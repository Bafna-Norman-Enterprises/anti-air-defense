import math
import sys
import numpy as np
import cv2

from simulator import VirtualCamera
from pid import PIDController
from track_manager import TrackManager
from hybrid_tracker import HybridFallbackTracker
from tracker import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
    PX_PER_DEG_X,
    PX_PER_DEG_Y,
    PAN_MIN,
    PAN_MAX,
    TILT_MIN,
    TILT_MAX,
    PAN_NEUTRAL,
    TILT_NEUTRAL,
    LOWER_HSV,
    UPPER_HSV,
    MIN_TARGET_RADIUS,
)


def run_scenario(
    name: str,
    flight_mode: str = "CRUISE",
    decoys: bool = False,
    occlusion_window: tuple[int, int] = None,
    num_frames: int = 240,
    max_rms_px: float = 55.0,
    min_lock_pct: float = 90.0,
) -> dict:
    """
    Runs a deterministic headless simulation scenario through the full Mark 1 pipeline
    (HSV Segmentation -> TrackManager TWS + IMMFilter2D -> Hybrid Fallback -> PID + Feedforward).
    """
    import time
    sim_cam = VirtualCamera(width=FRAME_WIDTH, height=FRAME_HEIGHT, target_fps=60)
    sim_cam.flight_mode_idx = sim_cam.FLIGHT_MODES.index(flight_mode)
    sim_cam.show_decoys = decoys
    sim_cam.frame_duration = 0.0  # Disable wall-clock sleep for fast headless T&E
    np.random.seed(42)

    tm = TrackManager(max_tracks=6, confirm_hits=3, max_tentative_misses=3, max_confirmed_misses=50)
    hybrid = HybridFallbackTracker()

    pan_pid = PIDController(kp=0.035, ki=0.008, kd=0.002, deadband=0.5, output_limit=12.0, integral_limit=20.0, d_filter_alpha=0.30)
    tilt_pid = PIDController(kp=0.035, ki=0.008, kd=0.002, deadband=0.5, output_limit=12.0, integral_limit=20.0, d_filter_alpha=0.30)

    current_pan = PAN_NEUTRAL
    current_tilt = TILT_NEUTRAL
    dt = 1.0 / 60.0
    frame_cx, frame_cy = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    errors_px = []
    tracked_frames = 0
    tqi_samples = []
    high_g_frames = 0
    eval_frames = 0
    warmup_frames = 10

    for idx in range(num_frames):
        # Advance simulator deterministically at 60 Hz without wall-clock sleep
        sim_cam.last_time = time.perf_counter() - dt
        _, frame = sim_cam.read()

        is_occluded = (
            occlusion_window is not None
            and occlusion_window[0] <= idx < occlusion_window[1]
        )

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        curr_gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, morph_kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidate_blobs = []
        if contours and not is_occluded:
            for c in contours:
                if cv2.contourArea(c) < 30:
                    continue
                ((_, _), radius) = cv2.minEnclosingCircle(c)
                if radius >= MIN_TARGET_RADIUS:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        bx = int(M["m10"] / M["m00"])
                        by = int(M["m01"] / M["m00"])
                        candidate_blobs.append({
                            "screen_x": bx,
                            "screen_y": by,
                            "pos_x": current_pan + (bx - frame_cx) / PX_PER_DEG_X,
                            "pos_y": current_tilt - (by - frame_cy) / PX_PER_DEG_Y,
                            "radius": radius,
                        })

        tm.step(
            candidate_blobs, dt, frame,
            current_pan, current_tilt, frame_cx, frame_cy,
            PX_PER_DEG_X, PX_PER_DEG_Y, is_occluded=is_occluded,
        )
        primary = tm.get_primary()

        state = "SRCH"
        if primary is not None and primary.misses == 0:
            est_pan, est_tilt = primary.kf.position
            if idx % 4 == 0 and primary.last_app_sim > 0.65:
                hybrid.update_reference(curr_gray, primary.last_screen_x, primary.last_screen_y, primary.last_radius)
            state = "LOCK"
        elif primary is not None and not is_occluded and hybrid.is_ready:
            pred_pan, pred_tilt = primary.kf.position
            pred_px = int(round(frame_cx + (pred_pan - current_pan) * PX_PER_DEG_X))
            pred_py = int(round(frame_cy - (pred_tilt - current_tilt) * PX_PER_DEG_Y))
            hyb_res = hybrid.track_fallback(curr_gray, pred_px, pred_py, primary.last_radius)
            if hyb_res is not None:
                hx, hy, _, _ = hyb_res
                est_pan, est_tilt = primary.kf.update(
                    current_pan + (hx - frame_cx) / PX_PER_DEG_X,
                    current_tilt - (hy - frame_cy) / PX_PER_DEG_Y,
                )
                primary.misses = 0
                state = "HYB"
            else:
                est_pan, est_tilt = primary.kf.position
                state = "CST"
        elif primary is not None:
            est_pan, est_tilt = primary.kf.position
            state = "CST"
        else:
            pan_pid.reset()
            tilt_pid.reset()
            hybrid.reset()

        if primary is not None and state in ("LOCK", "HYB", "CST"):
            tgt_x = frame_cx + (est_pan - current_pan) * PX_PER_DEG_X
            tgt_y = frame_cy - (est_tilt - current_tilt) * PX_PER_DEG_Y
            dx = tgt_x - frame_cx
            dy = tgt_y - frame_cy
            err_px = math.hypot(dx, dy)

            vel_x, vel_y = primary.kf.velocity
            d_pan = pan_pid.update(dx, dt, feedforward=0.95 * vel_x * dt)
            d_tilt = tilt_pid.update(-dy, dt, feedforward=0.95 * vel_y * dt)
            current_pan = float(np.clip(current_pan + d_pan, PAN_MIN, PAN_MAX))
            current_tilt = float(np.clip(current_tilt + d_tilt, TILT_MIN, TILT_MAX))
            sim_cam.set_gimbal_angles(current_pan, current_tilt)

            if idx >= warmup_frames:
                eval_frames += 1
                tracked_frames += 1
                errors_px.append(err_px)
                tqi_samples.append(primary.tqi)
                if primary.kf.active_mode == "HIGH-G":
                    high_g_frames += 1
        elif idx >= warmup_frames:
            eval_frames += 1

    sim_cam.release()

    rms_px = float(np.sqrt(np.mean(np.square(errors_px)))) if errors_px else 999.0
    lock_pct = (tracked_frames / max(eval_frames, 1)) * 100.0
    mean_tqi = float(np.mean(tqi_samples)) if tqi_samples else 0.0
    high_g_pct = (high_g_frames / max(tracked_frames, 1)) * 100.0
    passed = (rms_px <= max_rms_px) and (lock_pct >= min_lock_pct)

    return {
        "name": name,
        "rms_px": rms_px,
        "lock_pct": lock_pct,
        "mean_tqi": mean_tqi,
        "high_g_pct": high_g_pct,
        "passed": passed,
    }


def main():
    scenarios = [
        ("CRUISE_BASELINE", "CRUISE", False, None, 45.0, 95.0),
        ("EVASIVE_WEAVE", "EVASIVE", False, None, 85.0, 90.0),
        ("TURBULENT_GUSTS", "TURBULENT", False, None, 85.0, 90.0),
        ("DECOY_CLUTTER", "CRUISE", True, None, 55.0, 92.0),
        ("OCCLUSION_30F", "CRUISE", False, (90, 120), 65.0, 90.0),
    ]

    print("=" * 78)
    print(" BNE MARK 1 — AUTOMATED TEST & EVALUATION (T&E) BENCHMARK SUITE")
    print("=" * 78)
    print(f" {'SCENARIO':<18} | {'RMS ERR':>9} | {'LOCK %':>8} | {'MEAN TQI':>8} | {'IMM HI-G':>8} | {'STATUS':>6}")
    print("-" * 78)

    all_passed = True
    for name, mode, decoys, occ, max_rms, min_lock in scenarios:
        res = run_scenario(
            name=name,
            flight_mode=mode,
            decoys=decoys,
            occlusion_window=occ,
            max_rms_px=max_rms,
            min_lock_pct=min_lock,
        )
        status = "PASS" if res["passed"] else "FAIL"
        if not res["passed"]:
            all_passed = False
        print(
            f" {res['name']:<18} | {res['rms_px']:6.2f} px | {res['lock_pct']:6.1f}% | "
            f"{res['mean_tqi']:6.1f}% | {res['high_g_pct']:6.1f}% | {status:>6}"
        )

    print("=" * 78)
    if all_passed:
        print("[T&E RESULT] ALL 5 FLIGHT SCENARIOS PASSED ACCEPTANCE CRITERIA.")
        sys.exit(0)
    else:
        print("[T&E RESULT] ONE OR MORE SCENARIOS FAILED ACCEPTANCE CRITERIA.")
        sys.exit(1)


if __name__ == "__main__":
    main()
