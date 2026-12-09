import cv2
import numpy as np
import math
import time
import csv
import json
import os
import argparse
from datetime import datetime
from collections import deque
from simulator import VirtualCamera
from pid import PIDController
from kalman import KalmanFilter2D
from serial_interface import GimbalSerialController
from appearance import AppearanceModel
from hybrid_tracker import HybridFallbackTracker
from track_manager import TrackManager

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
DEFAULT_USE_SIMULATOR = True  # Can be toggled live using the 'C' key
CAMERA_INDEX = 0              # 0 = default computer webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Optical scaling (Logitech C270 / standard webcam FOV: ~55 deg H, ~42 deg V)
FOV_H = 55.0
FOV_V = 42.0
PX_PER_DEG_X = FRAME_WIDTH / FOV_H
PX_PER_DEG_Y = FRAME_HEIGHT / FOV_V

# Gimbal Travel Limits (degrees) - prevents cable twist and mechanical binding
PAN_MIN = 15.0
PAN_MAX = 165.0
TILT_MIN = 30.0
TILT_MAX = 150.0
PAN_NEUTRAL = 90.0
TILT_NEUTRAL = 90.0

# Telemetry and Calibration paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)
CSV_PATH = os.path.join(DATA_DIR, "tracking_telemetry.csv")
CALIBRATION_PATH = os.path.join(DATA_DIR, "hsv_calibration.json")
RAW_VIDEO_PATH = os.path.join(DATA_DIR, "flight_capture.avi")

# Default HSV Color Range for Pink / Magenta targets
# S >= 50 rejects washed-out curtains and glasses glare; V >= 65 catches indoor matte 3D prints
LOWER_HSV = np.array([145, 50, 65])
UPPER_HSV = np.array([179, 255, 255])

# Load custom user calibration if available
if os.path.exists(CALIBRATION_PATH):
    try:
        with open(CALIBRATION_PATH, "r") as f:
            _cfg = json.load(f)
            LOWER_HSV = np.array(_cfg["lower"])
            UPPER_HSV = np.array(_cfg["upper"])
            print(f"[CALIBRATION] Loaded custom HSV bounds: Lower={LOWER_HSV}, Upper={UPPER_HSV}")
    except Exception as e:
        print(f"[WARNING] Could not parse calibration file: {e}")

MIN_TARGET_RADIUS = 6     # Detect fast-moving or distant targets (pixels)

# HUD Colors (BGR format)
HUD_WHITE = (235, 235, 235)
HUD_DIM = (165, 165, 165)
HUD_DARK = (20, 20, 20)
RETICLE_GREEN = (120, 255, 120)  # Light green for optical lock
RETICLE_AMBER = (60, 200, 255)   # Amber/yellow for Kalman coasting


def apply_webcam_exposure(cap, manual_exposure: bool, exposure_val: int):
    """Configures manual fast-shutter exposure & white-balance lock on DirectShow webcams."""
    if cap is None or not cap.isOpened():
        return
    if manual_exposure:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # DirectShow manual mode
        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure_val))
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # DirectShow auto mode
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)


def open_webcam(index=CAMERA_INDEX, manual_exposure: bool = False, exposure_val: int = -5):
    """Attempts to open real computer webcam with MJPG fast streaming and zero latency."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Zero-latency frame buffer prevents stale frame lag
        # Read 2 warm-up frames so Logitech/DirectShow drivers accept exposure property changes
        cap.read()
        cap.read()
        apply_webcam_exposure(cap, manual_exposure, exposure_val)
        return cap
    return None


def init_csv():
    """Creates or updates the telemetry CSV file with complete headers."""
    headers = [
        "Timestamp", "Status", "Source", "Obj_X", "Obj_Y",
        "Frame_X", "Frame_Y", "Delta_X", "Delta_Y", "Error_Px",
        "Pan_Deg", "Tilt_Deg", "Vel_Pan", "Vel_Tilt"
    ]
    need_header = True
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, mode="r", newline="") as f:
            first_line = f.readline()
            if "Source" in first_line and "Vel_Pan" in first_line:
                need_header = False

    if need_header:
        with open(CSV_PATH, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)


def append_telemetry_row(
    tracking_state: str, use_simulator: bool, tgt_x: int, tgt_y: int,
    frame_cx: int, frame_cy: int, dx: int, dy: int, error_px: float,
    current_pan: float, current_tilt: float, vel_pan: float, vel_tilt: float
):
    """Appends one telemetry sample to the flight CSV log."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    source_tag = "SIM" if use_simulator else "CAM"
    with open(CSV_PATH, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            ts, tracking_state, source_tag,
            tgt_x, tgt_y, frame_cx, frame_cy, dx, dy, round(error_px, 2),
            round(current_pan, 2), round(current_tilt, 2),
            round(vel_pan, 2), round(vel_tilt, 2)
        ])
    return ts, source_tag


def draw_inverted_badge(img, text, x, y, bg_color=HUD_WHITE, text_color=HUD_DARK):
    """Draws a TGP-style solid highlight box with dark text."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 5, 4
    cv2.rectangle(img, (x - pad_x, y - th - pad_y), (x + tw + pad_x, y + pad_y), bg_color, -1)
    cv2.putText(img, text, (x, y), font, scale, text_color, thickness, cv2.LINE_AA)


def draw_tgp_frame(
    img, mode_label, tracking_state, elapsed_sec, fps, lock_pct,
    dx, dy, error_px, pan, tilt, vel_total, servo_status="MOCK",
    app_sim=1.0, target_label="OPT-PINK",
    track_id_label="TRK-01", tqi=99.0, flight_class="HOVER", active_tracks=0,
    imm_mode="CRUISE", imm_prob=0.20
):
    """Draws a clean military Targeting Pod (TGP) perimeter HUD."""
    h, w = img.shape[:2]
    m = 18  # Outer margin
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Perimeter Rails
    cv2.line(img, (m, m), (110, m), HUD_WHITE, 1)
    cv2.line(img, (215, m), (285, m), HUD_WHITE, 1)
    cv2.line(img, (375, m), (435, m), HUD_WHITE, 1)
    cv2.line(img, (515, m), (w - m, m), HUD_WHITE, 1)

    cv2.line(img, (m, h - m), (120, h - m), HUD_WHITE, 1)
    cv2.line(img, (205, h - m), (285, h - m), HUD_WHITE, 1)
    cv2.line(img, (355, h - m), (445, h - m), HUD_WHITE, 1)
    cv2.line(img, (535, h - m), (w - m, h - m), HUD_WHITE, 1)

    cv2.line(img, (m, m), (m, 145), HUD_WHITE, 1)
    cv2.line(img, (m, 235), (m, h - m), HUD_WHITE, 1)
    cv2.line(img, (w - m, m), (w - m, 145), HUD_WHITE, 1)
    cv2.line(img, (w - m, 335), (w - m, h - m), HUD_WHITE, 1)

    # 2. Top Rail Labels
    cv2.putText(img, "BNE-MK1", (120, m + 5), font, 0.45, HUD_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, mode_label, (295, m + 5), font, 0.45, HUD_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"SRV:{servo_status}", (445, m + 5), font, 0.42, HUD_WHITE, 1, cv2.LINE_AA)

    # 3. Left Rail Status Badge
    if tracking_state == "LOCK":
        draw_inverted_badge(img, "LOCK", m + 6, 175, bg_color=RETICLE_GREEN, text_color=HUD_DARK)
        cv2.putText(img, "TRK", (m + 6, 212), font, 0.45, HUD_WHITE, 1, cv2.LINE_AA)
    elif tracking_state == "HYB":
        draw_inverted_badge(img, "HYBRID", m + 2, 175, bg_color=(240, 220, 80), text_color=HUD_DARK)
        cv2.putText(img, "FLOW", (m + 4, 212), font, 0.43, (240, 220, 80), 1, cv2.LINE_AA)
    elif tracking_state == "CST":
        draw_inverted_badge(img, "COAST", m + 4, 175, bg_color=RETICLE_AMBER, text_color=HUD_DARK)
        cv2.putText(img, "KF", (m + 6, 212), font, 0.45, RETICLE_AMBER, 1, cv2.LINE_AA)
    else:
        draw_inverted_badge(img, "SCAN", m + 6, 175, bg_color=HUD_WHITE, text_color=HUD_DARK)
        cv2.putText(img, "SRCH", (m + 6, 212), font, 0.45, HUD_DIM, 1, cv2.LINE_AA)

    # 4. Right Rail Telemetry
    cv2.putText(img, f"{fps:04.1f} FPS", (w - m - 78, 45), font, 0.42, HUD_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"IV {lock_pct:05.1f}%", (w - m - 78, 65), font, 0.42, HUD_DIM, 1, cv2.LINE_AA)
    cv2.putText(img, f"PAN {pan:05.1f}", (w - m - 78, 85), font, 0.42, HUD_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"TLT {tilt:05.1f}", (w - m - 78, 105), font, 0.42, HUD_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"TWS {active_tracks:02d} TRK", (w - m - 82, 125), font, 0.36, HUD_DIM, 1, cv2.LINE_AA)
    if tracking_state in ("LOCK", "HYB", "CST"):
        cv2.putText(img, f"V {vel_total:04.1f}D/S", (w - m - 82, 145), font, 0.36, HUD_DIM, 1, cv2.LINE_AA)
        cv2.putText(img, f"TQI {int(tqi):02d}%", (w - m - 82, 165), font, 0.36,
                    RETICLE_GREEN if tqi >= 70.0 else RETICLE_AMBER, 1, cv2.LINE_AA)
        cv2.putText(img, flight_class[:9], (w - m - 82, 185), font, 0.34, (80, 220, 240), 1, cv2.LINE_AA)
        cv2.putText(img, track_id_label, (w - m - 82, 205), font, 0.36, HUD_WHITE, 1, cv2.LINE_AA)
        imm_col = RETICLE_AMBER if imm_mode == "HIGH-G" else RETICLE_GREEN
        cv2.putText(img, f"IMM {int(imm_prob * 100):02d}%", (w - m - 82, 223), font, 0.33, imm_col, 1, cv2.LINE_AA)

    # 5. Bottom Rail Indicators & Timer
    cv2.putText(img, target_label, (130, h - m + 5), font, 0.43, HUD_WHITE, 1, cv2.LINE_AA)
    draw_inverted_badge(img, "TGP", 302, h - m + 5, bg_color=HUD_WHITE, text_color=HUD_DARK)
    cv2.putText(img, "LOG:SPC", (455, h - m + 5), font, 0.43, HUD_DIM, 1, cv2.LINE_AA)

    mins = int(elapsed_sec // 60)
    secs = int(elapsed_sec % 60)
    cv2.putText(img, f"{mins:03d}:{secs:02d}", (w - m - 68, h - m - 14),
                font, 0.48, HUD_WHITE, 1, cv2.LINE_AA)

    # 6. Tracking Error Readout
    if tracking_state in ("LOCK", "HYB", "CST"):
        err_color = RETICLE_GREEN if tracking_state == "LOCK" else ((240, 220, 80) if tracking_state == "HYB" else RETICLE_AMBER)
        cv2.putText(img, f"ERR {error_px:05.1f} PX", (m + 10, h - m - 32),
                    font, 0.43, err_color, 1, cv2.LINE_AA)
        cv2.putText(img, f"dX {dx:+04d}  dY {dy:+04d}", (m + 10, h - m - 14),
                    font, 0.42, HUD_WHITE, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "SCANNING AIRSPACE", (m + 10, h - m - 14),
                    font, 0.41, HUD_DIM, 1, cv2.LINE_AA)


def draw_tgp_boresight(img, cx, cy):
    """Draws the crisp open-center TGP crosshair."""
    gap = 10
    arm = 28
    cv2.line(img, (cx - arm, cy), (cx - gap, cy), HUD_WHITE, 2, cv2.LINE_AA)
    cv2.line(img, (cx + gap, cy), (cx + arm, cy), HUD_WHITE, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy - arm), (cx, cy - gap), HUD_WHITE, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy + gap), (cx, cy + arm), HUD_WHITE, 2, cv2.LINE_AA)


def draw_target_reticle(img, x, y, r, color=RETICLE_GREEN, thickness=2, is_prediction=False):
    """Draws clean targeting brackets around the locked or predicted object."""
    d = int(r * 1.35)
    l = max(int(r * 0.45), 8)

    # Corner brackets
    cv2.line(img, (x - d, y - d), (x - d + l, y - d), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x - d, y - d), (x - d, y - d + l), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + d, y - d), (x + d - l, y - d), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + d, y - d), (x + d, y - d + l), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x - d, y + d), (x - d + l, y + d), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x - d, y + d), (x - d, y + d - l), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + d, y + d), (x + d - l, y + d), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + d, y + d), (x + d, y + d - l), color, thickness, cv2.LINE_AA)

    if is_prediction:
        cv2.circle(img, (x, y), 3, color, 1, cv2.LINE_AA)
    else:
        cv2.circle(img, (x, y), 2, color, -1, cv2.LINE_AA)


def draw_lead_pipper(
    img, tgt_x: int, tgt_y: int, vel_pan: float, vel_tilt: float,
    px_per_deg_x: float, px_per_deg_y: float, lead_time: float = 0.50,
    acc_pan: float = 0.0, acc_tilt: float = 0.0
) -> tuple[int, int]:
    """
    Renders a 2nd-order ballistic predictive lead pipper on the TGP HUD.
    Projects target position forward along the Kalman velocity & acceleration vectors:
        p_lead(t) = p_tgt + v * t + 0.5 * a * t^2
    """
    speed_deg = math.hypot(vel_pan, vel_tilt)
    if speed_deg < 2.0 and math.hypot(acc_pan, acc_tilt) < 15.0:
        return tgt_x, tgt_y  # Collapse lead indicator when target is nearly stationary

    def project_offset(tau: float) -> tuple[int, int]:
        dx_deg = vel_pan * tau + 0.5 * acc_pan * (tau * tau)
        dy_deg = vel_tilt * tau + 0.5 * acc_tilt * (tau * tau)
        return (
            int(round(tgt_x + dx_deg * px_per_deg_x)),
            int(round(tgt_y - dy_deg * px_per_deg_y)),
        )

    lead_x, lead_y = project_offset(lead_time)
    pipper_col = (80, 220, 240)  # Military tactical cyan reticle

    # 1. Curved segmented ballistic trajectory arc
    segments = 6
    for i in range(0, segments, 2):
        p1 = project_offset(lead_time * (i / segments))
        p2 = project_offset(lead_time * ((i + 1) / segments))
        cv2.line(img, p1, p2, pipper_col, 1, cv2.LINE_AA)

    # 2. Predictive Lead Pipper Reticle (open center dot with crosshair tick marks)
    pipper_r = 8
    cv2.circle(img, (lead_x, lead_y), pipper_r, pipper_col, 1, cv2.LINE_AA)
    cv2.circle(img, (lead_x, lead_y), 2, pipper_col, -1, cv2.LINE_AA)

    tick = 4
    cv2.line(img, (lead_x, lead_y - pipper_r - tick), (lead_x, lead_y - pipper_r), pipper_col, 1, cv2.LINE_AA)
    cv2.line(img, (lead_x, lead_y + pipper_r), (lead_x, lead_y + pipper_r + tick), pipper_col, 1, cv2.LINE_AA)
    cv2.line(img, (lead_x - pipper_r - tick, lead_y), (lead_x - pipper_r, lead_y), pipper_col, 1, cv2.LINE_AA)
    cv2.line(img, (lead_x + pipper_r, lead_y), (lead_x + pipper_r + tick, lead_y), pipper_col, 1, cv2.LINE_AA)

    # 3. Lead Time Telemetry Tag
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        img,
        f"+{lead_time:.2f}S",
        (lead_x + pipper_r + 4, lead_y + 4),
        font,
        0.33,
        pipper_col,
        1,
        cv2.LINE_AA,
    )

    return lead_x, lead_y


def main(video_path: str = None):
    init_csv()

    use_simulator = DEFAULT_USE_SIMULATOR if video_path is None else False
    sim_cam = VirtualCamera(width=FRAME_WIDTH, height=FRAME_HEIGHT, target_fps=60)
    webcam = None
    video_cap = cv2.VideoCapture(video_path) if video_path is not None else None
    if video_path is not None and (video_cap is None or not video_cap.isOpened()):
        print(f"[WARNING] Could not open video '{video_path}'. Falling back to Simulator.")
        video_path = None
        video_cap = None
        use_simulator = DEFAULT_USE_SIMULATOR

    def get_frame():
        nonlocal webcam, use_simulator, video_cap, video_path
        if video_cap is not None:
            ret, f = video_cap.read()
            if not ret or f is None:
                video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop playback seamlessly
                ret, f = video_cap.read()
            if not ret or f is None:
                return sim_cam.read()
            if f.shape[1] != FRAME_WIDTH or f.shape[0] != FRAME_HEIGHT:
                f = cv2.resize(f, (FRAME_WIDTH, FRAME_HEIGHT))
            time.sleep(1.0 / 30.0)
            return True, f
        if use_simulator:
            return sim_cam.read()
        else:
            if webcam is None or not webcam.isOpened():
                webcam = open_webcam(manual_exposure=manual_exposure, exposure_val=exposure_val)
                if webcam is None:
                    print("[WARNING] Could not open computer webcam. Reverting to Simulator.")
                    use_simulator = True
                    return sim_cam.read()
            ret, f = webcam.read()
            if not ret or f is None:
                print("[WARNING] Frame capture dropped from webcam. Reverting to Simulator.")
                use_simulator = True
                return sim_cam.read()
            # Resize if needed
            if f.shape[1] != FRAME_WIDTH or f.shape[0] != FRAME_HEIGHT:
                f = cv2.resize(f, (FRAME_WIDTH, FRAME_HEIGHT))
            return True, f

    # Closed-loop PID Controllers - Tuned for high-speed evasion and rapid drops
    pan_pid = PIDController(
        kp=0.035, ki=0.008, kd=0.002,
        deadband=0.5, output_limit=12.0,
        integral_limit=20.0, d_filter_alpha=0.30,
    )

    tilt_pid = PIDController(
        kp=0.035, ki=0.008, kd=0.002,
        deadband=0.5, output_limit=12.0,
        integral_limit=20.0, d_filter_alpha=0.30,
    )

    # Multi-Target Track-While-Scan (MTT/TWS) Engine + Hybrid Texture/Flow Fallback
    tm = TrackManager(
        max_tracks=6,
        confirm_hits=3,
        max_tentative_misses=3,
        max_confirmed_misses=50,
    )
    hybrid = HybridFallbackTracker()

    serial_gimbal = GimbalSerialController()

    current_pan = PAN_NEUTRAL
    current_tilt = TILT_NEUTRAL
    scan_sweep_dir = 1.0

    frame_times = deque(maxlen=30)
    start_t = time.perf_counter()
    prev_t = start_t

    total_frames = 0
    locked_frames = 0
    show_mask = False
    flir_mode = False
    occlusion_until = 0.0
    log_flash_until = 0.0
    target_radius = 22
    current_app_sim = 1.0
    current_tqi = 0.0
    current_flight_class = "HOVER"
    current_track_label = "TRK-01"
    show_pipper = True
    lead_time = 0.50

    # Interactive Click-to-Designate, Static Background Subtraction, Exclusion Zones & Fullscreen state
    designated_click = None
    designation_flash_until = 0.0
    designated_color_name = "OPT-PINK"
    designation_msg = ""
    is_fullscreen = False
    bg_snapshot = None
    bg_flash_until = 0.0
    bg_flash_msg = ""
    prev_gray = None
    blacklist_zones = []      # [(x, y, radius), ...] permanent No-Track zones ('X' key)
    temp_reject_zones = []    # [(x, y, radius, expire_t), ...] cooldown zones ('N' key)
    allow_bright_pale = False
    manual_exposure = False
    exposure_val = -5
    continuous_recording = False
    video_writer = None

    lower_hsv = LOWER_HSV.copy()
    upper_hsv = UPPER_HSV.copy()

    WINDOW_NAME = "BNE Mark 1 | TGP Optical HUD"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, FRAME_WIDTH, FRAME_HEIGHT)

    def on_mouse_click(event, x, y, flags, param):
        nonlocal designated_click
        if event == cv2.EVENT_LBUTTONDOWN:
            designated_click = (int(np.clip(x, 0, FRAME_WIDTH - 1)), int(np.clip(y, 0, FRAME_HEIGHT - 1)))

    cv2.setMouseCallback(WINDOW_NAME, on_mouse_click)

    print("[BNE MARK 1] Optical Tracker Online.")
    print("[CONTROLS] Click = Lock | N = Next | X = Blacklist | B = Zero BG | E = Exposure | [/] = Shutter | V = CSV Rec | G = Raw Video | F = Fullscreen | C = Cam/Sim | R = Reset | Q = Quit")

    while True:
        ret, frame = get_frame()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        if video_writer is not None:
            video_writer.write(frame)

        curr_t = time.perf_counter()
        dt = max(min(curr_t - prev_t, 0.05), 1e-4)
        frame_times.append(curr_t - prev_t)
        prev_t = curr_t

        total_frames += 1
        height, width = frame.shape[:2]
        frame_cx, frame_cy = width // 2, height // 2

        # Process Operator Click-to-Lock Designation
        if designated_click is not None:
            cx, cy = designated_click
            designated_click = None

            # Tight 11x11 patch prevents background bleeding on small/thin 3D-printed toys
            px1 = max(0, cx - 5)
            py1 = max(0, cy - 5)
            px2 = min(width, cx + 6)
            py2 = min(height, cy + 6)
            patch = frame[py1:py2, px1:px2]

            if patch.size > 0:
                patch_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                med_h = int(np.median(patch_hsv[:, :, 0]))
                med_s = int(np.median(patch_hsv[:, :, 1]))
                med_v = int(np.median(patch_hsv[:, :, 2]))

                # Guard: Reject desaturated/neutral objects (walls, desks, glare, shadows)
                if med_s < 40:
                    designation_msg = "REJECTED: LOW SATURATION (CLICK COLORFUL OBJECT)"
                    designation_flash_until = curr_t + 2.0
                    print(f"[DESIGNATION REJECTED] S={med_s} < 40. Please click a colorful target.")
                elif med_v < 35:
                    designation_msg = "REJECTED: TOO DARK (CLICK WELL-LIT OBJECT)"
                    designation_flash_until = curr_t + 2.0
                    print(f"[DESIGNATION REJECTED] V={med_v} < 35. Target is too dark.")
                else:
                    # Tight, robust color bounds with saturation floor to block curtains & glare
                    std_h = float(np.std(patch_hsv[:, :, 0]))
                    std_s = float(np.std(patch_hsv[:, :, 1]))
                    h_span = max(int(std_h * 2.2), 14)
                    s_span = max(int(std_s * 2.0), 35)

                    lower_h = med_h - h_span  # May be negative for red wrap-around
                    upper_h = med_h + h_span  # May exceed 179 for red wrap-around
                    lower_s = max(40, med_s - s_span)
                    upper_s = min(255, med_s + s_span)
                    lower_v = max(35, med_v - 75)
                    upper_v = min(255, med_v + 75)

                    lower_hsv = np.array([lower_h, lower_s, lower_v])
                    upper_hsv = np.array([upper_h, upper_s, upper_v])

                    if med_h < 10 or med_h > 168:
                        designated_color_name = "OPT-RED"
                    elif 10 <= med_h < 26:
                        designated_color_name = "OPT-ORANGE"
                    elif 26 <= med_h < 35:
                        designated_color_name = "OPT-YELLOW"
                    elif 35 <= med_h < 85:
                        designated_color_name = "OPT-GREEN"
                    elif 85 <= med_h < 130:
                        designated_color_name = "OPT-BLUE"
                    elif 130 <= med_h < 152:
                        designated_color_name = "OPT-PURPLE"
                    else:
                        designated_color_name = "OPT-PINK"

                    allow_bright_pale = (med_v > 205 and med_s < 85)
                    hybrid.reset()
                    hybrid.update_reference(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cx, cy, radius=18.0)

                    meas_pan = current_pan + (cx - frame_cx) / PX_PER_DEG_X
                    meas_tilt = current_tilt - (cy - frame_cy) / PX_PER_DEG_Y
                    tm.designate_at(meas_pan, meas_tilt, cx, cy, frame, radius=18.0)

                    designation_msg = f"DESIGNATED: {designated_color_name}"
                    designation_flash_until = curr_t + 1.5
                    print(f"[OPERATOR DESIGNATION] Locked on HSV({med_h}, {med_s}, {med_v}) -> Label: {designated_color_name}")

        is_occluded = curr_t < occlusion_until
        # Expire old temporary target-cycle cooldowns
        temp_reject_zones = [z for z in temp_reject_zones if z[3] > curr_t]

        # 1. Color Segmentation with Motion & Static Background Clutter Rejection
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Frame-to-frame motion mask (helps prioritize moving toys over static curtains)
        curr_gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and not use_simulator:
            frame_diff = cv2.absdiff(curr_gray, prev_gray)
            _, motion_mask = cv2.threshold(frame_diff, 16, 255, cv2.THRESH_BINARY)
            motion_mask = cv2.dilate(motion_mask, None, iterations=2)
        else:
            motion_mask = None
        prev_gray = curr_gray

        if lower_hsv[0] < 0:
            # Dual wrap-around mask for red
            mask1 = cv2.inRange(hsv, np.array([0, lower_hsv[1], lower_hsv[2]]), np.array([upper_hsv[0], upper_hsv[1], upper_hsv[2]]))
            mask2 = cv2.inRange(hsv, np.array([180 + lower_hsv[0], lower_hsv[1], lower_hsv[2]]), np.array([179, upper_hsv[1], upper_hsv[2]]))
            mask = cv2.bitwise_or(mask1, mask2)
        elif upper_hsv[0] > 179:
            mask1 = cv2.inRange(hsv, np.array([lower_hsv[0], lower_hsv[1], lower_hsv[2]]), np.array([179, upper_hsv[1], upper_hsv[2]]))
            mask2 = cv2.inRange(hsv, np.array([0, lower_hsv[1], lower_hsv[2]]), np.array([upper_hsv[0] - 180, upper_hsv[1], upper_hsv[2]]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

        # Anti-Glare Filter: monitor glare on eyeglasses is high-brightness + low-saturation
        if not use_simulator and not allow_bright_pale:
            glare_mask = (hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 85)
            mask[glare_mask] = 0

        # If operator captured a static room snapshot ('B' key), erase all stationary background
        if bg_snapshot is not None and not use_simulator:
            bg_diff = cv2.absdiff(blurred, bg_snapshot)
            fg_mask = (np.max(bg_diff, axis=2) > 22).astype(np.uint8) * 255
            mask = cv2.bitwise_and(mask, fg_mask)

        # Single-pass 3x3 morphology cleans noise without destroying thin motion streaks
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, morph_kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 2. Multi-Candidate Detection & Validation Gating (Aerospace NNDA)
        candidate_blobs = []
        rejected_clutter = []
        best_target = None
        optical_detected = False

        if contours and not is_occluded:
            has_primary = tm.get_primary() is not None
            for c in contours:
                area = cv2.contourArea(c)
                # Require larger area when scanning to ignore tiny glasses glare specks
                min_area = 85 if (not has_primary and not use_simulator) else 30
                if area < min_area:
                    continue
                ((cx, cy), radius) = cv2.minEnclosingCircle(c)
                if radius >= MIN_TARGET_RADIUS:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        blob_x = int(M["m10"] / M["m00"])
                        blob_y = int(M["m01"] / M["m00"])

                        # Skip any candidate inside a permanent ('X') or temporary ('N') exclusion zone
                        in_blacklist = any(
                            math.hypot(blob_x - bx, blob_y - by) <= br
                            for (bx, by, br) in blacklist_zones
                        )
                        in_temp_reject = any(
                            math.hypot(blob_x - rx, blob_y - ry) <= rr
                            for (rx, ry, rr, _) in temp_reject_zones
                        )
                        if in_blacklist or in_temp_reject:
                            continue

                        meas_pan = current_pan + (blob_x - frame_cx) / PX_PER_DEG_X
                        meas_tilt = current_tilt - (blob_y - frame_cy) / PX_PER_DEG_Y

                        blob_dict = {
                            "screen_x": blob_x,
                            "screen_y": blob_y,
                            "pos_x": meas_pan,
                            "pos_y": meas_tilt,
                            "radius": radius,
                        }

                        # Compute acquisition score on real webcam so moving, saturated toys beat static curtains/glare
                        if not use_simulator:
                            bx, by, bw, bh = cv2.boundingRect(c)
                            sat_roi = hsv[by:by + bh, bx:bx + bw, 1]
                            mean_sat = float(np.mean(sat_roi)) if sat_roi.size > 0 else 0.0
                            if motion_mask is not None:
                                mot_roi = motion_mask[by:by + bh, bx:bx + bw]
                                motion_score = float(np.mean(mot_roi)) / 255.0 if mot_roi.size > 0 else 0.0
                            else:
                                motion_score = 0.0
                            dist_norm = math.hypot(blob_x - frame_cx, blob_y - frame_cy) / 400.0
                            blob_dict["acq_score"] = (
                                (motion_score * 3.0)
                                + (mean_sat / 255.0) * 1.5
                                + min(area / 2000.0, 1.0)
                                - (dist_norm * 0.4)
                            )

                        candidate_blobs.append(blob_dict)

        # 3. Multi-Target Track-While-Scan (TWS) Update & Primary Target Selection
        tm.step(
            candidate_blobs, dt, frame,
            current_pan, current_tilt, frame_cx, frame_cy,
            PX_PER_DEG_X, PX_PER_DEG_Y, is_occluded=is_occluded,
        )
        primary = tm.get_primary()

        if primary is not None and primary.misses == 0:
            est_pan, est_tilt = primary.kf.position
            target_radius = int(primary.last_radius)
            current_app_sim = primary.last_app_sim
            current_tqi = primary.tqi
            current_flight_class = primary.flight_class
            current_track_label = primary.label
            if total_frames % 4 == 0 and current_app_sim > 0.65:
                hybrid.update_reference(curr_gray, primary.last_screen_x, primary.last_screen_y, target_radius)
            tracking_state = "LOCK"
            locked_frames += 1
            optical_detected = True
        elif primary is not None and not is_occluded and hybrid.is_ready:
            # Hybrid Fallback: Optical Flow / NCC Template keeps lock if color drops out in shadow/glare
            pred_pan, pred_tilt = primary.kf.position
            pred_px = int(round(frame_cx + (pred_pan - current_pan) * PX_PER_DEG_X))
            pred_py = int(round(frame_cy - (pred_tilt - current_tilt) * PX_PER_DEG_Y))
            hyb_res = hybrid.track_fallback(curr_gray, pred_px, pred_py, target_radius)
            if hyb_res is not None:
                hx, hy, h_conf, _ = hyb_res
                hyb_pan = current_pan + (hx - frame_cx) / PX_PER_DEG_X
                hyb_tilt = current_tilt - (hy - frame_cy) / PX_PER_DEG_Y
                est_pan, est_tilt = primary.kf.update(hyb_pan, hyb_tilt)
                primary.misses = 0
                primary.status = "CONFIRMED"
                primary.classify_kinematics()
                primary.update_quality(matched=True, d2=2.0)
                current_tqi = primary.tqi
                current_flight_class = primary.flight_class
                current_track_label = primary.label
                tracking_state = "HYB"
                locked_frames += 1
            else:
                est_pan, est_tilt = primary.kf.position
                current_tqi = primary.tqi
                current_flight_class = primary.flight_class
                current_track_label = primary.label
                tracking_state = "CST"
        elif primary is not None:
            est_pan, est_tilt = primary.kf.position
            current_tqi = primary.tqi
            current_flight_class = primary.flight_class
            current_track_label = primary.label
            tracking_state = "CST"
        else:
            tracking_state = "SRCH"
            pan_pid.reset()
            tilt_pid.reset()
            hybrid.reset()
            current_app_sim = 1.0
            current_tqi = 0.0
            current_flight_class = "HOVER"
            current_track_label = "TRK-00"

        # 4. Closed-Loop Tracking with Kinematic Velocity Feedforward
        dx, dy, error_px = 0, 0, -1.0
        tgt_x, tgt_y = -1, -1

        if tracking_state in ("LOCK", "HYB", "CST") and primary is not None:
            tgt_x = int(round(frame_cx + (est_pan - current_pan) * PX_PER_DEG_X))
            tgt_y = int(round(frame_cy - (est_tilt - current_tilt) * PX_PER_DEG_Y))

            dx = tgt_x - frame_cx
            dy = tgt_y - frame_cy
            error_px = math.hypot(dx, dy)

            # Velocity Feedforward: target motion in this time step (degrees)
            # Injects 95% forward rate to bypass mechanical servo lag and catch fast drops/throws
            vel_x, vel_y = primary.kf.velocity
            ff_pan = 0.95 * (vel_x * dt)
            ff_tilt = 0.95 * (vel_y * dt)

            d_pan = pan_pid.update(dx, dt, feedforward=ff_pan)
            d_tilt = tilt_pid.update(-dy, dt, feedforward=ff_tilt)

            current_pan = float(np.clip(current_pan + d_pan, PAN_MIN, PAN_MAX))
            current_tilt = float(np.clip(current_tilt + d_tilt, TILT_MIN, TILT_MAX))

            if use_simulator:
                sim_cam.set_gimbal_angles(current_pan, current_tilt)
            serial_gimbal.send_angles(current_pan, current_tilt)

        elif tracking_state == "SRCH":
            scan_speed = 35.0  # deg/s
            current_pan += scan_sweep_dir * (scan_speed * dt)
            if current_pan >= 145.0:
                current_pan = 145.0
                scan_sweep_dir = -1.0
            elif current_pan <= 35.0:
                current_pan = 35.0
                scan_sweep_dir = 1.0

            current_tilt += (TILT_NEUTRAL - current_tilt) * 0.1
            if use_simulator:
                sim_cam.set_gimbal_angles(current_pan, current_tilt)
            serial_gimbal.send_angles(current_pan, current_tilt)

        # 5. Display Frame Preparation & Velocity/Acceleration Extraction
        if primary is not None:
            vel_pan, vel_tilt = primary.kf.velocity
            acc_pan, acc_tilt = primary.kf.acceleration
        else:
            vel_pan, vel_tilt = 0.0, 0.0
            acc_pan, acc_tilt = 0.0, 0.0
        vel_total = math.hypot(vel_pan, vel_tilt)

        if flir_mode:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            display = frame

        # Draw permanent No-Track Blacklist Zones ('X' key) on live webcam
        if not use_simulator and blacklist_zones:
            for (bx, by, br) in blacklist_zones:
                cv2.circle(display, (bx, by), br, (65, 65, 160), 1, cv2.LINE_AA)
                cv2.line(display, (bx - 6, by - 6), (bx + 6, by + 6), (65, 65, 160), 1, cv2.LINE_AA)
                cv2.line(display, (bx - 6, by + 6), (bx + 6, by - 6), (65, 65, 160), 1, cv2.LINE_AA)

        # Draw Secondary Track-While-Scan (TWS) Targets
        font = cv2.FONT_HERSHEY_SIMPLEX
        secondary_tracks = tm.get_secondary_tracks()
        for sec in secondary_tracks:
            sx, sy = sec.last_screen_x, sec.last_screen_y
            sr = max(int(sec.last_radius * 1.15), 10)
            sec_col = (180, 180, 100) if sec.status == "CONFIRMED" else (110, 110, 140)
            cv2.rectangle(display, (sx - sr, sy - sr), (sx + sr, sy + sr), sec_col, 1, cv2.LINE_AA)
            cv2.putText(display, f"{sec.label} {int(sec.tqi)}%", (sx - sr, sy - sr - 4),
                        font, 0.33, sec_col, 1, cv2.LINE_AA)

        # Draw Target Reticle & Ballistic Lead Pipper for Primary Target
        if tracking_state in ("LOCK", "HYB", "CST"):
            is_pred = (tracking_state == "CST")
            if tracking_state == "LOCK":
                reticle_col = RETICLE_GREEN
            elif tracking_state == "HYB":
                reticle_col = (240, 220, 80)
            else:
                reticle_col = RETICLE_AMBER
            cv2.line(display, (frame_cx, frame_cy), (tgt_x, tgt_y), (80, 140, 80), 1, cv2.LINE_AA)
            draw_target_reticle(display, tgt_x, tgt_y, target_radius, color=reticle_col, is_prediction=is_pred)

            # 2nd-order Ballistic Predictive Lead Indicator
            if show_pipper:
                draw_lead_pipper(
                    display, tgt_x, tgt_y, vel_pan, vel_tilt,
                    PX_PER_DEG_X, PX_PER_DEG_Y, lead_time=lead_time,
                    acc_pan=acc_pan, acc_tilt=acc_tilt
                )

        # Continuous Flight Recording ('V' key)
        if continuous_recording:
            append_telemetry_row(
                tracking_state, use_simulator, tgt_x, tgt_y,
                frame_cx, frame_cy, dx, dy, error_px,
                current_pan, current_tilt, vel_pan, vel_tilt
            )

        # 6. Telemetry & FPS
        avg_fps = len(frame_times) / max(sum(frame_times), 1e-6)
        lock_pct = (locked_frames / total_frames) * 100.0
        elapsed_sec = curr_t - start_t

        # Mode label (e.g. SIM:CRU, SIM:EVA, SIM:TRB, VID:PLAY, or CAM)
        if video_cap is not None:
            mode_label = "VID:PLAY"
        elif use_simulator:
            mode_label = f"SIM:{sim_cam.flight_mode[:3]}"
        else:
            mode_label = f"CAM:E{exposure_val}" if manual_exposure else "CAM:AUTO"

        servo_tag = "LINK" if serial_gimbal.is_connected else "MOCK"

        # 7. Draw HUD
        active_tws_count = len([t for t in tm.tracks.values() if t.status in ("CONFIRMED", "COAST")])
        imm_mode = primary.kf.active_mode if primary is not None else "CRUISE"
        imm_prob = primary.kf.maneuver_prob if primary is not None else 0.20
        draw_tgp_boresight(display, frame_cx, frame_cy)
        draw_tgp_frame(
            display, mode_label, tracking_state, elapsed_sec, avg_fps, lock_pct,
            dx, dy, error_px, current_pan, current_tilt, vel_total,
            servo_status=servo_tag, app_sim=current_app_sim,
            target_label=designated_color_name,
            track_id_label=current_track_label,
            tqi=current_tqi,
            flight_class=current_flight_class,
            active_tracks=active_tws_count,
            imm_mode=imm_mode,
            imm_prob=imm_prob,
        )

        if continuous_recording:
            draw_inverted_badge(display, "REC", 26, 45, bg_color=(60, 60, 220), text_color=HUD_WHITE)
        if video_writer is not None:
            draw_inverted_badge(display, "VID REC", 26, 66, bg_color=(60, 60, 220), text_color=HUD_WHITE)

        if curr_t < bg_flash_until:
            draw_inverted_badge(display, bg_flash_msg, frame_cx - 115, 45,
                                bg_color=(120, 230, 255), text_color=HUD_DARK)
        elif curr_t < designation_flash_until:
            badge_bg = (240, 220, 80) if "REJECTED" not in designation_msg else (60, 60, 200)
            badge_text = HUD_DARK if "REJECTED" not in designation_msg else HUD_WHITE
            badge_x = frame_cx - 145 if "REJECTED" in designation_msg else frame_cx - 100
            draw_inverted_badge(display, designation_msg, badge_x, 45,
                                bg_color=badge_bg, text_color=badge_text)

        if is_occluded:
            rem = occlusion_until - curr_t
            draw_inverted_badge(display, f"OCCLUSION PULSE ({rem:.1f}S)", frame_cx - 95, 66,
                                bg_color=RETICLE_AMBER, text_color=HUD_DARK)

        if bg_snapshot is not None and not use_simulator:
            draw_inverted_badge(display, "BG ZEROED", frame_cx - 42, 66,
                                bg_color=(90, 140, 90), text_color=HUD_WHITE)

        if use_simulator and sim_cam.show_decoys:
            draw_inverted_badge(display, "CLUTTER / DECOYS ACTIVE", frame_cx - 90, 87,
                                bg_color=(60, 60, 180), text_color=HUD_WHITE)

        if curr_t < log_flash_until:
            draw_inverted_badge(display, "EVENT LOGGED", frame_cx - 52, height - 42,
                                bg_color=RETICLE_GREEN, text_color=HUD_DARK)

        cv2.imshow(WINDOW_NAME, display)
        if show_mask:
            cv2.imshow("BNE Mark 1 | HSV Mask Debug", mask)

        # 8. Keyboard Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            ts, source_tag = append_telemetry_row(
                tracking_state, use_simulator, tgt_x, tgt_y,
                frame_cx, frame_cy, dx, dy, error_px,
                current_pan, current_tilt, vel_pan, vel_tilt
            )
            log_flash_until = curr_t + 0.8
            print(f"[LOGGED] {ts} | {source_tag} | {tracking_state} | ERR: {error_px:.2f} px | VEL: {vel_total:.1f} d/s")
        elif key in (ord("v"), ord("V")):
            continuous_recording = not continuous_recording
            bg_flash_msg = "FLIGHT RECORDING: ON" if continuous_recording else "FLIGHT RECORDING: OFF"
            bg_flash_until = curr_t + 1.5
            print(f"[TELEMETRY] Continuous Flight Recording: {'ON' if continuous_recording else 'OFF'} -> {CSV_PATH}")
        elif key in (ord("g"), ord("G")):
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                video_writer = cv2.VideoWriter(RAW_VIDEO_PATH, fourcc, 30.0, (FRAME_WIDTH, FRAME_HEIGHT))
                bg_flash_msg = "RAW VIDEO REC: ON"
                print(f"[VIDEO] Recording raw frames to {RAW_VIDEO_PATH}")
            else:
                video_writer.release()
                video_writer = None
                bg_flash_msg = "RAW VIDEO SAVED"
                print(f"[VIDEO] Saved raw video -> {RAW_VIDEO_PATH}")
            bg_flash_until = curr_t + 1.5
        elif key in (ord("e"), ord("E")):
            if not use_simulator and webcam is not None:
                manual_exposure = not manual_exposure
                apply_webcam_exposure(webcam, manual_exposure, exposure_val)
                bg_flash_msg = f"MANUAL EXP: {exposure_val}" if manual_exposure else "AUTO EXPOSURE"
                bg_flash_until = curr_t + 1.5
                print(f"[OPTICS] Webcam Exposure Mode: {bg_flash_msg}")
        elif key in (ord("["), ord("{")):
            if not use_simulator and webcam is not None:
                manual_exposure = True
                exposure_val = max(-10, exposure_val - 1)
                apply_webcam_exposure(webcam, True, exposure_val)
                bg_flash_msg = f"SHUTTER FASTER: EXP {exposure_val}"
                bg_flash_until = curr_t + 1.2
                print(f"[OPTICS] Manual Exposure: {exposure_val} (Faster shutter / less blur)")
        elif key in (ord("]"), ord("}")):
            if not use_simulator and webcam is not None:
                manual_exposure = True
                exposure_val = min(-1, exposure_val + 1)
                apply_webcam_exposure(webcam, True, exposure_val)
                bg_flash_msg = f"SHUTTER BRIGHTER: EXP {exposure_val}"
                bg_flash_until = curr_t + 1.2
                print(f"[OPTICS] Manual Exposure: {exposure_val} (Brighter)")
        elif key in (ord("n"), ord("N")):
            # Cycle to next track in TWS table, or put a 4s cooldown if only 1 track exists
            if primary is not None:
                if len(tm.tracks) > 1:
                    nxt = tm.cycle_primary()
                    hybrid.reset()
                    bg_flash_msg = f"CYCLED -> {nxt.label}"
                    print(f"[TWS] Switched Primary Target to {nxt.label} ({nxt.flight_class})")
                else:
                    if tgt_x >= 0:
                        temp_reject_zones.append((tgt_x, tgt_y, 65, curr_t + 4.0))
                    tm.tracks.pop(primary.track_id, None)
                    tm.primary_id = None
                    hybrid.reset()
                    bg_flash_msg = "REJECTED TARGET (4S COOLDOWN)"
                    print("[TWS] Rejected current lock for 4s. Searching for next target...")
                bg_flash_until = curr_t + 1.5
        elif key in (ord("x"), ord("X")):
            # Permanently blacklist current locked spot ('X' = No-Track Zone, cleared with 'R')
            if primary is not None and tgt_x >= 0:
                blacklist_zones.append((tgt_x, tgt_y, 70))
                tm.tracks.pop(primary.track_id, None)
                tm.primary_id = None
                hybrid.reset()
                bg_flash_msg = "NO-TRACK ZONE ADDED (R=CLEAR)"
                bg_flash_until = curr_t + 1.8
                print(f"[BLACKLIST] Added permanent 70px No-Track Zone at ({tgt_x}, {tgt_y}). Press 'R' to clear.")
        elif key in (ord("b"), ord("B")):
            if not use_simulator:
                if bg_snapshot is None:
                    bg_snapshot = blurred.copy()
                    tm.reset()
                    hybrid.reset()
                    bg_flash_msg = "STATIC BACKGROUND ZEROED"
                    print("[OPTICS] Static room background captured & masked out! Press 'B' again to clear.")
                else:
                    bg_snapshot = None
                    bg_flash_msg = "BACKGROUND MASK CLEARED"
                    print("[OPTICS] Static background mask cleared.")
                bg_flash_until = curr_t + 1.8
        elif key == ord("c"):
            # Toggle between Simulator and Real Webcam
            use_simulator = not use_simulator
            if not use_simulator and webcam is None:
                webcam = open_webcam(manual_exposure=manual_exposure, exposure_val=exposure_val)
            tm.reset()
            hybrid.reset()
            print(f"[FEED] Switched Video Source: {'SIMULATOR' if use_simulator else 'REAL WEBCAM'}")
        elif key == ord("t"):
            # Cycle simulator flight dynamics profile
            if use_simulator:
                new_mode = sim_cam.cycle_flight_mode()
                print(f"[TARGET] Flight Dynamics Profile: {new_mode}")
        elif key == ord("d"):
            # Toggle simulated clutter / decoys in simulator
            if use_simulator:
                d_state = sim_cam.toggle_decoys()
                print(f"[CLUTTER] Simulated Decoys: {'ACTIVE' if d_state else 'DISABLED'}")
        elif key == ord("p"):
            # Toggle Predictive Lead Pipper
            show_pipper = not show_pipper
            print(f"[HUD] Predictive Lead Pipper (+{lead_time:.2f}s): {'ENABLED' if show_pipper else 'DISABLED'}")
        elif key in (ord("f"), ord("F")):
            # Fullscreen toggle
            is_fullscreen = not is_fullscreen
            if is_fullscreen:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                print("[DISPLAY] Fullscreen: ON (Press 'F' again to exit)")
            else:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, FRAME_WIDTH, FRAME_HEIGHT)
                print("[DISPLAY] Fullscreen: OFF (Standard 640x480)")
        elif key in (ord("i"), ord("I")):
            flir_mode = not flir_mode
            print(f"[OPTICS] FLIR / Infrared Mode: {'ON' if flir_mode else 'OFF'}")
        elif key == ord("o"):
            occlusion_until = curr_t + 1.2
            print("[TEST] 1.2s Occlusion Pulse triggered! Watch Kalman coasting.")
        elif key == ord("r"):
            current_pan = PAN_NEUTRAL
            current_tilt = TILT_NEUTRAL
            pan_pid.reset()
            tilt_pid.reset()
            tm.reset()
            hybrid.reset()
            bg_snapshot = None
            blacklist_zones.clear()
            temp_reject_zones.clear()
            allow_bright_pale = False
            lower_hsv = LOWER_HSV.copy()
            upper_hsv = UPPER_HSV.copy()
            designated_color_name = "OPT-PINK"
            occlusion_until = 0.0
            serial_gimbal.send_angles(PAN_NEUTRAL, TILT_NEUTRAL)
            if use_simulator:
                sim_cam.reset_target()
            print("[RESET] Gimbal, target, background, blacklist zones, and color thresholds reset.")
        elif key == ord("m"):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow("BNE Mark 1 | HSV Mask Debug")
        elif key == ord("q"):
            break

    sim_cam.release()
    if webcam is not None:
        webcam.release()
    if video_cap is not None:
        video_cap.release()
    if video_writer is not None:
        video_writer.release()
    serial_gimbal.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BNE Mark 1 Optical Tracker")
    parser.add_argument("--video", type=str, default=None, help="Optional path to raw video file for deterministic replay")
    args = parser.parse_args()
    main(video_path=args.video)
