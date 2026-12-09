import threading
import cv2
from flask import Flask, Response, jsonify, request, render_template_string, send_from_directory
import time
import argparse
import os
import shutil
import logging
import gc
import subprocess
import json
import math
import copy
from datetime import datetime
import numpy as np
import requests
from collections import deque
from ultralytics import YOLO

# --- Hailo Platform Imports ---
try:
    from hailo_platform import (
        HEF, VDevice, HailoStreamInterface, InferVStreams,
        ConfigureParams, InputVStreamParams, OutputVStreamParams, FormatType
    )
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False

# --- Arguments ---
parser = argparse.ArgumentParser(description="LSF Tech YOLO26 Dual Camera ROI Inspection")
parser.add_argument('--input1', type=str, default='/dev/video0', help="Camera 1 Device Path")
parser.add_argument('--input2', type=str, default='/dev/video2', help="Camera 2 Device Path")
parser.add_argument('--port', type=int, default=5001, help="Flask server port")
args = parser.parse_args()

app_stream = Flask(__name__)

# --- Silence logging clutter ---
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# --- State Control Globals ---
lock1 = threading.Lock()
lock2 = threading.Lock()
model_lock = threading.Lock()  # Lock to prevent NPU race conditions during hot-swapping

frame1 = None
frame2 = None

# Live camera health flags (used by ROI drift auto-correction)
camera_online = {1: False, 2: False}

current_mode = "training"
is_training_ai = False
training_logs = "System idle. Ready."
active_hef_filename = "best_welding_model.hef"

BASE_DIR = '/home/pi/iriv-edgeai-examples'
DATASET_MASTER = f'{BASE_DIR}/dataset_shared'
DATASET_DIR = DATASET_MASTER

# Ensure directories exist
os.makedirs(f"{DATASET_MASTER}/pass", exist_ok=True)
os.makedirs(f"{DATASET_MASTER}/defect", exist_ok=True)
os.makedirs(f"{DATASET_MASTER}/waiting", exist_ok=True)

# --- AUDIT DATASET DIRECTORY SETUP ---
AUDIT_DIR = os.path.join(BASE_DIR, 'ai_operator_audit')
AUDIT_PASS_DIR = os.path.join(AUDIT_DIR, 'pass')
AUDIT_DEFECT_DIR = os.path.join(AUDIT_DIR, 'defect')

os.makedirs(AUDIT_PASS_DIR, exist_ok=True)
os.makedirs(AUDIT_DEFECT_DIR, exist_ok=True)

# --- ROI DRIFT CALIBRATION DIRECTORY SETUP ---
ROI_CALIB_DIR = os.path.join(BASE_DIR, 'roi_calibration')
ROI_CALIB_FILE = os.path.join(ROI_CALIB_DIR, 'roi_calibration.json')
ROI_DRIFT_LOG = os.path.join(ROI_CALIB_DIR, 'roi_drift_log.csv')

os.makedirs(ROI_CALIB_DIR, exist_ok=True)



# -------------------------------------------------------------------------
# --- ROI BOUNDING BOX CONFIGURATION ---
# -------------------------------------------------------------------------
#1. Position Adjustments
#⬅️ Move LEFT: Lower the 1st number (x) >>> e.g., 40 to 30
#➡️ Move RIGHT: Raise the 1st number (x) >>> e.g., 40 to 50
#⬆️ Move UP (Top): Lower the 2nd number (y) >>> e.g., 45 to 35
#⬇️ Move DOWN (Bottom): Raise the 2nd number (y) >>> e.g., 45 to 55

#2. Size Adjustments
#↔️ Make WIDER: Raise the 3rd number (width) >>> e.g., 90 to 100
#↔️ Make NARROWER: Lower the 3rd number (width) >>> e.g., 90 to 80
#↕️ Make TALLER: Raise the 4th number (height) >>> e.g., 60 to 70
#↕️ Make SHORTER: Lower the 4th number (height) >>> e.g., 60 to 50

# NOTE: These values are the BASELINE (reference) ROI positions.
# ROI drift auto-correction shifts these boxes at runtime by the measured
# camera drift (dx, dy). If you edit these numbers, press
# "SET REFERENCE" again in the DATA COLLECTION tab.

CAM1_ROIS = [
    {"box": (55, 130, 65, 65), "name": "rod1"},   # Cam 1 Left
    {"box": (325, 125, 65, 65), "name": "rod2"}   # Cam 1 Right
]

CAM2_ROIS = [
    {"box": (175, 90, 65, 65), "name": "rod2"},   # Cam 2 Left
    {"box": (449, 93, 65, 65), "name": "rod1"}   # Cam 2 Right
]

# Frozen copy of the hard-coded ROI positions (drift offsets are applied relative to these)
BASELINE_ROIS = {
    1: copy.deepcopy(CAM1_ROIS),
    2: copy.deepcopy(CAM2_ROIS)
}


# Color Constants (BGR format for OpenCV)
COLOR_WHITE = (255, 255, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_RED   = (0, 0, 255)
COLOR_ANCHOR = (0, 215, 255)  # Amber - ROI drift anchor patches

latest_predictions = {
    "c1_rod1": "waiting",
    "c1_rod2": "waiting",
    "c2_rod1": "waiting",
    "c2_rod2": "waiting"
}

# 5-frame rolling buffer for prediction smoothing
prediction_history = {
    "c1_rod1": deque(maxlen=5),
    "c1_rod2": deque(maxlen=5),
    "c2_rod1": deque(maxlen=5),
    "c2_rod2": deque(maxlen=5)
}

def get_box_color(status, mode):
    """Determines bounding box color based on system mode and inference status."""
    if mode == "training":
        return COLOR_WHITE
    
    st = str(status).lower()
    if "pass" in st:
        return COLOR_GREEN
    elif "defect" in st:
        return COLOR_RED
    else:  # waiting / empty
        return COLOR_WHITE

# -------------------------------------------------------------------------
# --- ROI DRIFT AUTO-CORRECTION (Anchor Template Matching) ---
# -------------------------------------------------------------------------
# How it works:
#  1. With the jig EMPTY and the ROI boxes correctly aligned, the admin presses
#     "SET REFERENCE" (DATA COLLECTION tab). The system takes the median of a few
#     frames, auto-selects 2-4 fixed, high-texture, non-repeating "anchor" patches
#     on the jig/frame (away from the rod ROIs) and stores them in roi_calibration/.
#  2. On startup and every DRIFT_CFG["check_interval_s"] seconds, each anchor is
#     template-matched inside a +/- search_margin px window around its reference
#     position. The shift of the anchors that agree with each other = camera drift.
#  3. If AUTO-CORRECT is ON, CAM1_ROIS / CAM2_ROIS are shifted by (dx, dy) from
#     BASELINE_ROIS. Missing, inconsistent or out-of-range matches are NOT applied;
#     the UI shows a warning instead (operator must re-tighten the mount).
# Tip: stick a small NON-REPEATING high-contrast marker (printed ArUco/QR code,
# part-number label) on the jig frame inside each camera's view, away from the
# rods. Avoid checkerboards / slots - repeating patterns are rejected on purpose.

DRIFT_CFG = {
    "anchor_size": 48,            # px, square anchor patch size
    "max_anchors": 4,             # anchors selected per camera
    "min_anchors": 2,             # minimum agreeing anchors to trust a measurement
    "search_margin": 40,          # px, max detectable drift in each direction
    "roi_exclusion_margin": 40,   # px, keep anchors this far from rod ROIs
    "min_anchor_spacing": 80,     # px, spread anchors across the frame
    "min_patch_std": 12.0,        # grey-level std dev, rejects flat patches
    "min_uniqueness": 0.20,       # peak - 2nd peak (NCC), rejects edges / repeats
    "match_min_score": 0.65,      # NCC score required for a live match
    "agreement_tol_px": 3.0,      # anchors must agree within this many px
    "deadband_px": 2,             # ignore drift changes smaller than this
    "near_limit_ratio": 0.75,     # warn when drift >= 75% of search_margin
    "lost_after_checks": 3,       # consecutive low-confidence checks -> LOST
    "sample_frames": 5,           # frames per drift check (median filtered)
    "calib_frames": 7,            # frames median-stacked for the reference
    "sample_interval_s": 0.1,
    "check_interval_s": 30,       # periodic background check interval
    "startup_wait_s": 60,         # max wait for cameras before first check
    "log_max_bytes": 5 * 1024 * 1024
}

# Optional: force fixed anchor boxes (x, y, w, h) instead of auto-selection.
# Example: MANUAL_ANCHORS = {1: [(10, 400, 48, 48), (580, 20, 48, 48)], 2: []}
MANUAL_ANCHORS = {1: [], 2: []}


def _drift_prep_gray(frame_bgr):
    """Grayscale + light blur + CLAHE for illumination-robust matching."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _drift_search_window(shape, x, y, w, h, margin):
    H, W = shape[:2]
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(W, x + w + margin), min(H, y + h + margin)
    return x0, y0, x1, y1


def _drift_uniqueness(gray, x, y, s):
    """Return NCC peak minus best secondary peak inside the search window."""
    x0, y0, x1, y1 = _drift_search_window(gray.shape, x, y, s, s, DRIFT_CFG["search_margin"])
    win = gray[y0:y1, x0:x1]
    tpl = gray[y:y + s, x:x + s]
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    r = max(4, s // 4)
    cv2.rectangle(res, (loc[0] - r, loc[1] - r), (loc[0] + r, loc[1] + r), -1.0, -1)
    _, second, _, _ = cv2.minMaxLoc(res)
    return float(peak - second)


def _drift_select_anchors(gray, rois):
    """Auto-pick fixed, textured, unique anchor patches away from the rod ROIs."""
    H, W = gray.shape[:2]
    s = DRIFT_CFG["anchor_size"]
    m = DRIFT_CFG["search_margin"]
    em = DRIFT_CFG["roi_exclusion_margin"]
    stride = max(8, s // 2)

    excl = np.zeros((H, W), np.uint8)
    for roi in rois:
        x, y, w, h = roi["box"]
        cv2.rectangle(excl, (max(0, x - em), max(0, y - em)),
                      (min(W - 1, x + w + em), min(H - 1, y + h + em)), 255, -1)

    eig = cv2.cornerMinEigenVal(gray, blockSize=5, ksize=3)

    candidates = []
    for y in range(m, H - m - s + 1, stride):
        for x in range(m, W - m - s + 1, stride):
            if excl[y:y + s, x:x + s].any():
                continue
            patch = gray[y:y + s, x:x + s]
            if float(patch.std()) < DRIFT_CFG["min_patch_std"]:
                continue
            candidates.append((float(eig[y:y + s, x:x + s].mean()), x, y))

    candidates.sort(reverse=True)
    chosen = []
    for _, x, y in candidates:
        if len(chosen) >= DRIFT_CFG["max_anchors"]:
            break
        if any(math.hypot(x - cx, y - cy) < DRIFT_CFG["min_anchor_spacing"] for cx, cy, _, _ in chosen):
            continue
        if _drift_uniqueness(gray, x, y, s) < DRIFT_CFG["min_uniqueness"]:
            continue
        chosen.append((int(x), int(y), int(s), int(s)))
    return chosen


def _drift_match_anchors(gray, anchors):
    """Match each anchor template near its reference position. Returns [(dx, dy, score)]."""
    out = []
    m = DRIFT_CFG["search_margin"]
    for a in anchors:
        x, y, w, h = a["x"], a["y"], a["w"], a["h"]
        x0, y0, x1, y1 = _drift_search_window(gray.shape, x, y, w, h, m)
        win = gray[y0:y1, x0:x1]
        if win.shape[0] < h or win.shape[1] < w:
            continue
        res = cv2.matchTemplate(win, a["tpl"], cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        out.append((float(x0 + loc[0] - x), float(y0 + loc[1] - y), float(score)))
    return out


class RoiDriftCorrector:
    """Measures camera drift against a stored reference and shifts ROIs in place."""

    def __init__(self):
        self.lock = threading.RLock()        # protects state / applied offsets
        self.check_lock = threading.Lock()   # serialises calibrate / check runs
        self.auto_correct = True
        self.calib = {1: None, 2: None}
        self.entries = {}
        self.applied = {1: (0, 0), 2: (0, 0)}
        self.low_conf_streak = {1: 0, 2: 0}
        self.state = {
            1: self._new_state("UNCALIBRATED", "Empty the jig and press SET REFERENCE."),
            2: self._new_state("UNCALIBRATED", "Empty the jig and press SET REFERENCE.")
        }
        self._load()

    # ---------- helpers ----------
    @staticmethod
    def _new_state(state, message=""):
        return {
            "state": state, "message": message,
            "measured_dx": None, "measured_dy": None,
            "anchors_ok": 0, "anchors_total": 0,
            "mean_score": None, "last_check": None
        }

    @staticmethod
    def _baseline_signature(cid):
        return [[r["name"], [int(v) for v in r["box"]]] for r in BASELINE_ROIS[cid]]

    @staticmethod
    def _build_anchors(gray, boxes):
        anchors = []
        for b in boxes:
            x, y, w, h = [int(v) for v in b]
            tpl = gray[y:y + h, x:x + w]
            if tpl.shape[0] == h and tpl.shape[1] == w and h > 0 and w > 0:
                anchors.append({"x": x, "y": y, "w": w, "h": h, "tpl": tpl.copy()})
        return anchors

    @staticmethod
    def _snapshot(cid):
        lk = lock1 if cid == 1 else lock2
        with lk:
            f = frame1 if cid == 1 else frame2
            return f.copy() if f is not None else None

    def _sample_frames(self, cid, n):
        frames = []
        for i in range(n):
            f = self._snapshot(cid)
            if f is not None and f.size > 0:
                frames.append(f)
            if i < n - 1:
                time.sleep(DRIFT_CFG["sample_interval_s"])
        return frames

    def _apply(self, cid, dx, dy, shape):
        """Shift the live ROI list in place (baseline + offset, clamped to the frame)."""
        H, W = shape[:2]
        rois = CAM1_ROIS if cid == 1 else CAM2_ROIS
        for roi, base in zip(rois, BASELINE_ROIS[cid]):
            bx, by, bw, bh = base["box"]
            nx = int(min(max(0, bx + dx), max(0, W - bw)))
            ny = int(min(max(0, by + dy), max(0, H - bh)))
            roi["box"] = (nx, ny, bw, bh)
        self.applied[cid] = (int(dx), int(dy))

        # Clear smoothing buffers so old-ROI predictions are not mixed with new ones
        for key in prediction_history:
            if key.startswith(f"c{cid}_"):
                prediction_history[key].clear()
                latest_predictions[key] = "waiting"

    def _frame_shape(self, cid):
        c = self.calib.get(cid)
        if c:
            w, h = c["frame_size"]
            return (h, w)
        return (480, 640)

    # ---------- persistence ----------
    def _load(self):
        if not os.path.exists(ROI_CALIB_FILE):
            return
        try:
            with open(ROI_CALIB_FILE, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[ROI DRIFT WARNING] Could not read calibration file: {e}")
            return

        self.auto_correct = bool(data.get("auto_correct", True))
        for cid in (1, 2):
            entry = data.get("cams", {}).get(str(cid))
            if not entry:
                continue
            if entry.get("baseline_rois") != self._baseline_signature(cid):
                self.state[cid] = self._new_state(
                    "RECALIBRATE", "ROI coordinates in code changed since last calibration. Press SET REFERENCE.")
                print(f"[ROI DRIFT] CAM {cid}: baseline ROIs changed - recalibration required.")
                continue
            ref = cv2.imread(os.path.join(ROI_CALIB_DIR, entry.get("reference_image", "")))
            if ref is None:
                self.state[cid] = self._new_state("RECALIBRATE", "Reference image missing. Press SET REFERENCE.")
                continue
            anchors = self._build_anchors(_drift_prep_gray(ref), entry.get("anchors", []))
            if len(anchors) < DRIFT_CFG["min_anchors"]:
                self.state[cid] = self._new_state("RECALIBRATE", "Stored anchors invalid. Press SET REFERENCE.")
                continue
            self.entries[cid] = entry
            self.calib[cid] = {"frame_size": tuple(entry["frame_size"]), "anchors": anchors}
            st = self._new_state("PENDING", "Calibration loaded. Waiting for first drift check.")
            st["anchors_total"] = len(anchors)
            self.state[cid] = st
            print(f"[ROI DRIFT] CAM {cid}: calibration loaded ({len(anchors)} anchors).")

    def _save(self):
        data = {
            "version": 1,
            "auto_correct": self.auto_correct,
            "drift_cfg": DRIFT_CFG,
            "cams": {str(cid): e for cid, e in self.entries.items()}
        }
        tmp = ROI_CALIB_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, ROI_CALIB_FILE)

    def _log(self, cid, source, st):
        try:
            if os.path.exists(ROI_DRIFT_LOG) and os.path.getsize(ROI_DRIFT_LOG) > DRIFT_CFG["log_max_bytes"]:
                os.replace(ROI_DRIFT_LOG, ROI_DRIFT_LOG + ".1")
            new_file = not os.path.exists(ROI_DRIFT_LOG)
            ax, ay = self.applied[cid]
            def v(x):
                return "" if x is None else x
            with open(ROI_DRIFT_LOG, "a") as f:
                if new_file:
                    f.write("timestamp,camera,source,state,measured_dx,measured_dy,"
                            "applied_dx,applied_dy,anchors_ok,anchors_total,mean_score\n")
                f.write(f"{v(st.get('last_check'))},{cid},{source},{st['state']},"
                        f"{v(st['measured_dx'])},{v(st['measured_dy'])},{ax},{ay},"
                        f"{st['anchors_ok']},{st['anchors_total']},{v(st['mean_score'])}\n")
        except Exception as e:
            print(f"[ROI DRIFT WARNING] Could not write drift log: {e}")

    # ---------- public API ----------
    def calibrate(self, cid):
        """Capture the current (aligned, empty-jig) view as the new reference."""
        with self.check_lock:
            if not camera_online.get(cid):
                return False, "Camera is offline."

            frames = self._sample_frames(cid, DRIFT_CFG["calib_frames"])
            if not frames:
                return False, "No frames available."
            ref = np.median(np.stack(frames), axis=0).astype(np.uint8)

            with self.lock:
                self._apply(cid, 0, 0, ref.shape)  # ROIs back to baseline before selecting anchors

            gray = _drift_prep_gray(ref)
            manual = MANUAL_ANCHORS.get(cid) or []
            boxes = [tuple(int(v) for v in b) for b in manual] if manual else _drift_select_anchors(gray, BASELINE_ROIS[cid])
            anchors = self._build_anchors(gray, boxes)

            if len(anchors) < DRIFT_CFG["min_anchors"]:
                return False, (f"Only {len(anchors)} usable anchor(s) found (need {DRIFT_CFG['min_anchors']}). "
                               "Stick a non-repeating high-contrast marker (printed ArUco/QR code or label) on the "
                               "jig frame inside the camera view, away from the rods, then retry.")

            ref_name = f"cam{cid}_reference.png"
            cv2.imwrite(os.path.join(ROI_CALIB_DIR, ref_name), ref)
            now = datetime.now().isoformat(timespec="seconds")
            H, W = ref.shape[:2]

            with self.lock:
                self.entries[cid] = {
                    "created": now,
                    "frame_size": [int(W), int(H)],
                    "reference_image": ref_name,
                    "baseline_rois": self._baseline_signature(cid),
                    "anchors": [[a["x"], a["y"], a["w"], a["h"]] for a in anchors]
                }
                self.calib[cid] = {"frame_size": (int(W), int(H)), "anchors": anchors}
                self.low_conf_streak[cid] = 0
                st = self._new_state("OK", f"Reference set with {len(anchors)} anchors.")
                st.update({"measured_dx": 0.0, "measured_dy": 0.0, "anchors_ok": len(anchors),
                           "anchors_total": len(anchors), "mean_score": 1.0, "last_check": now})
                self.state[cid] = st
                self._save()

            self._log(cid, "calibrate", st)
            print(f"[ROI DRIFT] CAM {cid}: reference calibrated with {len(anchors)} anchors.")
            return True, f"Reference set with {len(anchors)} anchors."

    def check(self, cid, source="auto", blocking=True):
        """Measure drift and (if enabled) apply it. Returns the new state dict or None if busy."""
        if not self.check_lock.acquire(blocking=blocking):
            return None
        try:
            return self._check_locked(cid, source)
        finally:
            self.check_lock.release()

    def _check_locked(self, cid, source):
        with self.lock:
            calib = self.calib.get(cid)
            if calib is None:
                return dict(self.state[cid])

        now = datetime.now().isoformat(timespec="seconds")

        if not camera_online.get(cid):
            with self.lock:
                st = dict(self.state[cid])
                st.update({"state": "OFFLINE", "message": "Camera offline. Keeping last ROI offset.", "last_check": now})
                self.state[cid] = st
            return st

        frames = self._sample_frames(cid, DRIFT_CFG["sample_frames"])
        if not frames:
            with self.lock:
                st = dict(self.state[cid])
                st.update({"state": "OFFLINE", "message": "No frames available.", "last_check": now})
                self.state[cid] = st
            return st

        H, W = frames[0].shape[:2]
        if (W, H) != tuple(calib["frame_size"]):
            with self.lock:
                st = self._new_state("RECALIBRATE", f"Camera resolution changed to {W}x{H}. Press SET REFERENCE.")
                st["last_check"] = now
                self.state[cid] = st
            return st

        tol = DRIFT_CFG["agreement_tol_px"]
        min_a = DRIFT_CFG["min_anchors"]
        per_frame, ok_counts, scores = [], [], []
        inconsistent = 0

        for f in frames:
            matches = _drift_match_anchors(_drift_prep_gray(f), calib["anchors"])
            good = [mt for mt in matches if mt[2] >= DRIFT_CFG["match_min_score"]]
            if len(good) < min_a:
                continue
            mdx = float(np.median([g[0] for g in good]))
            mdy = float(np.median([g[1] for g in good]))
            agree = [g for g in good if abs(g[0] - mdx) <= tol and abs(g[1] - mdy) <= tol]
            if len(agree) < min_a:
                inconsistent += 1
                continue
            per_frame.append((float(np.mean([g[0] for g in agree])), float(np.mean([g[1] for g in agree]))))
            ok_counts.append(len(agree))
            scores.append(float(np.mean([g[2] for g in agree])))

        need = len(frames) // 2 + 1
        margin = DRIFT_CFG["search_margin"]
        deadband = DRIFT_CFG["deadband_px"]

        with self.lock:
            st = self._new_state("OK")
            st["last_check"] = now
            st["anchors_total"] = len(calib["anchors"])

            if len(per_frame) < need:
                st["measured_dx"] = st["measured_dy"] = None
                if inconsistent >= need:
                    st["state"] = "INCONSISTENT"
                    st["message"] = ("Anchors disagree - possible camera rotation, zoom or focus change. "
                                     "Inspect the mount, then recalibrate. Keeping last ROI offset.")
                else:
                    self.low_conf_streak[cid] += 1
                    if self.low_conf_streak[cid] >= DRIFT_CFG["lost_after_checks"]:
                        st["state"] = "LOST"
                        st["message"] = (f"Anchors not found for {self.low_conf_streak[cid]} checks. Camera may have "
                                         f"moved more than +/-{margin}px. Realign the mount and recalibrate.")
                    else:
                        st["state"] = "LOW_CONFIDENCE"
                        st["message"] = "Anchors not visible (occluded or poor lighting). Keeping last ROI offset."
            else:
                self.low_conf_streak[cid] = 0
                mdx = float(np.median([p[0] for p in per_frame]))
                mdy = float(np.median([p[1] for p in per_frame]))
                rdx, rdy = int(round(mdx)), int(round(mdy))
                st["measured_dx"], st["measured_dy"] = round(mdx, 1), round(mdy, 1)
                st["anchors_ok"] = int(np.median(ok_counts))
                st["mean_score"] = round(float(np.mean(scores)), 3)

                cur = self.applied[cid]
                if self.auto_correct:
                    target = cur
                    if abs(rdx - cur[0]) > deadband or abs(rdy - cur[1]) > deadband:
                        target = (rdx, rdy)
                    if abs(rdx) <= deadband and abs(rdy) <= deadband:
                        target = (0, 0)
                    if target != cur:
                        self._apply(cid, target[0], target[1], frames[0].shape)
                        print(f"[ROI DRIFT] CAM {cid}: ROI offset {cur} -> {target}")
                elif cur != (0, 0):
                    self._apply(cid, 0, 0, frames[0].shape)

                ax, ay = self.applied[cid]
                if not self.auto_correct:
                    st["state"] = "MONITOR"
                    st["message"] = "Auto-correct is OFF. Drift is measured only; ROIs stay at baseline."
                elif max(abs(rdx), abs(rdy)) >= DRIFT_CFG["near_limit_ratio"] * margin:
                    st["state"] = "NEAR_LIMIT"
                    st["message"] = (f"Drift close to the +/-{margin}px correction limit. "
                                     "Re-tighten the camera mount and recalibrate soon.")
                elif (ax, ay) == (0, 0):
                    st["state"] = "OK"
                    st["message"] = "Aligned with reference."
                else:
                    st["state"] = "CORRECTED"
                    st["message"] = f"ROIs auto-shifted by dx {ax:+d} / dy {ay:+d} px."

            self.state[cid] = st

        self._log(cid, source, st)
        return st

    def reset_to_baseline(self, cids):
        with self.lock:
            for cid in cids:
                self._apply(cid, 0, 0, self._frame_shape(cid))
                st = dict(self.state[cid])
                msg = "ROIs reset to baseline."
                if self.auto_correct and self.calib.get(cid):
                    msg += " The next drift check may re-apply a correction while AUTO-CORRECT is ON."
                st["message"] = msg
                if st["state"] == "CORRECTED":
                    st["state"] = "OK"
                self.state[cid] = st

    def set_auto_correct(self, enabled):
        with self.lock:
            self.auto_correct = bool(enabled)
            if not self.auto_correct:
                for cid in (1, 2):
                    self._apply(cid, 0, 0, self._frame_shape(cid))
            try:
                self._save()
            except Exception as e:
                print(f"[ROI DRIFT WARNING] Could not save auto-correct setting: {e}")

    def status(self):
        with self.lock:
            out = {
                "auto_correct": self.auto_correct,
                "search_margin": DRIFT_CFG["search_margin"],
                "check_interval_s": DRIFT_CFG["check_interval_s"],
                "cams": {}
            }
            for cid in (1, 2):
                s = dict(self.state[cid])
                s["applied_dx"], s["applied_dy"] = self.applied[cid]
                s["calibrated"] = self.calib.get(cid) is not None
                s["calibrated_at"] = self.entries.get(cid, {}).get("created")
                rois = CAM1_ROIS if cid == 1 else CAM2_ROIS
                s["rois"] = [{"name": r["name"], "box": [int(v) for v in r["box"]]} for r in rois]
                s["baseline_rois"] = [{"name": r["name"], "box": [int(v) for v in r["box"]]} for r in BASELINE_ROIS[cid]]
                out["cams"][str(cid)] = s
            return out

    def draw_overlay(self, frame, cid):
        """Draw anchor patches and drift readout (used in DATA COLLECTION mode)."""
        with self.lock:
            calib = self.calib.get(cid)
            dx, dy = self.applied[cid]
            state = self.state[cid]["state"]
        if calib:
            for a in calib["anchors"]:
                x, y = a["x"] + dx, a["y"] + dy
                cv2.rectangle(frame, (x, y), (x + a["w"], y + a["h"]), COLOR_ANCHOR, 1)
        txt = f"ROI DRIFT: {state}  dx={dx:+d} dy={dy:+d}"
        cv2.putText(frame, txt, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLOR_ANCHOR, 1, cv2.LINE_AA)


roi_drift = RoiDriftCorrector()


def drift_monitor_loop():
    """Startup drift check (once cameras are online) followed by periodic checks."""
    t0 = time.time()
    while time.time() - t0 < DRIFT_CFG["startup_wait_s"] and not all(camera_online.values()):
        time.sleep(1)
    time.sleep(2)  # let camera auto-exposure settle

    while True:
        if not is_training_ai:
            for cid in (1, 2):
                try:
                    roi_drift.check(cid, source="auto", blocking=False)
                except Exception as e:
                    print(f"[ROI DRIFT ERROR] CAM {cid} check failed: {e}")
        time.sleep(DRIFT_CFG["check_interval_s"])

# -------------------------------------------------------------------------
# --- Hailo-8L NPU Inference Class ---
# -------------------------------------------------------------------------
class HailoInferenceEngine:
    def __init__(self, hef_path, class_names=None):
        self.hef_path = hef_path
        self.class_names = class_names if class_names else ["defect", "pass", "waiting"]
        
        # Initialize Hailo-8L NPU
        self.hef = HEF(self.hef_path)
        self.target = VDevice()
        
        configure_params = ConfigureParams.create_from_hef(
            hef=self.hef, interface=HailoStreamInterface.PCIe
        )
        self.network_group = self.target.configure(self.hef, configure_params)[0]
        self.network_group_params = self.network_group.create_params()
        
        self.input_vstreams_params = InputVStreamParams.make(
            self.network_group, format_type=FormatType.UINT8
        )
        self.output_vstreams_params = OutputVStreamParams.make(
            self.network_group, format_type=FormatType.FLOAT32
        )
        
        input_info = self.hef.get_input_vstream_infos()[0]
        self.input_name = input_info.name
        self.height, self.width = input_info.shape[0], input_info.shape[1]
        
        output_info = self.hef.get_output_vstream_infos()[0]
        self.output_name = output_info.name

        self._pipeline_cm = InferVStreams(self.network_group, self.input_vstreams_params, self.output_vstreams_params)
        self._activate_cm = self.network_group.activate(self.network_group_params)
        self.infer_pipeline = self._pipeline_cm.__enter__()
        self._activate_cm.__enter__()

    def close(self):
        """Release Hailo NPU streams and resources safely."""
        try:
            self._activate_cm.__exit__(None, None, None)
        except Exception:
            pass
        try:
            self._pipeline_cm.__exit__(None, None, None)
        except Exception:
            pass

    def predict_crop(self, crop_bgr):
        """Preprocess BGR crop, run NPU inference, return top predicted label."""
        resized = cv2.resize(crop_bgr, (self.width, self.height))
        rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_data = {self.input_name: np.expand_dims(rgb_frame, axis=0)}
        
        results = self.infer_pipeline.infer(input_data)
        logits = results[self.output_name][0]
        
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / np.sum(exp_logits)
        
        class_id = int(np.argmax(probabilities))
        
        # Live debug print to see raw probabilities
        probs_formatted = [f"{self.class_names[i]}: {probabilities[i]*100:.1f}%" for i in range(min(len(self.class_names), len(probabilities)))]
        print(f"[LIVE AI DEBUG] Class: {class_id} | Probs -> {', '.join(probs_formatted)}")

        if class_id < len(self.class_names):
            return self.class_names[class_id].lower()
        return f"class_{class_id}"

# -------------------------------------------------------------------------
# --- Global Shared Model Setup & Dynamic Hot-Swapping ---
# -------------------------------------------------------------------------
shared_model = None

def load_production_model(target_hef_filename=None):
    global shared_model, active_hef_filename
    
    with model_lock:  # Prevent inference threads from accessing the model during unload
        if target_hef_filename:
            hef_path = f'{BASE_DIR}/{target_hef_filename}'
        else:
            hef_path = f'{BASE_DIR}/{active_hef_filename}'

        pt_path = f'{BASE_DIR}/best_welding_model.pt'

        # Safely close existing Hailo NPU stream if running
        if shared_model is not None and hasattr(shared_model, 'close'):
            try:
                shared_model.close()
            except Exception as e:
                print(f"[AI CORE WARNING] Error releasing NPU handle: {e}")
            shared_model = None
            gc.collect()
            time.sleep(0.3)  # Give C++ driver time to release memory handles safely

        if HAILO_AVAILABLE and os.path.exists(hef_path):
            try:
                class_names = ["defect", "pass", "waiting"]
                if os.path.exists(DATASET_MASTER):
                    dirs = sorted([d for d in os.listdir(DATASET_MASTER) if os.path.isdir(os.path.join(DATASET_MASTER, d))])
                    if len(dirs) > 0:
                        class_names = dirs
                shared_model = HailoInferenceEngine(hef_path, class_names=class_names)
                active_hef_filename = os.path.basename(hef_path)
                print(f"[AI CORE] Successfully loaded Hailo-8L HEF model: {hef_path}")
                return True
            except Exception as e:
                print(f"[AI CORE WARNING] Could not load Hailo NPU model ({e}). Falling back to CPU.")

        # Fallback to PyTorch CPU if HEF is unavailable
        try:
            from ultralytics import YOLO
            if os.path.exists(pt_path):
                shared_model = YOLO(pt_path)
                print(f"[AI CORE] Loaded YOLO26 PyTorch model (CPU): {pt_path}")
            else:
                shared_model = YOLO('yolo26n-cls.pt')
                print("[AI CORE] YOLO26 baseline model loaded. Ready for first training sequence.")
            return True
        except Exception as e:
            print(f"[AI CRITICAL ERROR] Could not initialize YOLO26 model: {e}")
            return False

def predict_roi(crop_img):
    global shared_model
    with model_lock:  # Prevent predict from running while model is unloading
        if shared_model is None:
            return "waiting"
        
        # 1. Check if model has the Hailo predict_crop method
        if hasattr(shared_model, 'predict_crop'):
            return shared_model.predict_crop(crop_img)
        
        # 2. Check if model is a PyTorch callable object
        elif callable(shared_model):
            out = shared_model(crop_img, verbose=False)[0]
            top_idx = out.probs.top1
            label = out.names[top_idx].lower()
            conf = float(out.probs.top1conf) * 100
            
            print(f"[PYTORCH CPU DEBUG] Pred: {label.upper()} | Confidence: {conf:.1f}%")
            return label
        
        # 3. Diagnostic output if neither match
        else:
            methods = [m for m in dir(shared_model) if not m.startswith('_')]
            print(f"[AI ERROR] shared_model ({type(shared_model).__name__}) has no 'predict_crop' and is not callable.")
            print(f"[AI ERROR] Available methods on shared_model: {methods}")
            return "waiting"
load_production_model()

def create_no_signal_frame(camera_id):
    """Generates a 640x480 black image with a red warning message when a camera is offline."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    text = f"CAM {camera_id}: DISCONNECTED / NO SIGNAL"

    cv2.putText(img, text, (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "Retrying connection in background...", (120, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    return img

def capture_stream(video_source, camera_id, lock_obj):
    global frame1, frame2
    
    if str(video_source).isdigit():
        dev_path = f"/dev/video{video_source}"
    else:
        dev_path = str(video_source)
        
    alt_node = "/dev/video3" if "video2" in dev_path else "/dev/video1"

    # Infinite auto-reconnect loop
    while True:
        print(f"[CAMERA {camera_id}] Attempting connection to: {dev_path}")
        cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
        
        if not cap.isOpened():
            print(f"[CAMERA {camera_id} WARNING] Could not open {dev_path}. Trying fallback {alt_node}...")
            cap = cv2.VideoCapture(alt_node, cv2.CAP_V4L2)
            if cap.isOpened():
                dev_path = alt_node

        # If camera driver isn't ready on boot, update frame buffer with 'NO SIGNAL' and retry
        if not cap.isOpened():
            camera_online[camera_id] = False
            no_sig = create_no_signal_frame(camera_id)
            with lock_obj:
                if camera_id == 1:
                    frame1 = no_sig
                else:
                    frame2 = no_sig

            print(f"[CAMERA {camera_id} BOOT RETRY] Device not ready yet. Retrying in 3s...")
            time.sleep(3)
            continue

# Configure stream settings for 640x480
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print(f"[CAMERA {camera_id} ONLINE] Successfully connected to {dev_path}")

        # Active frame acquisition loop
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                camera_online[camera_id] = False
                print(f"[CAMERA {camera_id} DISCONNECTED] Frame read failed. Reconnecting in 2s...")
                time.sleep(2)
                break  # Break inner loop to trigger top retry loop

            with lock_obj:
                if camera_id == 1: 
                    frame1 = frame.copy()
                else: 
                    frame2 = frame.copy()
            camera_online[camera_id] = True

        cap.release()
        time.sleep(1)

# -------------------------------------------------------------------------
# --- AUDIT AUTO-CAPTURE STATE MACHINE ---
# -------------------------------------------------------------------------

def save_rod_audit(active_rod_name, override_status=None, cam_selection='both'):
    """
    Saves cropped ROI boxes for 'rod1' or 'rod2'.
    Supports manual override and selective camera capturing ('cam1', 'cam2', or 'both').
    """
    global frame1, frame2, latest_predictions

    # Determine status (Operator override or live AI)
    if override_status in ['pass', 'defect']:
        status = override_status
        is_reported_error = True
    else:
        is_reported_error = False
        p_c1 = str(latest_predictions.get(f"c1_{active_rod_name}", "waiting")).lower()
        p_c2 = str(latest_predictions.get(f"c2_{active_rod_name}", "waiting")).lower()

        if "defect" in p_c1 or "defect" in p_c2:
            status = "defect"
        elif "pass" in p_c1 or "pass" in p_c2:
            status = "pass"
        else:
            status = "waiting"

    if status == "waiting":
        return None, f"Cannot save: {active_rod_name.upper()} status is currently WAITING / EMPTY"

    target_dir = AUDIT_PASS_DIR if status == 'pass' else AUDIT_DEFECT_DIR

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "OVERRIDE_" if is_reported_error else ""
    folder_name = f"{prefix}{active_rod_name}_{timestamp}"
    folder_path = os.path.join(target_dir, folder_name)
    os.makedirs(folder_path, exist_ok=True)

    with lock1: f1_snap = frame1.copy() if frame1 is not None else None
    with lock2: f2_snap = frame2.copy() if frame2 is not None else None

    # Save Cam 1 crop if requested
    if cam_selection in ['cam1', 'both'] and f1_snap is not None and f1_snap.size > 0:
        for roi in CAM1_ROIS:
            if roi['name'] == active_rod_name:
                x, y, w, h = roi['box']
                cv2.imwrite(os.path.join(folder_path, "cam1_crop.jpg"), f1_snap[y:y+h, x:x+w])

    # Save Cam 2 crop if requested
    if cam_selection in ['cam2', 'both'] and f2_snap is not None and f2_snap.size > 0:
        for roi in CAM2_ROIS:
            if roi['name'] == active_rod_name:
                x, y, w, h = roi['box']
                cv2.imwrite(os.path.join(folder_path, "cam2_crop.jpg"), f2_snap[y:y+h, x:x+w])

    log_type = "OPERATOR OVERRIDE" if is_reported_error else "MANUAL SAVE"
    print(f"[{log_type}] Saved {active_rod_name} ({cam_selection.upper()}) -> {status.upper()} in {folder_name}")

    msg = f"Reported {active_rod_name.upper()} as {status.upper()} ({cam_selection.upper()})" if is_reported_error else f"Saved inspection for {active_rod_name.upper()} ({status.upper()})"
    return folder_name, msg


# Start background camera threads
threading.Thread(target=capture_stream, args=(args.input1, 1, lock1), daemon=True).start()
threading.Thread(target=capture_stream, args=(args.input2, 2, lock2), daemon=True).start()

# Start ROI drift monitor (startup check + periodic checks)
threading.Thread(target=drift_monitor_loop, daemon=True).start()

def generate_frames(cam_id):
    """Yields video frames with dynamic ROI bounding boxes."""
    global frame1, frame2, current_mode, latest_predictions, is_training_ai
    lock = lock1 if cam_id == 1 else lock2
    rois = CAM1_ROIS if cam_id == 1 else CAM2_ROIS
    cam_key = f"c{cam_id}"

    while True:
        with lock:
            frame = frame1.copy() if cam_id == 1 and frame1 is not None else (frame2.copy() if cam_id == 2 and frame2 is not None else None)

        if frame is None:
            time.sleep(0.03)
            continue

        display_frame = frame.copy()

        for roi in rois:
            x, y, w, h = roi["box"]
            roi_name = roi["name"]
            pred_key = f"{cam_key}_{roi_name}"

            if current_mode == "operator" and not is_training_ai and shared_model is not None:
                crop = frame[y:y+h, x:x+w]
                try:
                    raw_pred = predict_roi(crop)
                except Exception as e:
                    print(f"[AI DEBUG ERROR] predict_roi failed for {pred_key}: {e}")
                    raw_pred = "waiting"

                # Push raw frame result into queue and calculate majority vote
                prediction_history[pred_key].append(raw_pred)
                history_list = list(prediction_history[pred_key])
                smoothed_pred = max(set(history_list), key=history_list.count)

                latest_predictions[pred_key] = smoothed_pred
                color = get_box_color(smoothed_pred, "operator")
                label_text = f"{roi_name.upper()}: {smoothed_pred.upper()}"
            else:
                # Commented out to prevent terminal spam on every frame
                # print(f"[AI DEBUG SKIP] mode={current_mode} | training={is_training_ai} | model_loaded={shared_model is not None}")
                
                color = COLOR_WHITE
                label_text = f"{roi_name.upper()}"

            # Draw ROI box
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            # Draw ROI label above box
            cv2.putText(display_frame, label_text, (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Show drift anchors + offset readout in DATA COLLECTION mode only
        if current_mode == "training":
            roi_drift.draw_overlay(display_frame, cam_id)


        ret, buffer = cv2.imencode('.jpg', display_frame)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

# -------------------------------------------------------------------------
# --- REMOTE .pt -> .hef COMPILATION (cloud compile server) ---
# Server URL + API key are read from BASE_DIR/compile_server.json (chmod 600):
#   {"url": "http://YOUR-SERVER-IP:8001", "api_key": "<key>"}
# or from env vars WELD_COMPILE_URL / WELD_COMPILE_KEY. Never hard-code the key here.
# -------------------------------------------------------------------------
COMPILE_CFG_PATH = f"{BASE_DIR}/compile_server.json"
compile_in_progress = False
compile_state_lock = threading.Lock()


def _load_compile_cfg():
    cfg = {"url": "", "api_key": "", "poll_s": 15, "max_total_min": 45, "max_consecutive_errors": 8}
    try:
        with open(COMPILE_CFG_PATH) as f:
            cfg.update(json.load(f))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[PI WARNING] Could not read {COMPILE_CFG_PATH}: {e}")
    cfg["url"] = os.environ.get("WELD_COMPILE_URL", cfg["url"]).rstrip("/")
    cfg["api_key"] = os.environ.get("WELD_COMPILE_KEY", cfg["api_key"])
    return cfg


def _clog(msg, error=False):
    """Update the on-screen training status and the console."""
    global training_logs
    training_logs = msg
    print(f"[PI ERROR] {msg}" if error else f"[PI] {msg}")


def trigger_remote_compilation():
    """Uploads best_welding_model.pt to the compile server, waits for the .hef,
    downloads it, and hot-reloads it onto the Hailo-8L NPU. Safe to run in a thread."""
    global compile_in_progress
    with compile_state_lock:
        if compile_in_progress:
            _clog("A previous model is still being compiled on the server - this model was not sent.", error=True)
            return
        compile_in_progress = True
    try:
        _remote_compile_pipeline()
    except Exception as e:
        _clog(f"ERROR: Remote pipeline failed: {e}. Current model kept.", error=True)
    finally:
        with compile_state_lock:
            compile_in_progress = False


def _remote_compile_pipeline():
    cfg = _load_compile_cfg()
    url, key = cfg["url"], cfg["api_key"]
    if not url or not key:
        _clog("ERROR: Compile server not configured (compile_server.json needs url + api_key). Current model kept.", error=True)
        return
    headers = {"X-API-Key": key}
    max_err = int(cfg["max_consecutive_errors"])
    pt_file_path = f"{BASE_DIR}/best_welding_model.pt"
    if not os.path.exists(pt_file_path):
        _clog(f"ERROR: Local model file not found: {pt_file_path}", error=True)
        return

    # 0. Is the server reachable at all?
    try:
        requests.get(f"{url}/api/health", timeout=10).raise_for_status()
    except requests.RequestException as e:
        _clog(f"ERROR: Compile server unreachable ({e.__class__.__name__}). Current model kept.", error=True)
        return

    # 1. Upload the .pt (3 attempts)
    task_id = None
    for attempt in range(1, 4):
        _clog(f"Uploading model to compile server (attempt {attempt}/3)...")
        try:
            with open(pt_file_path, "rb") as f:
                files = {"file": ("best_welding_model.pt", f, "application/octet-stream")}
                r = requests.post(f"{url}/api/compile", headers=headers, files=files, timeout=(10, 120))
            if r.status_code == 200:
                task_id = r.json().get("task_id")
                if task_id:
                    break
            elif r.status_code == 401:
                _clog("ERROR: Compile server rejected the API key. Check compile_server.json.", error=True)
                return
            elif r.status_code in (400, 413):
                _clog(f"ERROR: Server rejected the model file ({r.status_code}): {r.text[:200]}", error=True)
                return
            else:
                print(f"[PI WARNING] Upload returned HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            print(f"[PI WARNING] Upload attempt {attempt} failed: {e}")
        time.sleep(10 * attempt)
    if not task_id:
        _clog("ERROR: Could not upload model to compile server after 3 attempts. Current model kept.", error=True)
        return
    print(f"[PI] Compilation queued on server. Task ID: {task_id}")

    # 2. Poll until completed / failed. A dropped connection only counts as one error.
    deadline = time.time() + float(cfg["max_total_min"]) * 60
    errors = 0
    while True:
        if time.time() > deadline:
            _clog(f"ERROR: Compilation took longer than {cfg['max_total_min']} min (task {task_id[:8]}). Current model kept.", error=True)
            return
        time.sleep(float(cfg["poll_s"]))
        try:
            r = requests.get(f"{url}/api/status/{task_id}", headers=headers, timeout=(10, 20))
        except requests.RequestException as e:
            errors += 1
            if errors >= max_err:
                _clog(f"ERROR: Lost connection to compile server ({errors} failed checks). Current model kept.", error=True)
                return
            _clog(f"Connection problem ({e.__class__.__name__}), retrying ({errors}/{max_err})...")
            continue
        if r.status_code == 401:
            _clog("ERROR: Compile server rejected the API key during status check.", error=True)
            return
        if r.status_code == 404:
            _clog(f"ERROR: Server no longer knows task {task_id[:8]}. Current model kept.", error=True)
            return
        if r.status_code != 200:
            errors += 1
            if errors >= max_err:
                _clog(f"ERROR: Compile server kept returning HTTP {r.status_code}. Current model kept.", error=True)
                return
            continue

        errors = 0
        st = r.json()
        status = st.get("status", "unknown")
        if status == "completed":
            break
        if status.startswith("failed"):
            _clog(f"ERROR: Compilation failed on server: {status}", error=True)
            if st.get("log_tail"):
                print(f"[PI ERROR] Server log tail:\n{st['log_tail']}")
            return
        _clog(f"Compiling on server... {st.get('stage', status)}")

    # 3. Download the .hef to a temp file (3 attempts)
    tmp_path = f"{BASE_DIR}/best_welding_model.hef.download"
    downloaded = False
    for attempt in range(1, 4):
        _clog(f"Downloading compiled .hef (attempt {attempt}/3)...")
        try:
            with requests.get(f"{url}/api/download/{task_id}", headers=headers, timeout=(10, 120), stream=True) as r:
                if r.status_code == 200:
                    with open(tmp_path, "wb") as f_out:
                        for chunk in r.iter_content(1 << 20):
                            f_out.write(chunk)
                    if os.path.getsize(tmp_path) > 100 * 1024:
                        downloaded = True
                        break
                    print(f"[PI WARNING] Downloaded .hef is too small ({os.path.getsize(tmp_path)} bytes)")
                else:
                    print(f"[PI WARNING] Download returned HTTP {r.status_code}")
        except requests.RequestException as e:
            print(f"[PI WARNING] Download attempt {attempt} failed: {e}")
        time.sleep(10 * attempt)
    if not downloaded:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        _clog("ERROR: Failed to download compiled .hef. Current model kept.", error=True)
        return

    # 4. Archive, keep a backup of the current .hef, swap in the new one, hot-reload
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_hef_name = f"model_{timestamp}.hef"
    live_path = f"{BASE_DIR}/best_welding_model.hef"
    prev_path = f"{BASE_DIR}/best_welding_model_prev.hef"
    shutil.copy(tmp_path, f"{BASE_DIR}/{new_hef_name}")
    if os.path.exists(live_path):
        shutil.copy(live_path, prev_path)
    os.replace(tmp_path, live_path)

    _clog(f"Loading new model {new_hef_name} onto Hailo-8L NPU...")
    load_production_model("best_welding_model.hef")

    if HAILO_AVAILABLE and type(shared_model).__name__ != "HailoInferenceEngine":
        if os.path.exists(prev_path):
            shutil.copy(prev_path, live_path)
            load_production_model("best_welding_model.hef")
        _clog(f"ERROR: New model {new_hef_name} failed to load on the NPU - previous model restored.", error=True)
        return

    _clog(f"SUCCESS: Model {new_hef_name} loaded onto Hailo NPU!")


# -------------------------------------------------------------------------
# --- AI MODEL DEVELOPMENT: FULL RETRAIN / INCREMENTAL FINE-TUNING ---
# auto mode  : fine-tunes the CURRENT best_welding_model.pt using only the images
#              added since the last training + a small balanced replay sample of
#              old images (prevents forgetting). Falls back to full when needed.
# full mode  : trains from the yolo26n-cls base on the whole dataset (old behaviour).
# A fixed hold-out "gate" set (never trained on) is used to compare old vs new
# model; an incremental model that misses more defects is rejected.
# Settings can be overridden in BASE_DIR/training_config.json
# -------------------------------------------------------------------------
TRAIN_STATE_DIR = f"{BASE_DIR}/training_state"
TRAIN_STAGING_DIR = f"{BASE_DIR}/train_staging"
TRAIN_MANIFEST_PATH = f"{TRAIN_STATE_DIR}/trained_manifest.json"
TRAIN_HOLDOUT_PATH = f"{TRAIN_STATE_DIR}/holdout_gate.json"
TRAIN_HISTORY_CSV = f"{TRAIN_STATE_DIR}/training_history.csv"
TRAIN_CFG_PATH = f"{BASE_DIR}/training_config.json"
TRAIN_IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')
TRAIN_DEFAULTS = {
    "full_epochs": 20,            # same as before
    "inc_epochs": 8,              # short fine-tune
    "inc_lr0": 0.001,             # small learning rate = gentle update
    "inc_freeze": 6,              # freeze first 6 backbone blocks (faster, keeps old features)
    "replay_per_class": 30,       # old images mixed in per class
    "holdout_per_class": 6,       # gate images per class (never trained on)
    "gate_acc_tolerance": 0.05,   # new model may be at most 5% less accurate on the gate set
    "max_new_for_incremental": 300,
    "seed": 42,
}
last_training_result = {}


def _train_cfg():
    cfg = dict(TRAIN_DEFAULTS)
    try:
        with open(TRAIN_CFG_PATH) as f:
            cfg.update(json.load(f))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[LOCAL-TRAIN WARNING] Could not read {TRAIN_CFG_PATH}: {e}")
    return cfg


def _file_sha16(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def _read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return default


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _scan_dataset():
    """{'defect': ['defect/a.jpg', ...], 'pass': [...], 'waiting': [...]} (keys relative to DATASET_MASTER)."""
    out = {}
    for cls in sorted(d for d in os.listdir(DATASET_MASTER) if os.path.isdir(os.path.join(DATASET_MASTER, d))):
        files = sorted(f for f in os.listdir(os.path.join(DATASET_MASTER, cls)) if f.lower().endswith(TRAIN_IMG_EXT))
        out[cls] = [f"{cls}/{f}" for f in files]
    return out


def _get_holdout(dataset, trained, cfg):
    """Fixed gate set per class. Missing files are topped up, preferring images not yet trained on."""
    import random
    rng = random.Random(cfg["seed"])
    stored = _read_json(TRAIN_HOLDOUT_PATH, {})
    holdout = {}
    for cls, items in dataset.items():
        keep = [k for k in stored.get(cls, []) if k in set(items)]
        need = int(cfg["holdout_per_class"]) - len(keep)
        if need > 0:
            pool_new = [k for k in items if k not in keep and k not in trained]
            pool_old = [k for k in items if k not in keep and k in trained]
            rng.shuffle(pool_new)
            rng.shuffle(pool_old)
            keep += (pool_new + pool_old)[:need]
        holdout[cls] = sorted(keep)
    _write_json(TRAIN_HOLDOUT_PATH, holdout)
    return holdout


def _build_staging(train_keys, holdout):
    """Ultralytics layout train/<cls>, val/<cls> built from symlinks (no image copies)."""
    if os.path.isdir(TRAIN_STAGING_DIR):
        shutil.rmtree(TRAIN_STAGING_DIR)
    for split, keys_by_cls in (("train", train_keys), ("val", holdout)):
        for cls, keys in keys_by_cls.items():
            d = os.path.join(TRAIN_STAGING_DIR, split, cls)
            os.makedirs(d, exist_ok=True)
            for k in keys:
                os.symlink(os.path.join(DATASET_MASTER, k), os.path.join(d, os.path.basename(k)))


def _evaluate_on_gate(pt_path, holdout):
    """Accuracy + defect recall of a .pt model on the gate images (CPU)."""
    from ultralytics import YOLO
    items = [(cls, os.path.join(DATASET_MASTER, k)) for cls, keys in holdout.items() for k in keys]
    if not items or not os.path.exists(pt_path):
        return None
    m = YOLO(pt_path)
    correct = defect_total = defect_hit = 0
    for (cls, _), r in zip(items, m.predict([p for _, p in items], imgsz=224, device='cpu', verbose=False, stream=True)):
        pred = r.names[int(r.probs.top1)]
        correct += int(pred == cls)
        if cls == 'defect':
            defect_total += 1
            defect_hit += int(pred == 'defect')
    del m
    gc.collect()
    return {"acc": correct / len(items), "defect_recall": (defect_hit / defect_total) if defect_total else None,
            "n": len(items), "missed_defects": defect_total - defect_hit}


def _append_history(row):
    import csv
    os.makedirs(TRAIN_STATE_DIR, exist_ok=True)
    new_file = not os.path.exists(TRAIN_HISTORY_CSV)
    with open(TRAIN_HISTORY_CSV, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            w.writeheader()
        w.writerow(row)


def _fmt_metrics(m):
    if not m:
        return "n/a"
    rec = "n/a" if m["defect_recall"] is None else f"{m['defect_recall']*100:.0f}%"
    return f"acc {m['acc']*100:.0f}%, defect recall {rec}"


def run_background_training(requested_mode="auto"):
    global is_training_ai, training_logs, shared_model, latest_predictions, last_training_result  # <--- Added latest_predictions here

    # Reset all ROI predictions to 'waiting' as soon as training starts
    for key in latest_predictions:
        latest_predictions[key] = "waiting"

    start_t = time.time()
    last_training_result = {}
    try:
        import random
        from ultralytics import YOLO
        cfg = _train_cfg()
        rng = random.Random(cfg["seed"])
        live_pt = f'{BASE_DIR}/best_welding_model.pt'

        dataset = _scan_dataset()
        all_keys = {k for keys in dataset.values() for k in keys}
        manifest = _read_json(TRAIN_MANIFEST_PATH, {})
        trained = set(manifest.get("images", []))

        # ---- decide mode -------------------------------------------------
        mode, reason = requested_mode, "requested by operator"
        if mode == "auto":
            mode = "incremental"
            if not os.path.exists(live_pt):
                mode, reason = "full", "no existing model yet"
            elif not manifest:
                mode, reason = "full", "first training with tracking (creates baseline)"
            elif manifest.get("model_sha") != _file_sha16(live_pt):
                mode, reason = "full", "current model file is not the one recorded in the manifest"
            elif sorted(dataset.keys()) != sorted(manifest.get("classes", [])):
                mode, reason = "full", "class folders changed"

        holdout = _get_holdout(dataset, trained, cfg)
        holdout_keys = {k for keys in holdout.values() for k in keys}
        new_keys = sorted(all_keys - trained - holdout_keys)

        if mode == "incremental":
            if not new_keys:
                training_logs = "No new images since the last training - current model kept. Use FULL RETRAIN to rebuild."
                print(f"[LOCAL-TRAIN] {training_logs}")
                last_training_result = {"mode": "none", "accepted": False, "summary": training_logs}
                return
            if len(new_keys) > int(cfg["max_new_for_incremental"]):
                mode, reason = "full", f"{len(new_keys)} new images (too many for a fine-tune)"
            else:
                reason = f"{len(new_keys)} new images"

        # ---- build training set ------------------------------------------
        train_keys = {}
        for cls, keys in dataset.items():
            pool = [k for k in keys if k not in holdout_keys]
            if mode == "full":
                train_keys[cls] = pool
            else:
                new_c = [k for k in pool if k in set(new_keys)]
                old_c = [k for k in pool if k in trained]
                rng.shuffle(old_c)
                train_keys[cls] = new_c + old_c[:int(cfg["replay_per_class"])]
        n_train = sum(len(v) for v in train_keys.values())
        if any(len(holdout[c]) == 0 for c in dataset) or any(len(train_keys[c]) == 0 for c in dataset):
            if mode == "incremental":
                mode, reason = "full", "a class had no images for the fine-tune"
                train_keys = {c: [k for k in keys if k not in holdout_keys] for c, keys in dataset.items()}
                n_train = sum(len(v) for v in train_keys.values())
        _build_staging(train_keys, holdout)

        # ---- score the current model before it is unloaded ---------------
        old_metrics = _evaluate_on_gate(live_pt, holdout) if os.path.exists(live_pt) else None

        with model_lock:
            if shared_model is not None and hasattr(shared_model, 'close'):
                try:
                    shared_model.close()
                except Exception:
                    pass
            shared_model = None
            gc.collect()
            time.sleep(1.0)

        # ---- train -------------------------------------------------------
        common = dict(data=TRAIN_STAGING_DIR, imgsz=224, workers=1, device='cpu', cache=False,
                      project=f'{BASE_DIR}/runs_shared', exist_ok=True, seed=int(cfg["seed"]))
        if mode == "full":
            training_logs = f"FULL RETRAIN ({reason}): {n_train} images, {cfg['full_epochs']} epochs on CPU..."
            print(f"[LOCAL-TRAIN] {training_logs}")
            run_name = 'train'
            local_model = YOLO('yolo26n-cls.pt')
            local_model.train(epochs=int(cfg["full_epochs"]), name=run_name, **common)
        else:
            training_logs = (f"INCREMENTAL UPDATE ({reason}): {len(new_keys)} new + "
                             f"{n_train - len(new_keys)} replay images, {cfg['inc_epochs']} epochs on CPU...")
            print(f"[LOCAL-TRAIN] {training_logs}")
            run_name = 'train_incremental'
            local_model = YOLO(live_pt)
            local_model.train(epochs=int(cfg["inc_epochs"]), name=run_name, optimizer='AdamW',
                              lr0=float(cfg["inc_lr0"]), warmup_epochs=0, freeze=int(cfg["inc_freeze"]), **common)
        del local_model
        gc.collect()
        train_seconds = round(time.time() - start_t)

        best_w = f'{BASE_DIR}/runs_shared/{run_name}/weights/best.pt'
        if not os.path.exists(best_w):
            training_logs = "ERROR: Training completed but no weights generated."
            last_training_result = {"mode": "error", "accepted": False, "summary": training_logs}
            return

        # ---- gate: compare old vs new on the hold-out images -------------
        new_metrics = _evaluate_on_gate(best_w, holdout)
        accepted = True
        if mode == "incremental" and old_metrics and new_metrics:
            worse_recall = (old_metrics["defect_recall"] is not None and new_metrics["defect_recall"] is not None
                            and new_metrics["defect_recall"] < old_metrics["defect_recall"])
            worse_acc = new_metrics["acc"] < old_metrics["acc"] - float(cfg["gate_acc_tolerance"])
            accepted = not (worse_recall or worse_acc)

        _append_history({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "reason": reason,
            "new_images": len(new_keys) if mode == "incremental" else "", "train_images": n_train,
            "epochs": cfg["full_epochs"] if mode == "full" else cfg["inc_epochs"], "train_seconds": train_seconds,
            "gate_images": new_metrics["n"] if new_metrics else 0,
            "old_acc": f"{old_metrics['acc']:.3f}" if old_metrics else "",
            "new_acc": f"{new_metrics['acc']:.3f}" if new_metrics else "",
            "old_defect_recall": "" if not old_metrics or old_metrics["defect_recall"] is None else f"{old_metrics['defect_recall']:.3f}",
            "new_defect_recall": "" if not new_metrics or new_metrics["defect_recall"] is None else f"{new_metrics['defect_recall']:.3f}",
            "accepted": accepted,
        })
        last_training_result = {"mode": mode, "accepted": accepted, "seconds": train_seconds,
                                "old": old_metrics, "new": new_metrics}
        mins = f"{train_seconds // 60}m {train_seconds % 60}s"

        if not accepted:
            training_logs = (f"REJECTED: updated model was worse on the test images "
                             f"(old: {_fmt_metrics(old_metrics)} | new: {_fmt_metrics(new_metrics)}). "
                             f"Previous model kept. Training time {mins}.")
            print(f"[LOCAL-TRAIN] {training_logs}")
            last_training_result["summary"] = training_logs
            return

        # ---- accept: back up old .pt, install new, update manifest -------
        if os.path.exists(live_pt):
            shutil.copy(live_pt, f'{BASE_DIR}/best_welding_model_prev.pt')
        shutil.copy(best_w, live_pt)
        learned = (set(k for keys in train_keys.values() for k in keys) if mode == "full"
                   else trained | set(new_keys))
        _write_json(TRAIN_MANIFEST_PATH, {
            "model_sha": _file_sha16(live_pt), "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode, "classes": sorted(dataset.keys()), "images": sorted(learned & all_keys),
        })
        training_logs = (f"SUCCESS: {mode.upper()} training done in {mins} "
                         f"(test images - old: {_fmt_metrics(old_metrics)} | new: {_fmt_metrics(new_metrics)}). "
                         f"Sending to compile server...")
        print(f"[LOCAL-TRAIN] {training_logs}")
        last_training_result["summary"] = training_logs

        # Compile .pt -> .hef on the cloud server in the background (does not block the line)
        threading.Thread(target=trigger_remote_compilation, daemon=True, name='remote-compile').start()

    except Exception as e:
        training_logs = f"TRAINING FAILED: {str(e)}"
        print(f"[LOCAL-TRAIN CRITICAL] {training_logs}")
        last_training_result = {"mode": "error", "accepted": False, "summary": training_logs}
    finally:
        is_training_ai = False
        if shared_model is None:
            load_production_model()
        gc.collect()
# -------------------------------------------------------------------------
# --- FLASK ROUTES ---
# -------------------------------------------------------------------------
@app_stream.route('/video_feed1')
def video_feed1():
    return Response(generate_frames(1), mimetype='multipart/x-mixed-replace; boundary=frame')

@app_stream.route('/video_feed2')
def video_feed2():
    return Response(generate_frames(2), mimetype='multipart/x-mixed-replace; boundary=frame')

@app_stream.route('/set_mode')
def set_mode():
    global current_mode, latest_predictions
    mode = request.args.get('mode', 'training')
    if mode not in ('training', 'operator', 'audit'):
        mode = 'training'
    if mode != 'operator':
        # AI only runs on the AI OPERATOR page - clear stale results when leaving it
        for key in latest_predictions:
            latest_predictions[key] = "waiting"
    current_mode = mode
    return jsonify({"status": "success", "mode": current_mode})

@app_stream.route('/capture_label_independent', methods=['POST'])
def capture_label_independent():
    global frame1, frame2
    data = request.json
    camera_id = int(data.get('camera_id'))
    label = data.get('label')
    target_roi = data.get('roi_name', 'all')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    
    if camera_id == 1:
        with lock1: f_copy = frame1.copy() if frame1 is not None else None
        rois = CAM1_ROIS
    else:
        with lock2: f_copy = frame2.copy() if frame2 is not None else None
        rois = CAM2_ROIS
            
    if f_copy is not None:
        for roi in rois:
            if target_roi == 'all' or roi['name'] == target_roi:
                x, y, w, h = roi["box"]
                cropped_zone = f_copy[y:y+h, x:x+w]
                saved_file = f"{DATASET_MASTER}/{label}/cam{camera_id}_{roi['name']}_{timestamp}.jpg"
                cv2.imwrite(saved_file, cropped_zone)
                print(f"[ROI DATASET] Crop logged for {roi['name']}: {saved_file}")
            
        return jsonify({"status": "success", "message": f"Target ROI ({target_roi}) crop saved successfully"})
    return jsonify({"status": "error", "message": "Frame buffer empty"})

@app_stream.route('/trigger_training', methods=['POST'])
def trigger_training():
    global is_training_ai
    if is_training_ai or compile_in_progress:
        return jsonify({"status": "busy"})
    mode = (request.get_json(silent=True) or {}).get('mode', 'auto')
    if mode not in ('auto', 'full'):
        mode = 'auto'
    is_training_ai = True
    threading.Thread(target=run_background_training, args=(mode,), daemon=True).start()
    return jsonify({"status": "started", "mode": mode})

@app_stream.route('/training_status')
def training_status():
    global is_training_ai, training_logs
    return jsonify({"is_training": is_training_ai, "logs": training_logs,
                    "is_compiling": compile_in_progress, "last_result": last_training_result})

@app_stream.route('/operator_inference')
def operator_inference():
    global latest_predictions, is_training_ai
    if is_training_ai:
        return jsonify({k: "waiting" for k in latest_predictions})
    return jsonify(latest_predictions)

@app_stream.route('/status')
def get_status():
    """Returns live state machine data for UI polling."""
    global current_mode, latest_predictions

    vals = [str(v).lower() for v in latest_predictions.values()]
    if any(v == "defect" for v in vals):
        current_status = "DEFECT"
    elif any(v == "pass" for v in vals):
        current_status = "PASS"
    else:
        current_status = "WAITING"

    return jsonify({
        "status": current_status,
        "mode": current_mode,

    })


# -------------------------------------------------------------------------
# --- ROI DRIFT AUTO-CORRECTION ROUTES ---
# -------------------------------------------------------------------------
def _parse_drift_cams(data):
    cam = (data or {}).get('camera_id', 'all')
    if str(cam).lower() == 'all':
        return [1, 2]
    try:
        cid = int(cam)
    except (TypeError, ValueError):
        return None
    return [cid] if cid in (1, 2) else None

@app_stream.route('/roi_drift_status')
def roi_drift_status():
    return jsonify(roi_drift.status())

@app_stream.route('/roi_calibrate', methods=['POST'])
def roi_calibrate():
    if is_training_ai:
        return jsonify({"status": "error", "message": "Cannot calibrate while AI training is running.",
                        "drift": roi_drift.status()}), 409
    cams = _parse_drift_cams(request.get_json(silent=True))
    if cams is None:
        return jsonify({"status": "error", "message": "Invalid camera_id"}), 400

    msgs, all_ok = [], True
    for cid in cams:
        ok, msg = roi_drift.calibrate(cid)
        all_ok = all_ok and ok
        msgs.append(f"CAM {cid}: {'OK' if ok else 'FAILED'} - {msg}")
    return jsonify({"status": "success" if all_ok else "error", "message": "\n".join(msgs),
                    "drift": roi_drift.status()}), (200 if all_ok else 400)

@app_stream.route('/roi_drift_check', methods=['POST'])
def roi_drift_check():
    if is_training_ai:
        return jsonify({"status": "error", "message": "Drift check paused while AI training is running.",
                        "drift": roi_drift.status()}), 409
    cams = _parse_drift_cams(request.get_json(silent=True))
    if cams is None:
        return jsonify({"status": "error", "message": "Invalid camera_id"}), 400

    msgs = []
    for cid in cams:
        st = roi_drift.check(cid, source="manual", blocking=True)
        if st is None:
            msgs.append(f"CAM {cid}: busy, try again.")
        else:
            msgs.append(f"CAM {cid}: {st['state']} - {st['message']}")
    return jsonify({"status": "success", "message": "\n".join(msgs), "drift": roi_drift.status()})

@app_stream.route('/roi_reset_baseline', methods=['POST'])
def roi_reset_baseline():
    cams = _parse_drift_cams(request.get_json(silent=True))
    if cams is None:
        return jsonify({"status": "error", "message": "Invalid camera_id"}), 400
    roi_drift.reset_to_baseline(cams)
    return jsonify({"status": "success", "message": "ROIs reset to baseline coordinates.",
                    "drift": roi_drift.status()})

@app_stream.route('/roi_auto_correct', methods=['POST'])
def roi_auto_correct():
    data = request.get_json(silent=True) or {}
    enabled = bool(data.get('enabled', True))
    roi_drift.set_auto_correct(enabled)
    # Refresh state immediately in the background so the UI reflects the new mode
    threading.Thread(target=lambda: [roi_drift.check(c, source="toggle", blocking=True) for c in (1, 2)],
                     daemon=True).start()
    return jsonify({"status": "success", "auto_correct": enabled, "drift": roi_drift.status()})


@app_stream.route('/get_dataset_list')
def get_dataset_list():
    categories = ['pass', 'defect', 'waiting']
    data = {}
    for cat in categories:
        cat_dir = os.path.join(DATASET_DIR, cat)
        if os.path.exists(cat_dir):
            files = sorted([f for f in os.listdir(cat_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))], reverse=True)
            data[cat] = files
        else:
            data[cat] = []
    return jsonify(data)

@app_stream.route('/dataset_file/<category>/<filename>')
def serve_dataset_file(category, filename):
    cat_dir = os.path.join(DATASET_DIR, category)
    return send_from_directory(cat_dir, filename)

@app_stream.route('/delete_dataset_file', methods=['POST'])
def delete_dataset_file():
    try:
        req = request.get_json()
        category = req.get('category')
        filename = req.get('filename')
        
        file_path = os.path.join(DATASET_DIR, category, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
            return jsonify({'status': 'success', 'message': f'Deleted {filename}'})
        return jsonify({'status': 'error', 'message': 'File not found'}), 404
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app_stream.route('/get_operator_audit_logs')
def get_operator_audit_logs():
    """Lists all timestamped rod inspection logs for Section 2."""
    data = {"pass": [], "defect": []}
    
    if os.path.exists(AUDIT_PASS_DIR):
        data["pass"] = sorted([f for f in os.listdir(AUDIT_PASS_DIR) if os.path.isdir(os.path.join(AUDIT_PASS_DIR, f))], reverse=True)
        
    if os.path.exists(AUDIT_DEFECT_DIR):
        data["defect"] = sorted([f for f in os.listdir(AUDIT_DEFECT_DIR) if os.path.isdir(os.path.join(AUDIT_DEFECT_DIR, f))], reverse=True)
        
    return jsonify(data)

@app_stream.route('/operator_audit_file/<category>/<folder>/<filename>')
def serve_operator_audit_file(category, folder, filename):
    """Serves cropped ROI inspection photos from ai_operator_audit/."""
    target_dir = os.path.join(AUDIT_DIR, category, folder)
    return send_from_directory(target_dir, filename)

@app_stream.route('/get_hef_models')
def get_hef_models():
    """List all available .hef models sorted by newest first with timestamp."""
    hef_files = []
    if os.path.exists(BASE_DIR):
        for f in os.listdir(BASE_DIR):
            if f.endswith('.hef'):
                f_path = os.path.join(BASE_DIR, f)
                mod_time = os.path.getmtime(f_path)
                formatted_time = datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M:%S')
                hef_files.append({
                    'filename': f,
                    'datetime': formatted_time,
                    'is_active': (f == active_hef_filename)
                })
    hef_files.sort(key=lambda x: x['datetime'], reverse=True)
    return jsonify(hef_files)

@app_stream.route('/switch_hef_model', methods=['POST'])
def switch_hef_model():
    """Hot-swap the active .hef model on the NPU safely."""
    data = request.json
    selected_hef = data.get('filename')
    if selected_hef and load_production_model(selected_hef):
        return jsonify({"status": "success", "active": selected_hef})
    return jsonify({"status": "error", "message": "Failed to load model"}), 400

@app_stream.route('/save_manual_audit', methods=['POST'])
def save_manual_audit():
    data = request.json or {}
    rod_name = data.get('rod_name')  # 'rod1' or 'rod2'
    override_status = data.get('override_status')  # 'pass', 'defect', or None
    cam_selection = data.get('cam_selection', 'both')  # 'cam1', 'cam2', or 'both'

    if rod_name not in ['rod1', 'rod2']:
        return jsonify({"status": "error", "message": "Invalid rod selection"}), 400

    folder, msg = save_rod_audit(rod_name, override_status=override_status, cam_selection=cam_selection)
    if folder:
        return jsonify({"status": "success", "message": msg, "folder": folder})
    return jsonify({"status": "error", "message": msg}), 400

@app_stream.route('/delete_audit_log', methods=['POST'])
def delete_audit_log():
    data = request.json or {}
    folder_name = data.get('folder_name')
    status_type = data.get('status_type')  # 'pass' or 'defect'

    if not folder_name or status_type not in ['pass', 'defect']:
        return jsonify({"status": "error", "message": "Invalid parameters"}), 400

    target_base = AUDIT_PASS_DIR if status_type == 'pass' else AUDIT_DEFECT_DIR
    folder_path = os.path.join(target_base, folder_name)

    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
        return jsonify({"status": "success", "message": f"Deleted {folder_name}"})

    return jsonify({"status": "error", "message": "Log folder not found"}), 404

@app_stream.route('/exit_kiosk', methods=['POST'])
def exit_kiosk():
    os.system("pkill -f firefox")
    os.system("sudo systemctl stop iriv-ai.service")
    return jsonify({"status": "exited"})

@app_stream.route('/system_info')
def system_info():
    """Fetches wlan0 IP, CPU Load, CPU Temp, RAM, and Disk metrics directly from Linux."""
    ip_addr = "Not Connected"
    try:
        cmd = "ip -4 addr show wlan0 | grep -oP '(?<=inet\s)\d+(\.\d+){3}'"
        res = subprocess.check_output(cmd, shell=True).decode().strip()
        if res:
            ip_addr = res
    except Exception:
        pass

    try:
        load1, _, _ = os.getloadavg()
        cpu_load = f"{load1:.2f}"
    except Exception:
        cpu_load = "N/A"

    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp_c = float(f.read().strip()) / 1000.0
            cpu_temp = f"{temp_c:.1f} °C"
    except Exception:
        cpu_temp = "N/A"

    try:
        with open("/proc/meminfo", "r") as f:
            lines = f.readlines()
        mem_total, mem_avail = 0, 0
        for line in lines:
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail = int(line.split()[1])
        if mem_total > 0:
            mem_used = mem_total - mem_avail
            ram_str = f"{mem_used / 1048576:.1f}/{mem_total / 1048576:.1f}GB ({int((mem_used / mem_total) * 100)}%)"
        else:
            ram_str = "N/A"
    except Exception:
        ram_str = "N/A"

    try:
        total, used, free = shutil.disk_usage("/")
        total_gb = total / (1024**3)
        used_gb = used / (1024**3)
        disk_str = f"{used_gb:.1f}/{total_gb:.1f}GB ({int((used / total) * 100)}%)"
    except Exception:
        disk_str = "N/A"

    return jsonify({
        "wlan0_ip": ip_addr,
        "cpu_load": cpu_load,
        "cpu_temp": cpu_temp,
        "ram": ram_str,
        "disk": disk_str
    })

@app_stream.route('/')
def home():
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>LSF Tech - Dual Camera Inspection</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body, html { width: 100%; height: 100%; background-color: #0f111a; font-family: sans-serif; color: #ffffff; overflow-y: auto; }
        .navbar { display: flex; background: #171a26; padding: 12px 15px; justify-content: space-between; align-items: center; border-bottom: 2px solid #23293d; }
        .nav-brand { font-size: 1.4rem; font-weight: 800; color: #00adb5; }
        .tab-container { display: flex; gap: 10px; }
        .tab-btn { padding: 8px 20px; font-size: 1rem; font-weight: bold; border: none; border-radius: 6px; cursor: pointer; color: white; background: #2a2f45; }
        .tab-btn.active { background: #00adb5; }
        
        .main-layout { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding: 10px; background: #171a26; min-height: calc(100vh - 70px); }
        .camera-pane { display: flex; flex-direction: column; justify-content: space-between; background: #0f111a; padding: 12px; border-radius: 8px; border: 1px solid #23293d; }
        
        .video-window { width: 100%; aspect-ratio: 4 / 3; background: #000; border-radius: 6px; overflow: hidden; display: flex; justify-content: center; align-items: center; position: relative; }
        .video-feed { width: 100%; height: 100%; object-fit: cover; }
        
        .card-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; width: 100%; margin-top: 8px; }
        .roi-training-card { background: #181c2b; padding: 8px; border-radius: 6px; border: 1px solid #282e42; }
        .roi-title { font-size: 0.85rem; font-weight: 800; margin-bottom: 6px; text-align: center; }
        
        .control-block { display: flex; gap: 4px; width: 100%; }
        .action-btn { flex: 1; padding: 8px 2px; font-size: 0.85rem; font-weight: 800; border: none; border-radius: 4px; color: white; cursor: pointer; text-align: center; }
        .btn-pass { background: #2e7d32; }
        .btn-defect { background: #c62828; }
        .btn-waiting { background: #455a64; }
        
        /* MODEL SELECT & LIVE STATE MACHINE BAR */
        #model-select-bar {
            grid-column: span 2;
            background: #1e2235;
            padding: 10px 15px;
            border-radius: 6px;
            display: none;
            align-items: center;
            justify-content: space-between;
            gap: 15px;
            border: 1px solid #282e42;
        }

        /* ROI DRIFT AUTO-CORRECTION PANEL (DATA COLLECTION MODE) */
        #roi-calib-bar {
            grid-column: span 2;
            background: #1e2235;
            padding: 10px 15px;
            border-radius: 8px;
            border: 1px solid #282e42;
            display: flex;
            align-items: center;
            gap: 15px;
            flex-wrap: wrap;
        }
        .calib-title { font-weight: 800; color: #00adb5; font-size: 0.85rem; white-space: nowrap; display: flex; flex-direction: column; gap: 6px; }
        .calib-cams { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; flex: 1; min-width: 320px; }
        .calib-cam { background: #141724; border: 1px solid #2e364f; border-radius: 6px; padding: 6px 10px; font-size: 0.72rem; color: #a0a5ba; line-height: 1.4; }
        .calib-cam-head { display: flex; align-items: center; gap: 8px; margin-bottom: 3px; font-weight: 800; color: #ffffff; font-size: 0.8rem; }
        .drift-msg { color: #6c7293; }
        .calib-actions { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
        .calib-btn { padding: 8px 12px; font-size: 0.75rem; font-weight: 800; border: none; border-radius: 4px; color: white; cursor: pointer; white-space: nowrap; background: #2a2f45; }
        .calib-btn.primary { background: #00adb5; }
        .calib-btn:disabled { opacity: 0.5; cursor: wait; }
        .calib-toggle { display: flex; align-items: center; gap: 6px; font-size: 0.75rem; font-weight: 800; color: #ffffff; white-space: nowrap; cursor: pointer; }
        .calib-toggle input { width: 16px; height: 16px; cursor: pointer; }
        .drift-chip { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 0.68rem; font-weight: 800; letter-spacing: 0.5px; white-space: nowrap; }
        .drift-badge { display: inline-flex; align-items: center; padding: 6px 10px; border-radius: 4px; font-size: 0.75rem; font-weight: 800; white-space: nowrap; }
        .drift-ok { background: #2e7d32; color: #ffffff; }
        .drift-info { background: #455a64; color: #ffffff; }
        .drift-warn { background: #f57c00; color: #ffffff; }
        .drift-bad { background: #c62828; color: #ffffff; animation: redPulse 1s infinite; }

        .dev-btn { background: #f57c00; font-size: 1.1rem; font-weight: bold; padding: 10px 24px; border: none; border-radius: 6px; color: white; cursor: pointer; }
        .dev-btn:disabled { background: #555; }
        
        .operator-overlay { text-align: center; padding: 12px 8px; border-radius: 6px; font-size: 1rem; font-weight: 800; transition: background-color 0.2s ease; }
        .operator-overlay span { display: block; font-size: 1.3rem; font-weight: 900; margin-top: 4px; }

        .status-pass { background: #2e7d32; color: white; }
        .status-defect { background: #c62828; color: white; animation: redPulse 1s infinite; }
        .status-waiting { background: #2a2f45; color: #ffffff; }

        .cam-toast { position: absolute; top: 15px; right: 15px; background: rgba(0, 173, 181, 0.9); padding: 8px 15px; font-weight: bold; border-radius: 4px; display: none; font-size: 1.2rem; z-index: 10; }
        
        /* TRAINING LOADING OVERLAY & SPINNER */
        .video-overlay {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            background: #0f111a;
            display: none;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            z-index: 20;
            text-align: center;
            padding: 20px;
        }

        .spinner {
            width: 50px;
            height: 50px;
            border: 5px solid #23293d;
            border-top: 5px solid #00adb5;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-bottom: 12px;
        }

        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

        .timer-text { font-size: 1.4rem; font-weight: bold; color: #f57c00; margin-top: 10px; }

        /* FOLDER & AUDIT LAYOUT */
        #audit-layout { display: none; padding: 15px; background: #171a26; min-height: calc(100vh - 70px); }
        .audit-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; background: #1e2235; padding: 15px 20px; border-radius: 8px; border: 1px solid #282e42; }
        
        .folder-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 10px; }
        .folder-card { background: #1e2235; border: 2px solid #282e42; border-radius: 10px; padding: 35px 20px; text-align: center; cursor: pointer; transition: transform 0.2s, border-color 0.2s; }
        .folder-card:hover { transform: translateY(-4px); border-color: #00adb5; }
        .folder-icon { font-size: 3.5rem; margin-bottom: 10px; }
        .folder-name { font-size: 1.4rem; font-weight: bold; margin-bottom: 6px; }
        .folder-count { font-size: 1.1rem; color: #00adb5; font-weight: bold; }

        .gallery-sub-header { display: flex; align-items: center; gap: 20px; margin-bottom: 15px; }
        .back-btn { background: #2a2f45; color: white; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 0.95rem; }
        .back-btn:hover { background: #3d4463; }

        .pagination-bar { display: flex; justify-content: center; align-items: center; gap: 8px; margin-top: 25px; padding: 10px; flex-wrap: wrap; }
        .page-btn { padding: 8px 14px; background: #2a2f45; color: white; border: 1px solid #3d4463; border-radius: 5px; cursor: pointer; font-weight: bold; }
        .page-btn.active { background: #00adb5; border-color: #00adb5; }
        .page-btn:disabled { opacity: 0.3; cursor: not-allowed; }

        .gallery-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 15px; }
        .gallery-card { background: #0f111a; border: 1px solid #23293d; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
        .gallery-img { width: 100%; height: 150px; object-fit: cover; background: #000; }
        .gallery-info { padding: 8px; display: flex; flex-direction: column; gap: 5px; flex: 1; justify-content: space-between; }
        .gallery-filename { font-size: 0.7rem; color: #a0a5ba; word-break: break-all; }
        .delete-btn { background: #c62828; color: white; border: none; padding: 6px; border-radius: 4px; font-weight: bold; cursor: pointer; width: 100%; margin-top: 5px; }
        .delete-btn:hover { background: #e53935; }
        .empty-msg { grid-column: 1 / -1; text-align: center; color: #6c7293; font-size: 1.2rem; margin-top: 40px; }

        /* INFO ICON & MODAL STYLES */
        .info-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            margin-left: 10px;
            background: #00adb5;
            color: #0f111a;
            border-radius: 50%;
            font-size: 0.95rem;
            font-weight: bold;
            cursor: pointer;
            transition: transform 0.2s, background 0.2s;
        }
        .info-icon:hover {
            transform: scale(1.15);
            background: #00fff5;
        }

        .modal-overlay {
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.75);
            display: none;
            justify-content: center;
            align-items: center;
            z-index: 99999;
        }
        .modal-box {
            background: #1e2235;
            border: 2px solid #00adb5;
            border-radius: 10px;
            width: 320px;
            padding: 20px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
        }
        .modal-title {
            font-size: 1.2rem;
            color: #00adb5;
            font-weight: bold;
            margin-bottom: 15px;
            border-bottom: 1px solid #282e42;
            padding-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .modal-close {
            cursor: pointer;
            color: #aaa;
            font-size: 1.2rem;
        }
        .modal-close:hover { color: #fff; }
        .sys-info-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 10px;
            font-size: 0.95rem;
        }
        .sys-label { color: #a0a5ba; font-weight: bold; }
        .sys-val { color: #ffffff; font-weight: bold; }

        @keyframes redPulse { 0% { opacity: 1; } 50% { opacity: 0.6; } 100% { opacity: 1; } }
    </style>
</head>
<body>
    <!-- SECRET INVISIBLE EXIT BUTTON (5 Taps Required) -->
    <button onclick="secretExitTap()" 
            style="position: fixed; top: 0; left: 0; width: 80px; height: 80px; opacity: 0; z-index: 9999; cursor: default; border: none; outline: none; background: transparent;">
    </button>

<div class="navbar">
    <div class="nav-brand" style="display: flex; align-items: center;">
        LSF TECHNOLOGY
        <span class="info-icon" onclick="openSysInfoModal()" title="System Info">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0f111a" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle;">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
            </svg>
        </span>
    </div>
    <div class="tab-container">
        <button id="tab-train" class="tab-btn active" onclick="switchView('training')">DATA COLLECTION</button>
        <button id="tab-op" class="tab-btn" onclick="switchView('operator')">AI OPERATOR</button>
        <button id="tab-audit" class="tab-btn" onclick="switchView('audit')">DATASET AUDIT & TRAINING</button>
    </div>
</div>

    <!-- SYSTEM INFO POPUP MODAL -->
    <div id="sys-modal" class="modal-overlay" onclick="closeSysInfoModal(event)">
        <div class="modal-box" onclick="event.stopPropagation()">
            <div class="modal-title">
                <span>SYSTEM METRICS</span>
                <span class="modal-close" onclick="closeSysInfoModal()">&times;</span>
            </div>
            <div class="sys-info-row"><span class="sys-label">wlan0 IP:</span><span id="info-ip" class="sys-val">Loading...</span></div>
            <div class="sys-info-row"><span class="sys-label">CPU Load:</span><span id="info-load" class="sys-val">Loading...</span></div>
            <div class="sys-info-row"><span class="sys-label">CPU Temp:</span><span id="info-temp" class="sys-val">Loading...</span></div>
            <div class="sys-info-row"><span class="sys-label">RAM:</span><span id="info-ram" class="sys-val">Loading...</span></div>
            <div class="sys-info-row"><span class="sys-label">Disk:</span><span id="info-disk" class="sys-val">Loading...</span></div>
        </div>
    </div>

    <!-- MAIN CAMERA / DATA COLLECTION LAYOUT -->
    <div id="camera-layout" class="main-layout">

<!-- TOP OPERATOR CONTROL BAR (MODEL LEFT, RODS FAR RIGHT) -->
<div id="model-select-bar" style="grid-column: span 2; background: #1e2235; padding: 8px 18px; border-radius: 8px; border: 1px solid #282e42; display: none; align-items: center; justify-content: space-between; gap: 15px;">
    
    <!-- LEFT: ACTIVE AI MODEL SELECTOR + ROI DRIFT BADGE -->
    <div style="display: flex; align-items: center; gap: 8px;">
        <label style="font-weight: bold; font-size: 0.85rem; color: #00adb5; white-space: nowrap;">ACTIVE MODEL:</label>
        <select id="hef-dropdown" onchange="changeHefModel(this.value)" style="background: #0f111a; color: white; border: 1px solid #00adb5; padding: 6px 10px; border-radius: 4px; font-weight: bold; font-size: 0.85rem; cursor: pointer; min-width: 200px;">
            <option value="">Loading models...</option>
        </select>
        <span id="drift-badge" class="drift-badge drift-info" title="ROI drift auto-correction status">ROI: --</span>
    </div>

    <!-- RIGHT: ROD 1 & ROD 2 CONTROLS SIDE-BY-SIDE -->
    <div style="display: flex; align-items: center; gap: 12px; margin-left: auto;">
        
<!-- ROD 1 GROUP -->
<div style="display: flex; align-items: stretch; gap: 6px; background: #141724; padding: 5px 10px; border-radius: 6px; border: 1px solid #2e364f;">
    <span style="font-weight: 800; color: #00adb5; font-size: 0.8rem; margin-right: 2px; display: flex; align-items: center;">ROD 1:</span>
    <button class="action-btn" style="background: #00adb5; font-size: 0.75rem; padding: 6px 10px; display: inline-flex; align-items: center; justify-content: center;" onclick="triggerManualSave('rod1', null, 'both')">💾 SAVE</button>
    <button class="action-btn" style="background: #f57c00; font-size: 0.75rem; padding: 6px 10px;" onclick="openReportModal('rod1')">⚠️ REPORT</button>
</div>

<!-- ROD 2 GROUP -->
<div style="display: flex; align-items: stretch; gap: 6px; background: #141724; padding: 5px 10px; border-radius: 6px; border: 1px solid #2e364f;">
    <span style="font-weight: 800; color: #00adb5; font-size: 0.8rem; margin-right: 2px; display: flex; align-items: center;">ROD 2:</span>
    <button class="action-btn" style="background: #00adb5; font-size: 0.75rem; padding: 6px 10px; display: inline-flex; align-items: center; justify-content: center;" onclick="triggerManualSave('rod2', null, 'both')">💾 SAVE</button>
    <button class="action-btn" style="background: #f57c00; font-size: 0.75rem; padding: 6px 10px;" onclick="openReportModal('rod2')">⚠️ REPORT</button>
</div>

    </div>
</div>

<!-- ROI DRIFT AUTO-CORRECTION BAR (DATA COLLECTION MODE ONLY) -->
<div id="roi-calib-bar">
    <div class="calib-title">
        ROI DRIFT AUTO-CORRECTION
        <label class="calib-toggle"><input type="checkbox" id="chk-auto-correct" checked onchange="setAutoCorrect(this.checked)"> AUTO-CORRECT</label>
    </div>

    <div class="calib-cams">
        <div class="calib-cam">
            <div class="calib-cam-head">CAM 1 (LEFT) <span id="drift-chip-1" class="drift-chip drift-info">--</span></div>
            <div id="drift-detail-1">Loading...</div>
        </div>
        <div class="calib-cam">
            <div class="calib-cam-head">CAM 2 (RIGHT) <span id="drift-chip-2" class="drift-chip drift-info">--</span></div>
            <div id="drift-detail-2">Loading...</div>
        </div>
    </div>

    <div class="calib-actions">
        <button id="btn-calib-ref" class="calib-btn primary" onclick="calibrateReference()">📌 SET REFERENCE</button>
        <button id="btn-drift-check" class="calib-btn" onclick="runDriftCheck()">🔍 CHECK NOW</button>
        <button id="btn-drift-reset" class="calib-btn" onclick="resetRoiBaseline()">↺ RESET ROIs</button>
    </div>
</div>

<!-- REPORT MISCLASSIFICATION MODAL -->
<div id="report-modal" style="display: none; position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; background: rgba(0,0,0,0.75); z-index: 9999; align-items: center; justify-content: center;">
    <div style="background: #1e2235; border: 1px solid #00adb5; border-radius: 10px; width: 420px; padding: 20px; color: white; box-shadow: 0 10px 25px rgba(0,0,0,0.5);">
        <h3 id="modal-title" style="margin-top: 0; color: #00adb5; font-size: 1.1rem; border-bottom: 1px solid #282e42; padding-bottom: 8px;">Report AI Mistake</h3>
        
        <!-- STEP 1: CORRECT STATUS -->
        <div style="margin-bottom: 15px;">
            <label style="font-size: 0.85rem; font-weight: bold; color: #aaa; display: block; margin-bottom: 6px;">1. Select Correct Status:</label>
            <div style="display: flex; gap: 10px;">
                <button id="btn-opt-defect" type="button" style="flex: 1; padding: 8px; border-radius: 4px; border: 1px solid #e53935; background: #e53935; color: white; font-weight: bold; cursor: pointer;" onclick="selectReportStatus('defect')">⚠️ DEFECT</button>
                <button id="btn-opt-pass" type="button" style="flex: 1; padding: 8px; border-radius: 4px; border: 1px solid #43a047; background: #141724; color: white; font-weight: bold; cursor: pointer;" onclick="selectReportStatus('pass')">✅ PASS</button>
            </div>
        </div>

        <!-- STEP 2: CAMERA SELECTION -->
        <div style="margin-bottom: 20px;">
            <label style="font-size: 0.85rem; font-weight: bold; color: #aaa; display: block; margin-bottom: 6px;">2. Select Affected Camera:</label>
            <div style="display: flex; gap: 8px;">
                <button id="btn-cam-cam1" type="button" style="flex: 1; padding: 8px; border-radius: 4px; border: 1px solid #282e42; background: #141724; color: white; font-size: 0.8rem; font-weight: bold; cursor: pointer;" onclick="selectReportCam('cam1')">📷 LEFT (CAM 1)</button>
                <button id="btn-cam-cam2" type="button" style="flex: 1; padding: 8px; border-radius: 4px; border: 1px solid #282e42; background: #141724; color: white; font-size: 0.8rem; font-weight: bold; cursor: pointer;" onclick="selectReportCam('cam2')">📷 RIGHT (CAM 2)</button>
                <button id="btn-cam-both" type="button" style="flex: 1; padding: 8px; border-radius: 4px; border: 1px solid #00adb5; background: #00adb5; color: white; font-size: 0.8rem; font-weight: bold; cursor: pointer;" onclick="selectReportCam('both')">📷 BOTH</button>
            </div>
        </div>

        <!-- ACTION BUTTONS -->
        <div style="display: flex; justify-content: flex-end; gap: 10px; border-top: 1px solid #282e42; padding-top: 12px;">
            <button style="background: #555; color: white; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold;" onclick="closeReportModal()">Cancel</button>
            <button style="background: #00adb5; color: white; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold;" onclick="submitReportModal()">Submit Report</button>
        </div>
    </div>
</div>


        <div class="camera-pane">
            <h2 style="font-size: 1.2rem; margin-bottom: 5px;">LEFT CAMERA (CHANNEL 1)</h2>
            <div class="video-window">
                <div id="overlay-1" class="video-overlay">
                    <div class="spinner"></div>
                    <h3 style="color:#00adb5;">TRAINING & COMPILING</h3>
                    <p style="color:#aaa; font-size:0.85rem; margin-top:5px;">Stream paused to optimize resources</p>
                    <div id="timer-display-1" class="timer-text">Elapsed: 00:00</div>
                </div>
                <div id="toast-1" class="cam-toast">SAVED</div>
                <img id="feed1" class="video-feed" src="/video_feed1">
            </div>
            <div id="controls-cam1"></div>
        </div>

        <div class="camera-pane">
            <h2 style="font-size: 1.2rem; margin-bottom: 5px;">RIGHT CAMERA (CHANNEL 2)</h2>
            <div class="video-window">
                <div id="overlay-2" class="video-overlay">
                    <div class="spinner"></div>
                    <h3 style="color:#00adb5;">COMPILING ON CLOUD</h3>
                    <p style="color:#aaa; font-size:0.85rem; margin-top:5px;">Est. completion: ~15-20 mins</p>
                    <div id="timer-display-2" class="timer-text">Elapsed: 00:00</div>
                </div>
                <div id="toast-2" class="cam-toast">SAVED</div>
                <img id="feed2" class="video-feed" src="/video_feed2">
            </div>
            <div id="controls-cam2"></div>
        </div>
    </div>

<!-- DATASET AUDIT & MODEL TRAINING LAYOUT -->
<div id="audit-layout">
    <div class="audit-header">
        <div>
            <h2 style="font-size: 1.3rem; color: #00adb5;">DATASET AUDIT & MODEL TRAINING</h2>
            <div id="log-display" style="font-size: 0.85rem; color: #a0a5ba; margin-top: 4px;">Status: System idle. Datasets are ready for training.</div>
        </div>
        <div style="display:flex; gap:10px;">
            <button id="btn-develop" class="dev-btn" onclick="triggerAIDevelopment('auto')">DEVELOP AI MODEL</button>
            <button id="btn-full-retrain" class="dev-btn" style="background:#455a64; font-size:0.9rem;" onclick="triggerAIDevelopment('full')">FULL RETRAIN</button>
        </div>
    </div>

    <!-- MAIN FOLDER VIEW CONTAINER -->
    <div id="folder-view">
        
        <!-- SECTION 1: MODEL TRAINING DATASETS -->
        <div class="section-title" style="margin-bottom: 15px; font-weight: bold; color: #00adb5;">SECTION 1: MODEL TRAINING DATASETS</div>
        <div class="folder-grid">
            <div class="folder-card" onclick="openFolder('pass')">
                <div class="folder-icon" style="color: #2e7d32;">📁</div>
                <div class="folder-name">PASS FOLDER</div>
                <div class="folder-count"><span id="cnt-pass">0</span> Cropped Images</div>
            </div>
            <div class="folder-card" onclick="openFolder('defect')">
                <div class="folder-icon" style="color: #c62828;">📁</div>
                <div class="folder-name">DEFECT FOLDER</div>
                <div class="folder-count"><span id="cnt-defect">0</span> Cropped Images</div>
            </div>
            <div class="folder-card" onclick="openFolder('waiting')">
                <div class="folder-icon" style="color: #455a64;">📁</div>
                <div class="folder-name">EMPTY FOLDER</div>
                <div class="folder-count"><span id="cnt-waiting">0</span> Cropped Images</div>
            </div>
        </div>

        <!-- SECTION 2: AI OPERATOR LIVE INSPECTION LOGS -->
<div style="margin-top: 30px;">
    <div class="section-title" style="margin-bottom: 15px; font-weight: bold; color: #00adb5;">SECTION 2: AI OPERATOR LIVE INSPECTION LOGS</div>

    <!-- Summary Stats Cards -->
    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin-bottom: 20px;">
        <div style="background: #192233; padding: 15px; border-radius: 8px; border-left: 4px solid #00adb5;">
            <div style="font-size: 0.75rem; color: #8a99ad; font-weight: bold; text-transform: uppercase;">TOTAL INSPECTED</div>
            <div id="stat-total-inspected" style="font-size: 1.8rem; font-weight: bold; color: #fff; margin-top: 5px;">0</div>
        </div>
        <div style="background: #192233; padding: 15px; border-radius: 8px; border-left: 4px solid #2e7d32;">
            <div style="font-size: 0.75rem; color: #8a99ad; font-weight: bold; text-transform: uppercase;">PASSED</div>
            <div id="stat-total-pass" style="font-size: 1.8rem; font-weight: bold; color: #2e7d32; margin-top: 5px;">0</div>
        </div>
        <div style="background: #192233; padding: 15px; border-radius: 8px; border-left: 4px solid #c62828;">
            <div style="font-size: 0.75rem; color: #8a99ad; font-weight: bold; text-transform: uppercase;">DEFECTS</div>
            <div id="stat-total-defect" style="font-size: 1.8rem; font-weight: bold; color: #c62828; margin-top: 5px;">0</div>
        </div>
    </div>

    <!-- 1. Audit Folders View (Matches Section 1 Styling) -->
    <div id="audit-folder-view" class="folder-grid">
        <div class="folder-card" onclick="openAuditFolder('pass')">
            <div class="folder-icon" style="color: #2e7d32;">📁</div>
            <div class="folder-name">PASS LOGS FOLDER</div>
            <div class="folder-count"><span id="cnt-audit-pass">0</span> Inspection Logs</div>
        </div>

        <div class="folder-card" onclick="openAuditFolder('defect')">
            <div class="folder-icon" style="color: #c62828;">📁</div>
            <div class="folder-name">DEFECT LOGS FOLDER</div>
            <div class="folder-count"><span id="cnt-audit-defect">0</span> Inspection Logs</div>
        </div>
    </div>

    <!-- 2. Audit Table View (Hidden until folder is opened) -->
    <div id="audit-table-view" style="display: none; background: #141b2d; border: 1px solid #20293a; border-radius: 10px; padding: 20px; margin-top: 15px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px;">
            <div id="current-audit-folder-title" style="font-weight: bold; font-size: 1.1rem; color: #ffffff; letter-spacing: 1px;">FOLDER: PASS LOGS</div>
            <button onclick="showAuditFolderView()" style="background: #20293a; color: #00adb5; border: 1px solid #00adb5; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 0.85rem;">
                &larr; BACK 
            </button>
        </div>

        <table style="width: 100%; border-collapse: collapse; text-align: left;">
            <thead>
                <tr style="border-bottom: 2px solid #28344e; color: #8a99ad; font-size: 0.8rem; text-transform: uppercase;">
                    <th style="padding: 12px 10px;">INSPECTION FOLDER / TIMESTAMP</th>
                    <th style="padding: 12px 10px;">CAM 1 CROPPED ROI</th>
                    <th style="padding: 12px 10px;">CAM 2 CROPPED ROI</th>
                    <th style="padding: 12px 10px; text-align: center;">ACTION</th>
                </tr>
            </thead>
            <tbody id="audit-log-tbody">
                <!-- Log rows rendered dynamically -->
            </tbody>
        </table>

        <!-- Audit Pagination Controls -->
        <div id="audit-pagination" style="display: flex; justify-content: center; gap: 8px; margin-top: 20px;"></div>
    </div>
</div>

    </div>
    <!-- END MAIN FOLDER VIEW CONTAINER (folder-view) -->

    <!-- GALLERY VIEW (INSIDE A SPECIFIC SECTION 1 FOLDER) -->
    <div id="gallery-view" style="display: none;">
        <div class="gallery-sub-header">
            <button class="back-btn" onclick="showFolderView()">← Back to Folders</button>
            <h3 id="current-folder-title" style="color: #00adb5;">CATEGORY: PASS</h3>
        </div>
        
        <div id="gallery-container" class="gallery-grid"></div>
        <div id="pagination-controls" class="pagination-bar"></div>
    </div>
</div>

<script>
    // --- 5-Tap Exit Logic ---
    let tapCount = 0;
    let tapTimer;

    function secretExitTap() {
        tapCount++;
        clearTimeout(tapTimer);
        if (tapCount >= 5) {
            fetch('/exit_kiosk', {method: 'POST'});
            tapCount = 0;
        } else {
            tapTimer = setTimeout(() => { tapCount = 0; }, 2000);
        }
    }

    let currentMode = "training";
    let currentCategory = "pass";
    let datasetCache = { pass: [], defect: [], waiting: [] };
    let currentPage = 1;
    const pageSize = 20;

    // --- Section 2 Audit State ---
    let auditLogCache = { pass: [], defect: [] };
    let currentAuditFilter = 'pass';
    let currentAuditPage = 1;
    const LOGS_PER_PAGE = 10;

    let timerInterval = null;
    let secondsElapsed = 0;
    let currentReportRod = null;
    let currentReportStatus = 'defect';
    let currentReportCam = 'both';

// --- MODAL CONTROLS ---
function openReportModal(rodName) {
    // Check if both cameras for this rod are currently in WAITING / EMPTY status
    const c1El = document.getElementById(`op-c1_${rodName}`);
    const c2El = document.getElementById(`op-c2_${rodName}`);

    const isC1Waiting = c1El ? c1El.classList.contains('status-waiting') : true;
    const isC2Waiting = c2El ? c2El.classList.contains('status-waiting') : true;

    if (isC1Waiting && isC2Waiting) {
        alert(`Cannot report: ${rodName.toUpperCase()} status is currently WAITING / EMPTY`);
        return;
    }

    currentReportRod = rodName;
    currentReportStatus = 'defect';
    currentReportCam = 'both';
    
    document.getElementById('modal-title').innerText = `Report AI Mistake — ${rodName.toUpperCase()}`;
    selectReportStatus('defect');
    selectReportCam('both');
    document.getElementById('report-modal').style.display = 'flex';
}

function closeReportModal() {
    document.getElementById('report-modal').style.display = 'none';
}

function selectReportStatus(status) {
    currentReportStatus = status;
    const btnDefect = document.getElementById('btn-opt-defect');
    const btnPass = document.getElementById('btn-opt-pass');

    if (status === 'defect') {
        btnDefect.style.background = '#e53935';
        btnDefect.style.borderColor = '#e53935';
        btnPass.style.background = '#141724';
        btnPass.style.borderColor = '#282e42';
    } else {
        btnPass.style.background = '#43a047';
        btnPass.style.borderColor = '#43a047';
        btnDefect.style.background = '#141724';
        btnDefect.style.borderColor = '#282e42';
    }
}

function selectReportCam(cam) {
    currentReportCam = cam;
    ['cam1', 'cam2', 'both'].forEach(c => {
        const btn = document.getElementById(`btn-cam-${c}`);
        if (c === cam) {
            btn.style.background = '#00adb5';
            btn.style.borderColor = '#00adb5';
        } else {
            btn.style.background = '#141724';
            btn.style.borderColor = '#282e42';
        }
    });
}

function submitReportModal() {
    if (!currentReportRod) return;
    triggerManualSave(currentReportRod, currentReportStatus, currentReportCam);
    closeReportModal();
}

    function openSysInfoModal() {
        document.getElementById('sys-modal').style.display = 'flex';
        fetch('/system_info')
            .then(res => res.json())
            .then(data => {
                document.getElementById('info-ip').innerText = data.wlan0_ip;
                document.getElementById('info-load').innerText = data.cpu_load;
                document.getElementById('info-temp').innerText = data.cpu_temp;
                document.getElementById('info-ram').innerText = data.ram;
                document.getElementById('info-disk').innerText = data.disk;
            })
            .catch(err => console.error("Failed to load system stats:", err));
    }

    function closeSysInfoModal(e) {
        if (!e || e.target.id === 'sys-modal' || e.target.classList.contains('modal-close')) {
            document.getElementById('sys-modal').style.display = 'none';
        }
    }

    function switchView(mode) {
    currentMode = mode;
    lastLocalModeChange = Date.now();

    // 1. Control top operator bar visibility (ONLY show in 'operator' mode)
    const modelBar = document.getElementById('model-select-bar');
    if (modelBar) {
        modelBar.style.display = (mode === 'operator') ? 'flex' : 'none';
    }

    // 1b. ROI drift calibration bar (ONLY show in 'training' / DATA COLLECTION mode)
    const calibBar = document.getElementById('roi-calib-bar');
    if (calibBar) {
        calibBar.style.display = (mode === 'training') ? 'flex' : 'none';
    }

    // 2. Notify backend of mode change (audit too, so the AI stops when leaving AI OPERATOR)
    fetch('/set_mode?mode=' + mode);
    
    // 3. Highlight active top navigation tab
    const tabTrain = document.getElementById('tab-train');
    const tabOp = document.getElementById('tab-op');
    const tabAudit = document.getElementById('tab-audit');

    if (tabTrain) tabTrain.classList.toggle('active', mode === 'training');
    if (tabOp) tabOp.classList.toggle('active', mode === 'operator');
    if (tabAudit) tabAudit.classList.toggle('active', mode === 'audit');
    
    // 4. Toggle view layouts
    if (mode === 'audit') {
        document.getElementById('camera-layout').style.display = 'none';
        document.getElementById('audit-layout').style.display = 'block';
        if (typeof showFolderView === 'function') showFolderView();
	if (typeof showAuditFolderView === 'function') showAuditFolderView();
        if (typeof loadOperatorAuditLogs === 'function') loadOperatorAuditLogs();
    } else {
        document.getElementById('camera-layout').style.display = 'grid';
        document.getElementById('audit-layout').style.display = 'none';
        
        if (mode === 'operator') {
            if (typeof loadHefDropdown === 'function') loadHefDropdown();
        }
        renderControls();
        pollDriftStatus();
    }
}

    function loadHefDropdown() {
        fetch('/get_hef_models')
            .then(res => res.json())
            .then(models => {
                const dropdown = document.getElementById('hef-dropdown');
                dropdown.innerHTML = '';
                
                if (models.length === 0) {
                    dropdown.innerHTML = '<option value="">No .hef models found</option>';
                    return;
                }

                models.forEach(m => {
                    const opt = document.createElement('option');
                    opt.value = m.filename;
                    opt.textContent = `${m.filename} (${m.datetime})`;
                    if (m.is_active) opt.selected = true;
                    dropdown.appendChild(opt);
                });
            });
    }

    function changeHefModel(filename) {
        if (!filename) return;
        if (!confirm(`Switch live NPU model to: ${filename}?`)) {
            loadHefDropdown();
            return;
        }

        fetch('/switch_hef_model', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({filename: filename})
        })
        .then(res => res.json())
        .then(data => {
            if (data.status === 'success') {
                alert(`Successfully loaded ${filename} onto Hailo NPU!`);
                loadHefDropdown();
            }
        });
    }

    function startTrainingUI() {
        const btn = document.getElementById('btn-develop');
        if (btn) {
            btn.disabled = true;
            btn.innerText = "DEVELOPING AI MODEL...";
        }
        const fullBtn = document.getElementById('btn-full-retrain');
        if (fullBtn) fullBtn.disabled = true;

        document.getElementById('feed1').src = "";
        document.getElementById('feed2').src = "";

        document.getElementById('overlay-1').style.display = 'flex';
        document.getElementById('overlay-2').style.display = 'flex';

        secondsElapsed = 0;
        clearInterval(timerInterval);
        timerInterval = setInterval(() => {
            secondsElapsed++;
            let mins = String(Math.floor(secondsElapsed / 60)).padStart(2, '0');
            let secs = String(secondsElapsed % 60).padStart(2, '0');
            let timeStr = `Elapsed: ${mins}:${secs}`;
            
            document.getElementById('timer-display-1').innerText = timeStr;
            document.getElementById('timer-display-2').innerText = timeStr;
        }, 1000);
    }

    function stopTrainingUI() {
        clearInterval(timerInterval);

        document.getElementById('overlay-1').style.display = 'none';
        document.getElementById('overlay-2').style.display = 'none';

        document.getElementById('feed1').src = "/video_feed1";
        document.getElementById('feed2').src = "/video_feed2";

        const btn = document.getElementById('btn-develop');
        if (btn) {
            btn.disabled = false;
            btn.innerText = "DEVELOP AI MODEL";
        }
        const fullBtn = document.getElementById('btn-full-retrain');
        if (fullBtn) fullBtn.disabled = false;
    }

    function triggerAIDevelopment(mode = 'auto') {
        const msg = (mode === 'full')
            ? "FULL RETRAIN: train a new model on the whole dataset, then compile it for the NPU. This takes the longest. Continue?"
            : "DEVELOP AI MODEL: update the current model using only the newly added images (plus a small sample of old ones), then compile it for the NPU. Continue?";
        if (!confirm(msg)) {
            return;
        }

        fetch('/trigger_training', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({mode: mode})
        })
            .then(res => res.json())
            .then(data => {
                if (data.status === 'started') {
                    startTrainingUI();
                    pollTrainingStatus();
                } else if (data.status === 'busy') {
                    alert("System is already training or compiling a model!");
                }
            });
    }

    function pollTrainingStatus() {
        const statusInterval = setInterval(() => {
            fetch('/training_status')
                .then(res => res.json())
                .then(data => {
                    document.getElementById('log-display').innerText = "Status: " + data.logs;

                    if (!data.is_training) {
                        clearInterval(statusInterval);
                        stopTrainingUI();
                        const summary = (data.last_result && data.last_result.summary) ? data.last_result.summary : data.logs;
                        alert("Training finished.\\n\\n" + summary);
                        if (data.is_compiling) pollCompileStatus();
                    }
                })
                .catch(err => console.error(err));
        }, 5000);
    }

    function pollCompileStatus() {
        // Cameras/inspection stay live while the server compiles the .hef
        ['btn-develop', 'btn-full-retrain'].forEach(id => { const b = document.getElementById(id); if (b) b.disabled = true; });
        const compileInterval = setInterval(() => {
            fetch('/training_status')
                .then(res => res.json())
                .then(data => {
                    document.getElementById('log-display').innerText = "Status: " + data.logs;
                    if (!data.is_compiling) {
                        clearInterval(compileInterval);
                        ['btn-develop', 'btn-full-retrain'].forEach(id => { const b = document.getElementById(id); if (b) b.disabled = false; });
                    }
                })
                .catch(err => console.error(err));
        }, 10000);
    }

    function renderControls() {
    const cam1Box = document.getElementById('controls-cam1');
    const cam2Box = document.getElementById('controls-cam2');

    if (currentMode === 'training') {
        cam1Box.innerHTML = `
            <div class="card-grid">
                <div class="roi-training-card">
                    <div class="roi-title">ROD 1 (LEFT)</div>
                    <div class="control-block">
                        <button class="action-btn btn-pass" onclick="captureLabel(1, 'pass', 'rod1')">PASS</button>
                        <button class="action-btn btn-defect" onclick="captureLabel(1, 'defect', 'rod1')">DEFECT</button>
                        <button class="action-btn btn-waiting" onclick="captureLabel(1, 'waiting', 'rod1')">EMPTY</button>
                    </div>
                </div>
                <div class="roi-training-card">
                    <div class="roi-title">ROD 2 (RIGHT)</div>
                    <div class="control-block">
                        <button class="action-btn btn-pass" onclick="captureLabel(1, 'pass', 'rod2')">PASS</button>
                        <button class="action-btn btn-defect" onclick="captureLabel(1, 'defect', 'rod2')">DEFECT</button>
                        <button class="action-btn btn-waiting" onclick="captureLabel(1, 'waiting', 'rod2')">EMPTY</button>
                    </div>
                </div>
            </div>`;

        cam2Box.innerHTML = `
            <div class="card-grid">
                <div class="roi-training-card">
                    <div class="roi-title">ROD 2 (LEFT)</div>
                    <div class="control-block">
                        <button class="action-btn btn-pass" onclick="captureLabel(2, 'pass', 'rod2')">PASS</button>
                        <button class="action-btn btn-defect" onclick="captureLabel(2, 'defect', 'rod2')">DEFECT</button>
                        <button class="action-btn btn-waiting" onclick="captureLabel(2, 'waiting', 'rod2')">EMPTY</button>
                    </div>
                </div>
                <div class="roi-training-card">
                    <div class="roi-title">ROD 1 (RIGHT)</div>
                    <div class="control-block">
                        <button class="action-btn btn-pass" onclick="captureLabel(2, 'pass', 'rod1')">PASS</button>
                        <button class="action-btn btn-defect" onclick="captureLabel(2, 'defect', 'rod1')">DEFECT</button>
                        <button class="action-btn btn-waiting" onclick="captureLabel(2, 'waiting', 'rod1')">EMPTY</button>
                    </div>
                </div>
            </div>`;
    } else {
        cam1Box.innerHTML = `
            <div class="card-grid">
                <div id="op-c1_rod1" class="operator-overlay status-waiting">ROD 1: WAITING<span>--</span></div>
                <div id="op-c1_rod2" class="operator-overlay status-waiting">ROD 2: WAITING<span>--</span></div>
            </div>`;

        cam2Box.innerHTML = `
            <div class="card-grid">
                <div id="op-c2_rod2" class="operator-overlay status-waiting">ROD 2: WAITING<span>--</span></div>
                <div id="op-c2_rod1" class="operator-overlay status-waiting">ROD 1: WAITING<span>--</span></div>
            </div>`;
    }
}

    function captureLabel(camId, label, roiName) {
        fetch('/capture_label_independent', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({camera_id: camId, label: label, roi_name: roiName})
        })
        .then(res => res.json())
        .then(data => {
            if (data.status === 'success') {
                showToast(camId);
                loadDatasetCounts();
            }
        });
    }

    function showToast(camId) {
        const toast = document.getElementById(`toast-${camId}`);
        if (toast) {
            toast.style.display = 'block';
            setTimeout(() => { toast.style.display = 'none'; }, 1000);
        }
    }

    function pollOperatorInference() {
    if (currentMode !== 'operator') return;

    fetch('/operator_inference')
        .then(res => res.json())
        .then(data => {
            for (const [key, item] of Object.entries(data)) {
                const el = document.getElementById(`op-${key}`);
                if (!el) continue;

                const status = typeof item === 'object' ? item.status : item;
                const roiName = key.includes('_') ? key.split('_')[1].toUpperCase() : key.toUpperCase();
                const statStr = (status || 'WAITING').toUpperCase();

                el.className = `operator-overlay status-${status.toLowerCase()}`;
                el.innerHTML = `${roiName}: ${statStr} <span>${statStr}</span>`;
            }
        })
        .catch(err => console.error("Inference polling error:", err));
}

    setInterval(pollOperatorInference, 300);

    // --- ROI DRIFT AUTO-CORRECTION UI ---
    const DRIFT_SEVERITY = {
        OK: 0, CORRECTED: 0,
        PENDING: 1, MONITOR: 1,
        UNCALIBRATED: 2, LOW_CONFIDENCE: 2, NEAR_LIMIT: 2,
        INCONSISTENT: 3, LOST: 3, RECALIBRATE: 3, OFFLINE: 3
    };
    const DRIFT_CLASSES = ['drift-ok', 'drift-info', 'drift-warn', 'drift-bad'];

    function driftSeverity(state) {
        return (state in DRIFT_SEVERITY) ? DRIFT_SEVERITY[state] : 2;
    }

    function fmtSigned(n) {
        if (n === null || n === undefined) return '--';
        return (n >= 0 ? '+' : '') + n;
    }

    function pollDriftStatus() {
        if (currentMode === 'audit') return;
        fetch('/roi_drift_status')
            .then(res => res.json())
            .then(updateDriftUI)
            .catch(err => console.error("ROI drift status error:", err));
    }

    function updateDriftUI(data) {
        if (!data || !data.cams) return;

        const chk = document.getElementById('chk-auto-correct');
        if (chk && document.activeElement !== chk) chk.checked = !!data.auto_correct;

        let worstState = 'OK';
        let worstSev = -1;

        [1, 2].forEach(cid => {
            const s = data.cams[String(cid)];
            if (!s) return;

            const sev = driftSeverity(s.state);
            if (sev > worstSev) { worstSev = sev; worstState = s.state; }

            const chip = document.getElementById(`drift-chip-${cid}`);
            if (chip) {
                chip.className = `drift-chip ${DRIFT_CLASSES[sev]}`;
                chip.innerText = s.state.replace(/_/g, ' ');
            }

            const detail = document.getElementById(`drift-detail-${cid}`);
            if (detail) {
                const measured = (s.measured_dx === null || s.measured_dx === undefined)
                    ? 'measured: --'
                    : `measured: dx ${fmtSigned(s.measured_dx)} / dy ${fmtSigned(s.measured_dy)} px`;
                const lastChk = s.last_check ? s.last_check.replace('T', ' ') : '--';
                detail.innerHTML = '';
                const line1 = document.createElement('div');
                line1.innerText = `applied: dx ${fmtSigned(s.applied_dx)} / dy ${fmtSigned(s.applied_dy)} px | ${measured} | anchors ${s.anchors_ok}/${s.anchors_total} | last: ${lastChk}`;
                const line2 = document.createElement('div');
                line2.className = 'drift-msg';
                line2.innerText = s.message || '';
                detail.appendChild(line1);
                detail.appendChild(line2);
            }
        });

        const badge = document.getElementById('drift-badge');
        if (badge) {
            const sev = driftSeverity(worstState);
            badge.className = `drift-badge ${DRIFT_CLASSES[sev]}`;
            badge.innerText = `ROI: ${worstState.replace(/_/g, ' ')}`;
            const c1 = data.cams['1'], c2 = data.cams['2'];
            badge.title = `CAM 1: ${c1 ? c1.state : '--'} | CAM 2: ${c2 ? c2.state : '--'}`;
        }
    }

    function driftActionRequest(url, body, btnId, busyText) {
        const btn = document.getElementById(btnId);
        let originalText = '';
        if (btn) {
            originalText = btn.innerText;
            btn.disabled = true;
            btn.innerText = busyText;
        }

        fetch(url, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body)
        })
        .then(res => res.json())
        .then(data => {
            if (data.drift) updateDriftUI(data.drift);
            if (data.message) alert(data.message);
        })
        .catch(err => {
            console.error("ROI drift action error:", err);
            alert("Request failed: " + err);
        })
        .finally(() => {
            if (btn) {
                btn.disabled = false;
                btn.innerText = originalText;
            }
        });
    }

    function calibrateReference() {
        const ok = confirm(
            "SET ROI REFERENCE\\n\\n" +
            "Before continuing, make sure:\\n" +
            "1) The jig is EMPTY (no rods, no hands in view).\\n" +
            "2) The ROI boxes currently sit correctly on all weld zones.\\n\\n" +
            "The current view of BOTH cameras becomes the new alignment reference."
        );
        if (!ok) return;
        driftActionRequest('/roi_calibrate', {camera_id: 'all'}, 'btn-calib-ref', 'CALIBRATING...');
    }

    function runDriftCheck() {
        driftActionRequest('/roi_drift_check', {camera_id: 'all'}, 'btn-drift-check', 'CHECKING...');
    }

    function resetRoiBaseline() {
        if (!confirm("Reset both cameras' ROIs to the baseline coordinates defined in code?")) return;
        driftActionRequest('/roi_reset_baseline', {camera_id: 'all'}, 'btn-drift-reset', 'RESETTING...');
    }

    function setAutoCorrect(enabled) {
        fetch('/roi_auto_correct', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({enabled: enabled})
        })
        .then(res => res.json())
        .then(data => {
            if (data.drift) updateDriftUI(data.drift);
            setTimeout(pollDriftStatus, 1500);
        })
        .catch(err => console.error("Auto-correct toggle error:", err));
    }

    setInterval(pollDriftStatus, 3000);

    // --- SECTION 1: MANUAL TRAINING DATASET SYSTEM ---
    function loadDatasetCounts() {
        fetch('/get_dataset_list')
            .then(res => res.json())
            .then(data => {
                datasetCache = data;
                const p = document.getElementById('cnt-pass');
                const d = document.getElementById('cnt-defect');
                const w = document.getElementById('cnt-waiting');
                if (p) p.innerText = data.pass.length;
                if (d) d.innerText = data.defect.length;
                if (w) w.innerText = data.waiting.length;
            });
    }

    function showFolderView() {
        document.getElementById('folder-view').style.display = 'grid';
        document.getElementById('gallery-view').style.display = 'none';
        loadDatasetCounts();
    }

    function openFolder(category) {
        currentCategory = category;
        currentPage = 1;
        document.getElementById('folder-view').style.display = 'none';
        document.getElementById('gallery-view').style.display = 'block';
        document.getElementById('current-folder-title').innerText = `FOLDER: ${category.toUpperCase()}`;
        
        fetch('/get_dataset_list')
            .then(res => res.json())
            .then(data => {
                datasetCache = data;
                renderGallery();
            });
    }
    
    // --- Section 2 Folder Navigation ---
function showAuditFolderView() {
    document.getElementById('audit-folder-view').style.display = 'grid';
    document.getElementById('audit-table-view').style.display = 'none';
    loadOperatorAuditLogs();
}

function openAuditFolder(category) {
    currentAuditFilter = category;
    currentAuditPage = 1;

    document.getElementById('audit-folder-view').style.display = 'none';
    document.getElementById('audit-table-view').style.display = 'block';

    const titleEl = document.getElementById('current-audit-folder-title');
    if (titleEl) {
        titleEl.innerText = `FOLDER: ${category.toUpperCase()} LOGS`;
    }

    renderAuditTable();
}

    function renderGallery() {
        const container = document.getElementById('gallery-container');
        const paginationBox = document.getElementById('pagination-controls');
        const allFiles = datasetCache[currentCategory] || [];
        
        if (allFiles.length === 0) {
            container.innerHTML = `<div class="empty-msg">No cropped images found in ${currentCategory.toUpperCase()} folder.</div>`;
            paginationBox.innerHTML = '';
            return;
        }

        const totalPages = Math.ceil(allFiles.length / pageSize);
        if (currentPage > totalPages) currentPage = totalPages;
        if (currentPage < 1) currentPage = 1;

        const startIdx = (currentPage - 1) * pageSize;
        const pageFiles = allFiles.slice(startIdx, startIdx + pageSize);

        container.innerHTML = pageFiles.map(file => `
            <div class="gallery-card">
                <img class="gallery-img" src="/dataset_file/${currentCategory}/${file}" loading="lazy">
                <div class="gallery-info">
                    <div class="gallery-filename">${file}</div>
                    <button class="delete-btn" onclick="deleteFile('${currentCategory}', '${file}', this)">DELETE</button>
                </div>
            </div>
        `).join('');

        let pagHTML = `<button class="page-btn" onclick="changePage(${currentPage - 1})" ${currentPage === 1 ? 'disabled' : ''}>&laquo; Prev</button>`;
        
        for (let i = 1; i <= totalPages; i++) {
            pagHTML += `<button class="page-btn ${i === currentPage ? 'active' : ''}" onclick="changePage(${i})">${i}</button>`;
        }
        
        pagHTML += `<button class="page-btn" onclick="changePage(${currentPage + 1})" ${currentPage === totalPages ? 'disabled' : ''}>Next &raquo;</button>`;
        
        paginationBox.innerHTML = pagHTML;
    }

    function changePage(newPage) {
        currentPage = newPage;
        renderGallery();
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    function deleteFile(category, filename, btnElement) {
        if (btnElement) {
            btnElement.disabled = true;
            btnElement.style.opacity = "0.5";
            btnElement.innerText = "DELETING...";
        }

        fetch('/delete_dataset_file', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({category: category, filename: filename})
        })
        .then(res => res.json())
        .then(data => {
            if (data.status === 'success') {
                datasetCache[category] = datasetCache[category].filter(f => f !== filename);
                renderGallery();
            } else {
                alert("Failed to delete: " + (data.message || "Unknown error"));
                if (btnElement) {
                    btnElement.disabled = false;
                    btnElement.style.opacity = "1";
                    btnElement.innerText = "DELETE";
                }
            }
        })
        .catch(err => {
            console.error("Delete request error:", err);
            if (btnElement) {
                btnElement.disabled = false;
                btnElement.style.opacity = "1";
                btnElement.innerText = "DELETE";
            }
        });
    }

    // --- SECTION 2: AI OPERATOR LIVE INSPECTION LOGS FUNCTIONS ---
   function loadOperatorAuditLogs() {
    fetch('/get_operator_audit_logs')
        .then(res => res.json())
        .then(data => {
            auditLogCache = data;

            const passCount = auditLogCache.pass ? auditLogCache.pass.length : 0;
            const defectCount = auditLogCache.defect ? auditLogCache.defect.length : 0;
            
            // Stats Header Cards
            const statPass = document.getElementById('stat-total-pass');
            const statDefect = document.getElementById('stat-total-defect');
            const statTotal = document.getElementById('stat-total-inspected');

            if (statPass) statPass.innerText = passCount;
            if (statDefect) statDefect.innerText = defectCount;
            if (statTotal) statTotal.innerText = passCount + defectCount;

            // Section 2 Folder Counts (cnt-audit-pass & cnt-audit-defect)
            const cntAuditPass = document.getElementById('cnt-audit-pass');
            const cntAuditDefect = document.getElementById('cnt-audit-defect');
            if (cntAuditPass) cntAuditPass.innerText = passCount;
            if (cntAuditDefect) cntAuditDefect.innerText = defectCount;

            // Update table if it is currently visible
            const tableView = document.getElementById('audit-table-view');
            if (tableView && tableView.style.display !== 'none') {
                renderAuditTable();
            }
        })
        .catch(err => console.error("Error fetching audit logs:", err));
}

    // --- SAVE & OVERRIDE HANDLER ---
    function triggerManualSave(rodName, overrideStatus = null, camSelection = 'both') {
    fetch('/save_manual_audit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            rod_name: rodName,
            override_status: overrideStatus,
            cam_selection: camSelection
        })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === 'success') {
            alert(data.message);
            if (typeof loadOperatorAuditLogs === 'function') loadOperatorAuditLogs();
        } else {
            alert(data.message);
        }
    })
    .catch(err => console.error("Save error:", err));
}
    
    function deleteAuditLog(folderName, statusType) {
    if (!confirm(`Are you sure you want to delete inspection record: ${folderName}?`)) return;

    fetch('/delete_audit_log', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            folder_name: folderName,
            status_type: statusType
        })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === 'success') {
            if (typeof loadOperatorAuditLogs === 'function') loadOperatorAuditLogs();
        } else {
            alert(data.message);
        }
    })
    .catch(err => console.error("Delete error:", err));
}

    function switchAuditFilter(category) {
        currentAuditFilter = category;
        currentAuditPage = 1;

        const btnPass = document.getElementById('btn-filter-pass');
        const btnDefect = document.getElementById('btn-filter-defect');
        if (btnPass) btnPass.classList.toggle('active', category === 'pass');
        if (btnDefect) btnDefect.classList.toggle('active', category === 'defect');

        renderAuditTable();
    }

    function renderAuditTable() {
    const tbody = document.getElementById('audit-log-tbody');
    if (!tbody) return;

    const records = auditLogCache[currentAuditFilter] || [];
    tbody.innerHTML = '';

    // Calculate total pages & safety check for page overflow
    const totalPages = Math.ceil(records.length / LOGS_PER_PAGE) || 1;
    if (currentAuditPage > totalPages) {
        currentAuditPage = totalPages;
    }

    if (records.length === 0) {
        tbody.innerHTML = `<tr><td colspan="4" style="text-align: center; padding: 20px; color: #8a99ad;">No ${currentAuditFilter.toUpperCase()} inspection logs recorded yet.</td></tr>`;
        const pagContainer = document.getElementById('audit-pagination');
        if (pagContainer) pagContainer.innerHTML = '';
        return;
    }

    const startIdx = (currentAuditPage - 1) * LOGS_PER_PAGE;
    const pageRecords = records.slice(startIdx, startIdx + LOGS_PER_PAGE);

    pageRecords.forEach(folderName => {
        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid #20293a';

        const cam1Url = `/operator_audit_file/${currentAuditFilter}/${folderName}/cam1_crop.jpg`;
        const cam2Url = `/operator_audit_file/${currentAuditFilter}/${folderName}/cam2_crop.jpg`;

        tr.innerHTML = `
            <td style="padding: 10px; font-weight: bold; color: #00d2ff;">
                ${folderName}
            </td>
            <td style="padding: 10px;">
                <img src="${cam1Url}" onerror="this.onerror=null; this.parentNode.innerText='N/A';" style="height: 60px; border-radius: 4px; border: 1px solid #2d384e; object-fit: contain;" />
            </td>
            <td style="padding: 10px;">
                <img src="${cam2Url}" onerror="this.onerror=null; this.parentNode.innerText='N/A';" style="height: 60px; border-radius: 4px; border: 1px solid #2d384e; object-fit: contain;" />
            </td>
            <td style="padding: 10px; text-align: center;">
                <button style="background: #e53935; color: white; border: none; padding: 6px 12px; border-radius: 4px; cursor: pointer; font-weight: bold; font-size: 0.75rem;" 
                        onclick="deleteAuditLog('${folderName}', '${currentAuditFilter}')">
                    🗑️ DELETE
                </button>
            </td>
        `;
        tbody.appendChild(tr);
    });

    renderAuditPagination(totalPages);
}

    function renderAuditPagination(totalPages) {
        const container = document.getElementById('audit-pagination');
        if (!container) return;
        container.innerHTML = '';

        if (totalPages <= 1) return;

        for (let i = 1; i <= totalPages; i++) {
            const btn = document.createElement('button');
            btn.innerText = i;
            btn.style.cssText = `padding: 4px 10px; border-radius: 4px; border: 1px solid #2d384e; background: ${i === currentAuditPage ? '#00d2ff' : '#20293a'}; color: ${i === currentAuditPage ? '#000' : '#fff'}; cursor: pointer; font-weight: bold;`;
            btn.onclick = () => {
                currentAuditPage = i;
                renderAuditTable();
            };
            container.appendChild(btn);
        }
    }

    // --- Initial Setup ---
    renderControls();
    loadDatasetCounts();
    pollDriftStatus();

    // --- Keep the page tab and the backend mode in sync ---
    // The backend mode is global. After a page reload / browser restart the page used to
    // show DATA COLLECTION while the backend could still be in 'operator' (AI running).
    // On load we open whichever page the backend is really in, and we keep following it.
    var lastLocalModeChange = 0;
    function syncModeFromBackend() {
        fetch('/status')
            .then(res => res.json())
            .then(data => {
                const m = data.mode;
                if (!['training', 'operator', 'audit'].includes(m)) return;
                if (Date.now() - lastLocalModeChange < 4000) return;   // a tab was just tapped
                if (m !== currentMode) switchView(m);
            })
            .catch(err => console.error("Mode sync failed:", err));
    }
    syncModeFromBackend();
    setInterval(syncModeFromBackend, 3000);


</script>
</body>
</html>
    """)

if __name__ == '__main__':
    app_stream.run(host='0.0.0.0', port=args.port, threaded=True)
