#!/usr/bin/env python3
"""Control your Mac with one hand.

  POINT (index finger up)        cursor sits on your fingertip
    pinch thumb + index          left click (hold + move = drag)
    pinch thumb + middle         right click
  THREE FINGERS (index+middle+ring up) - same as a trackpad 3-finger swipe
    swipe left / right           previous / next desktop or full-screen app
    swipe up                     Mission Control
    swipe down                   App Expose (current app's windows)
  PEACE SIGN (index + middle)    move slowly up/down = scroll
    swipe left / right           previous / next browser tab
  OPEN PALM                      rest

Startup calibration learns your pinch (press C to redo it).
Keys in the preview window: SPACE on/off, M exact/small-movement mode,
D dwell click, C recalibrate, q / Esc quit.
macOS: allow Camera AND Accessibility for Terminal (System Settings > Privacy & Security).
"""

import argparse
import math
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True    # push the real mouse into a screen corner to abort

# Camera area mapped to the whole screen. exact: cursor matches your finger in the
# camera view. small: small finger movements cover the screen (less tiring).
BOXES = {"exact": ((0.0, 1.0), (0.0, 1.0)), "small": ((0.30, 0.70), (0.20, 0.55))}
DEFAULT_OPEN, DEFAULT_PINCHED = 1.0, 0.2   # used if calibration is skipped/fails
CALIBRATE_SECONDS = 2.5
DRAG_DEADZONE = 25           # screen px you must move while pinched before it drags
SWIPE_WINDOW = 0.35          # seconds a swipe must happen within
SWIPE_X, SWIPE_Y = 0.22, 0.20   # fraction of camera view the hand must travel
SWIPE_COOLDOWN = 1.0
SCROLL_SPEED = 0.6
DWELL_TIME, DWELL_RADIUS = 1.0, 18

HAND_MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def open_camera(index):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened():
        camera.release()
        return None
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


def draw_hand_landmarks(frame, lm):
    h, w = frame.shape[:2]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, (int(lm[a].x * w), int(lm[a].y * h)),
                 (int(lm[b].x * w), int(lm[b].y * h)), (80, 220, 80), 2)
    for p in lm:
        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (30, 80, 255), -1)


def create_landmarker():
    if not HAND_MODEL_PATH.exists():
        sys.exit("hand_landmarker.task is missing. Download it from the repository again.")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def dist3(a, b, w, h):
    """True 3D distance in pixels (x and y are scaled differently in MediaPipe)."""
    return math.sqrt(((a.x - b.x) * w) ** 2 + ((a.y - b.y) * h) ** 2 + ((a.z - b.z) * w) ** 2)


def pinch_ratio(lm, finger_tip, w, h):
    """Thumb-tip to finger-tip distance divided by palm width (knuckle to knuckle)."""
    palm = max(dist3(lm[5], lm[17], w, h), 1e-6)
    return dist3(lm[4], lm[finger_tip], w, h) / palm


def extended(lm, tip, pip):
    return dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]) * 1.1


def to_screen(x, y, box, screen_w, screen_h):
    (x0, x1), (y0, y1) = box
    nx = min(max((x - x0) / (x1 - x0), 0.0), 1.0)
    ny = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
    return 2 + nx * (screen_w - 5), 2 + ny * (screen_h - 5)  # stay off fail-safe corners


def detect_swipe(trail, now):
    """Return 'left'/'right'/'up'/'down' if the hand moved fast enough, else None."""
    while trail and now - trail[0][0] > SWIPE_WINDOW:
        trail.popleft()
    if len(trail) < 3:
        return None
    dx = trail[-1][1] - trail[0][1]
    dy = trail[-1][2] - trail[0][2]
    if abs(dx) > SWIPE_X and abs(dx) > 1.5 * abs(dy):
        return "right" if dx > 0 else "left"
    if abs(dy) > SWIPE_Y and abs(dy) > 1.5 * abs(dx):
        return "down" if dy > 0 else "up"
    return None


class Pinch:
    """Pinch detector with calibrated thresholds, hysteresis and 2-frame debounce."""

    def __init__(self):
        self.set_range(DEFAULT_OPEN, DEFAULT_PINCHED)
        self.on, self.streak, self.fired = False, 0, False

    def set_range(self, open_ratio, pinched_ratio):
        span = open_ratio - pinched_ratio
        self.close_at = pinched_ratio + 0.40 * span
        self.open_at = pinched_ratio + 0.60 * span
        self.open_ratio, self.pinched_ratio = open_ratio, pinched_ratio

    def update(self, ratio):
        want = ratio < (self.open_at if self.on else self.close_at)
        self.streak = self.streak + 1 if want != self.on else 0
        if self.streak >= 2:
            self.on, self.streak = want, 0
        return self.on

    def reset(self):
        self.on, self.streak, self.fired = False, 0, False


def draw_meter(frame, ratio, pinch, x):
    """Vertical bar: fills as fingers close; white line = click point."""
    h = frame.shape[0]
    top, bottom = 90, h - 90
    lo, hi = pinch.pinched_ratio * 0.5, pinch.open_ratio * 1.1
    fill = min(max((hi - ratio) / (hi - lo), 0.0), 1.0)
    line = min(max((hi - pinch.close_at) / (hi - lo), 0.0), 1.0)
    cv2.rectangle(frame, (x, top), (x + 26, bottom), (60, 60, 60), -1)
    y_fill = int(bottom - fill * (bottom - top))
    cv2.rectangle(frame, (x, y_fill), (x + 26, bottom), (40, 220, 40) if pinch.on else (0, 170, 255), -1)
    y_line = int(bottom - line * (bottom - top))
    cv2.line(frame, (x - 6, y_line), (x + 32, y_line), (255, 255, 255), 3)
    cv2.putText(frame, "pinch", (x - 14, top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(description="One-hand Mac control.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0).")
    parser.add_argument("--small", action="store_true", help="Start in small-movement mode.")
    parser.add_argument("--dwell", action="store_true", help="Start with dwell click on.")
    parser.add_argument("--no-calibrate", action="store_true", help="Skip startup pinch calibration.")
    args = parser.parse_args()

    camera = open_camera(args.camera)
    if camera is None:
        sys.exit(f"Could not open camera {args.camera}. Try another one, e.g. --camera 1")

    landmarker = create_landmarker()
    screen_w, screen_h = pyautogui.size()
    window = "Hand Control (SPACE on/off, M mode, D dwell, C calibrate, q quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 640, 360)

    enabled, dwell = True, args.dwell
    mode = "small" if args.small else "exact"
    left, right = Pinch(), Pinch()
    calib = None if args.no_calibrate else {"phase": "open", "start": None, "open": [], "pinch": []}
    cursor = None
    history = deque(maxlen=30)       # (time, cursor): undo the jump pinching causes
    drag = None                      # dict while thumb+index pinch is held
    trail, trail_pose = deque(), None
    last_swipe = 0.0
    scroll_anchor = None
    dwell_start, dwell_pos, dwell_done = None, None, False
    flash, flash_until = "", 0.0
    last_ts = 0

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            now = time.monotonic()
            h, w = frame.shape[:2]
            box = BOXES[mode]
            lm = result.hand_landmarks[0] if result.hand_landmarks else None

            def show(text):
                nonlocal flash, flash_until
                flash, flash_until = text, now + 0.8

            # ---------------- Calibration ----------------
            if calib is not None:
                if lm:
                    draw_hand_landmarks(frame, lm)
                    if calib["start"] is None:
                        calib["start"] = now
                    elapsed = now - calib["start"]
                    if elapsed > CALIBRATE_SECONDS * 0.4:   # ignore the first moment (moving into pose)
                        calib[calib["phase"]].append(pinch_ratio(lm, 8, w, h))
                    if elapsed >= CALIBRATE_SECONDS:
                        if calib["phase"] == "open":
                            calib["phase"], calib["start"] = "pinch", None
                        else:
                            o = statistics.median(calib["open"]) if calib["open"] else 0
                            p = statistics.median(calib["pinch"]) if calib["pinch"] else 0
                            if o > p * 1.5 and o > 0:
                                left.set_range(o, p)
                                right.set_range(o, p)
                                show("CALIBRATED")
                            else:
                                show("CALIBRATION FAILED - press C")
                            calib = None
                    left_s = max(0.0, CALIBRATE_SECONDS - elapsed)
                else:
                    left_s = CALIBRATE_SECONDS
                if calib is not None:
                    text = ("OPEN your hand wide" if calib["phase"] == "open"
                            else "PINCH thumb + index")
                    cv2.putText(frame, "CALIBRATION", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3)
                    cv2.putText(frame, f"{text}  ({left_s:.1f}s)", (15, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
                    if not lm:
                        cv2.putText(frame, "show your hand to the camera", (15, 160),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue

            # ---------------- Normal control ----------------
            status = "OFF (space)" if not enabled else "no hand"
            if lm and enabled:
                draw_hand_landmarks(frame, lm)
                l_ratio = pinch_ratio(lm, 8, w, h)
                r_ratio = pinch_ratio(lm, 12, w, h)
                left_on = left.update(l_ratio)
                right_on = right.update(r_ratio) and not left_on
                draw_meter(frame, l_ratio, left, w - 60)

                index_up = extended(lm, 8, 6)
                middle_up = extended(lm, 12, 10)
                ring_up = extended(lm, 16, 14)
                pinky_up = extended(lm, 20, 18)
                if left_on or drag:
                    pose = "point"          # pinching bends the index; still pointer mode
                elif index_up and middle_up and ring_up and pinky_up:
                    pose = "palm"
                elif index_up and middle_up and ring_up:
                    pose = "three"
                elif index_up and middle_up:
                    pose = "peace"
                elif index_up or right_on:
                    pose = "point"
                else:
                    pose = "rest"

                # ---- Swipes ----
                if pose in ("three", "peace"):
                    if pose != trail_pose:
                        trail.clear()
                    trail_pose = pose
                    trail.append((now, lm[9].x, lm[9].y))
                    swipe = detect_swipe(trail, now) if now - last_swipe > SWIPE_COOLDOWN else None
                    if swipe and (pose == "three" or swipe in ("left", "right")):
                        last_swipe = now
                        trail.clear()
                        scroll_anchor = None
                        if pose == "three":
                            pyautogui.hotkey("ctrl", swipe)   # exactly what the trackpad does
                            show({"left": "DESKTOP LEFT", "right": "DESKTOP RIGHT",
                                  "up": "MISSION CONTROL", "down": "APP WINDOWS"}[swipe])
                        else:
                            pyautogui.hotkey(*(("ctrl", "tab") if swipe == "right"
                                               else ("ctrl", "shift", "tab")), interval=0.05)
                            show("NEXT TAB" if swipe == "right" else "PREVIOUS TAB")
                else:
                    trail.clear()
                    trail_pose = None

                if pose == "three":
                    status = "3 fingers: swipe"
                    scroll_anchor, dwell_pos = None, None
                elif pose == "peace":
                    status = "peace: scroll / swipe tabs"
                    dwell_pos = None
                    if scroll_anchor is None:
                        scroll_anchor = lm[9].y
                    offset = (scroll_anchor - lm[9].y) * screen_h * SCROLL_SPEED / 10
                    if abs(offset) >= 1 and now - last_swipe > 0.4:
                        pyautogui.scroll(int(offset))
                        scroll_anchor = lm[9].y
                elif pose == "point":
                    scroll_anchor = None
                    tx, ty = to_screen(lm[8].x, lm[8].y, box, screen_w, screen_h)

                    if left_on and drag is None:
                        # Pinch started: go back to where the finger was just before it moved.
                        start = next((p for t, p in reversed(history) if now - t >= 0.12), cursor) or (tx, ty)
                        mid = to_screen((lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2, box, screen_w, screen_h)
                        drag = {"start": start, "offset": (start[0] - mid[0], start[1] - mid[1]),
                                "dragging": False}
                        cursor = start
                        pyautogui.mouseDown(*start)
                        status = "CLICK"
                    elif left_on and drag:
                        # Holding the pinch: follow the pinch point (drag) past a small dead zone.
                        mid = to_screen((lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2, box, screen_w, screen_h)
                        target = (mid[0] + drag["offset"][0], mid[1] + drag["offset"][1])
                        if drag["dragging"] or math.dist(target, drag["start"]) > DRAG_DEADZONE:
                            drag["dragging"] = True
                            cursor = target
                            pyautogui.moveTo(*cursor, _pause=False)
                            status = "DRAG"
                        else:
                            status = "pinched"
                    else:
                        if drag:
                            pyautogui.mouseUp(*cursor)
                            if not drag["dragging"]:
                                show("CLICK")
                            drag = None
                        status = "point"
                        if cursor is None:
                            cursor = (tx, ty)
                        else:
                            speed = math.hypot(tx - cursor[0], ty - cursor[1])
                            alpha = 0.35 + 0.55 * min(speed / 60, 1.0)   # light smoothing, little lag
                            cursor = (cursor[0] + (tx - cursor[0]) * alpha,
                                      cursor[1] + (ty - cursor[1]) * alpha)
                        pyautogui.moveTo(*cursor, _pause=False)
                        history.append((now, cursor))

                        if right_on and not right.fired:
                            pyautogui.click(*cursor, button="right")
                            show("RIGHT CLICK")
                        right.fired = right_on

                        if dwell:
                            if dwell_pos is None or math.dist(cursor, dwell_pos) > DWELL_RADIUS:
                                dwell_start, dwell_pos, dwell_done = now, cursor, False
                            elif not dwell_done and now - dwell_start >= DWELL_TIME:
                                pyautogui.click(*dwell_pos)
                                dwell_done = True
                                show("DWELL CLICK")
                            elif not dwell_done:
                                frac = (now - dwell_start) / DWELL_TIME
                                tip = (int(lm[8].x * w), int(lm[8].y * h))
                                cv2.ellipse(frame, tip, (24, 24), -90, 0, int(360 * frac), (0, 200, 255), 4)

                    tip = (int(lm[8].x * w), int(lm[8].y * h))
                    cv2.circle(frame, tip, 16, (40, 230, 40) if left_on else (255, 255, 255), 3)
                else:
                    status = "rest" if pose == "rest" else "palm: rest"
                    scroll_anchor = None
            else:
                if drag:
                    pyautogui.mouseUp()
                    drag = None
                left.reset()
                right.reset()
                cursor, scroll_anchor, dwell_pos = None, None, None
                trail.clear()

            if cursor:   # where the cursor is, drawn on the preview (on your fingertip in exact mode)
                (x0, x1), (y0, y1) = box
                px = int((x0 + (cursor[0] - 2) / (screen_w - 5) * (x1 - x0)) * w)
                py = int((y0 + (cursor[1] - 2) / (screen_h - 5) * (y1 - y0)) * h)
                cv2.circle(frame, (px, py), 8, (0, 255, 255), -1)
            if mode == "small":
                cv2.rectangle(frame, (int(box[0][0] * w), int(box[1][0] * h)),
                              (int(box[0][1] * w), int(box[1][1] * h)), (255, 180, 0), 2)
            label = f"{status}   [{mode}{', dwell' if dwell else ''}]"
            cv2.putText(frame, label, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (40, 230, 40) if enabled else (40, 40, 230), 3, cv2.LINE_AA)
            if now < flash_until:
                cv2.putText(frame, flash, (15, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                            (0, 220, 255), 5, cv2.LINE_AA)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                enabled = not enabled
            elif key in (ord("m"), ord("M")):
                mode = "small" if mode == "exact" else "exact"
            elif key in (ord("d"), ord("D")):
                dwell, dwell_pos = not dwell, None
            elif key in (ord("c"), ord("C")):
                if drag:
                    pyautogui.mouseUp()
                    drag = None
                calib = {"phase": "open", "start": None, "open": [], "pinch": []}
    except pyautogui.FailSafeException:
        print("Fail-safe triggered (mouse hit a screen corner). Stopped.")
    finally:
        if drag:
            pyautogui.mouseUp()
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
