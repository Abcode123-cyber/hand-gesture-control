# Hand Gesture Control for Mac

Control your Mac with one hand in front of the webcam: move the cursor with your fingertip, pinch to click, swipe with three fingers like a trackpad, and scroll with a peace sign. Built with MediaPipe hand tracking, OpenCV and PyAutoGUI.

## Setup

```sh
git clone https://github.com/Abcode123-cyber/hand-gesture-control.git
cd hand-gesture-control
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS needs **Camera** and **Accessibility** permission for Terminal (System Settings → Privacy & Security), otherwise the cursor won't move.

## Run

```sh
python gesture_mouse.py            # or double-click "Run Gesture Mouse.command"
python gesture_mouse.py --camera 1 # use another camera
python gesture_mouse.py --small    # small-movement mode
```

## Gestures

| Hand shape | Gesture | Action |
|---|---|---|
| Point (index up) | Move finger | Cursor sits on your fingertip |
| Point | Pinch thumb + index | Left click (hold pinch and move = drag) |
| Point | Pinch thumb + middle | Right click |
| Three fingers (index+middle+ring) | Swipe left / right | Previous / next desktop or full-screen app (like the trackpad) |
| Three fingers | Swipe up | Mission Control |
| Three fingers | Swipe down | App Exposé (current app's windows) |
| Peace sign ✌️ | Move slowly up / down | Scroll |
| Peace sign ✌️ | Swipe left / right | Previous / next browser tab |
| Open palm | Hold | Rest |

**Startup calibration (about 5 s):** open your hand wide when asked, then pinch thumb + index. This learns your pinch. The bar on the right of the preview fills as you pinch; crossing the white line = click. Press **C** to recalibrate.

Keys in the preview window: **SPACE** on/off, **C** recalibrate pinch, **M** exact ↔ small-movement mode (less arm movement), **D** dwell click (hold still 1 s), **q** quit. Push the real mouse into a screen corner to stop it in an emergency.
macOS needs **Camera** and **Accessibility** permission for Terminal (System Settings → Privacy & Security), otherwise the cursor won't move.
Tune `DRAG_DEADZONE`, `SWIPE_X`/`SWIPE_Y`, `SWIPE_COOLDOWN`, `SCROLL_SPEED` and `BOXES` at the top of `gesture_mouse.py`.
