"""FingerPaint: draw in the air with your index finger.

Gestures
    Index finger only          draw
    Open hand (five fingers)   erase with your palm
    Thumb + index (L shape)    spread / close to enlarge or shrink the drawing
    OK sign (pinch, 3 up)      PEN: grab and move the drawing
                               shapes: pinch to start, move, let go to place
    Index + middle             show toolbar, hover to select
    Three fingers (hold)       undo
    Index + pinky (hold)       clear
    Fist                       pause

Keys
    t  keep toolbar visible
    q / Esc  quit            s  save              c  clear
    z  undo                  y  redo              h  help on/off
    [ / ]    brush size      e  eraser            m  side-by-side / overlay
    1 pen    2 line          3 rectangle          4 circle
"""

import math
import os
import time
import urllib.request
from datetime import datetime

import cv2
import numpy as np

# ==========================================
# 1. SETTINGS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
SAVE_DIR = os.path.join(BASE_DIR, "drawings")
WINDOW = "FingerPaint"

COLORS = {  # BGR
    "RED": (0, 0, 255),
    "ORANGE": (0, 140, 255),
    "YELLOW": (0, 255, 255),
    "GREEN": (0, 200, 0),
    "BLUE": (255, 0, 0),
    "PURPLE": (255, 0, 255),
    "BLACK": (0, 0, 0),
}
TOOLS = ["PEN", "LINE", "RECT", "CIRCLE"]

MIN_BRUSH, MAX_BRUSH, BRUSH_STEP = 2, 40, 3
GESTURE_DELAY = 0.12     # gesture must be stable this long
SELECT_DWELL = 0.30      # hover time needed to press a button
CLEAR_HOLD = 1.5         # index + pinky hold time to clear
UNDO_HOLD = 0.6          # three-finger hold time to undo
PINCH_ON = 0.30          # thumb-index gap / palm size that starts a pinch
PINCH_OFF = 0.45         # larger gap needed to let go (stops flickering)
LOST_HAND_GRACE = 0.15   # ignore very short tracking drop-outs
MAX_HISTORY = 30

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ==========================================
# 2. ONE EURO FILTER (jitter removal)
# ==========================================

class SmoothFilter:

    def __init__(self, min_cutoff=1.2, beta=0.025, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, value, now):
        value = np.array(value, dtype=float)

        if self.value is None:
            self.value, self.derivative, self.time = value, np.zeros(2), now
        else:
            dt = max(now - self.time, 0.001)
            a = self.alpha(self.derivative_cutoff, dt)
            self.derivative = (
                a * (value - self.value) / dt + (1 - a) * self.derivative
            )
            cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.derivative)
            a = self.alpha(cutoff, dt)
            self.value = a * value + (1 - a) * self.value
            self.time = now

        return int(round(self.value[0])), int(round(self.value[1]))

    def reset(self):
        self.value = self.derivative = self.time = None


# ==========================================
# 3. GESTURE RECOGNITION
# ==========================================

def finger_up(points, tip, joint):
    """A finger is extended if its tip is farther from the wrist than its
    middle joint. This still works when the hand is tilted."""
    wrist = points[0]
    return math.dist(points[tip], wrist) > math.dist(points[joint], wrist) * 1.1


def palm_size(points):
    return max(math.dist(points[0], points[9]), 1.0)


def pinch_gap(points):
    """Thumb-to-index distance, independent of distance from the camera."""
    return math.dist(points[4], points[8]) / palm_size(points)


def classify_gesture(points, pinching=False):
    index, middle, ring, pinky = (
        finger_up(points, tip, tip - 2) for tip in (8, 12, 16, 20)
    )
    thumb = math.dist(points[4], points[5]) > palm_size(points) * 0.6

    # A fist also brings thumb and index together, so a pinch needs
    # the other three fingers raised (OK sign).
    if middle and ring and pinky:
        if pinch_gap(points) < (PINCH_OFF if pinching else PINCH_ON):
            return "PINCH"
        if index:
            return "ERASE" if thumb else "NONE"

    if index and middle and ring and not pinky:
        return "UNDO"
    if index and middle and not ring and not pinky:
        return "SELECT"
    if index and pinky and not middle and not ring:
        return "CLEAR"
    if index and not (middle or ring or pinky):
        return "ZOOM" if thumb else "DRAW"
    return "NONE"


# ==========================================
# 4. APPLICATION STATE (no camera code here)
# ==========================================

class FingerPaint:

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.canvas = np.full((height, width, 3), 255, np.uint8)

        self.color = "BLUE"
        self.tool = "PEN"
        self.eraser = False
        self.brush = 8
        self.overlay = False
        self.show_help = False
        self.pin_toolbar = False
        self.anchor = None          # start state of a move or zoom
        self.erase_radius = 0
        self.erase_locked = False   # set after a pinch

        self.undo_stack, self.redo_stack = [], []
        self.filter = SmoothFilter()
        self.previous_point = None
        self.shape_start = None
        self.shape_end = None

        self.candidate = "NONE"
        self.candidate_since = 0.0
        self.gesture = "NONE"
        self.last_seen = 0.0

        self.hover = None
        self.hover_since = 0.0
        self.hover_fired = False
        self.hold_fired = False

        self.message = ""
        self.message_until = 0.0

        self.buttons = self._build_toolbar()

    # ---------- toolbar ----------

    def _build_toolbar(self):
        rows = [
            list(COLORS) + ["ERASER"],
            TOOLS + ["SIZE-", "SIZE+", "UNDO", "REDO", "CLEAR", "SAVE"],
        ]
        buttons = []
        gap, box_h = 5, 40

        for r, row in enumerate(rows):
            box_w = min(70, (self.width - gap * (len(row) + 1)) // len(row))
            x = (self.width - len(row) * (box_w + gap) + gap) // 2
            y = 8 + r * (box_h + gap)

            for name in row:
                buttons.append((name, x, y, x + box_w, y + box_h))
                x += box_w + gap

        return buttons

    def button_at(self, point):
        x, y = point
        for name, x1, y1, x2, y2 in self.buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return name
        return None

    def press(self, name):
        if name in COLORS:
            self.color, self.eraser = name, False
        elif name in TOOLS:
            self.tool, self.eraser = name, False
        elif name == "ERASER":
            self.eraser = True
        elif name == "SIZE-":
            self.brush = max(MIN_BRUSH, self.brush - BRUSH_STEP)
        elif name == "SIZE+":
            self.brush = min(MAX_BRUSH, self.brush + BRUSH_STEP)
        elif name == "UNDO":
            self.undo()
        elif name == "REDO":
            self.redo()
        elif name == "CLEAR":
            self.clear()
        elif name == "SAVE":
            self.save()

    # ---------- history and files ----------

    def notify(self, text):
        self.message = text
        self.message_until = time.perf_counter() + 2.0

    def push_history(self):
        self.undo_stack.append(self.canvas.copy())
        del self.undo_stack[:-MAX_HISTORY]
        self.redo_stack.clear()

    def undo(self):
        self.end_stroke(commit=False)
        if self.undo_stack:
            self.redo_stack.append(self.canvas.copy())
            self.canvas = self.undo_stack.pop()
            self.notify("Undo")

    def redo(self):
        self.end_stroke(commit=False)
        if self.redo_stack:
            self.undo_stack.append(self.canvas.copy())
            self.canvas = self.redo_stack.pop()
            self.notify("Redo")

    def clear(self):
        self.end_stroke(commit=False)
        if np.any(self.canvas != 255):
            self.push_history()
            self.canvas[:] = 255
            self.notify("Canvas cleared")

    def save(self):
        os.makedirs(SAVE_DIR, exist_ok=True)
        name = datetime.now().strftime("drawing_%Y%m%d_%H%M%S_%f.png")
        path = os.path.join(SAVE_DIR, name)

        if cv2.imwrite(path, self.canvas):
            self.notify("Saved " + name)
            print("Drawing saved:", path)
        else:
            self.notify("Save failed!")
            print("Could not save:", path)

    # ---------- drawing ----------

    def draw_shape(self, image, start, end, color):
        if self.tool == "LINE":
            cv2.line(image, start, end, color, self.brush, cv2.LINE_AA)
        elif self.tool == "RECT":
            cv2.rectangle(image, start, end, color, self.brush, cv2.LINE_AA)
        elif self.tool == "CIRCLE":
            radius = int(math.dist(start, end))
            cv2.circle(image, start, radius, color, self.brush, cv2.LINE_AA)

    def stroke(self, point, erase=False, thickness=None):
        if self.previous_point is None:
            self.push_history()

        erase = erase or self.eraser
        color = (255, 255, 255) if erase else COLORS[self.color]
        if thickness is None:
            thickness = self.brush * 4 if erase else self.brush
        start = self.previous_point or point

        cv2.line(self.canvas, start, point, color, thickness, cv2.LINE_AA)
        self.previous_point = point

    def shape(self, point):
        if self.shape_start is None:
            self.shape_start = point
        self.shape_end = point

    def transform(self, scale=1.0, shift=(0, 0)):
        """Move or resize the drawing, always from the untouched snapshot."""
        cx, cy = self.width / 2, self.height / 2
        matrix = np.float32([
            [scale, 0, cx * (1 - scale) + shift[0]],
            [0, scale, cy * (1 - scale) + shift[1]],
        ])
        self.canvas = cv2.warpAffine(
            self.anchor[1], matrix, (self.width, self.height),
            borderValue=(255, 255, 255),
        )

    def end_stroke(self, commit=True):
        if commit and self.shape_start and self.shape_start != self.shape_end:
            self.push_history()
            self.draw_shape(
                self.canvas, self.shape_start, self.shape_end,
                COLORS[self.color],
            )

        self.previous_point = self.shape_start = self.shape_end = None
        self.anchor = None
        self.filter.reset()

    # ---------- per-frame update ----------

    def update(self, points, now):
        """points: 21 (x, y) landmarks, or None. Returns the cursor."""
        if points is None:
            if now - self.last_seen > LOST_HAND_GRACE:
                self.end_stroke()
                self.candidate = self.gesture = "NONE"
                self.hover = None
                self.hold_fired = self.erase_locked = False
            return None

        self.last_seen = now
        intended = classify_gesture(points, self.gesture == "PINCH")

        # Letting go of a pinch looks like an open hand. Don't erase then:
        # the user must show another gesture first.
        if intended == "PINCH":
            self.erase_locked = True
        elif intended != "ERASE":
            self.erase_locked = False
        elif self.erase_locked:
            intended = "NONE"

        if intended != self.candidate:
            self.candidate, self.candidate_since = intended, now

        elif intended != self.gesture and now - self.candidate_since >= GESTURE_DELAY:
            self.end_stroke()       # this is what places a finished shape
            self.gesture = intended
            self.hover = None
            self.hold_fired = False

        if self.gesture == "ERASE":
            tip = points[9]                        # middle of the palm
        elif self.gesture == "PINCH":
            tip = ((points[4][0] + points[8][0]) // 2,
                   (points[4][1] + points[8][1]) // 2)
        else:
            tip = points[8]

        # While the hand is changing shape, do nothing. This keeps a shape
        # at its last size and prevents stray marks.
        if intended != self.gesture:
            return tip

        held = now - self.candidate_since

        if self.gesture == "DRAW":
            if self.tool == "PEN" or self.eraser:
                self.stroke(self.filter.update(tip, now))

        elif self.gesture == "ERASE":
            self.erase_radius = int(palm_size(points) * 0.5)
            self.stroke(self.filter.update(tip, now), True,
                        self.erase_radius * 2)

        elif self.gesture == "PINCH":
            point = self.filter.update(tip, now)
            if self.tool != "PEN" and not self.eraser:
                self.shape(point)
            elif self.anchor is None:
                self.push_history()
                self.anchor = (point, self.canvas.copy())
            else:
                start = self.anchor[0]
                self.transform(shift=(point[0] - start[0], point[1] - start[1]))

        elif self.gesture == "ZOOM":
            gap = max(pinch_gap(points), 0.2)
            if self.anchor is None:
                self.push_history()
                self.anchor = (gap, self.canvas.copy())
            else:
                scale = min(3.0, max(0.3, gap / self.anchor[0]))
                if abs(scale - 1) < 0.05:          # ignore small tremor
                    scale = 1.0
                self.transform(scale=scale)
                self.message = "Size {:.0%}".format(scale)
                self.message_until = now + 0.3

        elif self.gesture == "SELECT":
            name = self.button_at(tip)

            if name != self.hover:
                self.hover, self.hover_since = name, now
                self.hover_fired = False

            elif name and not self.hover_fired and now - self.hover_since >= SELECT_DWELL:
                self.press(name)
                self.hover_fired = True

        elif self.gesture in ("UNDO", "CLEAR") and not self.hold_fired:
            if held >= (UNDO_HOLD if self.gesture == "UNDO" else CLEAR_HOLD):
                self.press(self.gesture)
                self.hold_fired = True

        return tip

    def toolbar_visible(self):
        return self.pin_toolbar or self.gesture == "SELECT"

    # ---------- screen rendering ----------

    def render(self, frame, tip, now, fps):
        art = self.canvas.copy()

        if self.shape_start and self.shape_end:      # live shape preview
            self.draw_shape(art, self.shape_start, self.shape_end,
                            COLORS[self.color])

        if self.overlay:                             # paint on the video
            mask = np.any(art != 255, axis=2)
            frame[mask] = art[mask]

        if self.toolbar_visible():
            self._draw_toolbar(frame, now)

        if tip:
            color = (200, 200, 200) if self.eraser else COLORS[self.color]
            radius = self.brush * 2 if self.eraser else max(4, self.brush // 2)
            if self.gesture == "ERASE":
                color, radius = (200, 200, 200), self.erase_radius
                cv2.circle(art, tip, radius, (90, 90, 90), 2, cv2.LINE_AA)
            cv2.circle(frame, tip, radius, color,
                       2 if self.gesture == "ERASE" else cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, tip, radius + 2, (255, 255, 255), 1, cv2.LINE_AA)

            if not self.overlay:                     # cursor on the canvas too
                cv2.circle(art, tip, radius + 2, (90, 90, 90), 1, cv2.LINE_AA)

        if self.gesture in ("UNDO", "CLEAR") and not self.hold_fired:
            hold = UNDO_HOLD if self.gesture == "UNDO" else CLEAR_HOLD
            progress = min(1.0, (now - self.candidate_since) / hold)
            status = "HOLD TO {} {:.0%}".format(self.gesture, progress)
        else:
            tool = "ERASER" if self.eraser else self.tool + " " + self.color
            status = "{} | size {} | {}".format(self.gesture, self.brush, tool)

        if now < self.message_until:
            status = self.message

        self._text(frame, status, (12, self.height - 15))
        self._text(frame, "FPS {:.0f}  H: help".format(fps),
                   (12, self.height - 42), 0.45)

        if self.show_help:
            self._draw_help(frame)

        return frame if self.overlay else np.hstack((frame, art))

    @staticmethod
    def _text(image, text, position, scale=0.6):
        # Drop shadow with equal thickness, so both layers line up
        x, y = position
        for color, offset in (((0, 0, 0), 2), ((255, 255, 255), 0)):
            cv2.putText(image, text, (x + offset, y + offset),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def _draw_toolbar(self, frame, now):
        for name, x1, y1, x2, y2 in self.buttons:
            fill = COLORS.get(name, (60, 60, 60))
            cv2.rectangle(frame, (x1, y1), (x2, y2), fill, cv2.FILLED)

            active = (
                (name == self.color and not self.eraser)
                or (name == self.tool and not self.eraser)
                or (name == "ERASER" and self.eraser)
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (255, 255, 255) if active else (120, 120, 120),
                          3 if active else 1)

            if name not in COLORS:
                scale = 0.38
                (w, h), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX,
                                            scale, 1)
                scale *= min(1.0, (x2 - x1 - 4) / w)
                (w, h), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX,
                                            scale, 1)
                cv2.putText(frame, name,
                            ((x1 + x2 - w) // 2, (y1 + y2 + h) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, scale,
                            (255, 255, 255), 1, cv2.LINE_AA)

            if name == self.hover and not self.hover_fired:
                progress = min(1.0, (now - self.hover_since) / SELECT_DWELL)
                end = x1 + int((x2 - x1) * progress)
                cv2.line(frame, (x1, y2), (end, y2), (0, 255, 0), 4)

    def _draw_help(self, frame):
        lines = [
            "Index: draw    Five fingers: erase",
            "L shape: spread/close to resize",
            "OK pinch: move drawing / place shape",
            "Two fingers: toolbar",
            "Hold 3 fingers: undo",
            "Hold index+pinky: clear   Fist: pause",
            "Z undo  Y redo  S save  C clear  T bar",
            "[ ] size  E eraser  M view  Q quit",
            "1 pen  2 line  3 rect  4 circle",
        ]
        for i, line in enumerate(lines):
            self._text(frame, line, (20, 130 + i * 28), 0.55)

    # ---------- keyboard and mouse ----------

    def handle_key(self, key):
        """Returns False when the app should quit."""
        if key in (ord("q"), 27):
            return False

        actions = {
            "s": "SAVE", "c": "CLEAR", "z": "UNDO", "y": "REDO",
            "e": "ERASER", "[": "SIZE-", "]": "SIZE+",
            "1": "PEN", "2": "LINE", "3": "RECT", "4": "CIRCLE",
        }
        char = chr(key).lower() if 0 <= key < 128 else ""

        if char in actions:
            self.end_stroke(commit=False)
            self.press(actions[char])
        elif char == "m":
            self.overlay = not self.overlay
        elif char == "t":
            self.pin_toolbar = not self.pin_toolbar
        elif char == "h":
            self.show_help = not self.show_help

        return True

    def handle_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and self.toolbar_visible():
            name = self.button_at((x, y))
            if name:
                self.press(name)


# ==========================================
# 5. CAMERA AND MAIN LOOP
# ==========================================

def ensure_model():
    if os.path.exists(MODEL_PATH):
        return

    print("Downloading hand tracking model (first run only)...")
    temp_path = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, temp_path)
    os.replace(temp_path, MODEL_PATH)


def main():
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    ensure_model()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)

    try:
        success, frame = cap.read()
        if not success:
            print("Could not open webcam!")
            return

        # Size everything from a real frame, not from camera properties
        height, width = frame.shape[:2]
        app = FingerPaint(width, height)

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, width * 2, height)
        cv2.setMouseCallback(WINDOW, app.handle_mouse)

        with vision.HandLandmarker.create_from_options(options) as landmarker:
            last_timestamp = -1
            last_time = time.perf_counter()
            fps = 0.0

            while success:
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()

                # MediaPipe requires strictly increasing timestamps
                last_timestamp = max(last_timestamp + 1, int(now * 1000))

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                result = landmarker.detect_for_video(image, last_timestamp)

                points = None
                if result.hand_landmarks:
                    points = [
                        (int(p.x * width), int(p.y * height))
                        for p in result.hand_landmarks[0]
                    ]
                    for a, b in CONNECTIONS:
                        cv2.line(frame, points[a], points[b], (0, 255, 0), 2)

                tip = app.update(points, now)

                fps = 0.9 * fps + 0.1 / max(now - last_time, 0.001)
                last_time = now

                cv2.imshow(WINDOW, app.render(frame, tip, now, fps))

                if not app.handle_key(cv2.waitKey(1) & 0xFF):
                    break

                success, frame = cap.read()

            if not success:
                print("Camera frame unavailable!")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("FingerPaint closed.")


if __name__ == "__main__":
    main()