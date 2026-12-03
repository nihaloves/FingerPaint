# FingerPaint

Draw in the air with your hand. FingerPaint uses your webcam, OpenCV and MediaPipe to track hand gestures and turn them into drawing actions.

## Features

- Freehand pen, line, rectangle and circle tools
- Palm eraser and brush eraser
- Move and resize your drawing with gestures
- Undo, redo and clear
- 7 colors and adjustable brush size
- Smoothed fingertip tracking
- Side-by-side or video overlay view
- Save drawings as PNG files

## Requirements

- Python 3
- A webcam
- `opencv-python`, `mediapipe`, `numpy`

## Setup

```bash
pip install opencv-python mediapipe numpy
python fingerpaint.py
```

On the first run, the app downloads the hand tracking model (`hand_landmarker.task`) into the same folder as the script. This needs an internet connection.

## Gestures

| Hand shape | Action |
|---|---|
| Index finger only, thumb tucked | Draw (Pen) or erase (Eraser) |
| All five fingers open | Erase with your palm |
| Thumb and index in an L, others folded | Spread to enlarge the drawing, pinch in to shrink it |
| Pinch (thumb touches index, other three up), Pen selected | Grab and move the drawing |
| Pinch, shape selected | Create a line, rectangle or circle |
| Index and middle fingers | Show the toolbar and select |
| Index, middle and ring (hold) | Undo |
| Index and pinky (hold) | Clear the canvas |
| Fist | Pause |

### Drawing a shape

1. Raise two fingers and hover over **LINE**, **RECT** or **CIRCLE**.
2. Pinch to set the start point (the center, for a circle).
3. Move your hand while pinching to size the shape.
4. Let go to place it.

## Keyboard controls

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Pen, line, rectangle, circle |
| `E` | Eraser |
| `[` `]` | Decrease or increase brush size |
| `Z` / `Y` | Undo / redo |
| `C` | Clear |
| `S` | Save |
| `M` | Switch between side-by-side and overlay view |
| `T` | Keep the toolbar visible |
| `H` | Show or hide help |
| `Q` or `Esc` | Quit |

You can also click toolbar buttons with the mouse while the toolbar is visible.

## Saved drawings

Drawings are saved with a timestamp in the `drawings/` folder next to the script.

## Tips

- Use good, even lighting and keep your whole hand in view.
- Keep your thumb tucked while drawing, or it may be read as the resize gesture.
- Make a fist after resizing so the size does not change as you move away.
- After a pinch, show another gesture (such as a fist) before using the palm eraser.

## Troubleshooting

| Problem | Try |
|---|---|
| "Could not open webcam!" | Close other apps using the camera and check camera permissions. To use another camera, change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`. |
| Model download fails | Download `hand_landmarker.task` from the `MODEL_URL` in the script and place it next to `fingerpaint.py`. |
| Pinch is hard to trigger or release | Adjust `PINCH_ON` and `PINCH_OFF` at the top of the script. |
| Lines are shaky or lag behind | In `SmoothFilter`, lower `min_cutoff` to reduce shake or raise `beta` to reduce lag. |

## Limitations

- Only one hand is tracked.
- Parts of a drawing moved or enlarged past the canvas edge are cut off. Use undo to restore them.
- Repeated resizing blurs lines.
- Undo keeps the last 30 steps.