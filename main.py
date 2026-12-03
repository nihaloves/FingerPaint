
import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------
# 1. Initialize MediaPipe
# ---------------------------------

model_path = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

landmarker = vision.HandLandmarker.create_from_options(options)


# ---------------------------------
# 2. Hand connections
# ---------------------------------

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ---------------------------------
# 3. Color palette
# ---------------------------------

colors = {
    "RED": (0, 0, 255),
    "BLUE": (255, 0, 0),
    "GREEN": (0, 255, 0),
    "YELLOW": (0, 255, 255),
    "PURPLE": (255, 0, 255),
    "BLACK": (0, 0, 0)
}

selected_color = "BLUE"

brush_thickness = 8

palette_boxes = []


# ---------------------------------
# 4. Open webcam and canvas
# ---------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam!")
    landmarker.close()
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

canvas = np.ones(
    (height, width, 3),
    dtype=np.uint8
) * 255

previous_point = None


# ---------------------------------
# 5. Create color palette
# ---------------------------------

box_width = 65
box_height = 55
gap = 12

total_width = len(colors) * box_width + (len(colors) - 1) * gap

start_x = (width - total_width) // 2

for i, (name, color) in enumerate(colors.items()):

    x1 = start_x + i * (box_width + gap)
    y1 = 15

    x2 = x1 + box_width
    y2 = y1 + box_height

    palette_boxes.append(
        (name, color, x1, y1, x2, y2)
    )


# ---------------------------------
# 6. Main application loop
# ---------------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Camera frame unavailable!")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(time.perf_counter() * 1000)

    result = landmarker.detect_for_video(
        mp_image, timestamp_ms
    )

    drawing = False
    selecting = False

    # ---------------------------------
    # 7. Draw color palette on webcam
    # ---------------------------------

    for name, color, x1, y1, x2, y2 in palette_boxes:

        # Highlight selected color
        border_color = (
            (255, 255, 255)
            if name == selected_color
            else (150, 150, 150)
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            cv2.FILLED
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            border_color,
            4 if name == selected_color else 1
        )

    # ---------------------------------
    # 8. Hand tracking and gestures
    # ---------------------------------

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Draw hand skeleton
            for start, end in connections:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Detect raised fingers
            index_up = points[8][1] < points[6][1]
            middle_up = points[12][1] < points[10][1]

            # Index + middle = selection
            if index_up and middle_up:

                selecting = True

                x, y = points[8]

                # Check whether fingertip touches a color
                for name, color, x1, y1, x2, y2 in palette_boxes:

                    if x1 <= x <= x2 and y1 <= y <= y2:

                        selected_color = name

                        cv2.putText(
                            frame,
                            "COLOR SELECTED: " + name,
                            (20, height - 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )

                        break

            # Index alone = drawing
            elif index_up and not middle_up:

                drawing = True

                x, y = points[8]

                current_point = (x, y)

                if previous_point is not None:

                    cv2.line(
                        canvas,
                        previous_point,
                        current_point,
                        colors[selected_color],
                        brush_thickness,
                        cv2.LINE_AA
                    )

                previous_point = current_point

            else:

                previous_point = None

            # Show fingertip
            x, y = points[8]

            cv2.circle(
                frame,
                (x, y),
                10,
                (0, 0, 255),
                cv2.FILLED
            )

    else:

        previous_point = None

    # ---------------------------------
    # 9. Display status
    # ---------------------------------

    if drawing:
        status = "DRAWING - " + selected_color

    elif selecting:
        status = "SELECT A COLOR"

    else:
        status = "RAISE INDEX FINGER TO DRAW"

    cv2.putText(
        frame,
        status,
        (20, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # ---------------------------------
    # 10. Canvas title
    # ---------------------------------

    cv2.putText(
        canvas,
        "FINGERPAINT CANVAS",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    # Combine webcam and drawing canvas
    combined = np.hstack((frame, canvas))

    combined = cv2.resize(
        combined,
        (1000, 375)
    )

    cv2.imshow(
        "FingerPaint - Color Selection",
        combined
    )

    # ---------------------------------
    # 11. Keyboard controls
    # ---------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("c"):

        canvas[:] = 255
        previous_point = None

    if key == ord("s"):

        cv2.imwrite("my_drawing.png", canvas)
        print("Drawing saved!")


# ---------------------------------
# 12. Cleanup
# ---------------------------------

cap.release()
landmarker.close()
cv2.destroyAllWindows()
