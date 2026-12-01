
import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------
# 1. Load MediaPipe hand model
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

landmarker = vision.HandLandmarker.create_from_options(
    options
)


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
# 3. Create drawing canvas
# ---------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam!")
    landmarker.close()
    exit()

# Get webcam dimensions
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# White canvas
canvas = np.ones(
    (height, width, 3),
    dtype=np.uint8
) * 255

# Drawing settings
drawing_color = (255, 0, 0)  # Blue in BGR
brush_thickness = 8

previous_point = None


# ---------------------------------
# 4. Main loop
# ---------------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Could not read camera frame!")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # Convert frame to RGB
    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(time.perf_counter() * 1000)

    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    # ---------------------------------
    # 5. Detect finger gestures
    # ---------------------------------

    drawing = False
    selecting = False

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Draw hand skeleton on webcam
            for start, end in connections:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Index finger raised?
            index_up = (
                points[8][1] < points[6][1]
            )

            # Middle finger raised?
            middle_up = (
                points[12][1] < points[10][1]
            )

            # Index alone = drawing
            if index_up and not middle_up:
                drawing = True

            # Index + middle = selection mode
            elif index_up and middle_up:
                selecting = True

            # Fingertip coordinates
            x, y = points[8]

            # Show fingertip
            cv2.circle(
                frame,
                (x, y),
                10,
                (0, 0, 255),
                cv2.FILLED
            )

            # ---------------------------------
            # 6. Draw continuous lines
            # ---------------------------------

            if drawing:

                current_point = (x, y)

                if previous_point is not None:

                    cv2.line(
                        canvas,
                        previous_point,
                        current_point,
                        drawing_color,
                        brush_thickness,
                        cv2.LINE_AA
                    )

                previous_point = current_point

            else:
                previous_point = None

    else:
        previous_point = None

    # ---------------------------------
    # 7. Show gesture status
    # ---------------------------------

    if drawing:
        status = "DRAWING"
        status_color = (0, 255, 0)

    elif selecting:
        status = "SELECTION MODE"
        status_color = (0, 255, 255)

    else:
        status = "RAISE INDEX FINGER"
        status_color = (255, 255, 255)

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    # ---------------------------------
    # 8. Add canvas instructions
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

    # Combine webcam and canvas
    combined = np.hstack((frame, canvas))

    # Resize for laptop screen
    combined = cv2.resize(
        combined,
        (1000, 375)
    )

    cv2.imshow(
        "FingerPaint - Virtual Drawing",
        combined
    )

    # ---------------------------------
    # 9. Keyboard controls
    # ---------------------------------

    key = cv2.waitKey(1) & 0xFF

    # Q = quit
    if key == ord("q"):
        break

    # C = clear canvas
    if key == ord("c"):

        canvas[:] = 255
        previous_point = None

    # S = save drawing
    if key == ord("s"):

        cv2.imwrite(
            "my_drawing.png",
            canvas
        )

        print("Drawing saved as my_drawing.png")


# ---------------------------------
# 10. Clean up
# ---------------------------------

cap.release()
landmarker.close()
cv2.destroyAllWindows()
