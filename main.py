
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------
# 1. Load the hand tracking model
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
# 3. Open the webcam
# ---------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam!")
    landmarker.close()
    exit()


# ---------------------------------
# 4. Main camera loop
# ---------------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Could not read camera frame!")
        break

    # Mirror the webcam
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Create MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Timestamp in milliseconds
    timestamp_ms = int(time.perf_counter() * 1000)

    # Detect hand
    result = landmarker.detect_for_video(
        mp_image, timestamp_ms
    )

    # ---------------------------------
    # 5. Process detected hand
    # ---------------------------------

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            # Convert landmarks to pixel coordinates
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

            # Index fingertip = landmark 8
            x, y = points[8]

            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 0, 255),
                cv2.FILLED
            )

            cv2.putText(
                frame,
                "INDEX FINGER",
                (x + 15, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    # Show webcam
    cv2.imshow(
        "FingerPaint - Hand Tracking",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ---------------------------------
# 6. Clean up
# ---------------------------------

cap.release()
landmarker.close()
cv2.destroyAllWindows()
