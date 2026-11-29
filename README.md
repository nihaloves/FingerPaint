# FingerPaint 🎨

A virtual air-drawing application that lets you draw using your fingertip in front of your laptop webcam.

## Features

- Real-time hand tracking
- Index fingertip detection
- Virtual drawing canvas (in development)
- Gesture-based drawing controls (planned)
- Color selection and brush tools (planned)

## Technologies

- Python
- OpenCV
- MediaPipe Tasks
- NumPy

## Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd FingerPaint
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install opencv-python mediapipe numpy
```

### 4. Download the hand tracking model

Download the MediaPipe Hand Landmarker model:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Save it in the project folder as `hand_landmarker.task`.

### 5. Run the application

```bash
python main.py
```

Press `Q` to close the webcam window.

## Project status

Currently implemented: webcam hand tracking and index fingertip detection.

Next: virtual drawing canvas, gesture controls, color palette and eraser.
