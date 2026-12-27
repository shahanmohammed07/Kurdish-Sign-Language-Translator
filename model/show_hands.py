"""Show hand and body points live on the webcam. Press Q to stop.

Nothing is saved: each frame is shown once and then thrown away.
Run from the project folder:
    .\\.venv\\Scripts\\python model\\show_hands.py
"""
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL = Path(__file__).with_name("holistic_landmarker.task")
WINDOW = "Hand points - press Q to stop"

# Which of the 21 hand points are joined by a line
HAND_LINES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # first finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),                                 # palm
]
# Shoulders, elbows and wrists
ARM_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

# Colours are blue, green, red
LEFT, RIGHT, ARMS = (255, 160, 60), (80, 200, 80), (180, 180, 180)


def draw(frame, points, lines, colour):
    """Draw the points and the lines between them. Returns True if any were found."""
    if not points:
        return False
    height, width = frame.shape[:2]
    pixels = [(int(p.x * width), int(p.y * height)) for p in points]
    for a, b in lines:
        cv2.line(frame, pixels[a], pixels[b], colour, 2)
    for i in {i for line in lines for i in line}:
        cv2.circle(frame, pixels[i], 4, (255, 255, 255), -1)
    return True


def open_camera():
    if sys.platform == "win32":
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if camera.isOpened():
            return camera
    return cv2.VideoCapture(0)


def main():
    if not MODEL.exists():
        sys.exit(f"Model file not found. Put holistic_landmarker.task here: {MODEL.parent}")

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
    )
    camera = open_camera()
    if not camera.isOpened():
        sys.exit("Could not open the camera. Close Zoom, Teams or other camera apps and try again.")

    start, last_ms = time.monotonic(), -1
    try:
        with vision.HolisticLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("The camera stopped sending pictures.")
                    break

                # MediaPipe needs RGB pictures and a time that always goes up
                now_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, now_ms)
                speed = 1000 / max(1, now_ms - last_ms)
                last_ms = now_ms

                draw(frame, result.pose_landmarks, ARM_LINES, ARMS)
                left = draw(frame, result.left_hand_landmarks, HAND_LINES, LEFT)
                right = draw(frame, result.right_hand_landmarks, HAND_LINES, RIGHT)

                frame = cv2.flip(frame, 1)  # show it like a mirror
                text = f"Left: {'yes' if left else 'no'}   Right: {'yes' if right else 'no'}   {speed:.0f} fps"
                cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow(WINDOW, frame)

                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break  # the window was closed with the X
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
