"""Recognise the practice gestures live on the webcam. Press Q to stop.

Nothing is saved. These are test gestures, not Kurdish signs.
Run from the project folder:
    .\\.venv\\Scripts\\python model\\live_gestures.py
"""
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from gesture_model import GestureGRU, even_frames, prepare, to_features
from record_gestures import to_array, write
from show_hands import ARM_LINES, ARMS, HAND_LINES, LEFT, MODEL, RIGHT, draw, open_camera

TRAINED = Path(__file__).with_name("gestures.pt")
WINDOW = "Live gestures - press Q to stop"
SECONDS = 2.0    # the model looks at the last 2 seconds, like the recorded clips
SURE = 0.75      # below this it says "Not sure"
WORDS = {"wave": "Hello (wave)", "thumbs_up": "Thumbs up", "fist": "Fist",
         "open_palm": "Open palm", "point": "Pointing", "nothing": "Resting"}


def load_model():
    if not TRAINED.exists():
        sys.exit("No trained model yet. Run train_gestures.py first.")
    saved = torch.load(TRAINED, weights_only=True)
    model = GestureGRU(len(saved["gestures"]))
    try:
        model.load_state_dict(saved["weights"])
    except RuntimeError:
        sys.exit("The trained model is from an older version. Run train_gestures.py again.")
    return model.eval(), saved["gestures"]


def guess(model, recent, size):
    """Return how likely each gesture is, from 0 to 1."""
    times, pose, left, right = zip(*recent)
    points = prepare(np.stack(pose), np.stack(left), np.stack(right), size)
    x = to_features(*(even_frames(p, np.array(times)) for p in points))
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(x)[None]), dim=1)[0].numpy()


def main():
    if not MODEL.exists():
        sys.exit(f"Model file not found. Put holistic_landmarker.task here: {MODEL.parent}")
    model, gestures = load_model()
    camera = open_camera()
    if not camera.isOpened():
        sys.exit("Could not open the camera. Close other camera apps and try again.")
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
    )
    recent, scores = deque(), deque(maxlen=5)
    start, last_ms = time.monotonic(), -1
    try:
        with vision.HolisticLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("The camera stopped sending pictures.")
                    break
                now = time.monotonic() - start
                last_ms = max(last_ms + 1, int(now * 1000))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
                recent.append((now, to_array(result.pose_landmarks, 33),
                               to_array(result.left_hand_landmarks, 21),
                               to_array(result.right_hand_landmarks, 21)))
                while now - recent[0][0] > SECONDS:
                    recent.popleft()

                text, colour = "", (255, 255, 255)
                hands = [not (np.isnan(l).all() and np.isnan(r).all()) for _, _, l, r in recent]
                if now - recent[0][0] < SECONDS * 0.75:
                    text = "Starting..."
                elif np.mean(hands) < 0.5:
                    scores.clear()
                    text = "Show me a gesture"
                else:
                    scores.append(guess(model, recent, (frame.shape[1], frame.shape[0])))
                    average = np.mean(scores, axis=0)
                    best = int(average.argmax())
                    if average[best] < SURE:
                        text, colour = f"Not sure ({gestures[best]} {average[best]:.0%})", (0, 220, 255)
                    elif gestures[best] == "nothing":
                        text = WORDS["nothing"]
                    else:
                        text, colour = f"{WORDS[gestures[best]]}  {average[best]:.0%}", (80, 220, 80)

                draw(frame, result.pose_landmarks, ARM_LINES, ARMS)
                draw(frame, result.left_hand_landmarks, HAND_LINES, LEFT)
                draw(frame, result.right_hand_landmarks, HAND_LINES, RIGHT)
                frame = cv2.flip(frame, 1)
                write(frame, text, 50, colour, 1.2)
                write(frame, "Test gestures, not Kurdish signs", frame.shape[0] - 16, scale=0.6)
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
