"""Record practice gestures as hand and body points. No video is saved.

These are test gestures, not Kurdish signs. Do not use this for deaf signers:
Lawand's recorder, with encryption and consent, is for that.

Run from the project folder:
    .\\.venv\\Scripts\\python model\\record_gestures.py

Keys: SPACE = start or pause, U = undo the last clip, Q = stop.
You can stop at any time. Run it again with the same name to continue.
"""
import re
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from show_hands import ARM_LINES, ARMS, HAND_LINES, LEFT, MODEL, RIGHT, draw, open_camera

GESTURES = {
    "wave": "Wave hello",
    "thumbs_up": "Thumb stretched up, keep still",
    "fist": "Fist, thumb tucked in, keep still",
    "open_palm": "Show an open palm, keep still",
    "point": "Point to the side",
    "nothing": "Rest, scratch your head, move about",
}
# Shown one after the other, so the clips are not all the same
HINTS = ["right hand", "left hand", "sit closer", "sit further back", "turn a little left",
         "turn a little right", "hand higher", "hand lower", "slower", "faster"]
# "Slower" and "faster" made people move gestures that should stay still
STILL_HINTS = HINTS[:-2]
STILL = {"thumbs_up", "fist", "open_palm"}
CLIPS = 30       # clips for each gesture
READY = 1.5      # seconds to get ready
RECORD = 2.0     # seconds recorded
DATA = Path(__file__).resolve().parent.parent / "data" / "test_gestures"
WINDOW = "Record gestures"


def hint(name, done):
    if name == "nothing":
        return "anything except the 5 gestures"
    hints = STILL_HINTS if name in STILL else HINTS
    return hints[done % len(hints)]


def to_array(points, count):
    """Turn points into numbers. Missing points become NaN."""
    if not points:
        return np.full((count, 3), np.nan, np.float32)
    return np.array([(p.x, p.y, p.z) for p in points], np.float32)


def clips_in(folder):
    return sorted(folder.glob("*.npz"))


def save_clip(folder, frames, size):
    folder.mkdir(parents=True, exist_ok=True)
    old = clips_in(folder)
    number = int(old[-1].stem) + 1 if old else 1
    times, pose, left, right = zip(*frames)
    np.savez_compressed(
        folder / f"{number:03d}.npz",
        time=np.array(times, np.float32),
        pose=np.stack(pose), left=np.stack(left), right=np.stack(right),
        size=np.array(size),
    )


def hand_share(frames):
    """How much of the clip has at least one hand in it, from 0 to 1."""
    seen = [not (np.isnan(l).all() and np.isnan(r).all()) for _, _, l, r in frames]
    return sum(seen) / len(seen) if seen else 0


def write(frame, text, y, colour=(255, 255, 255), scale=0.8):
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2)


def main():
    if not MODEL.exists():
        sys.exit(f"Model file not found. Put holistic_landmarker.task here: {MODEL.parent}")
    person = re.sub(r"[^a-z0-9]+", "_", input("Who is recording? (for example shahy): ").strip().lower()).strip("_")
    if not person:
        sys.exit("Please type a name in English letters.")
    camera = open_camera()
    if not camera.isOpened():
        sys.exit("Could not open the camera. Close other camera apps and try again.")

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
    )
    names = list(GESTURES)
    state, since, frames, message, last_ms = "paused", 0.0, [], "", -1
    start = time.monotonic()
    try:
        with vision.HolisticLandmarker.create_from_options(options) as landmarker:
            while True:
                left_to_do = [n for n in names if len(clips_in(DATA / person / n)) < CLIPS]
                if not left_to_do:
                    print("All gestures are recorded. Well done!")
                    break
                name = left_to_do[0]
                folder = DATA / person / name

                ok, frame = camera.read()
                if not ok:
                    print("The camera stopped sending pictures.")
                    break
                now = time.monotonic() - start
                last_ms = max(last_ms + 1, int(now * 1000))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)

                if state == "ready" and now - since >= READY:
                    state, since, frames = "record", now, []
                if state == "record":
                    frames.append((now - since,
                                   to_array(result.pose_landmarks, 33),
                                   to_array(result.left_hand_landmarks, 21),
                                   to_array(result.right_hand_landmarks, 21)))
                    if now - since >= RECORD:
                        if name != "nothing" and hand_share(frames) < 0.5:
                            message = "Not saved: keep your hand in view"
                        else:
                            save_clip(folder, frames, (frame.shape[1], frame.shape[0]))
                            message = "Saved"
                        # Stop between gestures so there is time to read the next one
                        state = "paused" if len(clips_in(folder)) >= CLIPS else "ready"
                        since = now

                draw(frame, result.pose_landmarks, ARM_LINES, ARMS)
                draw(frame, result.left_hand_landmarks, HAND_LINES, LEFT)
                draw(frame, result.right_hand_landmarks, HAND_LINES, RIGHT)
                frame = cv2.flip(frame, 1)
                write(frame, f"{GESTURES[name]}  ({len(clips_in(folder))}/{CLIPS})", 34)
                status = {"paused": ("Press SPACE to start", (255, 255, 255)),
                          "ready": ("Get ready...", (0, 220, 255)),
                          "record": ("GO!", (80, 80, 255))}[state]
                write(frame, *[status[0], 74, status[1]], scale=1.0)
                if state != "paused":
                    write(frame, "This time: " + hint(name, len(clips_in(folder))), 108, (0, 220, 255), 0.8)
                write(frame, message, 140, scale=0.6)
                write(frame, "SPACE start/pause   U undo   Q stop", frame.shape[0] - 16, scale=0.6)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    state, since, frames = ("ready" if state == "paused" else "paused"), now, []
                if key in (ord("u"), ord("U")):
                    state, frames = "paused", []
                    # The last clip may belong to the gesture before this one
                    for n in reversed(names[:names.index(name) + 1]):
                        if clips_in(DATA / person / n):
                            clips_in(DATA / person / n)[-1].unlink()
                            message = f"Deleted the last clip of: {GESTURES[n]}"
                            break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    for n in names:
        print(f"{n:10} {len(clips_in(DATA / person / n))}/{CLIPS}")


if __name__ == "__main__":
    main()
