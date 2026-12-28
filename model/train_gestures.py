"""Train the GRU on the practice gestures and test it on a person it has not seen.

Run from the project folder:
    .\\.venv\\Scripts\\python model\\train_gestures.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gesture_model import GestureGRU, even_frames, mirror, prepare, to_features

DATA = Path(__file__).resolve().parent.parent / "data" / "test_gestures"
SAVE = Path(__file__).with_name("gestures.pt")
GESTURES = ["wave", "thumbs_up", "fist", "open_palm", "point", "nothing"]
ROUNDS = 60
rng = np.random.default_rng(0)


def load():
    clips = []
    for file in sorted(DATA.glob("*/*/*.npz")):
        # lawoooos and lawoooos_2 are the same person, so they stay together in the test
        person, gesture = re.sub(r"_\d+$", "", file.parts[-3]), file.parts[-2]
        if gesture not in GESTURES:
            continue
        with np.load(file) as f:
            points = prepare(f["pose"], f["left"], f["right"], f["size"])
            points = tuple(even_frames(p, f["time"]) for p in points)
        clips.append((person, GESTURES.index(gesture), points))
    return clips


def vary(points):
    """Make a slightly different copy, so the model does not learn one exact position."""
    if rng.random() < 0.5:
        points = mirror(*points)
    angle, scale = rng.normal(0, 0.12), rng.normal(1, 0.1)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32) * scale
    move = rng.normal(0, 0.12, 2).astype(np.float32)
    pick = np.clip(np.round(np.linspace(0, 31, 32) * rng.uniform(0.85, 1.15) + rng.uniform(-3, 3)), 0, 31).astype(int)
    return tuple(((p @ turn.T + move + rng.normal(0, 0.008, p.shape))[pick]).astype(np.float32) for p in points)


def batch_of(clips, varied):
    x = np.stack([to_features(*(vary(p) if varied else p)) for _, _, p in clips])
    return torch.from_numpy(x), torch.tensor([label for _, label, _ in clips])


def train(clips):
    torch.manual_seed(0)
    model = GestureGRU(len(GESTURES))
    best = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    slow = torch.optim.lr_scheduler.CosineAnnealingLR(best, ROUNDS)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.05)
    for _ in range(ROUNDS):
        model.train()
        order = rng.permutation(len(clips))
        for part in np.array_split(order, max(1, len(order) // 32)):
            x, y = batch_of([clips[i] for i in part], varied=True)
            loss = loss_of(model(x), y)
            best.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            best.step()
        slow.step()
    return model.eval()


def test(model, clips, title):
    x, y = batch_of(clips, varied=False)
    with torch.no_grad():
        guess = model(x).argmax(dim=1)
    print(f"\n{title}: {100 * (guess == y).float().mean():.0f}% correct ({int((guess == y).sum())} of {len(y)})")
    for i, name in enumerate(GESTURES):
        mine = guess[y == i]
        if not len(mine):
            continue
        wrong = torch.bincount(mine[mine != i], minlength=len(GESTURES))
        note = f"   mostly confused with {GESTURES[int(wrong.argmax())]}" if wrong.sum() else ""
        print(f"  {name:10} {int((mine == i).sum()):3} of {len(mine)}{note}")


def main():
    clips = load()
    people = sorted({c[0] for c in clips})
    if not clips:
        sys.exit("No clips found. Record some with record_gestures.py first.")
    print("Clips:", ", ".join(f"{p} {sum(c[0] == p for c in clips)}" for p in people))
    missing = [g for i, g in enumerate(GESTURES) if not any(c[1] == i for c in clips)]
    if missing:
        sys.exit("No clips yet for: " + ", ".join(missing))

    if len(people) > 1:
        for person in people:
            print(f"\nTraining without {person}...", flush=True)
            model = train([c for c in clips if c[0] != person])
            test(model, [c for c in clips if c[0] == person], f"Tested on {person}, who it had never seen")
    else:
        print("\nOnly one person so far, so this is an EASY test. The real test needs a second person.", flush=True)
        order = rng.permutation(len(clips))
        cut = max(1, len(clips) // 5)
        model = train([clips[i] for i in order[cut:]])
        test(model, [clips[i] for i in order[:cut]], f"Tested on clips of {people[0]} that it had not seen")

    print("\nTraining the final model on everyone...", flush=True)
    model = train(clips)
    torch.save({"weights": model.state_dict(), "gestures": GESTURES, "people": people}, SAVE)
    print(f"Saved: {SAVE.name}")


if __name__ == "__main__":
    main()
