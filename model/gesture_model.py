"""The GRU model, and the steps that prepare points for it."""
import numpy as np
import torch
from torch import nn

FRAMES = 32                    # every clip is stretched or squeezed to this many frames
ARMS = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists
HAND_FEATURES = 20
FEATURES = HAND_FEATURES * 2


def even_frames(points, times):
    """Pick FRAMES evenly spaced moments, so laptop speed does not matter."""
    wanted = np.linspace(times[0], times[-1], FRAMES)
    nearest = np.abs(np.asarray(times)[None, :] - wanted[:, None]).argmin(axis=1)
    return points[nearest]


def mirror(pose, left, right):
    """Turn a left-handed clip into a right-handed one, and the other way round."""
    flip = np.array([-1, 1], np.float32)
    swapped = pose[:, [1, 0, 3, 2, 5, 4]]
    return swapped * flip, right * flip, left * flip


def prepare(pose, left, right, size):
    """Keep x and y, centred on the shoulders and scaled by shoulder width.

    This makes it matter less where you sit and how far away you are.
    """
    shape = np.array([size[0] / size[1], 1.0], np.float32)  # undo the wide picture
    pose, left, right = (a[..., :2] * shape for a in (pose[:, ARMS], left, right))
    shoulders = pose[:, :2]
    if np.isnan(shoulders).all():
        centre, width = shape / 2, 0.5
    else:
        centre = np.nanmean(shoulders, axis=(0, 1))
        width = max(float(np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1))), 0.05)
    return tuple(((a - centre) / width).astype(np.float32) for a in (pose, left, right))


def busy_hand_first(pose, left, right):
    """Mirror left-handed clips, so either hand can make a gesture."""
    if (~np.isnan(left[:, 0, 0])).sum() > (~np.isnan(right[:, 0, 0])).sum():
        return mirror(pose, left, right)
    return pose, left, right


def describe_hand(hand):
    """Say which fingers are out and how the hand moves, for every frame."""
    seen = ~np.isnan(hand[:, 0, 0])
    if not seen.any():
        return np.zeros((len(hand), HAND_FEATURES), np.float32)
    from_wrist = hand - hand[:, :1]
    palm = np.linalg.norm(from_wrist[:, 9], axis=1)[:, None, None]
    shape = from_wrist / np.maximum(palm, 1e-3)
    tips, knuckles = [4, 8, 12, 16, 20], [2, 5, 9, 13, 17]
    reach = np.linalg.norm(shape[:, tips], axis=2)
    length = np.linalg.norm(shape[:, tips] - shape[:, knuckles], axis=2)
    gaps = np.linalg.norm(shape[:, tips[:-1]] - shape[:, tips[1:]], axis=2)
    # Movement of the wrist and middle fingertip around their average place
    path = hand[:, [0, 12]].reshape(len(hand), -1)
    path = np.nan_to_num(path - np.nanmean(path, axis=0))
    travel = np.full((len(hand), 1), np.log1p(20 * path[:, 2:].std(axis=0).max()))
    parts = [reach, length, gaps, seen[:, None], path * 4, travel]
    return np.nan_to_num(np.concatenate(parts, axis=1)).astype(np.float32).clip(-10, 10)


def to_features(pose, left, right):
    """Numbers for the model.

    It does not get the hand's direction or its place near the body, because with
    two people it only memorised where each person held their hand. Real signs need
    both, so add them back once about 5 signers have been recorded.
    """
    _, left, right = busy_hand_first(pose, left, right)
    return np.concatenate([describe_hand(left), describe_hand(right)], axis=1)


class GestureGRU(nn.Module):
    def __init__(self, classes, hidden=64):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(FEATURES, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.3))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.end = nn.Sequential(nn.Dropout(0.4), nn.Linear(hidden * 2, classes))

    def forward(self, x):
        steps, _ = self.gru(self.start(x))
        return self.end(steps.mean(dim=1))
