"""The GRU model, and the steps that prepare points for it."""
import numpy as np
import torch
from torch import nn

FRAMES = 32                    # every clip is stretched or squeezed to this many frames
ARMS = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists
FEATURES = len(ARMS) * 2 + 42 * 2 + 42 * 2 + 2 + 4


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


def to_features(pose, left, right):
    parts, seen = [pose.reshape(len(pose), -1)], []
    shapes, moves = [], []
    for hand in (left, right):
        parts.append(hand.reshape(len(hand), -1))
        from_wrist = hand - hand[:, :1]
        reach = np.linalg.norm(from_wrist[:, 9], axis=1)[:, None, None]
        shapes.append((from_wrist / np.maximum(reach, 1e-3)).reshape(len(hand), -1))
        # Movement between frames, made bigger so the model notices it
        moves.append(np.diff(hand[:, 0], axis=0, prepend=hand[:1, 0]) * 10)
        seen.append((~np.isnan(hand[:, 0, 0])).astype(np.float32)[:, None])
    return np.nan_to_num(np.concatenate(parts + shapes + moves + seen, axis=1)).astype(np.float32).clip(-10, 10)


class GestureGRU(nn.Module):
    def __init__(self, classes, hidden=64):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(FEATURES, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.3))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.end = nn.Sequential(nn.Dropout(0.4), nn.Linear(hidden * 2, classes))

    def forward(self, x):
        steps, _ = self.gru(self.start(x))
        return self.end(steps.mean(dim=1))
