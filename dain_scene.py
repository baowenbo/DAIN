"""Scene-cut helpers for video interpolation."""
from __future__ import absolute_import

import numpy as np


def mean_abs_diff(frame_a, frame_b):
    a = np.asarray(frame_a, dtype=np.float32)
    b = np.asarray(frame_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError("Scene comparison needs frames with the same shape, got {} and {}".format(a.shape, b.shape))
    return float(np.mean(np.abs(a - b)))


def is_scene_cut(frame_a, frame_b, threshold):
    if threshold is None or threshold <= 0:
        return False
    return mean_abs_diff(frame_a, frame_b) >= float(threshold)


def held_frame_for_offset(frame_a, frame_b, time_offset):
    """Hold the nearer source frame instead of interpolating across a cut."""
    if time_offset < 0.5:
        return frame_a
    return frame_b
