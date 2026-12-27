"""Scene-cut helpers for video interpolation."""
from __future__ import absolute_import

import numpy as np


def _as_8bit_float(frame):
    """Scale integer frames onto the 8-bit range used by scene_threshold."""
    array = np.asarray(frame)
    values = array.astype(np.float32)
    if array.dtype == np.uint16:
        return values * (255.0 / 65535.0)
    if np.issubdtype(array.dtype, np.integer):
        return values
    peak = float(values.max()) if values.size else 0.0
    if peak > 255.0:
        return values * (255.0 / 65535.0)
    return values


def mean_abs_diff(frame_a, frame_b):
    a = _as_8bit_float(frame_a)
    b = _as_8bit_float(frame_b)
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
