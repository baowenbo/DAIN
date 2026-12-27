"""Detect held animation frames and choose claymation interpolation neighbors."""
from __future__ import absolute_import

import numpy as np

from dain_scene import _as_8bit_float, is_scene_cut


def distorted_pixel_ratio(frame_a, frame_b, distortion_threshold):
    """Fraction of pixels whose largest channel difference exceeds the threshold."""
    a = _as_8bit_float(frame_a)
    b = _as_8bit_float(frame_b)
    if a.shape != b.shape:
        raise ValueError(
            "Double-frame comparison needs frames with the same shape, got {} and {}".format(
                a.shape, b.shape
            )
        )
    if a.ndim == 2:
        delta = np.abs(a - b)
    else:
        delta = np.max(np.abs(a - b), axis=-1)
    return float(np.mean(delta > float(distortion_threshold)))


def is_double_frame(frame_a, frame_b, distortion_threshold, distorted_pixel_ratio_limit):
    """Held drawings are usually near-duplicates with small brightness or color noise."""
    return distorted_pixel_ratio(frame_a, frame_b, distortion_threshold) < float(
        distorted_pixel_ratio_limit
    )


def contains_double_frames(frames, distortion_threshold, distorted_pixel_ratio_limit):
    for index in range(len(frames) - 1):
        if is_double_frame(
            frames[index],
            frames[index + 1],
            distortion_threshold,
            distorted_pixel_ratio_limit,
        ):
            return True
    return False


def neighbor_index(frames, current, target, start_frame, end_frame, scene_threshold):
    """Walk from current toward target, stopping at clip edges or a scene cut."""
    if target == current:
        return current
    step = 1 if target > current else -1
    index = current
    while index != target:
        nxt = index + step
        if nxt < start_frame or nxt > end_frame:
            return index
        if is_scene_cut(frames[index], frames[nxt], scene_threshold):
            return index
        index = nxt
    return index


def claymation_plan(
    frames,
    input_frame,
    start_frame,
    end_frame,
    scene_threshold,
    distortion_threshold,
    distorted_pixel_ratio_limit,
):
    """Return source and midpoint frame indices for one 2x claymation step.

    frames is a dict of loaded RGB frames keyed by 1-based frame number.
    The plan never looks across a detected scene cut. Edge frames fall back
    to ordinary adjacent interpolation.
    """
    if input_frame - 2 < start_frame or input_frame + 2 > end_frame:
        return {
            "mode": "normal",
            "source": input_frame,
            "mid_from": input_frame,
            "mid_to": input_frame + 1,
        }

    index_a = neighbor_index(
        frames, input_frame, input_frame - 2, start_frame, end_frame, scene_threshold
    )
    index_b = neighbor_index(
        frames, input_frame, input_frame - 1, start_frame, end_frame, scene_threshold
    )
    index_d = neighbor_index(
        frames, input_frame, input_frame + 1, start_frame, end_frame, scene_threshold
    )
    index_e = neighbor_index(
        frames, input_frame, input_frame + 2, start_frame, end_frame, scene_threshold
    )
    if index_b == input_frame or index_d == input_frame:
        return {
            "mode": "normal",
            "source": input_frame,
            "mid_from": input_frame,
            "mid_to": input_frame + 1,
        }
    image_a = frames[index_a]
    image_b = frames[index_b]
    image_c = frames[input_frame]
    image_d = frames[index_d]
    image_e = frames[index_e]

    if contains_double_frames(
        [image_b, image_c, image_d], distortion_threshold, distorted_pixel_ratio_limit
    ):
        source = ("mid", ("mid", index_a, input_frame), index_d)
    elif contains_double_frames(
        [image_d, image_e], distortion_threshold, distorted_pixel_ratio_limit
    ):
        source = (
            "mid",
            ("mid", index_b, input_frame),
            ("mid", input_frame, index_d),
        )
    else:
        source = input_frame

    if contains_double_frames(
        [image_c, image_d, image_e], distortion_threshold, distorted_pixel_ratio_limit
    ):
        midpoint = (
            "mid",
            ("mid", index_b, input_frame),
            ("mid", index_d, index_e),
        )
    else:
        midpoint = ("mid", input_frame, index_d)

    return {
        "mode": "claymation",
        "source": source,
        "midpoint": midpoint,
        "neighbors": (index_a, index_b, input_frame, index_d, index_e),
    }
