"""Unpack DAIN frame tensors from batch-first or legacy layouts."""


def unpack_frame_tensors(input, frame_count):
    if input.dim() != 5:
        raise ValueError(
            "DAIN expects a 5D tensor, got shape {}".format(tuple(input.size()))
        )

    # Batch-first layout used by DataParallel: (batch, frames, C, H, W)
    if input.size(1) == frame_count and input.size(2) in (1, 3):
        return [input[:, index].contiguous() for index in range(frame_count)]

    # Legacy layout used by older scripts: (frames, batch, C, H, W)
    if input.size(0) == frame_count:
        return [input[index].contiguous() for index in range(frame_count)]

    raise ValueError(
        "Expected {0} frames on dim 0 or dim 1, got shape {1}. "
        "Use (batch, frames, C, H, W) with nn.DataParallel, or the legacy "
        "(frames, batch, C, H, W) layout.".format(frame_count, tuple(input.size()))
    )
