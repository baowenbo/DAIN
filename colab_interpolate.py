import math
import time
import os
from torch.autograd import Variable
import torch
import numpy as np
import numpy
import networks
from my_args import args
from dain_io import imread, imsave
from dain_scene import is_scene_cut, mean_abs_diff
from dain_claymation import claymation_plan
from AverageMeter import  *
import shutil
import datetime
torch.backends.cudnn.benchmark = args.use_cudnn and args.cudnn_benchmark

if args.tile_size < 0:
    raise ValueError("tile_size must be 0 (whole frame) or a positive number of pixels")

timestep = args.time_step
if not 0 < timestep < 1:
    raise ValueError(
        "time_step must be in (0, 1) for interpolation, got {}. "
        "Use 0.5 for 2x, 0.25 for 4x, and so on.".format(timestep)
    )

mixer = args.mixer
if mixer not in ("normal", "claymation"):
    raise ValueError('mixer must be "normal" or "claymation", got {}'.format(mixer))
if mixer == "claymation":
    # Accept fractional NTSC rates aimed at integer 2x output (e.g. 29.97 → 60).
    if not math.isclose(timestep, 0.5, rel_tol=0, abs_tol=0.001):
        raise ValueError(
            "claymation mixer needs a 2x frame-rate increase, got time_step {}".format(timestep)
        )
    timestep = 0.5

time_offsets = [kk * timestep for kk in range(1, int(1.0 / timestep))]
if not time_offsets:
    raise ValueError(
        "time_step {} generates 0 intermediate frames. "
        "Use 0.5 or a smaller value so at least one frame is interpolated.".format(timestep)
    )

model = networks.__dict__[args.netName](
                                    channel = args.channels,
                                    filter_size = args.filter_size,
                                    timestep = timestep,
                                    training = False)

if args.use_cuda:
    model = model.cuda()

model_path = './model_weights/best.pth'
if not os.path.exists(model_path):
    print("*****************************************************************")
    print("**** We couldn't load any trained weights ***********************")
    print("*****************************************************************")
    exit(1)
if os.path.getsize(model_path) < 90 * 1024 * 1024:
    raise RuntimeError(
        "Pretrained weights at {} look incomplete. Re-run: bash download_pretrained.sh".format(model_path)
    )

map_location = None if args.use_cuda and torch.cuda.is_available() else 'cpu'
pretrained_dict = torch.load(model_path, map_location=map_location)

model_dict = model.state_dict()
# 1. filter out unnecessary keys
pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
# 2. overwrite entries in the existing state dict
model_dict.update(pretrained_dict)
# 3. load the new state dict
model.load_state_dict(model_dict)
# 4. release the pretrained dict for saving memory
pretrained_dict = []

model = model.eval() # deploy mode

frames_dir = args.frame_input_dir
output_dir = args.frame_output_dir
os.makedirs(output_dir, exist_ok=True)

input_frame = args.start_frame - 1
loop_timer = AverageMeter()

final_frame = args.end_frame

torch.set_grad_enabled(False)


def frame_path(frame_number):
    return os.path.join(frames_dir, "{:0>5d}.png".format(frame_number))


def output_path(frame_number, subframe):
    return os.path.join(output_dir, "{:0>5d}{:0>3d}.png".format(frame_number, subframe))


def load_frame(frame_number):
    path = frame_path(frame_number)
    if not os.path.exists(path):
        raise FileNotFoundError("Missing input frame: {}".format(path))
    return imread(path)


def interpolate_tile(frame_1, frame_2):
    X0 = torch.from_numpy(np.transpose(frame_1, (2,0,1)).astype("float32") / 255.0).type(args.dtype)
    X1 = torch.from_numpy(np.transpose(frame_2, (2,0,1)).astype("float32") / 255.0).type(args.dtype)

    assert (X0.size(1) == X1.size(1))
    assert (X0.size(2) == X1.size(2))

    intWidth = X0.size(2)
    intHeight = X0.size(1)
    channels = X0.size(0)
    if not channels == 3:
        raise ValueError("expected 3 color channels but found {}".format(channels))

    if intWidth != ((intWidth >> 7) << 7):
        intWidth_pad = (((intWidth >> 7) + 1) << 7)  # more than necessary
        intPaddingLeft = int((intWidth_pad - intWidth) / 2)
        intPaddingRight = intWidth_pad - intWidth - intPaddingLeft
    else:
        intPaddingLeft = 32
        intPaddingRight= 32

    if intHeight != ((intHeight >> 7) << 7):
        intHeight_pad = (((intHeight >> 7) + 1) << 7)  # more than necessary
        intPaddingTop = int((intHeight_pad - intHeight) / 2)
        intPaddingBottom = intHeight_pad - intHeight - intPaddingTop
    else:
        intPaddingTop = 32
        intPaddingBottom = 32

    pader = torch.nn.ReplicationPad2d([intPaddingLeft, intPaddingRight, intPaddingTop, intPaddingBottom])

    X0 = Variable(torch.unsqueeze(X0,0))
    X1 = Variable(torch.unsqueeze(X1,0))
    X0 = pader(X0)
    X1 = pader(X1)

    if args.use_cuda:
        X0 = X0.cuda()
        X1 = X1.cuda()

    y_s, offset, filter = model(torch.stack((X0, X1),dim = 1))
    y_ = y_s[args.save_which]

    if args.use_cuda:
        if not isinstance(y_, list):
            y_ = y_.data.cpu().numpy()
        else:
            y_ = [item.data.cpu().numpy() for item in y_]
    else:
        if not isinstance(y_, list):
            y_ = y_.data.numpy()
        else:
            y_ = [item.data.numpy() for item in y_]

    outputs = []
    for item in y_:
        cropped = np.transpose(
            255.0 * item.clip(0, 1.0)[0, :, intPaddingTop:intPaddingTop + intHeight, intPaddingLeft:intPaddingLeft + intWidth],
            (1, 2, 0),
        )
        outputs.append(np.round(cropped).astype(numpy.uint8))
    return outputs


def interpolate_pair(frame_1, frame_2):
    if frame_1.shape != frame_2.shape:
        raise ValueError("input frame sizes differ: {} and {}".format(frame_1.shape, frame_2.shape))
    height, width = frame_1.shape[:2]
    tile_size = args.tile_size
    if not tile_size or max(height, width) <= tile_size:
        return interpolate_tile(frame_1, frame_2)

    # Give the model neighboring pixels for motion estimation, then discard
    # the tile border so replicated padding stays outside the assembled cores.
    margin = 64
    outputs = [np.empty_like(frame_1, dtype=np.uint8) for _ in time_offsets]
    for top in range(0, height, tile_size):
        bottom = min(top + tile_size, height)
        padded_top = max(0, top - margin)
        padded_bottom = min(height, bottom + margin)
        for left in range(0, width, tile_size):
            right = min(left + tile_size, width)
            padded_left = max(0, left - margin)
            padded_right = min(width, right + margin)
            region = np.s_[padded_top:padded_bottom, padded_left:padded_right]
            tile_outputs = interpolate_tile(frame_1[region], frame_2[region])
            core = np.s_[top-padded_top:bottom-padded_top, left-padded_left:right-padded_left]
            for output, tile in zip(outputs, tile_outputs):
                output[top:bottom, left:right] = tile[core]
    return outputs


def midframe(frame_1, frame_2):
    outputs = interpolate_pair(frame_1, frame_2)
    if len(outputs) != 1:
        raise RuntimeError("claymation mixer expected one intermediate frame, got {}".format(len(outputs)))
    return outputs[0]


def resolve_claymation_frame(spec, frames, cache):
    if isinstance(spec, int):
        return frames[spec]
    kind, left, right = spec
    if kind != "mid":
        raise ValueError("unknown claymation frame spec: {}".format(spec))
    key = (resolve_key(left), resolve_key(right))
    if key not in cache:
        cache[key] = midframe(
            resolve_claymation_frame(left, frames, cache),
            resolve_claymation_frame(right, frames, cache),
        )
    return cache[key]


def resolve_key(spec):
    if isinstance(spec, int):
        return spec
    return (spec[0], resolve_key(spec[1]), resolve_key(spec[2]))


def write_held_pair(frame_number, filename_frame_1, filename_frame_2):
    interpolated_frame_number = 0
    shutil.copy(filename_frame_1, output_path(frame_number, interpolated_frame_number))
    for time_offset in time_offsets:
        interpolated_frame_number += 1
        held_path = filename_frame_1 if time_offset < 0.5 else filename_frame_2
        shutil.copy(held_path, output_path(frame_number, interpolated_frame_number))


def report_progress(frame_number, start_time):
    loop_timer.update(time.time() - start_time)
    frames_left = final_frame - frame_number
    estimated_time_left = datetime.timedelta(seconds=frames_left * loop_timer.avg)
    print(f"****** Processed frame {frame_number} | Time per frame (avg): {loop_timer.avg:2.2f}s | Time left: {estimated_time_left} ******************" )


# we want to have input_frame between (start_frame-1) and (end_frame-2)
# this is because at each step we read (frame) and (frame+1)
# so the last iteration will actuall be (end_frame-1) and (end_frame)
while input_frame < final_frame - 1:
    input_frame += 1

    start_time = time.time()

    filename_frame_1 = frame_path(input_frame)
    filename_frame_2 = frame_path(input_frame + 1)

    if not os.path.exists(filename_frame_1) or not os.path.exists(filename_frame_2):
        raise FileNotFoundError(
            "Missing input frames: {} or {}".format(filename_frame_1, filename_frame_2)
        )

    frame_1 = imread(filename_frame_1)
    frame_2 = imread(filename_frame_2)
    loop_pair = args.seamless and input_frame + 1 == final_frame
    if (not loop_pair) and is_scene_cut(frame_1, frame_2, args.scene_threshold):
        print("Scene cut between frames {} and {} (mean abs diff {:.2f}); holding source frames.".format(
            input_frame, input_frame + 1, mean_abs_diff(frame_1, frame_2)
        ))
        write_held_pair(input_frame, filename_frame_1, filename_frame_2)
        report_progress(input_frame, start_time)
        continue

    channels = frame_1.shape[-1] if frame_1.ndim == 3 else 1
    if channels != 3:
        print(f"Skipping {filename_frame_1}-{filename_frame_2} -- expected 3 color channels but found {channels}.")
        continue

    if mixer == "claymation" and not loop_pair:
        window = {}
        for frame_number in range(max(args.start_frame, input_frame - 2), min(final_frame, input_frame + 2) + 1):
            window[frame_number] = load_frame(frame_number)
        plan = claymation_plan(
            window,
            input_frame,
            args.start_frame,
            final_frame,
            args.scene_threshold,
            args.doubleframe_distortion_threshold,
            args.doubleframe_distorted_pixel_ratio,
        )
        if plan["mode"] == "claymation":
            cache = {}
            source = resolve_claymation_frame(plan["source"], window, cache)
            midpoint = resolve_claymation_frame(plan["midpoint"], window, cache)
            imsave(output_path(input_frame, 0), source)
            imsave(output_path(input_frame, 1), midpoint)
            report_progress(input_frame, start_time)
            continue

    try:
        interpolated = interpolate_pair(frame_1, frame_2)
    except ValueError as exc:
        print(f"Skipping {filename_frame_1}-{filename_frame_2} -- {exc}.")
        continue

    shutil.copy(filename_frame_1, output_path(input_frame, 0))
    for offset, item in enumerate(interpolated, start=1):
        imsave(output_path(input_frame, offset), item)

    report_progress(input_frame, start_time)

# Copying last frame
last_frame_filename = os.path.join(frames_dir, str(str(final_frame).zfill(5))+'.png')
shutil.copy(last_frame_filename, os.path.join(output_dir, f"{final_frame:0>5d}{0:0>3d}.png"))

print("Finished processing images.")
