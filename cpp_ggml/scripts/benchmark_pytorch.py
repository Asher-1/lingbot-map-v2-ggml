#!/usr/bin/env python3
"""Measure the Python engine (lingbot_map2 + PyTorch) with the ggml bench protocol.

The same contract as tools/lingbot-map2-bench.cpp: a warm-up stream, then one
measured stream over FRAMES frames with the Uniform320 keyframe policy. Frames
are preprocessed once with the official `cover_resize` path so neither engine's
number includes image I/O. Prints one `RESULT key=value` line.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lingbot_map2 import load_model  # noqa: E402
from lingbot_map2.utils.load_fn import image_paths, uniform_keyframe_ids  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_stream(model, images, persistent_ids, device):
    prefix = model.config.scale_frames
    stream_ms, prefix_total, prefix_batch = [], 0.0, 0.0
    with model.create_stream(output_device="cpu") as stream:
        for index, frame in enumerate(images[0]):
            sync(device)
            t0 = time.perf_counter()
            prediction = stream.online(frame, persistent=index in persistent_ids)
            sync(device)
            ms = (time.perf_counter() - t0) * 1000
            if prediction is None:
                continue
            if index < prefix:
                prefix_total += ms
                if len(prediction["poses_c2w"]) == prefix:
                    prefix_batch = ms
            else:
                stream_ms.append(ms)
    return prefix_total, prefix_batch, sorted(stream_ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("image_folder", type=Path)
    ap.add_argument("--config", type=Path, help="checkpoint JSON (default: next to the checkpoint)")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--keyframe-interval", type=int, default=0, help="0 = Uniform320 (ceil(N/320))")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compile", action="store_true", help="torch.compile the blocks (reduce-overhead)")
    args = ap.parse_args()

    paths = image_paths(str(args.image_folder), None)[: args.frames]
    if args.keyframe_interval <= 0:
        args.keyframe_interval = (len(paths) + 319) // 320
    persistent_ids = set(uniform_keyframe_ids(len(paths), prefix=8, interval=args.keyframe_interval))
    config = args.config or args.checkpoint.with_name("config.json")

    torch.backends.cuda.matmul.allow_tf32 = False  # the official benchmark setting
    t0 = time.perf_counter()
    model = load_model(str(args.checkpoint), config=str(config), device=args.device, compile=args.compile,
                       max_frames=None)
    load_s = time.perf_counter() - t0
    device = model.device
    sync(device)
    load_ms = load_s * 1000
    images = model.prepare(list(paths)).to(device)
    used_after_load = peak = total = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        used_after_load = peak = total - free

    def run():
        nonlocal peak
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            peak = max(peak, total - free)
        return run_stream(model, images, persistent_ids, device)

    run()  # warm-up
    prefix_ms, prefix_batch_ms, stream = run()
    torch_alloc_peak_mb = torch.cuda.max_memory_allocated(device) / 1048576 if device.type == "cuda" else 0.0
    median = stream[len(stream) // 2]
    print(
        f"RESULT engine=pytorch backend={device.type} weights=bf16-autocast kv=bf16 frames={len(paths)} "
        f"stream_frames={len(stream)} image={model.width}x{model.height} "
        f"model_mb={args.checkpoint.stat().st_size / 1048576:.1f} load_ms={load_ms:.1f} "
        f"prefix_ms={prefix_ms:.1f} prefix_batch_ms={prefix_batch_ms:.1f} "
        f"prefix_per_frame_ms={prefix_batch_ms / model.config.scale_frames:.3f} "
        f"stream_median_ms={median:.3f} stream_p90_ms={stream[len(stream) * 9 // 10]:.3f} "
        f"stream_max_ms={stream[-1]:.3f} stream_mean_ms={float(np.mean(stream)):.3f} stream_fps={1000 / median:.2f} "
        f"device_used_after_load_mb={used_after_load / 1048576:.0f} device_used_peak_mb={peak / 1048576:.0f} "
        f"device_total_mb={total / 1048576:.0f} torch_alloc_peak_mb={torch_alloc_peak_mb:.0f} "
        f"compile={int(args.compile)} torch={torch.__version__}"
    )


if __name__ == "__main__":
    main()
