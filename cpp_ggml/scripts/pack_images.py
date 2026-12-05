#!/usr/bin/env python3
# Modifications copyright 2026 The Robbyant Team Authors.
"""Pack an image folder into the float32 [F, 3, H, W] blob the ggml CLI consumes.

The pixels are produced by the Python engine's own loader
(`lingbot_map2.utils.load_fn.load_images`: RGB float32 cover-resize with cv2
INTER_AREA, centre crop, /255), so the C++ engine sees bit-identical inputs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lingbot_map2.utils import load_fn  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_folder")
    parser.add_argument("out_bin")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--frames", type=int, default=0, help="use only the first N frames (0 = all)")
    args = parser.parse_args()

    paths = load_fn.image_paths(args.image_folder, None)
    if args.frames > 0:
        paths = paths[: args.frames]
    images = load_fn.load_images(paths, args.width, args.height)[0]  # [F, 3, H, W]
    images.numpy().tofile(args.out_bin)
    print(f"wrote {args.out_bin}: {tuple(images.shape)} float32 from {len(paths)} image(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
