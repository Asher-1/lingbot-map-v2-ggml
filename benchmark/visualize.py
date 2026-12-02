# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Render paper-style 2D trajectory plots for long-trajectory benchmark predictions."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmark"

import argparse
import json

from .benchmark.evaluation.visualize import visualize_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", help="frozen plan.json from prepare.py")
    parser.add_argument("--predictions", help="predictions root from run.py")
    parser.add_argument("--output", help="output directory for trajectory figures")
    parser.add_argument("--config", help="base YAML under benchmark/configs")
    parser.add_argument("--scene", action="append", help="optional scene subset")
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("png", "pdf", "svg"),
        default="png",
        help="output figure format (default: png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="raster DPI for PNG output (default: 300)",
    )
    parser.add_argument(
        "--overview",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also render a multi-panel dataset overview grid when >1 scene is plotted",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print resolved settings without reading predictions",
    )
    args = parser.parse_args()
    if args.config:
        if (
            args.plan is not None
            or args.predictions is not None
            or args.output is not None
        ):
            parser.error("do not mix --config with low-level path flags")
        from .benchmark.core.config import configured_stage

        try:
            configured_stage(
                args.config,
                "visualize",
                scenes=args.scene,
                dry_run=args.dry_run,
                fmt=args.fmt,
                dpi=args.dpi,
                overview=args.overview,
            )
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            AssertionError,
            ModuleNotFoundError,
        ) as error:
            parser.exit(2, f"{error}\n")
        return

    if args.dry_run:
        parser.error("--dry-run requires --config")
    if not all([args.plan, args.predictions, args.output]):
        parser.error("provide --config, or --plan --predictions --output")
    try:
        summary = visualize_run(
            args.plan,
            args.predictions,
            args.output,
            scenes=args.scene,
            fmt=args.fmt,
            dpi=args.dpi,
            overview=args.overview,
        )
    except (OSError, ValueError, KeyError, RuntimeError, ModuleNotFoundError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
