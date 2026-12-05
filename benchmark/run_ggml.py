# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Run one pure Online prediction per selected scene on the native GGML engine.

The paper pipeline (`prepare.py` -> `run.py` -> `evaluate.py`) stays as it is;
this runner replaces only the `run.py` inference stage with the C++ engine of
`cpp_ggml/`. It shares the prepared plan, the scene runner and the prediction
layout with the PyTorch method, so `evaluate.py --config <base yaml>` scores
GGML predictions unchanged.

    python run_ggml.py --config configs/kitti.yaml [--scene 00] [--dry-run]
    python run_ggml.py --plan <workspace>/kitti/plan/plan.json --gguf <model>.gguf --output <dir>

Engine settings come from `configs/methods/lingbot_map2_ggml.yaml` (`_gguf`,
`_backend`, `_build`, `_kv_dtype`, `_depth`) and can be overridden on the
command line. The GGUF must carry the protocol's input geometry (the engine
does not resize) and its temporal capacity must hold the plan's keyframes.
`--plot-trajectory` renders the paper-style Sim(3)-aligned trajectory plots of
`visualize.py` after inference, exactly like `run.py` does on its predictions.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmark"

import argparse
import json

from .benchmark.core.storage import source_identity
from .methods.lingbot_map2_ggml import load_model, run_scene
from .prepare import load_plan

METHOD_FIELDS = {"model", "_mode", "_gguf", "_backend", "_build", "_kv_dtype", "_depth"}


def method_settings(path):
    """Read configs/methods/lingbot_map2_ggml.yaml; paths resolve relative to the YAML."""
    import yaml

    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data) - METHOD_FIELDS or data.get("_mode", "online") != "online":
        raise ValueError(f"Method config must select online mode and only use {sorted(METHOD_FIELDS)}: {path}")
    if type(data.get("_depth", True)) is not bool:
        raise ValueError("_depth must be a YAML Boolean")
    resolve = lambda key: str((path.parent / Path(data[key]).expanduser()).resolve()) if data.get(key) else None  # noqa: E731
    return dict(
        gguf=resolve("_gguf"),
        backend=data.get("_backend", "CUDA0"),
        build=resolve("_build"),
        kv_dtype=data.get("_kv_dtype"),
        depth=data.get("_depth", True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", help="prepared plan.json of one dataset")
    source.add_argument("--config", help="base YAML under configs (plan and output come from its workspace)")
    parser.add_argument("--gguf", help="GGUF model (default: methods/lingbot_map2_ggml.yaml)")
    parser.add_argument("--output", help="prediction root (required with --plan)")
    parser.add_argument("--scene", action="append")
    parser.add_argument("--backend", help="ggml backend: CUDA0, Vulkan0 or CPU")
    parser.add_argument("--build", type=Path, help="directory holding lingbot-map2-cli")
    parser.add_argument("--kv-dtype", choices=["bf16", "f16", "f32"])
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--threads", type=int, help="CPU backend threads")
    parser.add_argument(
        "--plot-trajectory",
        action="store_true",
        help="render paper-style 2D trajectory plots for long-trajectory protocols after inference",
    )
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings without loading anything")
    args = parser.parse_args()

    settings = method_settings(Path(__file__).resolve().parent / "configs/methods/lingbot_map2_ggml.yaml")
    overrides = {"gguf": args.gguf, "backend": args.backend, "kv_dtype": args.kv_dtype, "depth": args.depth}
    settings.update({key: value for key, value in overrides.items() if value is not None})
    if args.build is not None:
        settings["build"] = str(args.build.resolve())
    if settings["gguf"] is None:
        parser.error("no GGUF: set _gguf in configs/methods/lingbot_map2_ggml.yaml or pass --gguf")

    if args.config:
        from .benchmark.core.config import prepared_plan, read_configs

        (config,) = read_configs(args.config)
        if not config["scenes"] or args.scene:
            config["scenes"] = args.scene or config["scenes"]
        if args.dry_run:
            print(json.dumps(dict(stage="run-ggml", protocol=config["protocol"], workspace=config["workspace"],
                                  scenes=config["scenes"], plot_trajectory=args.plot_trajectory, **settings), indent=2))
            return
        plan_path, plan = prepared_plan(config)
        output = Path(config["workspace"]) / "predictions"
    else:
        if args.output is None:
            parser.error("--plan needs --output")
        if args.dry_run:
            print(json.dumps(dict(stage="run-ggml", plan=args.plan, output=args.output,
                                  plot_trajectory=args.plot_trajectory, **settings), indent=2))
            return
        plan_path, plan, output = Path(args.plan), load_plan(args.plan), Path(args.output)
    if args.scene:
        if set(args.scene) - {r["name"] for r in plan["scenes"]}:
            parser.error("requested scene is absent from the plan")
    rows = [r for r in plan["scenes"] if not args.scene or r["name"] in args.scene]
    for row in rows:
        if (output / row["name"]).exists():
            raise FileExistsError("existing predictions are immutable; select unfinished scenes or a new output root")
    protocol = plan["protocol"]
    if protocol["kind"] == "dense" and not settings["depth"]:
        parser.error("dense reconstruction requires --depth")
    if args.plot_trajectory and protocol["kind"] != "trajectory":
        parser.error(
            "--plot-trajectory applies only to long-trajectory protocols "
            "(kitti_trajectory, vbr_trajectory, oxford_trajectory)"
        )
    print(f"GGML engine: {Path(settings['gguf']).name} on {settings['backend']}", flush=True)
    model = load_model(plan, settings["gguf"], backend=settings["backend"], build=settings["build"],
                       kv_dtype=settings["kv_dtype"], depth=settings["depth"], threads=args.threads)
    code_id = source_identity()
    try:
        for row in rows:
            run_scene(model, row, protocol, output / row["name"], plan["plan_id"], code_id)
            print(f"Completed {row['name']}", flush=True)
    finally:
        model.close()
    if args.plot_trajectory:
        from .benchmark.evaluation.visualize import visualize_run

        vis_dir = output.parent / "trajectories"
        summary = visualize_run(plan_path, output, vis_dir, scenes=args.scene)
        print(
            f"Saved trajectory plots ({summary['plotted_scenes']} scenes) to {vis_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
