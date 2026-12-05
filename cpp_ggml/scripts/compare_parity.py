#!/usr/bin/env python3
# Modifications copyright 2026 The Robbyant Team Authors.
"""Compare the ggml engine with the Python engine on the same image sequence.

The Python reference is `demo.run_online_inference` (BF16 backbone, FlashInfer
FA2 paged attention online). The ggml engine shares the weights and the graph
but not the kernels (its SDPA / FA2 are ggml's flash-attention), so the
contract is statistical: the ggml deviation must sit inside the noise band of
the Python engine itself.

The Python kernels are deterministic, so running the reference twice yields
exactly zero self-noise. `--self-noise` instead re-runs the reference under a
benign numerics perturbation (full-precision BF16 GEMM accumulation instead of
cuBLAS' reduced-precision one), which measures how sensitive the predictions are
to kernel numerics alone: the streaming depth of this model sits around 1e-2
relative under that switch, so a fixed 1e-2 floor is below the model's own noise.
Without `--self-noise` the fixed budget is used.

Both engines consume the same float32 [F, 3, H, W] blob (`pack_images.py`), so
the comparison starts after preprocessing.

    python cpp_ggml/scripts/compare_parity.py IMAGE_FOLDER --gguf MODEL.gguf \
        --cli cpp_ggml/build-cuda/lingbot-map2-cli --frames 16 --self-noise

The reference weights are the local release by default; `--hub` runs the
Python reference on the published Hub Safetensors (the GGUF side converts them
when the default one is missing), the same sources `demo.py` / `infer.py` use.
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LBF3 = 0x4C424633
HEADER = 4  # magic, frame index, height, width


def python_reference(args, paths, keyframes):
    import torch

    from demo import run_online_inference
    from lingbot_map2 import load_model
    from lingbot_map2.utils.checkpoint import checkpoint_paths

    checkpoint, config = checkpoint_paths(args.checkpoint, str(Path(args.checkpoint).with_name("config.json")))
    model = load_model(
        checkpoint,
        config=config,
        device=args.device,
        width=args.width,
        height=args.height,
        compile=args.compile,
        depth=True,
    )
    if args.compile:
        model.warmup(paths[: min(model.config.scale_frames + 2, model.config.max_frames)])
    with torch.inference_mode():
        pred = run_online_inference(model, paths, keyframes)
    # The engine emits depth channel-last ([N, H, W, 1]); confidence is [N, H, W].
    def plain(v):
        v = np.asarray(v, dtype=np.float32)
        return v.squeeze(-1) if v.ndim == 4 and v.shape[-1] == 1 else v

    out = {k: (intrinsics_vector(v) if k == "intrinsics" else plain(v)) for k, v in pred.items() if k != "images"}
    del model
    torch.cuda.empty_cache()
    return out


def perturbed_reference(args, paths, keyframes):
    """Reference under full-precision BF16 GEMM accumulation (see module docstring)."""
    import torch

    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        return python_reference(args, paths, keyframes)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag


def pack_images(paths, width, height, out_bin):
    from lingbot_map2.utils import load_fn

    images = load_fn.load_images(paths, width, height)[0]
    images.numpy().tofile(out_bin)
    return images.shape[0]


def cpp_reference(args, n_frames, out_dir):
    stream_dir = out_dir / "stream"
    stream_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.cli), str(args.gguf), str(out_dir / "images.bin"), args.backend,
        str(args.height), str(args.width), str(out_dir / "out.bin"), str(n_frames), str(stream_dir),
    ]
    if args.kv_dtype:
        cmd += ["--kv-dtype", args.kv_dtype]
    cmd += ["--keyframe-interval", str(args.keyframe_interval)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    (out_dir / "cli.log").write_text(run.stdout + run.stderr)
    result = [line for line in run.stdout.splitlines() if line.startswith("RESULT")]
    if run.returncode != 0 or not result:
        raise SystemExit(f"ggml CLI failed ({run.returncode}): {(run.stdout + run.stderr).strip()[-2000:]}")
    print(result[0])

    frames = sorted(stream_dir.glob("frame_*.bin"))
    if len(frames) != n_frames:
        raise SystemExit(f"ggml engine wrote {len(frames)} of {n_frames} frames")
    c2w, intrinsics, depth, conf = [], [], [], []
    for path in frames:
        raw = path.read_bytes()
        magic, index, h, w = struct.unpack_from("<4I", raw)
        if magic != LBF3 or index != len(c2w):
            raise SystemExit(f"invalid frame container {path.name}")
        # LBF3: pose_enc[9], depth, depth_conf, c2w[16], intrinsics[4]
        values = np.frombuffer(raw, dtype=np.float32, offset=HEADER * 4)
        expected = 9 + 2 * h * w + 20
        if values.size != expected:
            raise SystemExit(f"truncated frame container {path.name}")
        depth.append(values[9 : 9 + h * w].reshape(h, w))
        conf.append(values[9 + h * w : 9 + 2 * h * w].reshape(h, w))
        c2w.append(values[-20:-4].reshape(4, 4))
        intrinsics.append(values[-4:])
    return {
        "poses_c2w": np.stack(c2w),
        "intrinsics": np.stack(intrinsics),
        "depth": np.stack(depth),
        "depth_conf": np.stack(conf),
    }


def intrinsics_vector(v):
    """[N, 3, 3] K matrices -> [N, (fx, fy, cx, cy)]; vectors pass through."""
    v = np.asarray(v, dtype=np.float32)
    return v if v.ndim == 2 else np.stack([v[:, 0, 0], v[:, 1, 1], v[:, 0, 2], v[:, 1, 2]], axis=1)


def fov_radians(intrinsics, width, height):
    """Horizontal / vertical field of view from [N, (fx, fy, cx, cy)]."""
    return np.stack(
        [2.0 * np.arctan(width / (2.0 * intrinsics[:, 0])), 2.0 * np.arctan(height / (2.0 * intrinsics[:, 1]))], axis=1
    )


def rotation_degrees(a, b):
    """Geodesic angle between two [N, 3, 3] rotation sets."""
    rel = np.einsum("nji,njk->nik", a, b)
    trace = np.trace(rel, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def compare(a, b, prefix, label):
    """Per-group deviation of `a` from `b`; returns {group: {metric: value}}."""
    groups = {"prefix": slice(0, prefix), "stream": slice(prefix, None), "all": slice(None)}
    ca, cb = a["poses_c2w"], b["poses_c2w"]
    h, w = a["depth"].shape[1:]
    fa, fb = fov_radians(intrinsics_vector(a["intrinsics"]), w, h), fov_radians(intrinsics_vector(b["intrinsics"]), w, h)
    report = {}
    for name, idx in groups.items():
        if not range(len(ca))[idx]:
            continue
        trans = np.linalg.norm(ca[idx, :3, 3] - cb[idx, :3, 3], axis=1)
        report[name] = {
            "pos_rmse": float(np.sqrt(np.mean(trans**2))),
            "pos_max": float(trans.max()),
            "rot_rmse": float(np.sqrt(np.mean(rotation_degrees(ca[idx, :3, :3], cb[idx, :3, :3]) ** 2))),
            "rot_max": float(rotation_degrees(ca[idx, :3, :3], cb[idx, :3, :3]).max()),
            "fov": float(np.abs(fa[idx] - fb[idx]).max()),
            "depth_rel": float(np.mean(np.abs(a["depth"][idx] - b["depth"][idx]) / np.maximum(b["depth"][idx], 1e-6))),
            "depth_mad": float(np.mean(np.abs(a["depth"][idx] - b["depth"][idx]))),
            "conf_mad": float(np.mean(np.abs(a["depth_conf"][idx] - b["depth_conf"][idx]))),
        }
    print(f"\n{label}")
    print(f"{'group':8s} {'pos RMSE':>9s} {'pos max':>8s} {'rot RMSE':>9s} {'rot max':>8s} {'fov':>8s} {'depth REL':>10s} {'depth MAD':>10s} {'conf MAD':>9s}")
    for name, m in report.items():
        print(
            f"{name:8s} {m['pos_rmse']:9.5f} {m['pos_max']:8.5f} {m['rot_rmse']:9.4f} {m['rot_max']:8.4f} "
            f"{m['fov']:8.5f} {m['depth_rel']:10.5f} {m['depth_mad']:10.5f} {m['conf_mad']:9.5f}"
        )
    return report


# Metrics whose ggml deviation must stay within `factor` x the Python self-noise
# measured by `--self-noise` (floored by `floor`; the deterministic pose pieces
# stay tight, the depth floor is lifted to the model's kernel-numerics noise).
METRICS = {
    "pos_rmse": (5.0, 0.01),
    "rot_rmse": (5.0, 0.5),
    "fov": (5.0, 0.01),
    "depth_rel": (2.0, 0.02),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image_folder")
    parser.add_argument("--gguf", default=str(ROOT / "cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf"))
    parser.add_argument("--checkpoint", default=None,
                        help="reference weights: model_weights.pt / model.safetensors (default: the local release, or the Hub pair with --hub)")
    parser.add_argument("--hub", action="store_true", help="run the Python reference on the published Hub Safetensors")
    parser.add_argument("--cli", default=str(ROOT / "cpp_ggml/build-cuda/lingbot-map2-cli"))
    parser.add_argument("--backend", default="CUDA0")
    parser.add_argument("--kv-dtype", default=None, help="cache dtype of the ggml engine (default: its own)")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--keyframe-interval", type=int, default=1, help="commit every N-th streaming frame")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compile", action="store_true", help="torch.compile the Python reference")
    parser.add_argument("--self-noise", action="store_true", help="measure the Python kernel-numerics noise band with a perturbed re-run")
    parser.add_argument("--work", default="/tmp/lingbot-map2-parity")
    parser.add_argument("--save", action="store_true", help="keep both predictions as npz")
    args = parser.parse_args()

    from lingbot_map2.utils import load_fn

    if args.hub:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from checkpoint_io import resolve

        args.checkpoint, _ = resolve(None, None, hub=True)
    elif args.checkpoint is None:
        args.checkpoint = str(ROOT / "checkpoints/base-streaming/model_weights.pt")
    from ggml_infer import resolve_gguf

    args.gguf = str(resolve_gguf(args.gguf))

    paths = load_fn.image_paths(args.image_folder, None)[: args.frames]
    if len(paths) < args.frames:
        raise SystemExit(f"{args.image_folder} has {len(paths)} images, fewer than --frames {args.frames}")
    spec_prefix = 8
    keyframes = set(load_fn.uniform_keyframe_ids(len(paths), prefix=spec_prefix, interval=args.keyframe_interval))

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    n_frames = pack_images(paths, args.width, args.height, work / "images.bin")
    print(f"packed {n_frames} frames from {args.image_folder}")

    ref = python_reference(args, paths, keyframes)
    ref2 = perturbed_reference(args, paths, keyframes) if args.self_noise else None
    got = cpp_reference(args, n_frames, work)
    if ref["poses_c2w"].shape != got["poses_c2w"].shape or ref["depth"].shape != got["depth"].shape:
        raise SystemExit(f"shape mismatch: torch {ref['depth'].shape} vs ggml {got['depth'].shape}")

    if args.save:
        np.savez(work / "torch.npz", **ref)
        np.savez(work / "ggml.npz", **got)
        print(f"saved predictions to {work}")

    report = compare(got, ref, spec_prefix, "ggml vs python")
    noise = compare(ref2, ref, spec_prefix, "python vs python (kernel-numerics noise)") if ref2 is not None else {}
    budget, failed = {}, []
    for group in ("prefix", "stream", "all"):
        for metric, (factor, floor) in METRICS.items():
            observed = report[group][metric]
            limit = max(factor * noise.get(group, {}).get(metric, 0.0), floor)
            budget[f"{group}.{metric}"] = limit
            if observed > limit:
                failed.append(f"{group}.{metric}={observed:.5g} > {limit:.5g}")
    print("\nbudgets:", ", ".join(f"{k}<={v:.4g}" for k, v in budget.items()))
    if failed:
        print("PARITY FAIL:", "; ".join(failed))
        return 1
    print("PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
