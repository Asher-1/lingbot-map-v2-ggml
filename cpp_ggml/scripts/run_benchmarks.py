#!/usr/bin/env python3
"""Measure ggml (every weight format / backend) and PyTorch on the same frames.

Protocol (identical for both engines): warm-up stream, one measured stream,
Uniform320 keyframes, image I/O excluded, RTX-class CUDA unless --backends says
otherwise. No synthetic numbers: a missing GGUF or build is skipped and listed.

    python cpp_ggml/scripts/run_benchmarks.py --image_folder example/courthouse \
        --frames 64 --pytorch-checkpoint checkpoints/base-streaming/model_weights.pt

Writes cpp_ggml/benchmarks/inference_speed.{csv,md,png} (or --name.*). The PyTorch
row needs the torch environment (python3.12); run this script with that
interpreter. Rows of another build can be merged with --extra-csv, e.g. the
Vulkan build next to the CUDA build and PyTorch in one chart.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP = ROOT / "cpp_ggml"
TYPES = ("bf16", "f16", "f32", "q8_0", "q6_k", "q4_k")
COLUMNS = ["engine", "backend", "weights", "kv", "frames", "stream_frames", "image", "model_mb", "load_ms",
           "prefix_ms", "prefix_per_frame_ms", "stream_median_ms", "stream_p90_ms", "stream_max_ms", "stream_fps",
           "device_used_after_load_mb", "device_used_peak_mb", "device_total_mb"]


def parse_result(text):
    for line in text.splitlines():
        if line.startswith("RESULT"):
            return dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
    return None


def run_ggml(args, backend, weights, blob):
    model = args.models / f"lingbot-map2-base-streaming-{weights}.gguf"
    exe = args.build / "lingbot-map2-bench"
    if not model.is_file():
        return None, f"missing {model.name}"
    if not exe.is_file():
        raise SystemExit(f"benchmark executable not found: {exe}; build cpp_ggml first")
    cmd = [str(exe), str(model), backend, str(args.height), str(args.width), str(args.frames), str(blob)]
    if args.kv_dtype:
        cmd += ["--kv-dtype", args.kv_dtype]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    fields = parse_result(proc.stdout)
    if proc.returncode != 0 or fields is None:
        raise SystemExit(f"{exe.name} failed for {backend}/{weights}:\n{proc.stderr}")
    return fields, None


def run_pytorch(args, checkpoint):
    if not checkpoint:
        return None, None
    if not checkpoint.is_file():
        return None, f"missing {checkpoint}"
    cmd = [sys.executable, str(Path(__file__).with_name("benchmark_pytorch.py")), str(checkpoint), str(args.image_folder),
           "--frames", str(args.frames)] + (["--compile"] if args.pytorch_compile else [])
    proc = subprocess.run(cmd, text=True, capture_output=True, cwd=str(ROOT))
    fields = parse_result(proc.stdout)
    if proc.returncode != 0 or fields is None:
        print(proc.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"benchmark_pytorch.py failed; drop --pytorch-checkpoint to skip it")
    return fields, None


def markdown(rows):
    cols = ["engine", "backend", "weights", "kv", "model_mb", "load_ms", "prefix_per_frame_ms", "stream_median_ms",
            "stream_p90_ms", "stream_fps", "device_used_peak_mb"]
    head = {"engine": "engine", "backend": "backend", "weights": "weights", "kv": "KV", "model_mb": "model MB",
            "load_ms": "load ms", "prefix_per_frame_ms": "prefix ms/frame", "stream_median_ms": "stream ms/frame (median)",
            "stream_p90_ms": "p90", "stream_fps": "stream FPS", "device_used_peak_mb": "device peak MB"}
    out = ["| " + " | ".join(head[c] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            if c in ("model_mb", "load_ms", "device_used_peak_mb"):
                v = f"{float(v):.0f}"
            elif c in ("prefix_per_frame_ms", "stream_median_ms", "stream_p90_ms"):
                v = f"{float(v):.1f}"
            elif c == "stream_fps":
                v = f"{float(v):.1f}"
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: PNG skipped")
        return
    groups = sorted({(r["engine"], r["backend"]) for r in rows})
    types = [t for t in TYPES if any(r["weights"] == t for r in rows)] + sorted(
        {r["weights"] for r in rows} - set(TYPES))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    width = 0.8 / max(1, len(groups))
    for panel, (key, title, scale) in enumerate((("stream_median_ms", "streaming latency, ms / frame (median, lower is better)", 1.0),
                                                 ("device_used_peak_mb", "device memory peak, MB (lower is better)", 1.0))):
        ax = axes[panel]
        for gi, group in enumerate(groups):
            xs, ys = [], []
            for ti, t in enumerate(types):
                match = [r for r in rows if (r["engine"], r["backend"]) == group and r["weights"] == t]
                if match:
                    xs.append(ti + gi * width)
                    ys.append(float(match[0][key]) * scale)
            ax.bar(xs, ys, width=width, label=f"{group[0]} {group[1]}")
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:.0f}" if key == "device_used_peak_mb" else f"{y:.1f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=90)
        ax.set_xticks([i + width * (len(groups) - 1) / 2 for i in range(len(types))])
        ax.set_xticklabels(types, rotation=20, ha="right", fontsize=9)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=CPP / "build-cuda", help="directory holding lingbot-map2-bench")
    ap.add_argument("--models", type=Path, default=CPP / "models/gguf")
    ap.add_argument("--types", nargs="+", default=list(TYPES), help="weight formats present in --models")
    ap.add_argument("--backends", nargs="+", default=["CUDA0"], help="ggml backends (CUDA0, Vulkan0, CPU)")
    ap.add_argument("--kv-dtype", default=None, help="ggml K/V pool type (default: engine default bf16)")
    ap.add_argument("--image_folder", type=Path, default=ROOT / "example/courthouse", help="RGB folder (natural order)")
    ap.add_argument("--frames", type=int, default=64, help="prefix + streaming frames of one stream")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--pytorch-checkpoint", type=Path, default=None, help="add a PyTorch row (torch environment)")
    ap.add_argument("--pytorch-compile", action="store_true", help="PyTorch row with torch.compile")
    ap.add_argument("--out", type=Path, default=CPP / "benchmarks", help="output directory")
    ap.add_argument("--name", default="inference_speed", help="output basename (<name>.csv/.md/.png)")
    ap.add_argument("--extra-csv", type=Path, action="append", default=[],
                    help="rows of a previous run to include in the table and chart (repeatable)")
    args = ap.parse_args()
    args.build = args.build if args.build.is_absolute() else ROOT / args.build
    args.models = args.models if args.models.is_absolute() else ROOT / args.models

    if not args.image_folder.is_dir():
        raise SystemExit(f"image folder not found: {args.image_folder}")
    args.out.mkdir(parents=True, exist_ok=True)
    blob = args.out / f"bench_input_{args.width}x{args.height}_{args.frames}.bin"
    subprocess.run([sys.executable, str(Path(__file__).with_name("pack_images.py")), str(args.image_folder), str(blob),
                     "--width", str(args.width), "--height", str(args.height), "--frames", str(args.frames)], check=True)

    rows, skipped = [], []
    for backend in args.backends:
        for weights in args.types:
            fields, why = run_ggml(args, backend, weights, blob)
            if fields is None:
                skipped.append(f"{backend}/{weights}: {why}")
                continue
            row = {"engine": "ggml", "backend": backend, "weights": weights, "kv": fields.get("kv", "bf16")}
            row.update({c: fields.get(c, "") for c in COLUMNS if c not in row})
            rows.append(row)
            print(f"ggml {backend:8s} {weights:7s} stream {float(fields['stream_median_ms']):7.2f} ms/frame  "
                  f"prefix {float(fields['prefix_per_frame_ms']):7.2f} ms/frame  peak {float(fields['device_used_peak_mb']):6.0f} MB")
    fields, why = run_pytorch(args, args.pytorch_checkpoint)
    if fields is None:
        if why:
            skipped.append(f"pytorch: {why}")
    else:
        row = {"engine": "pytorch", "backend": fields.get("backend", "cuda"), "weights": fields["weights"], "kv": "bf16"}
        row.update({c: fields.get(c, "") for c in COLUMNS if c not in row})
        rows.append(row)
        print(f"pytorch {row['backend']:8s} bf16     stream {float(fields['stream_median_ms']):7.2f} ms/frame  "
              f"prefix {float(fields['prefix_per_frame_ms']):7.2f} ms/frame  peak {float(fields['device_used_peak_mb']):6.0f} MB")
    for path in args.extra_csv:
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise SystemExit("nothing measured:\n  " + "\n  ".join(skipped))

    csv_path = args.out / f"{args.name}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / f"{args.name}.md").write_text(markdown(rows) + "\n")
    plot(rows, args.out / f"{args.name}.png")
    print(f"wrote {csv_path}, {args.name}.md, {args.name}.png ({len(rows)} rows)")
    for line in skipped:
        print(f"skipped {line}")


if __name__ == "__main__":
    main()
