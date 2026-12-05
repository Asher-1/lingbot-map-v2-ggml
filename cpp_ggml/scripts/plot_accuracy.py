#!/usr/bin/env python3
"""Plot the accuracy of every GGUF weight format against the Python engine.

Reads the raw `compare_parity.py` tables of the markdown files under
cpp_ggml/benchmarks (one `## <type>` section per weight format, with the
`ggml vs python` streaming row) and draws the three gated metrics on a
log scale next to their budgets and to the Python self-noise floor.

    python cpp_ggml/scripts/plot_accuracy.py \
        --parity cpp_ggml/benchmarks/parity_weights.md --label "ggml CUDA0" \
        --parity cpp_ggml/benchmarks/parity_vulkan.md --label "ggml Vulkan0" \
        --self-noise cpp_ggml/benchmarks/parity_weights.md \
        --out cpp_ggml/benchmarks/accuracy_weights.png
"""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TYPES = ("bf16", "f16", "f32", "q8_0", "q6_k", "q4_k")
METRICS = (("pos RMSE", "position RMSE vs Python, m", 1.0),
           ("rot RMSE", "rotation RMSE vs Python, deg", 1.0),
           ("depth REL", "streaming depth relative error", 1.0))
COLS = ["group", "pos RMSE", "pos max", "rot RMSE", "rot max", "fov", "depth REL", "depth MAD", "conf MAD"]


def parse(path, section):
    """Return {type: {metric: value}} for the `stream` rows of one section title."""
    text = Path(path).read_text().splitlines()
    out = {}
    current = None
    in_section = False
    for line in text:
        if line.startswith("## `"):
            current = line[4:line.index("`", 4)]
            in_section = False
        elif line.strip() == section:
            in_section = True
        elif line.startswith("## ") or (line.strip() and not line.startswith("|")):
            in_section = False
        elif in_section and current and line.startswith("| stream |"):
            values = [c.strip() for c in line.split("|")[2:-1]]
            out[current] = dict(zip(COLS[1:], map(float, values)))
    return out


def budgets(path):
    m = re.search(r"`budgets: ([^`]+)`", Path(path).read_text())
    return {k.strip(): float(v) for k, v in (item.split("<=") for item in m.group(1).split(","))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parity", type=Path, action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--self-noise", type=Path, default=None, help="parity file whose python-vs-python row is the noise floor")
    ap.add_argument("--out", type=Path, default=ROOT / "cpp_ggml/benchmarks/accuracy_weights.png")
    args = ap.parse_args()
    if len(args.parity) != len(args.label):
        raise SystemExit("pass one --label per --parity")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [(label, parse(path, "ggml vs python"), path) for label, path in zip(args.label, args.parity)]
    present = [t for t in TYPES if any(t in data for _, data, _ in series)]
    limits = budgets(series[0][2])
    noise = parse(args.self_noise, "python vs python (kernel-numerics noise)") if args.self_noise else {}
    noise_row = noise.get("bf16")

    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 4.2))
    width = 0.8 / len(series)
    for ax, (metric, title, _) in zip(axes, METRICS):
        for gi, (label, data, _) in enumerate(series):
            xs = [i + gi * width for i, t in enumerate(present) if t in data]
            ys = [data[t][metric] for t in present if t in data]
            ax.bar(xs, ys, width=width, label=label)
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:.4g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        budget = limits[f"stream.{ {'pos RMSE': 'pos_rmse', 'rot RMSE': 'rot_rmse', 'depth REL': 'depth_rel'}[metric] }"]
        ax.axhline(budget, color="crimson", ls="--", lw=1.2, label="budget")
        if noise_row:
            ax.axhline(noise_row[metric], color="gray", ls=":", lw=1.2, label="Python self-noise")
        ax.set_yscale("log")
        ax.set_xticks([i + width * (len(series) - 1) / 2 for i in range(len(present))])
        ax.set_xticklabels(present)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("log scale, lower is better")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
