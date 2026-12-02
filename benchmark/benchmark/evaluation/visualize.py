# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Paper-style 2D top-down trajectory visualization for long-trajectory benchmarks."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

import numpy as np

from ..core.storage import validated_poses, write_json
from .pose import sim3

# Paper Figure 6 / Figure S1 styling (trajectory-main.pdf / trajectory-supplement.pdf).
COLOR_GT = "#1F1F1F"
COLOR_PRED = "#1769AA"
COLOR_GRID = "#EFEFEF"
COLOR_SPINE = "#D4D4D4"
COLOR_TEXT = "#1F1F1F"
COLOR_SUBTEXT = "#4A4A4A"
GT_DASHES = (3.5, 2.2)

_OXFORD_NAMES = {
    "bodleian-library": "Bodleian Library",
    "christ-church": "Christ Church",
    "keble-college": "Keble College",
    "observatory-quarter": "Observatory Quarter",
}


def projection_axes(dataset: str) -> tuple[tuple[int, int], tuple[str, str]]:
    """Return horizontal 2D projection axes and labels matching the paper figures."""
    if str(dataset).strip().lower() == "kitti":
        return (0, 2), ("X (m)", "Z (m)")
    return (0, 1), ("X (m)", "Y (m)")


def format_dataset_name(dataset: str) -> str:
    key = str(dataset).strip().lower()
    return {
        "kitti": "KITTI",
        "vbr": "VBR",
        "oxford": "Oxford Spires",
    }.get(key, dataset)


def format_scene_title(dataset: str, scene: str) -> str:
    """Format benchmark scene IDs cleanly as in the technical report figures."""
    key = str(dataset).strip().lower()
    if key == "kitti":
        return f"KITTI {scene}"
    if key == "vbr":
        match = re.fullmatch(r"([a-zA-Z]+)_train(\d+)", scene)
        if match:
            name, idx = match.groups()
            return f"VBR {name.capitalize()}-{idx}"
        return f"VBR {scene.replace('_', ' ').title()}"
    if key == "oxford":
        match = re.fullmatch(r"(.+)-(\d+)$", scene)
        if match:
            prefix, idx = match.groups()
            label = _OXFORD_NAMES.get(
                prefix, " ".join(part.capitalize() for part in prefix.split("-"))
            )
            return f"Oxford {label}-{idx}"
        return f"Oxford {scene}"
    return f"{dataset} {scene}"


def format_scene_subtitle(valid_frames: int, total_frames: int, length_km: float) -> str:
    if valid_frames == total_frames:
        return f"{total_frames:,} frames · {length_km:.2f} km"
    return f"{valid_frames:,} scored · {length_km:.2f} km"


def align_trajectory(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Align predicted C2W poses to GT with Umeyama Sim(3) and anchor at GT start."""
    gt_raw, pred_raw = np.asarray(gt, dtype=float), np.asarray(pred, dtype=float)
    gt_valid, pred_valid, valid = validated_poses(gt_raw, pred_raw)
    gt_valid_xyz = gt_valid[:, :3, 3]
    pred_valid_xyz = pred_valid[:, :3, 3]
    scale, rotation, translation = sim3(pred_valid_xyz, gt_valid_xyz)
    pred_aligned_valid = scale * (pred_valid_xyz @ rotation.T) + translation
    ate_m = float(
        np.sqrt(np.square(pred_aligned_valid - gt_valid_xyz).sum(axis=-1).mean())
    )

    origin = gt_valid_xyz[0].copy()
    gt_xyz = np.full((len(valid), 3), np.nan, dtype=float)
    pred_xyz = np.full((len(valid), 3), np.nan, dtype=float)
    gt_xyz[valid] = gt_valid_xyz - origin
    pred_xyz[valid] = pred_aligned_valid - origin

    step_valid = valid[:-1] & valid[1:]
    if np.any(step_valid):
        diffs = gt_xyz[1:][step_valid] - gt_xyz[:-1][step_valid]
        length_km = float(np.linalg.norm(diffs, axis=-1).sum() / 1000.0)
    else:
        length_km = 0.0

    return {
        "gt_xyz": gt_xyz,
        "pred_xyz": pred_xyz,
        "ate_m": ate_m,
        "valid_frames": int(valid.sum()),
        "total_frames": int(len(valid)),
        "length_km": length_km,
        "sim3": {
            "scale": float(scale),
            "rotation": rotation.tolist(),
            "translation": translation.tolist(),
        },
    }


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "matplotlib is required for trajectory visualization; "
            'install with: pip install matplotlib (or pip install -e ".[vis]")',
            name="matplotlib",
        ) from error
    return plt, Line2D, MaxNLocator


def _paper_rc_params() -> dict:
    return {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "STIXGeneral",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }


def _compute_equal_limits(
    gt_2d: np.ndarray,
    pred_2d: np.ndarray,
    *,
    pad_frac: float = 0.08,
    bottom_extra_frac: float = 0.08,
    min_aspect: float = 0.72,
    square: bool = False,
) -> tuple[tuple[float, float], tuple[float, float]]:
    pts = np.concatenate([gt_2d, pred_2d], axis=0)
    pts = pts[np.isfinite(pts).all(axis=1)]
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    dx = max(float(xmax - xmin), 1.0)
    dy = max(float(ymax - ymin), 1.0)

    # Preserve strict 1:1 metric scale while keeping boxes visually balanced.
    ref = max(dx, dy) if square else None
    xpad = (ref if square else dx) * pad_frac
    ypad_top = (ref if square else dy) * pad_frac
    ypad_bot = (ref if square else dy) * (pad_frac + bottom_extra_frac)

    x0, x1 = xmin - xpad, xmax + xpad
    y0, y1 = ymin - ypad_bot, ymax + ypad_top

    span_x = x1 - x0
    span_y = y1 - y0
    if square:
        span = max(span_x, span_y)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        # Shift vertical center slightly up when Y was shorter so bottom ATE has room.
        if span_y < span:
            cy -= (span - span_y) * 0.05
        return (cx - 0.5 * span, cx + 0.5 * span), (cy - 0.5 * span, cy + 0.5 * span)

    if span_y < span_x * min_aspect:
        extra = span_x * min_aspect - span_y
        y0 -= extra * 0.55
        y1 += extra * 0.45
    elif span_x < span_y * min_aspect:
        extra = span_y * min_aspect - span_x
        x0 -= extra * 0.5
        x1 += extra * 0.5
    return (x0, x1), (y0, y1)


def _draw_panel(
    ax,
    gt_2d: np.ndarray,
    pred_2d: np.ndarray,
    *,
    ate_m: float,
    xlabel: str,
    ylabel: str,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    max_locator,
    square: bool = False,
    lw_pred: float = 1.35,
    lw_gt: float = 1.1,
    tick_fontsize: float = 8.5,
    label_fontsize: float = 9.5,
    ate_fontsize: float = 9.0,
) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=COLOR_GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)

    ax.plot(
        pred_2d[:, 0],
        pred_2d[:, 1],
        color=COLOR_PRED,
        linewidth=lw_pred,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=2,
    )
    ax.plot(
        gt_2d[:, 0],
        gt_2d[:, 1],
        color=COLOR_GT,
        linewidth=lw_gt,
        linestyle=(0, GT_DASHES),
        dash_capstyle="round",
        zorder=3,
    )

    xlim, ylim = _compute_equal_limits(gt_2d, pred_2d, square=square)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")

    ax.xaxis.set_major_locator(max_locator(nbins=4, prune="both"))
    ax.yaxis.set_major_locator(max_locator(nbins=4, prune="both"))
    ax.tick_params(
        axis="both",
        which="both",
        length=0,
        pad=4.0,
        labelsize=tick_fontsize,
        colors=COLOR_TEXT,
    )
    for spine in ax.spines.values():
        spine.set_color(COLOR_SPINE)
        spine.set_linewidth(0.75)

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=label_fontsize, color=COLOR_SUBTEXT, labelpad=4)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=label_fontsize, color=COLOR_SUBTEXT, labelpad=4)

    if title and subtitle:
        ax.set_title(
            f"{title}\n",
            fontsize=label_fontsize + 1.0,
            color=COLOR_TEXT,
            pad=8,
        )
        ax.text(
            0.5,
            1.022,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=tick_fontsize,
            color=COLOR_SUBTEXT,
        )
    elif title:
        ax.set_title(title, fontsize=label_fontsize + 1.0, color=COLOR_TEXT, pad=6)

    ax.text(
        0.965,
        0.04,
        f"ATE {ate_m:.2f} m",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ate_fontsize,
        color=COLOR_PRED,
        bbox={
            "facecolor": "white",
            "alpha": 0.78,
            "edgecolor": "none",
            "pad": 1.2,
        },
        zorder=5,
    )


def plot_scene_trajectory(
    gt: np.ndarray,
    pred: np.ndarray,
    output_path: str | Path,
    *,
    dataset: str,
    scene: str,
    pred_label: str = "LingBot-Map 2.0 (Online Streaming)",
    dpi: int = 300,
) -> dict:
    """Render one Sim(3)-aligned top-down trajectory figure in paper style."""
    plt, Line2D, MaxNLocator = _import_matplotlib()
    aligned = align_trajectory(gt, pred)
    (ix, iy), (xlabel, ylabel) = projection_axes(dataset)
    gt_2d = aligned["gt_xyz"][:, [ix, iy]]
    pred_2d = aligned["pred_xyz"][:, [ix, iy]]
    title = format_scene_title(dataset, scene)
    subtitle = format_scene_subtitle(
        aligned["valid_frames"], aligned["total_frames"], aligned["length_km"]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(_paper_rc_params()):
        fig, ax = plt.subplots(figsize=(4.4, 4.55), dpi=dpi)
        _draw_panel(
            ax,
            gt_2d,
            pred_2d,
            ate_m=aligned["ate_m"],
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            subtitle=subtitle,
            max_locator=MaxNLocator,
            square=True,
            lw_pred=1.45,
            lw_gt=1.15,
            tick_fontsize=9.0,
            label_fontsize=10.0,
            ate_fontsize=9.5,
        )
        handles = [
            Line2D(
                [0],
                [0],
                color=COLOR_GT,
                linewidth=1.25,
                linestyle=(0, GT_DASHES),
                label="Ground truth",
            ),
            Line2D([0], [0], color=COLOR_PRED, linewidth=1.6, label=pred_label),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.99),
            ncol=2,
            frameon=False,
            fontsize=9.3,
            handlelength=2.1,
            columnspacing=1.4,
        )
        fig.subplots_adjust(left=0.17, right=0.96, top=0.82, bottom=0.12)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)

    return {
        "scene": scene,
        "title": title,
        "ate_m": aligned["ate_m"],
        "valid_frames": aligned["valid_frames"],
        "total_frames": aligned["total_frames"],
        "length_km": aligned["length_km"],
        "figure": str(output_path),
    }


def plot_dataset_overview(
    entries: list[dict],
    output_path: str | Path,
    *,
    dataset: str,
    pred_label: str = "LingBot-Map 2.0 (Online Streaming)",
    dpi: int = 300,
) -> Path:
    """Render a multi-panel paper-style grid of all scenes in a dataset."""
    if not entries:
        raise ValueError("no scenes provided for overview plot")
    plt, Line2D, MaxNLocator = _import_matplotlib()
    (ix, iy), (xlabel, ylabel) = projection_axes(dataset)
    count = len(entries)
    if count <= 3:
        ncols = count
    elif count <= 4:
        ncols = 2
    elif count <= 8:
        ncols = 4
    elif count == 10:
        ncols = 5
    else:
        ncols = 4
    nrows = (count + ncols - 1) // ncols

    mean_ate = float(np.mean([e["ate_m"] for e in entries]))
    dataset_label = format_dataset_name(dataset)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(_paper_rc_params()):
        cell_in = 3.1
        header_in = 1.22
        bottom_in = 0.52
        fig_w = max(ncols * cell_in, 6.4)
        fig_h = nrows * cell_in + header_in + bottom_in
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=dpi)
        flat_axes = np.atleast_1d(axes).ravel()

        for idx, (ax, entry) in enumerate(zip(flat_axes, entries)):
            row_idx = idx // ncols
            col_idx = idx % ncols
            is_bottom_in_col = (idx + ncols) >= count
            gt_2d = entry["gt_xyz"][:, [ix, iy]]
            pred_2d = entry["pred_xyz"][:, [ix, iy]]
            title = format_scene_title(dataset, entry["scene"])
            subtitle = format_scene_subtitle(
                entry["valid_frames"], entry["total_frames"], entry["length_km"]
            )
            _draw_panel(
                ax,
                gt_2d,
                pred_2d,
                ate_m=entry["ate_m"],
                xlabel=xlabel if (row_idx == nrows - 1 or is_bottom_in_col) else "",
                ylabel=ylabel if col_idx == 0 else "",
                title=title,
                subtitle=subtitle,
                max_locator=MaxNLocator,
                square=True,
                lw_pred=1.25,
                lw_gt=1.0,
                tick_fontsize=7.8,
                label_fontsize=8.8,
                ate_fontsize=8.2,
            )

        for ax in flat_axes[count:]:
            ax.axis("off")

        fig.suptitle(
            f"{dataset_label} · {count} scenes · Mean ATE {mean_ate:.2f} m",
            fontsize=12.0,
            color=COLOR_TEXT,
            y=1.0 - 0.16 / fig_h,
        )
        handles = [
            Line2D(
                [0],
                [0],
                color=COLOR_GT,
                linewidth=1.25,
                linestyle=(0, GT_DASHES),
                label="Ground truth",
            ),
            Line2D([0], [0], color=COLOR_PRED, linewidth=1.6, label=pred_label),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0 - 0.44 / fig_h),
            ncol=2,
            frameon=False,
            fontsize=9.5,
            handlelength=2.2,
            columnspacing=1.8,
        )
        fig.subplots_adjust(
            left=0.06,
            right=0.99,
            top=1.0 - header_in / fig_h,
            bottom=bottom_in / fig_h,
            wspace=0.22,
            hspace=0.38,
        )
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.10)
        plt.close(fig)

    return output_path


def visualize_run(
    plan_path: str | Path,
    prediction_root: str | Path,
    output: str | Path,
    *,
    scenes: Optional[list[str]] = None,
    fmt: str = "png",
    dpi: int = 300,
    overview: bool = True,
    pred_label: str = "LingBot-Map 2.0 (Online Streaming)",
) -> dict:
    """Visualize completed long-trajectory predictions against frozen GT poses."""
    from ...evaluate import verify_predictions
    from ...prepare import load_plan

    fmt = str(fmt).strip().lower().lstrip(".")
    if fmt not in ("png", "pdf", "svg"):
        raise ValueError(f"unsupported figure format {fmt!r}; choose png, pdf, or svg")
    if dpi < 72:
        raise ValueError("dpi must be at least 72")

    plan_path = Path(plan_path)
    prediction_root = Path(prediction_root)
    output = Path(output)
    plan = load_plan(plan_path)
    protocol = plan["protocol"]
    if protocol["kind"] != "trajectory":
        raise ValueError(
            f"trajectory visualization applies only to long-trajectory protocols "
            f"(kitti_trajectory, vbr_trajectory, oxford_trajectory); got {protocol['name']}"
        )
    if not prediction_root.is_dir():
        raise FileNotFoundError(f"No predictions: {prediction_root}")

    rows = plan["scenes"]
    if scenes is not None:
        known = {row["name"] for row in rows}
        unknown = sorted(set(scenes) - known)
        if unknown:
            raise ValueError(f"requested scene(s) absent from plan: {unknown}")
        selected = set(scenes)
        rows = [row for row in rows if row["name"] in selected]

    dataset = protocol["dataset"]
    output.mkdir(parents=True, exist_ok=True)

    overview_entries = []
    scene_summaries = []
    for row in rows:
        folder = prediction_root / row["name"]
        if not (folder / "COMPLETE.json").exists():
            continue
        _, arrays = verify_predictions(plan, row, folder)
        gt = np.load(plan_path.parent / row["gt_file"], allow_pickle=False)
        pred = np.asarray(arrays["poses_c2w"])
        aligned = align_trajectory(gt, pred)
        fig_path = output / f"{row['name']}.{fmt}"
        summary = plot_scene_trajectory(
            gt,
            pred,
            fig_path,
            dataset=dataset,
            scene=row["name"],
            pred_label=pred_label,
            dpi=dpi,
        )
        scene_summaries.append(summary)
        overview_entries.append(
            {
                "scene": row["name"],
                "gt_xyz": aligned["gt_xyz"],
                "pred_xyz": aligned["pred_xyz"],
                "ate_m": aligned["ate_m"],
                "valid_frames": aligned["valid_frames"],
                "total_frames": aligned["total_frames"],
                "length_km": aligned["length_km"],
            }
        )

    if not scene_summaries:
        raise FileNotFoundError(
            f"No completed predictions found under {prediction_root}"
        )

    overview_path = None
    if overview and len(overview_entries) > 1:
        overview_path = str(
            plot_dataset_overview(
                overview_entries,
                output / f"overview.{fmt}",
                dataset=dataset,
                pred_label=pred_label,
                dpi=dpi,
            )
        )

    result = {
        "protocol": protocol["name"],
        "dataset": dataset,
        "plotted_scenes": len(scene_summaries),
        "mean_ate_m": float(np.mean([s["ate_m"] for s in scene_summaries])),
        "overview": overview_path,
        "scenes": scene_summaries,
    }
    write_json(output / "summary.json", result)
    return result
