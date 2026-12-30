"""Headless Matplotlib generators for WaitLift-4D signature figures and failure gallery."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from waitlift4d.eval.kitti_metrics import (
    CANONICAL_EVAL_CLASSES,
    box3d_to_array,
    box_to_3d_corners,
    box_to_bev_corners,
)
from waitlift4d.types import Box3D, FrameSample, project_radar_to_image

# Colorblind-friendly publication palette (Okabe-Ito inspired)
_PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#334155",
    "gray": "#94A3B8",
}

# Wireframe edge pairs for 8 corners (0..3 bottom CCW, 4..7 top CCW)
_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
    (4, 5), (5, 6), (6, 7), (7, 4),  # top
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
)


def _apply_academic_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 180,
        }
    )


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def _load_rgb_or_canvas(sample: FrameSample) -> tuple[np.ndarray, bool]:
    """Load real RGB image_2 if present on disk, else render a clean synthetic road canvas."""
    img_h, img_w = sample.image_hw
    if sample.image_path:
        img_p = Path(sample.image_path)
        if img_p.is_file():
            try:
                img = plt.imread(str(img_p))
                if img is not None and img.ndim >= 2:
                    return img, True
            except Exception:
                pass
    canvas = np.zeros((img_h, img_w, 3), dtype=np.float32)
    horizon = int(img_h * 0.45)
    canvas[:horizon, :, :] = np.array([0.10, 0.14, 0.22], dtype=np.float32)
    canvas[horizon:, :, :] = np.array([0.16, 0.18, 0.21], dtype=np.float32)
    return canvas, False


def _place_non_overlapping_pos(
    u: float,
    v: float,
    placed: list[tuple[float, float]],
    min_du: float,
    min_dv: float,
    u_bounds: tuple[float, float],
    v_bounds: tuple[float, float],
    v_step: float,
) -> tuple[float, float]:
    """Adjust text anchor (u, v) slightly to prevent overlapping label badges."""
    cu = float(np.clip(u, u_bounds[0], u_bounds[1]))
    cv = float(np.clip(v, v_bounds[0], v_bounds[1]))
    for attempt in range(8):
        candidate_v = float(np.clip(cv + attempt * v_step, v_bounds[0], v_bounds[1]))
        conflict = any(
            abs(cu - pu) < min_du and abs(candidate_v - pv) < min_dv
            for pu, pv in placed
        )
        if not conflict:
            placed.append((cu, candidate_v))
            return cu, candidate_v
    placed.append((cu, cv))
    return cu, cv


def _lum(color: Any) -> float:
    r, g, b = matplotlib.colors.to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _label_bar(
    ax: plt.Axes,
    rect: Any,
    text: str,
    ymax: float,
    avoid_y: float | None = None,
) -> None:
    """Rotated in-bar value label (no horizontal collisions between adjacent bars, clear of reference line)."""
    h = float(rect.get_height())
    cx = rect.get_x() + rect.get_width() / 2.0
    face = rect.get_facecolor()
    txt_color = "#0F172A" if _lum(face) > 0.5 else "white"
    if h >= 0.17 * ymax:
        top = h - 0.012 * ymax
        if avoid_y is not None and abs(h - avoid_y) < 0.12 * ymax:
            top = min(h, avoid_y) - 0.045 * ymax
        ax.text(cx, top, text, rotation=90, ha="center", va="top", fontsize=7.4, fontweight="bold", color=txt_color, zorder=9)
    else:
        ax.text(cx, h + 0.012 * ymax, text, rotation=90, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=9)


def plot_sparsity_rescue(
    diagnostics_by_mode: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
    dataset_label: str = "Synthetic",
) -> Path:
    """Generate Signature Figure 1: k=1 vs k=3 vs k=5 sparsity & zero-point frustum rescue."""
    _apply_academic_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    chosen: list[tuple[str, str]] = []
    if "W2" in diagnostics_by_mode:
        chosen.append(("W2", "k=1 (W2 Single-Frame)"))
    elif "W0" in diagnostics_by_mode:
        chosen.append(("W0", "k=1 (W0 Single-Frame)"))
    if "W3_k3" in diagnostics_by_mode:
        chosen.append(("W3_k3", "k=3 (W3_k3 Causal)"))
    if "W3" in diagnostics_by_mode:
        chosen.append(("W3", "k=5 (W3 Causal)"))
    elif "W3_k5" in diagnostics_by_mode:
        chosen.append(("W3_k5", "k=5 (W3 Causal)"))
    elif "W5" in diagnostics_by_mode:
        chosen.append(("W5", "k=5 (W5 Full)"))

    if not chosen:
        for key in list(diagnostics_by_mode.keys())[:3]:
            chosen.append((key, key))

    classes = list(CANONICAL_EVAL_CLASSES)
    x = np.arange(len(classes), dtype=np.float64)
    n_modes = len(chosen)
    bar_w = 0.72 / max(n_modes, 1)
    colors = [_PALETTE["gray"], _PALETTE["sky"], _PALETTE["blue"], _PALETTE["green"]]

    fig, (ax_pts, ax_zero) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    legend_handles: list[Any] = []
    for idx, (mode_key, label) in enumerate(chosen):
        diag = diagnostics_by_mode[mode_key]
        sp_cls = diag.get("sparsity", {}).get("per_class", {})
        means = [_safe_float(sp_cls.get(c, {}).get("mean_points_accum", 0.0)) for c in classes]
        z_rates = [100.0 * _safe_float(sp_cls.get(c, {}).get("zero_point_frustum_rate", 0.0)) for c in classes]
        offset = (idx - 0.5 * (n_modes - 1)) * bar_w

        b1 = ax_pts.bar(
            x + offset,
            means,
            width=bar_w,
            label=label,
            color=colors[idx % len(colors)],
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        b2 = ax_zero.bar(
            x + offset,
            z_rates,
            width=bar_w,
            label=label,
            color=colors[idx % len(colors)],
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        legend_handles.append(b1[0])
        for rect in b1:
            h = rect.get_height()
            ax_pts.annotate(
                f"{h:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
        for rect in b2:
            h = rect.get_height()
            ax_zero.annotate(
                f"{h:.0f}%",
                xy=(rect.get_x() + rect.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax_pts.set_xticks(x)
    ax_pts.set_xticklabels(classes)
    ax_pts.set_yscale("log")
    ax_pts.set_ylim(bottom=1.0)
    ax_pts.set_ylabel("Mean Effective Radar Points / Box (log scale)")
    ax_pts.set_title("(a) Short-Horizon Point Densification (Matched 2D Frustum Subset)")
    ax_pts.spines["top"].set_visible(False)
    ax_pts.spines["right"].set_visible(False)

    ax_zero.set_xticks(x)
    ax_zero.set_xticklabels(classes)
    ax_zero.set_ylabel("Zero-Point Box Rate (%)")
    ax_zero.margins(y=0.2)
    ax_zero.set_ylim(bottom=0)
    ax_zero.set_title("(b) Zero-Point Target Dropout Rescue (Matched 2D Frustum Subset)")
    ax_zero.spines["top"].set_visible(False)
    ax_zero.spines["right"].set_visible(False)

    fig.suptitle(
        f"WaitLift-4D Sparsity & Zero-Point Rescue ({dataset_label})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        legend_handles,
        [lbl for _, lbl in chosen],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=len(chosen),
        frameon=True,
        fontsize=9.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_surface_offset_ablation(
    diagnostics_by_mode: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
    dataset_label: str = "Synthetic",
) -> Path:
    """Generate Signature Figure 2: No-offset (W0) vs Fixed l/2 (W1) vs View-Aware d_off(psi) (W2)."""
    _apply_academic_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("W0", "W0: No Offset (Centroid)", _PALETTE["gray"]),
        ("W1", "W1: Fixed l/2 Offset", _PALETTE["red"]),
        ("W2", "W2: View-Aware (k=1)", _PALETTE["blue"]),
        ("W4_plus", "W4_plus: Ray-OBB + Aniso. MAP", _PALETTE["orange"]),
        ("W5", "W5: View-Aware + Kish Shrink", _PALETTE["green"]),
    ]
    modes = [(k, lbl, col) for k, lbl, col in candidates if k in diagnostics_by_mode]
    if not modes:
        fallback_cols = [_PALETTE["gray"], _PALETTE["red"], _PALETTE["blue"]]
        for i, k in enumerate(list(diagnostics_by_mode.keys())[:3]):
            modes.append((k, k, fallback_cols[i % 3]))

    buckets = [
        ("rear_front", "Rear / Front\n(|sin ψ| ≤ 0.7)"),
        ("broadside", "Broadside\n(|sin ψ| > 0.7)"),
        ("overall", "Overall"),
    ]
    x = np.arange(len(buckets), dtype=np.float64)
    n_modes = len(modes)
    bar_w = 0.72 / max(n_modes, 1)

    fig, (ax_err, ax_rate) = plt.subplots(1, 2, figsize=(12.6, 5.1))

    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    err_bars: list[Any] = []
    rate_bars: list[Any] = []
    for idx, (mode_key, label, col) in enumerate(modes):
        depth = diagnostics_by_mode[mode_key].get("depth", {})
        meds = [_safe_float(depth.get(bk, {}).get("median_abs_delta_d", 0.0)) for bk, _ in buckets]
        rates = [100.0 * _safe_float(depth.get(bk, {}).get("within_1_4m_rate", 0.0)) for bk, _ in buckets]
        offset = (idx - 0.5 * (n_modes - 1)) * bar_w

        b1 = ax_err.bar(
            x + offset,
            meds,
            width=bar_w,
            label=label,
            color=col,
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        b2 = ax_rate.bar(
            x + offset,
            rates,
            width=bar_w,
            label=label,
            color=col,
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        legend_handles.append(b1[0])
        legend_labels.append(label)
        err_bars.extend(list(b1))
        rate_bars.extend(list(b2))

    ref_line = ax_err.axhline(
        1.4,
        color="#0F172A",
        linestyle="--",
        linewidth=1.4,
        label="1.4m Car IoU≥0.5 Limit",
        zorder=5,
    )
    legend_handles.append(ref_line)
    legend_labels.append("1.4m Car IoU≥0.5 Limit")

    err_ymax = max(1.62, 1.12 * max((r.get_height() for r in err_bars), default=1.0))
    ax_err.set_ylim(0, err_ymax)
    for rect in err_bars:
        _label_bar(ax_err, rect, f"{rect.get_height():.2f} m", err_ymax, avoid_y=1.4)
    for rect in rate_bars:
        _label_bar(ax_rate, rect, f"{rect.get_height():.0f}%", 100.0)
    ax_err.set_xticks(x)
    ax_err.set_xticklabels([b[1] for b in buckets])
    ax_err.set_ylabel("Median Radial Depth Error |Δd| (m)")
    ax_err.set_title("(a) Front-Bumper Bias vs. View-Angle Offset")
    ax_err.spines["top"].set_visible(False)
    ax_err.spines["right"].set_visible(False)

    ax_rate.set_xticks(x)
    ax_rate.set_xticklabels([b[1] for b in buckets])
    ax_rate.set_ylabel("Within 1.4m Tolerance Rate (%)")
    ax_rate.set_ylim(0, 105)
    ax_rate.set_title("(b) |Δd| ≤ 1.4m Pass Rate by View Angle")
    ax_rate.spines["top"].set_visible(False)
    ax_rate.spines["right"].set_visible(False)

    fig.suptitle(
        f"Surface-to-Center Offset Ablation ({dataset_label})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=min(5, len(legend_handles)),
        frameon=True,
        fontsize=8.4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _draw_projected_3d_box(
    ax: plt.Axes,
    box_arr: np.ndarray,
    P2: np.ndarray,
    Tr: np.ndarray,
    color: str,
    linestyle: str = "-",
    linewidth: float = 1.6,
    label_text: str | None = None,
    img_hw: tuple[int, int] | None = None,
    placed_labels: list[tuple[float, float]] | None = None,
    view_xlim: tuple[float, float] | None = None,
    view_ylim: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    corners = box_to_3d_corners(box_arr)
    uv, depth = project_radar_to_image(corners, P2, Tr)
    if np.any(depth <= 0.2):
        return None
    for i, j in _BOX_EDGES:
        ax.plot(
            [uv[i, 0], uv[j, 0]],
            [uv[i, 1], uv[j, 1]],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            zorder=6,
        )
    # Highlight front face (corners 0, 1, 5, 4) with a subtle diagonal cross
    ax.plot(
        [uv[0, 0], uv[5, 0]],
        [uv[0, 1], uv[5, 1]],
        color=color,
        linestyle=linestyle,
        linewidth=0.95,
        alpha=0.75,
        zorder=6,
    )
    if label_text:
        x_lo, x_hi = view_xlim if view_xlim is not None else (0.0, float(img_hw[1] if img_hw else 1280))
        y_lo, y_hi = view_ylim if view_ylim is not None else (0.0, float(img_hw[0] if img_hw else 720))
        anchor_u = float(np.mean(uv[4:, 0]))
        anchor_v = float(np.min(uv[4:, 1]))
        top_u, top_v = anchor_u, anchor_v - 0.03 * max(((view_ylim[1] - view_ylim[0]) if view_ylim is not None else float(img_hw[0] if img_hw else 720)), 100.0)
        # Only draw label if box projects inside visible view
        if x_lo - 40.0 <= top_u <= x_hi + 40.0 and y_lo - 40.0 <= top_v <= y_hi + 40.0:
            span_u = max(x_hi - x_lo, 100.0)
            span_v = max(y_hi - y_lo, 100.0)
            if placed_labels is not None:
                top_u, top_v = _place_non_overlapping_pos(
                    top_u,
                    top_v,
                    placed_labels,
                    min_du=0.115 * span_u,
                    min_dv=0.052 * span_v,
                    u_bounds=(x_lo + 0.07 * span_u, x_hi - 0.07 * span_u),
                    v_bounds=(y_lo + 0.04 * span_v, y_hi - 0.03 * span_v),
                    v_step=-0.056 * span_v,
                )
            ax.annotate(
                label_text,
                xy=(anchor_u, anchor_v),
                xytext=(top_u, top_v),
                color="white",
                fontsize=7.2,
                fontweight="bold",
                ha="center",
                va="bottom",
                zorder=10,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.9, "shrinkA": 0, "shrinkB": 1},
                bbox={
                    "facecolor": "#0F172A",
                    "alpha": 0.85,
                    "edgecolor": color,
                    "linewidth": 0.85,
                    "pad": 1.6,
                },
            )
    return uv, depth


def _draw_bev_box(
    ax: plt.Axes,
    box_arr: np.ndarray,
    color: str,
    linestyle: str = "-",
    linewidth: float = 1.8,
    fill_alpha: float = 0.08,
    label_text: str | None = None,
    bev_x_lim: tuple[float, float] | None = None,
    bev_y_lim: tuple[float, float] | None = None,
    placed_labels: list[tuple[float, float]] | None = None,
) -> None:
    """Draw oriented BEV box in standard driving BEV view: horizontal = -Y (right), vertical = +X (forward).

    Note: Radar frame has +X forward, +Y left. Plotting (-Y) on x-axis and (+X) on y-axis
    makes +X point upward and +Y point left, matching front-camera left/right intuition.
    """
    corners = box_to_bev_corners(box_arr)  # (4, 2) [X, Y]
    poly_xy = np.column_stack([-corners[:, 1], corners[:, 0]])
    if fill_alpha > 0:
        poly = patches.Polygon(
            poly_xy,
            closed=True,
            edgecolor="none",
            facecolor=color,
            alpha=fill_alpha,
        )
        ax.add_patch(poly)
    border = patches.Polygon(
        poly_xy,
        closed=True,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
        linewidth=linewidth,
    )
    ax.add_patch(border)

    # Front-edge heading indicator from center to midpoint of front edge (corners 0 and 1)
    cx_plot = -float(box_arr[1])
    cy_plot = float(box_arr[0])
    front_mid = 0.5 * (poly_xy[0] + poly_xy[1])
    ax.plot(
        [cx_plot, front_mid[0]],
        [cy_plot, front_mid[1]],
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    if label_text:
        in_x = bev_y_lim is None or (bev_y_lim[0] + 1.0 <= cx_plot <= bev_y_lim[1] - 1.0)
        in_y = bev_x_lim is None or (bev_x_lim[0] + 1.0 <= cy_plot <= bev_x_lim[1] - 1.5)
        if in_x and in_y:
            side = -1.0 if cx_plot < 0.5 * (bev_y_lim[0] + bev_y_lim[1] if bev_y_lim is not None else 0.0) else 1.0
            lx, ly = cx_plot + side * 6.0, cy_plot + 1.0
            if placed_labels is not None and bev_x_lim is not None and bev_y_lim is not None:
                lx, ly = _place_non_overlapping_pos(
                    lx,
                    ly,
                    placed_labels,
                    min_du=5.4,
                    min_dv=2.5,
                    u_bounds=(bev_y_lim[0] + 3.0, bev_y_lim[1] - 3.0),
                    v_bounds=(bev_x_lim[0] + 1.5, bev_x_lim[1] - 2.0),
                    v_step=2.6,
                )
            ax.annotate(
                label_text,
                xy=(cx_plot, cy_plot),
                xytext=(lx, ly),
                color="white",
                fontsize=7.2,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=10,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.9, "shrinkA": 2, "shrinkB": 3},
                bbox={
                    "facecolor": "#0F172A",
                    "alpha": 0.85,
                    "edgecolor": color,
                    "linewidth": 0.75,
                    "pad": 1.2,
                },
            )


def plot_bev_and_projection(
    sample: FrameSample,
    predictions: Sequence[Box3D],
    output_path: str | Path,
    title: str | None = None,
    gt_boxes: np.ndarray | None = None,
    bev_x_lim: tuple[float, float] = (0.0, 55.0),
    bev_y_lim: tuple[float, float] = (-22.0, 22.0),
) -> Path:
    """Generate Signature Figure 3: Front Camera RGB 2D->3D Projection + BEV with velocity vectors."""
    _apply_academic_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_cam, ax_bev) = plt.subplots(
        1, 2, figsize=(13.8, 6.3), gridspec_kw={"width_ratios": [1.3, 0.85]}
    )

    # --- Left Panel: Front Camera RGB Projection ---
    img, img_loaded = _load_rgb_or_canvas(sample)
    img_h, img_w = int(img.shape[0]), int(img.shape[1])
    ax_cam.imshow(img)
    if not img_loaded:
        ax_cam.axhline(int(img_h * 0.45), color="#475569", linestyle=":", linewidth=0.8)

    # Project radar points colored by ego-compensated radial velocity V_r,abs
    pts = sample.radar_points
    vr_abs = None
    if pts.size > 0:
        from waitlift4d.radar.ego_velocity import compensate_radial_velocity, estimate_ego_velocity

        ego_res = estimate_ego_velocity(pts, planar_2d=True, max_iters=64, seed=42)
        vr_abs = compensate_radial_velocity(pts, ego_res.velocity_xyz)

    sc_cam = None
    if pts.size > 0 and vr_abs is not None:
        uv, depth = project_radar_to_image(pts[:, :3], sample.P2, sample.Tr_radar_to_cam)
        in_img = (
            (depth > 0.2)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < img_w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < img_h)
        )
        if np.any(in_img):
            sc_cam = ax_cam.scatter(
                uv[in_img, 0],
                uv[in_img, 1],
                c=vr_abs[in_img],
                cmap="coolwarm",
                vmin=-8.0,
                vmax=8.0,
                s=22,
                alpha=0.92,
                edgecolors="#0F172A",
                linewidths=0.35,
                zorder=4,
            )

    # Draw GT 3D boxes in camera
    gt_arr = gt_boxes if gt_boxes is not None else sample.gt_boxes_3d
    if gt_arr is not None and len(gt_arr) > 0:
        for i in range(len(gt_arr)):
            _draw_projected_3d_box(
                ax_cam,
                gt_arr[i],
                sample.P2,
                sample.Tr_radar_to_cam,
                color="#22C55E",
                linestyle="--",
                linewidth=1.7,
                img_hw=(img_h, img_w),
            )

    # Draw 2D detections + Predicted 3D wireframes (sorted far-to-near so nearer labels win)
    cam_placed: list[tuple[float, float]] = []
    sorted_preds = sorted(
        predictions,
        key=lambda b: math.hypot(b.center_xyz[0], b.center_xyz[1]),
        reverse=True,
    )
    for box in sorted_preds:
        if box.bbox_2d is not None:
            x1, y1, x2, y2 = box.bbox_2d
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=1.1,
                edgecolor=_PALETTE["sky"],
                facecolor="none",
                linestyle=":",
                alpha=0.88,
            )
            ax_cam.add_patch(rect)
        _draw_projected_3d_box(
            ax_cam,
            box3d_to_array(box),
            sample.P2,
            sample.Tr_radar_to_cam,
            color=_PALETTE["orange"],
            linestyle="-",
            linewidth=2.0,
            label_text=f"{box.label} ({box.num_points_accum}pt)",
            img_hw=(img_h, img_w),
            placed_labels=cam_placed,
        )

    ax_cam.set_xlim(0, img_w)
    ax_cam.set_ylim(img_h, 0)
    ax_cam.set_xlabel("Image u (px)")
    ax_cam.set_ylabel("Image v (px)")
    ax_cam.set_title("(a) Camera RGB Overlay: 2D Frustum + 4D Radar + 3D Boxes")
    ax_cam.grid(False)

    cam_legend = [
        patches.Patch(edgecolor="#22C55E", facecolor="none", linestyle="--", linewidth=1.7, label="GT 3D Box"),
        patches.Patch(edgecolor=_PALETTE["orange"], facecolor="none", linewidth=2.0, label="WaitLift-4D Pred 3D"),
        patches.Patch(edgecolor=_PALETTE["sky"], facecolor="none", linestyle=":", linewidth=1.2, label="2D Detector Frustum"),
    ]
    ax_cam.legend(
        handles=cam_legend,
        loc="upper left",
        facecolor="#0F172A",
        edgecolor="#475569",
        labelcolor="white",
        fontsize=8.2,
        framealpha=0.82,
    )

    # --- Right Panel: Bird's-Eye View (BEV) ---
    ax_bev.set_facecolor("#0F172A")
    ax_bev.plot(0.0, 0.0, marker="^", markersize=9, color="white", zorder=6)

    for r_ring in (15.0, 30.0, 50.0):
        theta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 100)
        ax_bev.plot(
            r_ring * np.sin(theta),
            r_ring * np.cos(theta),
            color="#334155",
            linestyle=":",
            linewidth=0.85,
        )
        if bev_x_lim[0] < r_ring < bev_x_lim[1]:
            ang = math.radians(-28.0)
            rx = float(np.clip(r_ring * math.sin(ang), bev_y_lim[0] + 1.5, bev_y_lim[1] - 4.0))
            ry = float(r_ring * math.cos(ang))
            ax_bev.text(rx, ry + 0.5, f"{int(r_ring)}m", color="#94A3B8", fontsize=7.5, zorder=2)

    sc_bev = None
    if pts.size > 0 and vr_abs is not None:
        sc_bev = ax_bev.scatter(
            -pts[:, 1],
            pts[:, 0],
            c=vr_abs,
            cmap="coolwarm",
            vmin=-8.0,
            vmax=8.0,
            s=16,
            alpha=0.88,
            zorder=3,
        )
        cbar = fig.colorbar(sc_bev, ax=ax_bev, fraction=0.046, pad=0.03)
        cbar.set_label("Ego-Compensated Radial Velocity V_r,abs (m/s)", fontsize=8.8)
    elif sc_cam is not None:
        cbar = fig.colorbar(sc_cam, ax=ax_bev, fraction=0.046, pad=0.03)
        cbar.set_label("Ego-Compensated Radial Velocity V_r,abs (m/s)", fontsize=8.8)

    if gt_arr is not None and len(gt_arr) > 0:
        for i in range(len(gt_arr)):
            _draw_bev_box(
                ax_bev,
                gt_arr[i],
                color="#22C55E",
                linestyle="--",
                linewidth=1.7,
                fill_alpha=0.08,
            )

    bev_placed: list[tuple[float, float]] = []
    for box in sorted_preds:
        arr = box3d_to_array(box)
        _draw_bev_box(
            ax_bev,
            arr,
            color=_PALETTE["orange"],
            linestyle="-",
            linewidth=1.9,
            fill_alpha=0.14,
            label_text=f"{box.label}",
            bev_x_lim=bev_x_lim,
            bev_y_lim=bev_y_lim,
            placed_labels=bev_placed,
        )
        if box.velocity_xy is not None:
            vx, vy = box.velocity_xy
            speed = math.hypot(vx, vy)
            if speed > 0.3:
                ax_bev.arrow(
                    -arr[1],
                    arr[0],
                    -vy * 0.6,
                    vx * 0.6,
                    head_width=0.75,
                    head_length=0.9,
                    fc="#38BDF8",
                    ec="#38BDF8",
                    linewidth=1.5,
                    length_includes_head=True,
                    zorder=5,
                )

    legend_handles = [
        patches.Patch(edgecolor="#22C55E", facecolor="none", linestyle="--", linewidth=1.7, label="GT 3D Box"),
        patches.Patch(edgecolor=_PALETTE["orange"], facecolor="none", linewidth=1.9, label="WaitLift-4D Pred"),
        plt.Line2D([0], [0], color="#38BDF8", lw=2, label="Fused Velocity Vector"),
        plt.Line2D([0], [0], marker="^", color="w", linestyle="none", markersize=7, label="Ego Radar"),
    ]
    ax_bev.legend(
        handles=legend_handles,
        loc="upper right",
        facecolor="#1E293B",
        edgecolor="#475569",
        labelcolor="white",
        fontsize=8.2,
    )
    ax_bev.set_xlim(bev_y_lim[0], bev_y_lim[1])
    ax_bev.set_ylim(bev_x_lim[0], bev_x_lim[1])
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.set_xlabel("Lateral -Y (m, Left ← 0 → Right)")
    ax_bev.set_ylabel("Forward +X (m)")
    ax_bev.set_title("(b) Bird's-Eye View (BEV) Boxes & Fused Velocity")
    ax_bev.grid(True, color="#1E293B", alpha=0.55)

    suptitle = title or f"WaitLift-4D Qualitative Lifting | Frame {sample.frame_id} (Seq {sample.seq_id})"
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _select_best_failure_case(
    bucket_key: str,
    cases: Sequence[Mapping[str, Any]],
    samples_by_frame: Mapping[str, FrameSample],
) -> Mapping[str, Any] | None:
    """Select the clearest visualizable failure case whose GT projects inside the camera image."""
    if not cases:
        return None

    def _case_rank(case: Mapping[str, Any]) -> tuple[int, int, int, float]:
        fid = str(case.get("frame_id", ""))
        sample = samples_by_frame.get(fid)
        if sample is None or case.get("gt_box") is None:
            return (0, 0, 0, 0.0)
        has_img = 1 if (sample.image_path and Path(sample.image_path).is_file()) else 0
        gt_arr = np.asarray(case["gt_box"], dtype=np.float64)
        corners = box_to_3d_corners(gt_arr)
        uv, depth = project_radar_to_image(corners, sample.P2, sample.Tr_radar_to_cam)
        img_h, img_w = sample.image_hw
        in_view = int(
            np.all(depth > 0.5)
            and np.any((uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h))
        )
        has_pred = 1 if case.get("pred_box") is not None else 0
        # For Far-Zero-Point prefer true 0-accum-point far targets; for others prefer matched pred_box
        if bucket_key == "Far-Zero-Point":
            zero_accum = 1 if int(case.get("num_points_accum", 1)) == 0 else 0
            score = _safe_float(case.get("range_gt"), 0.0)
            return (has_img, in_view, zero_accum, score)
        score = _safe_float(case.get("abs_delta_d"), 0.0) + 0.02 * _safe_float(
            case.get("orientation_err_deg"), 0.0
        )
        return (has_img, in_view, has_pred, score)

    return max(cases, key=_case_rank)


def _compute_camera_crop_bounds(
    uv_points: np.ndarray,
    img_w: int,
    img_h: int,
    min_crop_w: float = 480.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute aspect-matched contextual RGB crop around projected 3D box corners."""
    if uv_points.size == 0:
        return (0.0, float(img_w)), (0.0, float(img_h))

    u_min = float(np.min(uv_points[:, 0]))
    u_max = float(np.max(uv_points[:, 0]))
    v_min = float(np.min(uv_points[:, 1]))
    v_max = float(np.max(uv_points[:, 1]))

    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)
    bw = max(u_max - u_min, 30.0)
    bh = max(v_max - v_min, 30.0)

    aspect = max(float(img_w) / max(float(img_h), 1.0), 1.0)
    crop_w = min(float(img_w), max(min_crop_w, 3.6 * bw, 3.6 * bh * aspect))
    crop_h = min(float(img_h), crop_w / aspect)

    x0 = float(np.clip(cu - 0.5 * crop_w, 0.0, max(0.0, float(img_w) - crop_w)))
    y0 = float(np.clip(cv - 0.5 * crop_h, 0.0, max(0.0, float(img_h) - crop_h)))
    return (x0, x0 + crop_w), (y0, y0 + crop_h)


def plot_failure_gallery(
    samples_by_frame: Mapping[str, FrameSample],
    predictions_by_frame: Mapping[str, Sequence[Box3D]],
    failure_buckets: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: str | Path,
    dataset_label: str = "Synthetic",
) -> Path:
    """Generate a 2x2 diagnostic failure gallery with paired RGB Camera + Local BEV overlays."""
    _apply_academic_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bucket_order = [
        ("Static-Broadside", "Bucket 1: Static-Broadside (Unobservable Heading)"),
        ("Far-Zero-Point", "Bucket 2: Far-Range Zero-Point Target"),
        ("Turning-Smear", "Bucket 3: Ego-Turn Residual / Smearing"),
        ("Low-Speed-Heading", "Bucket 4: Low-Speed Heading Fallback"),
    ]

    fig = plt.figure(figsize=(16.5, 9.2))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.20, hspace=0.22)
    last_scatter = None

    for q_idx, (bucket_key, panel_title) in enumerate(bucket_order):
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[q_idx], width_ratios=[1.35, 1.0], wspace=0.28
        )
        ax_cam = fig.add_subplot(inner[0, 0])
        ax_bev = fig.add_subplot(inner[0, 1])
        ax_bev.set_facecolor("#0F172A")
        for _ax in (ax_cam, ax_bev):
            _ax.set_anchor("N")

        cases = list(failure_buckets.get(bucket_key, ()))
        case = _select_best_failure_case(bucket_key, cases, samples_by_frame)

        if case is None:
            ax_cam.set_facecolor("#0F172A")
            for a in (ax_cam, ax_bev):
                a.text(
                    0.5,
                    0.5,
                    f"0 cases triggered in\n{bucket_key}"
                    + ("\n(no frame exceeded\nturn-residual threshold)" if bucket_key == "Turning-Smear" else ""),
                    color="#94A3B8",
                    fontsize=9.5,
                    ha="center",
                    va="center",
                    transform=a.transAxes,
                )
                a.set_xticks([])
                a.set_yticks([])
            ax_cam.set_xlim(0.0, 4.0)
            ax_cam.set_ylim(3.0, 0.0)
            ax_cam.set_aspect("equal", adjustable="box")
            ax_bev.set_xlim(0.0, 1.0)
            ax_bev.set_ylim(0.0, 1.0)
            ax_bev.set_aspect("equal", adjustable="box")
            ax_cam.set_title(f"{panel_title}", fontsize=9.6, loc="left")
            ax_bev.set_title("Local BEV (±10 m)", fontsize=9.6)
            continue

        fid = str(case.get("frame_id", ""))
        sample = samples_by_frame.get(fid)
        gt_raw = case.get("gt_box")
        pred_raw = case.get("pred_box")

        if sample is not None and gt_raw is not None:
            gt_arr = np.asarray(gt_raw, dtype=np.float64)
            pred_arr = np.asarray(pred_raw, dtype=np.float64) if pred_raw is not None else None

            # --- Left subpanel: Real RGB image_2 overlay ---
            img, img_loaded = _load_rgb_or_canvas(sample)
            img_h, img_w = int(img.shape[0]), int(img.shape[1])
            ax_cam.imshow(img)
            if not img_loaded:
                ax_cam.axhline(int(img_h * 0.45), color="#475569", linestyle=":", linewidth=0.8)

            pts = sample.radar_points
            vr_abs_f = None
            if pts.size > 0:
                from waitlift4d.radar.ego_velocity import compensate_radial_velocity, estimate_ego_velocity

                ego_f = estimate_ego_velocity(pts, planar_2d=True, max_iters=64, seed=42)
                vr_abs_f = compensate_radial_velocity(pts, ego_f.velocity_xyz)
                uv_pts, depth_pts = project_radar_to_image(pts[:, :3], sample.P2, sample.Tr_radar_to_cam)
                in_img = (
                    (depth_pts > 0.2)
                    & (uv_pts[:, 0] >= 0)
                    & (uv_pts[:, 0] < img_w)
                    & (uv_pts[:, 1] >= 0)
                    & (uv_pts[:, 1] < img_h)
                )
                if np.any(in_img):
                    ax_cam.scatter(
                        uv_pts[in_img, 0],
                        uv_pts[in_img, 1],
                        c=vr_abs_f[in_img],
                        cmap="coolwarm",
                        vmin=-8.0,
                        vmax=8.0,
                        s=24,
                        alpha=0.92,
                        edgecolors="#0F172A",
                        linewidths=0.35,
                        zorder=4,
                    )

            uv_collect: list[np.ndarray] = []
            gt_proj = _draw_projected_3d_box(
                ax_cam,
                gt_arr,
                sample.P2,
                sample.Tr_radar_to_cam,
                color="#22C55E",
                linestyle="--",
                linewidth=2.0,
                img_hw=(img_h, img_w),
            )
            if gt_proj is not None:
                uv_collect.append(gt_proj[0])

            if pred_arr is not None:
                pred_proj = _draw_projected_3d_box(
                    ax_cam,
                    pred_arr,
                    sample.P2,
                    sample.Tr_radar_to_cam,
                    color=_PALETTE["red"],
                    linestyle="-",
                    linewidth=2.0,
                    img_hw=(img_h, img_w),
                )
                if pred_proj is not None:
                    uv_collect.append(pred_proj[0])

            if uv_collect:
                crop_xlim, crop_ylim = _compute_camera_crop_bounds(
                    np.vstack(uv_collect), img_w=img_w, img_h=img_h
                )
                ax_cam.set_xlim(crop_xlim[0], crop_xlim[1])
                ax_cam.set_ylim(crop_ylim[1], crop_ylim[0])
            else:
                ax_cam.set_xlim(0, img_w)
                ax_cam.set_ylim(img_h, 0)

            ax_cam.set_xlabel("Image u (px)", fontsize=8.8)
            ax_cam.set_ylabel("Image v (px)", fontsize=8.8)
            ax_cam.grid(False)

            reason = str(case.get("reason", bucket_key)).replace("|sin psi|", "|sinψ|")
            wrapped_reason = textwrap.fill(
                reason, width=40, break_long_words=False, break_on_hyphens=False
            )
            ax_cam.text(
                0.025,
                0.97,
                f"Frame {fid} (n={len(cases)} in bucket)\n{wrapped_reason}",
                transform=ax_cam.transAxes,
                fontsize=7.2,
                color="white",
                va="top",
                ha="left",
                zorder=12,
                clip_on=True,
                bbox={
                    "facecolor": "#0F172A",
                    "alpha": 0.86,
                    "edgecolor": _PALETTE["red"],
                    "linewidth": 1.0,
                    "pad": 3.0,
                },
            )

            # --- Right subpanel: Local BEV zoom ---
            cx_plot = -float(gt_arr[1])
            cy_plot = float(gt_arr[0])

            if pts.size > 0 and vr_abs_f is not None:
                last_scatter = ax_bev.scatter(
                    -pts[:, 1],
                    pts[:, 0],
                    c=vr_abs_f,
                    cmap="coolwarm",
                    vmin=-8.0,
                    vmax=8.0,
                    s=28,
                    alpha=0.9,
                    zorder=3,
                )

            _draw_bev_box(ax_bev, gt_arr, color="#22C55E", linestyle="--", linewidth=2.0, fill_alpha=0.12)
            if pred_arr is not None:
                _draw_bev_box(
                    ax_bev, pred_arr, color=_PALETTE["red"], linestyle="-", linewidth=2.0, fill_alpha=0.14
                )
            else:
                for p in predictions_by_frame.get(fid, ()):
                    _draw_bev_box(
                        ax_bev,
                        box3d_to_array(p),
                        color=_PALETTE["orange"],
                        linestyle=":",
                        linewidth=1.2,
                        fill_alpha=0.05,
                    )

            window = 10.0
            ax_bev.set_xlim(cx_plot - window, cx_plot + window)
            ax_bev.set_ylim(cy_plot - window, cy_plot + window)
            ax_bev.set_aspect("equal", adjustable="box")
            ax_bev.set_xlabel("Lateral -Y (m)", fontsize=8.8)
            ax_bev.set_ylabel("Forward +X (m)", fontsize=8.8)
            ax_bev.grid(True, color="#1E293B", alpha=0.6)

        ax_cam.set_title(f"{panel_title}", fontsize=9.8, loc="left")
        ax_bev.set_title("Local BEV (±10 m)", fontsize=9.8)

    # Shared figure-level legend and colorbar
    legend_handles = [
        patches.Patch(edgecolor="#22C55E", facecolor="none", linestyle="--", linewidth=2.0, label="GT 3D Box"),
        patches.Patch(edgecolor=_PALETTE["red"], facecolor="none", linewidth=2.0, label="Matched Pred 3D Box"),
        patches.Patch(edgecolor=_PALETTE["orange"], facecolor="none", linestyle=":", linewidth=1.4, label="Nearby Context Pred"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38BDF8", markeredgecolor="#0F172A", markersize=6.5, label="4D Radar Points (Color = V_r,abs)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.945),
        ncol=4,
        frameon=True,
        fontsize=8.8,
    )

    if last_scatter is not None:
        cax = fig.add_axes([0.935, 0.14, 0.014, 0.72])
        cbar = fig.colorbar(last_scatter, cax=cax)
        cbar.set_label("Ego-Compensated Radial Velocity V_r,abs (m/s)", fontsize=9.0)

    fig.suptitle(
        f"WaitLift-4D Failure Mode Analysis Gallery ({dataset_label})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.045, right=0.915, top=0.88, bottom=0.06)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_vlm_pareto(
    output_path: str | Path,
    points: Sequence[Mapping[str, Any]] | None = None,
    dataset_label: str = "TJ4DRadSet test (2,040 frames, W4_plus)",
) -> Path:
    """Generate Figure 5: Latency vs. mAP BEV-Off Pareto frontier across semantic priors."""
    _apply_academic_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    data = list(
        points
        if points is not None
        else [
            {"label": "Fallback\n(85.6%)", "latency_ms": 0.02, "map_bev": 10.21, "class_acc": 85.58, "color": _PALETTE["green"], "offset": (12, -16)},
            {"label": "CLIP ViT-B/32\n5-cls blind (60.3%)", "latency_ms": 2.88, "map_bev": 8.51, "class_acc": 60.27, "color": _PALETTE["gray"], "offset": (12, -10)},
            {"label": "CLIP ViT-B/32\n4-cls closed (71.4%)", "latency_ms": 12.97, "map_bev": 9.50, "class_acc": 71.43, "color": _PALETTE["sky"], "offset": (12, -14)},
            {"label": "CLIP ViT-B/32\n4-cls + prior (87.2%)", "latency_ms": 12.97, "map_bev": 10.50, "class_acc": 87.23, "color": _PALETTE["blue"], "offset": (12, 10)},
            {"label": "Qwen2.5-VL-7B\nDecoupled-Dims (90.1%)", "latency_ms": 808.6, "map_bev": 11.52, "class_acc": 90.14, "color": _PALETTE["orange"], "offset": (-118, -18)},
        ]
    )

    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for item in data:
        size = 110.0 + 4.8 * max(float(item["class_acc"]) - 50.0, 5.0)
        ax.scatter(
            float(item["latency_ms"]),
            float(item["map_bev"]),
            s=size,
            color=item["color"],
            edgecolors="#0F172A",
            linewidths=1.0,
            alpha=0.92,
            zorder=5,
        )
        dx, dy = item.get("offset", (10, 8))
        ax.annotate(
            str(item["label"]),
            xy=(float(item["latency_ms"]), float(item["map_bev"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#64748B", "linewidth": 0.8},
            zorder=6,
        )

    # Pareto frontier line connecting non-dominated points (Fallback -> CLIP+prior -> Qwen2.5-VL-7B)
    pareto_pts = sorted(
        [(float(d["latency_ms"]), float(d["map_bev"])) for d in data if "5-cls" not in d["label"] and "closed" not in d["label"]],
        key=lambda t: t[0],
    )
    if len(pareto_pts) >= 2:
        ax.plot(
            [p[0] for p in pareto_pts],
            [p[1] for p in pareto_pts],
            linestyle="--",
            color="#334155",
            linewidth=1.2,
            alpha=0.75,
            label="Pareto Frontier (W4_plus)",
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.01, 1800.0)
    ax.set_ylim(7.8, 12.2)
    ax.set_xlabel("Prior Latency (ms / object, log scale)")
    ax.set_ylabel("Official mAP BEV-Off @ 50 m (%)")
    ax.set_title(f"Semantic Prior Latency vs. Accuracy Pareto ({dataset_label})", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


__all__ = [
    "plot_sparsity_rescue",
    "plot_surface_offset_ablation",
    "plot_bev_and_projection",
    "plot_failure_gallery",
    "plot_vlm_pareto",
]
