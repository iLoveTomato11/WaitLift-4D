"""Exploratory Data Analysis (EDA) script for TJ4DRadSet or SyntheticRadarCameraDataset.

Checks calibration projection validity, ego-pose availability, zero-leakage splits,
and k=1 vs k=5 points_per_gt_box sparsity statistics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.data.synthetic import SyntheticRadarCameraDataset
from waitlift4d.data.tj4d import TJ4DDataset
from waitlift4d.types import FrameSample, project_radar_to_image


def _points_inside_box_mask(points_xyz: np.ndarray, box_7: np.ndarray, margin: float = 0.25) -> np.ndarray:
    """Boolean mask of Radar-frame points inside an oriented 3D box (with small margin)."""
    if points_xyz.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    x, y, z, l, w, h, yaw = [float(v) for v in box_7]
    rel = points_xyz[:, :3] - np.array([x, y, z], dtype=np.float64)
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = c * rel[:, 0] - s * rel[:, 1]
    ly = s * rel[:, 0] + c * rel[:, 1]
    lz = rel[:, 2]
    return (
        (np.abs(lx) <= l / 2.0 + margin)
        & (np.abs(ly) <= w / 2.0 + margin)
        & (np.abs(lz) <= h / 2.0 + margin)
    )


def run_eda(
    dataset: BaseRadarCameraDataset,
    output_dir: str | Path | None = None,
    window_k: int = 5,
) -> dict:
    """Compute EDA statistics for a BaseRadarCameraDataset."""
    train_cal_seqs = dataset.get_split_sequences("train_cal")
    test_seqs = dataset.get_split_sequences("test")
    assert_zero_split_leakage(train_cal_seqs, test_seqs)

    all_seqs = dataset.get_split_sequences("all")
    points_per_frame: list[int] = []
    valid_proj_rates: list[float] = []
    ego_pose_count = 0

    k1_counts: dict[str, list[int]] = {}
    kk_counts: dict[str, list[int]] = {}

    for seq_id in all_seqs:
        samples = dataset.get_sequence_samples(seq_id)
        # Track historical single-frame inside-box counts per track_id for causal window k
        track_history: dict[int, list[int]] = {}

        for sample in samples:
            pts = sample.radar_points
            points_per_frame.append(int(pts.shape[0]))
            if sample.ego_pose is not None:
                ego_pose_count += 1

            if pts.shape[0] > 0:
                uv, depth = project_radar_to_image(pts[:, :3], sample.P2, sample.Tr_radar_to_cam)
                H, W = sample.image_hw
                in_front = depth > 0.0
                if np.any(in_front):
                    in_img = (
                        in_front
                        & (uv[:, 0] >= 0.0)
                        & (uv[:, 0] < W)
                        & (uv[:, 1] >= 0.0)
                        & (uv[:, 1] < H)
                    )
                    valid_proj_rates.append(float(np.sum(in_img) / np.sum(in_front)))

            if sample.gt_boxes_3d is None or len(sample.gt_boxes_3d) == 0:
                continue

            labels = sample.gt_labels or ["Other"] * len(sample.gt_boxes_3d)
            track_ids = sample.gt_track_ids

            for i, box in enumerate(sample.gt_boxes_3d):
                cls = str(labels[i])
                n_k1 = int(np.sum(_points_inside_box_mask(pts[:, :3], box)))
                k1_counts.setdefault(cls, []).append(n_k1)

                if track_ids is not None:
                    tid = int(track_ids[i])
                    hist = track_history.setdefault(tid, [])
                    hist.append(n_k1)
                    n_kk = int(sum(hist[-window_k:]))
                else:
                    n_kk = n_k1
                kk_counts.setdefault(cls, []).append(n_kk)

    def _summarize_counts(counts_map: dict[str, list[int]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for cls, vals in sorted(counts_map.items()):
            arr = np.asarray(vals, dtype=np.float64)
            out[cls] = {
                "count": int(arr.size),
                "mean_pts": round(float(np.mean(arr)), 3) if arr.size else 0.0,
                "median_pts": round(float(np.median(arr)), 3) if arr.size else 0.0,
                "zero_point_rate": round(float(np.mean(arr == 0)), 4) if arr.size else 0.0,
            }
        return out

    summary = {
        "dataset_source": getattr(dataset, "source_name", type(dataset).__name__),
        "num_frames": len(dataset),
        "num_sequences_all": len(all_seqs),
        "num_sequences_train_cal": len(train_cal_seqs),
        "num_sequences_test": len(test_seqs),
        "zero_split_leakage_verified": True,
        "frames_with_ego_pose": ego_pose_count,
        "has_ego_pose": ego_pose_count > 0,
        "radar_points_per_frame": {
            "mean": round(float(np.mean(points_per_frame)), 2) if points_per_frame else 0.0,
            "median": round(float(np.median(points_per_frame)), 2) if points_per_frame else 0.0,
            "min": int(min(points_per_frame)) if points_per_frame else 0,
            "max": int(max(points_per_frame)) if points_per_frame else 0,
        },
        "mean_in_image_projection_rate": (
            round(float(np.mean(valid_proj_rates)), 4) if valid_proj_rates else 0.0
        ),
        "points_per_gt_box_k1": _summarize_counts(k1_counts),
        f"points_per_gt_box_k{window_k}": _summarize_counts(kk_counts),
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "eda_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        _save_eda_histogram(k1_counts, kk_counts, window_k, out_path / "eda_points_per_gt_box.png")

    return summary


def _save_eda_histogram(
    k1_counts: dict[str, list[int]],
    kk_counts: dict[str, list[int]],
    window_k: int,
    save_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    classes = sorted(set(k1_counts.keys()) | set(kk_counts.keys()))
    if not classes:
        return

    fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 3.2), squeeze=False)
    for ax, cls in zip(axes[0], classes):
        c1 = k1_counts.get(cls, [])
        ck = kk_counts.get(cls, [])
        max_val = max(max(c1, default=1), max(ck, default=1), 5)
        bins = np.linspace(0, max_val + 1, 16)
        ax.hist(c1, bins=bins, alpha=0.6, label="k=1 (single)")
        ax.hist(ck, bins=bins, alpha=0.6, label=f"k={window_k} (causal)")
        ax.set_title(cls)
        ax.set_xlabel("Points / GT Box")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    fig.suptitle("WaitLift-4D EDA: Radar Points per GT Box (k=1 vs Causal Window)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def _box_3d_corners_radar(box_7: np.ndarray) -> np.ndarray:
    """Compute 8 corners (8, 3) in Radar frame for box [x, y, z, l, w, h, yaw]."""
    x, y, z, l, w, h, yaw = [float(v) for v in box_7]
    hl, hw, hh = l / 2.0, w / 2.0, h / 2.0
    local = np.array(
        [
            [+hl, +hw, -hh],
            [+hl, -hw, -hh],
            [-hl, -hw, -hh],
            [-hl, +hw, -hh],
            [+hl, +hw, +hh],
            [+hl, -hw, +hh],
            [-hl, -hw, +hh],
            [-hl, +hw, +hh],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return local @ R.T + np.array([x, y, z], dtype=np.float64)


def render_calib_overlay(sample: FrameSample, save_path: Path) -> bool:
    """Render image_2 with projected 4D radar points and GT 3D box wireframes."""
    if not sample.image_path or not Path(sample.image_path).is_file():
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except Exception:
        return False

    img = np.asarray(Image.open(sample.image_path).convert("RGB"))
    H, W = img.shape[:2]

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=120)
    ax.imshow(img)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)

    # Project and plot 4D radar points colored by range (m)
    pts = sample.radar_points
    n_in_img = 0
    if pts.shape[0] > 0:
        uv, depth = project_radar_to_image(pts[:, :3], sample.P2, sample.Tr_radar_to_cam)
        mask = (
            (depth > 0.1)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < W)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < H)
        )
        n_in_img = int(np.sum(mask))
        if n_in_img > 0:
            sc = ax.scatter(
                uv[mask, 0],
                uv[mask, 1],
                c=depth[mask],
                cmap="turbo",
                vmin=0.0,
                vmax=70.0,
                s=14,
                alpha=0.85,
                edgecolors="black",
                linewidths=0.3,
                zorder=3,
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
            cbar.set_label("Radar Depth (m)", fontsize=9)

    # Draw GT 3D box wireframes
    cls_colors = {
        "Car": "#00FF66",
        "Truck": "#FF8800",
        "Cyclist": "#FFEE00",
        "Pedestrian": "#FF33CC",
        "Other": "#FFFFFF",
    }
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
        (4, 5), (5, 6), (6, 7), (7, 4),  # top
        (0, 4), (1, 5), (2, 6), (3, 7),  # vertical
    ]
    n_boxes = 0
    if sample.gt_boxes_3d is not None and len(sample.gt_boxes_3d) > 0:
        labels = sample.gt_labels or ["Other"] * len(sample.gt_boxes_3d)
        tids = sample.gt_track_ids
        for i, box in enumerate(sample.gt_boxes_3d):
            corners = _box_3d_corners_radar(box)
            uv_c, d_c = project_radar_to_image(corners, sample.P2, sample.Tr_radar_to_cam)
            if np.any(d_c <= 0.2):
                continue
            n_boxes += 1
            cls = str(labels[i])
            color = cls_colors.get(cls, "#FFFFFF")
            for a, b in edges:
                lw = 2.0 if (a in (0, 1, 4, 5) and b in (0, 1, 4, 5)) else 1.3
                ax.plot(
                    [uv_c[a, 0], uv_c[b, 0]],
                    [uv_c[a, 1], uv_c[b, 1]],
                    color=color,
                    linewidth=lw,
                    alpha=0.92,
                    zorder=4,
                )
            # Front-face diagonal cross to indicate heading
            ax.plot(
                [uv_c[0, 0], uv_c[5, 0]],
                [uv_c[0, 1], uv_c[5, 1]],
                color=color,
                linewidth=1.0,
                linestyle="--",
                alpha=0.8,
                zorder=4,
            )
            tag = f"{cls} #{tids[i]}" if (tids is not None and i < len(tids)) else cls
            top_u = float(np.clip(np.min(uv_c[:, 0]), 4.0, W - 80.0))
            top_v = float(np.clip(np.min(uv_c[:, 1]) - 6.0, 14.0, H - 10.0))
            ax.text(
                top_u,
                top_v,
                tag,
                color=color,
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "edgecolor": "none"},
                zorder=5,
            )

    ax.set_title(
        f"Calibration Sanity Overlay | seq={sample.seq_id} frame={sample.frame_id} | "
        f"radar_in_img={n_in_img}/{pts.shape[0]} | gt_boxes={n_boxes}",
        fontsize=11,
    )
    ax.axis("off")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return True


def render_test_calib_overlays(
    dataset: BaseRadarCameraDataset,
    output_dir: str | Path,
    num_overlays: int = 3,
    preferred_frame_ids: tuple[str, ...] = ("000000",),
) -> list[str]:
    """Render calibration sanity overlays on test frames from distinct sequences."""
    if num_overlays <= 0:
        return []

    out_path = Path(output_dir)
    test_seqs = dataset.get_split_sequences("test")
    chosen_samples: list[FrameSample] = []
    used_seqs: set[str] = set()

    # 1. Include any preferred frame IDs first (e.g. 000000)
    for pref_fid in preferred_frame_ids:
        if len(chosen_samples) >= num_overlays:
            break
        for seq_id in test_seqs:
            if seq_id in used_seqs:
                continue
            for idx in dataset.get_sequence_frames(seq_id):
                sample = dataset[idx]
                if sample.frame_id == pref_fid and sample.image_path and Path(sample.image_path).is_file():
                    chosen_samples.append(sample)
                    used_seqs.add(seq_id)
                    break
            if seq_id in used_seqs:
                break

    # 2. Pick remaining overlays from distinct test sequences with rich GT boxes + radar points
    remaining_seqs = [s for s in test_seqs if s not in used_seqs]
    if remaining_seqs and len(chosen_samples) < num_overlays:
        need = num_overlays - len(chosen_samples)
        # Spread across remaining test sequences deterministically
        pick_positions = np.linspace(0, len(remaining_seqs) - 1, need, dtype=int)
        for pos in pick_positions:
            seq_id = remaining_seqs[int(pos)]
            if seq_id in used_seqs:
                continue
            frame_idxs = dataset.get_sequence_frames(seq_id)
            if not frame_idxs:
                continue
            # Pick a mid-sequence frame with >= 2 GT boxes if available
            best_sample: FrameSample | None = None
            best_score = -1
            step = max(1, len(frame_idxs) // 10)
            for idx in frame_idxs[::step]:
                s = dataset[idx]
                if not s.image_path or not Path(s.image_path).is_file():
                    continue
                n_gt = len(s.gt_boxes_3d) if s.gt_boxes_3d is not None else 0
                score = n_gt * 100 + int(s.radar_points.shape[0])
                if score > best_score:
                    best_score = score
                    best_sample = s
            if best_sample is not None:
                chosen_samples.append(best_sample)
                used_seqs.add(seq_id)

    saved_paths: list[str] = []
    for sample in chosen_samples:
        save_file = out_path / f"calib_overlay_{sample.frame_id}.png"
        if render_calib_overlay(sample, save_file):
            saved_paths.append(str(save_file))
    return saved_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WaitLift-4D dataset EDA.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run EDA on SyntheticRadarCameraDataset.",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to local TJ4DRadSet KITTI-layout root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/eda",
        help="Directory to write eda_summary.json and histogram PNG.",
    )
    parser.add_argument(
        "--window-k",
        type=int,
        default=5,
        help="Causal accumulation window length for sparsity comparison.",
    )
    parser.add_argument(
        "--no-ego-pose",
        action="store_true",
        help="Disable synthetic ego_pose to simulate ego-pose-free datasets.",
    )
    parser.add_argument(
        "--num-overlays",
        type=int,
        default=3,
        help="Number of calibration projection sanity overlay PNGs to render (if images exist).",
    )
    args = parser.parse_args(argv)

    if args.dataset_root:
        dataset: BaseRadarCameraDataset = TJ4DDataset(root=args.dataset_root, split="all")
    else:
        dataset = SyntheticRadarCameraDataset(
            split="all",
            include_ego_pose=not args.no_ego_pose,
        )

    summary = run_eda(dataset, output_dir=args.output_dir, window_k=args.window_k)
    overlay_paths = render_test_calib_overlays(
        dataset,
        output_dir=args.output_dir,
        num_overlays=args.num_overlays,
    )
    if overlay_paths:
        summary["calib_overlay_paths"] = overlay_paths
        out_summary = Path(args.output_dir) / "eda_summary.json"
        if out_summary.is_file():
            out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
