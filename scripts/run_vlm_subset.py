"""Run VLM prior subset benchmark and export Table 2 (JSON + Markdown).

Compares `DeterministicFallbackProvider` against optional pluggable VLM providers
(`openai_compatible`, `gemini`, `local_4bit`) on a sampled subset of objects,
recording latency, cache hit/miss counts, fallback rates, class accuracy,
3D dimension MAE, and facing-hint accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

# Ensure src/ layout is importable even before editable install completes
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from waitlift4d.detection.tracker import compute_iou_matrix
from waitlift4d.detection.yolo_world_cache import YOLOWorldCache
from waitlift4d.types import (
    Detection2D,
    FrameSample,
    canonicalize_label,
    project_radar_to_image,
    wrap_angle,
)
from waitlift4d.vlm.base import BaseVLMProvider, CachedVLMProvider, build_vlm_provider


def _gt_box_to_2d_bbox(
    gt_box: np.ndarray,
    P2: np.ndarray,
    Tr_radar_to_cam: np.ndarray,
    image_hw: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Project an oriented 3D GT box [x, y, z, l, w, h, yaw] into a 2D xyxy image box."""
    x, y, z, l, w, h, yaw = [float(v) for v in gt_box[:7]]
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    corners_local = np.array(
        [
            [hl, hw, hh],
            [hl, -hw, hh],
            [-hl, -hw, hh],
            [-hl, hw, hh],
            [hl, hw, -hh],
            [hl, -hw, -hh],
            [-hl, -hw, -hh],
            [-hl, hw, -hh],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_radar = corners_local @ rot.T + np.array([x, y, z], dtype=np.float64)
    uv, depth = project_radar_to_image(corners_radar, P2, Tr_radar_to_cam)
    valid = (depth > 0.2) & np.all(np.isfinite(uv), axis=1)
    if np.count_nonzero(valid) < 2:
        return None
    u = uv[valid, 0]
    v = uv[valid, 1]
    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    x1 = float(np.clip(np.min(u), 0.0, img_w - 1.0))
    y1 = float(np.clip(np.min(v), 0.0, img_h - 1.0))
    x2 = float(np.clip(np.max(u), 0.0, img_w - 1.0))
    y2 = float(np.clip(np.max(v), 0.0, img_h - 1.0))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


def _gt_facing_bucket(gt_box: np.ndarray) -> str:
    """Compute ground-truth coarse facing bucket ('rear', 'front', 'broadside') in Radar frame."""
    x, y = float(gt_box[0]), float(gt_box[1])
    yaw = float(gt_box[6])
    ray_angle = float(np.arctan2(y, x))
    psi = wrap_angle(yaw - ray_angle)
    if abs(np.sin(psi)) > 0.7:
        return "broadside"
    return "rear" if np.cos(psi) >= 0.0 else "front"


def _make_crop(sample: FrameSample, bbox_xyxy: tuple[float, float, float, float]) -> np.ndarray:
    """Extract BGR crop from sample image if present on disk, else build aspect-matched canvas."""
    x1, y1, x2, y2 = bbox_xyxy
    w = max(8, int(round(x2 - x1)))
    h = max(8, int(round(y2 - y1)))

    if sample.image_path and Path(sample.image_path).exists():
        with Image.open(sample.image_path) as im:
            img = np.asarray(im.convert("RGB"))[:, :, ::-1]
        if img is not None and img.size > 0:
            ih, iw = img.shape[:2]
            cx1 = int(np.clip(np.floor(x1), 0, iw - 1))
            cy1 = int(np.clip(np.floor(y1), 0, ih - 1))
            cx2 = int(np.clip(np.ceil(x2), cx1 + 1, iw))
            cy2 = int(np.clip(np.ceil(y2), cy1 + 1, ih))
            crop = img[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                return crop

    # Cap synthetic canvas while preserving exact aspect ratio for deterministic hashing & speed
    scale = min(1.0, 96.0 / float(max(w, h)))
    cw = max(8, int(round(w * scale)))
    ch = max(8, int(round(h * scale)))
    canvas = np.full((ch, cw, 3), 120, dtype=np.uint8)
    return canvas


def _extract_radar_stats(
    sample: FrameSample,
    bbox_xyxy: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Summarize 4D radar points projecting into `bbox_xyxy`."""
    x1, y1, x2, y2 = bbox_xyxy
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    stats: dict[str, Any] = {
        "frame_id": str(sample.frame_id),
        "bbox_2d": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
        "aspect_ratio": round(float(w / h), 3),
        "num_points": 0,
    }

    pts = np.asarray(sample.radar_points, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[0] > 0 and pts.shape[1] >= 4:
        uv, depth = project_radar_to_image(pts[:, :3], sample.P2, sample.Tr_radar_to_cam)
        in_box = (
            (depth > 0.5)
            & np.isfinite(uv[:, 0])
            & np.isfinite(uv[:, 1])
            & (uv[:, 0] >= x1)
            & (uv[:, 0] <= x2)
            & (uv[:, 1] >= y1)
            & (uv[:, 1] <= y2)
        )
        sub = pts[in_box]
        stats["num_points"] = int(sub.shape[0])
        if sub.shape[0] > 0:
            ranges = np.linalg.norm(sub[:, :3], axis=1)
            stats["range_m"] = round(float(np.median(ranges)), 2)
            stats["median_vr"] = round(float(np.median(sub[:, 3])), 3)
    return stats


def _collect_subset_items(
    dataset: Any,
    synthetic: bool,
    det_cache_path: str | Path | None,
    max_frames: int,
    max_boxes: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Collect a deterministic subset of (crop, label_2d, radar_stats, optional GT) items."""
    det_cache: YOLOWorldCache | None = None
    if det_cache_path is not None and Path(det_cache_path).exists():
        det_cache = YOLOWorldCache(cache_path=det_cache_path)

    synth_det_fn = None
    if synthetic and det_cache is None:
        from waitlift4d.data.synthetic import generate_synthetic_detections

        synth_det_fn = generate_synthetic_detections

    items: list[dict[str, Any]] = []
    num_frames = min(len(dataset), int(max_frames))

    for idx in range(num_frames):
        if len(items) >= max_boxes:
            break
        sample: FrameSample = dataset[idx]
        if det_cache is not None and det_cache.has_frame(sample.frame_id):
            dets = det_cache.get(sample.frame_id)
        elif synth_det_fn is not None:
            dets = synth_det_fn(sample, noise_px=2.0, seed=seed + idx)
        elif sample.gt_boxes_3d is not None and sample.gt_labels is not None:
            dets = []
            for box, lbl in zip(sample.gt_boxes_3d, sample.gt_labels):
                b2d = _gt_box_to_2d_bbox(box, sample.P2, sample.Tr_radar_to_cam, sample.image_hw)
                if b2d is not None:
                    dets.append(Detection2D(bbox_xyxy=b2d, score=1.0, label=str(lbl)))
        else:
            dets = []

        # Precompute GT 2D projections for matching
        gt_2d: list[tuple[int, tuple[float, float, float, float]]] = []
        if sample.gt_boxes_3d is not None and sample.gt_labels is not None:
            for g_idx, g_box in enumerate(sample.gt_boxes_3d):
                b2d = _gt_box_to_2d_bbox(g_box, sample.P2, sample.Tr_radar_to_cam, sample.image_hw)
                if b2d is not None:
                    gt_2d.append((g_idx, b2d))

        gt_box_arr = (
            np.array([b for _, b in gt_2d], dtype=np.float64)
            if gt_2d
            else np.zeros((0, 4), dtype=np.float64)
        )

        for det in dets:
            if len(items) >= max_boxes:
                break
            gt_info: dict[str, Any] | None = None
            if gt_box_arr.shape[0] > 0 and sample.gt_boxes_3d is not None and sample.gt_labels is not None:
                iou_row = compute_iou_matrix(
                    np.array([det.bbox_xyxy], dtype=np.float64), gt_box_arr
                )[0]
                best_pos = int(np.argmax(iou_row))
                if float(iou_row[best_pos]) >= 0.25:
                    g_idx = gt_2d[best_pos][0]
                    g_box = sample.gt_boxes_3d[g_idx]
                    gt_info = {
                        "canonical_class": canonicalize_label(sample.gt_labels[g_idx]),
                        "dims_lwh": [float(g_box[3]), float(g_box[4]), float(g_box[5])],
                        "facing": _gt_facing_bucket(g_box),
                    }

            items.append(
                {
                    "frame_id": str(sample.frame_id),
                    "label_2d": str(det.label),
                    "crop_bgr": _make_crop(sample, det.bbox_xyxy),
                    "radar_stats": _extract_radar_stats(sample, det.bbox_xyxy),
                    "gt": gt_info,
                }
            )

    return items


def _evaluate_provider(
    provider_label: str,
    provider: BaseVLMProvider,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run a single VLM provider over subset items and compute Table 2 metrics."""
    latencies_ms: list[float] = []
    fallback_count = 0
    cls_correct = 0
    cls_total = 0
    dim_errors: list[float] = []
    facing_correct = 0
    facing_known = 0
    facing_total = 0

    try:
        for item in items:
            t0 = time.perf_counter()
            prior = provider.get_object_prior(
                item["crop_bgr"], item["label_2d"], item["radar_stats"]
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            if ":fallback" in prior.provider_name:
                fallback_count += 1

            gt = item.get("gt")
            if gt is not None:
                cls_total += 1
                if prior.canonical_class == gt["canonical_class"]:
                    cls_correct += 1

                gt_dims = np.asarray(gt["dims_lwh"], dtype=np.float64)
                pred_dims = np.asarray(prior.dims_lwh, dtype=np.float64)
                dim_errors.append(float(np.mean(np.abs(pred_dims - gt_dims))))

                if gt["canonical_class"] != "Pedestrian":
                    facing_total += 1
                    if prior.facing_hint != "unknown":
                        facing_known += 1
                        if prior.facing_hint == gt["facing"]:
                            facing_correct += 1
    finally:
        provider.unload()

    n = len(items)
    cache_hits = getattr(provider, "cache_hits", 0)
    cache_misses = getattr(provider, "cache_misses", n)

    if n == 0:
        status = "empty_subset"
    elif fallback_count == n and provider_label != "deterministic_fallback":
        status = "fallback_triggered"
    elif fallback_count > 0:
        status = "partial_fallback"
    else:
        status = "active"

    return {
        "provider": provider_label,
        "status": status,
        "num_boxes": n,
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 4),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 4),
        "fallback_rate": round(float(fallback_count / n) if n > 0 else 0.0, 4),
        "cache_hits": int(cache_hits),
        "cache_misses": int(cache_misses),
        "class_accuracy": round(float(cls_correct / cls_total), 4) if cls_total > 0 else None,
        "dim_mae_m": round(float(np.mean(dim_errors)), 4) if dim_errors else None,
        "facing_accuracy_known": (
            round(float(facing_correct / facing_known), 4) if facing_known > 0 else None
        ),
        "facing_coverage": (
            round(float(facing_known / facing_total), 4) if facing_total > 0 else None
        ),
    }


def format_table2_markdown(report: dict[str, Any]) -> str:
    """Render Table 2 VLM subset report as publication-ready Markdown."""
    meta = report["metadata"]
    rows = report["rows"]
    lines = [
        f"## Table 2: VLM Semantic & Geometric Prior Subset Comparison ({meta['dataset_source']})",
        "",
        f"- **Dataset Source**: `{meta['dataset_source']}` (split: `{meta['split']}`)",
        f"- **Subset Size**: {meta['num_boxes']} objects across up to {meta['max_frames']} frames",
        "- **Note**: Providers without API keys or sufficient GPU VRAM cleanly fall back to "
        "`DeterministicFallbackProvider` and are explicitly flagged via `Status` and `Fallback Rate`.",
        "",
        "| Provider | Status | Boxes | Mean Lat (ms) | Fallback Rate | Class Acc | Dim MAE (m) | Facing Acc (known) | Facing Cov | Cache H/M |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _fmt(val: float | None, pct: bool = False) -> str:
        if val is None:
            return "N/A"
        return f"{val * 100.0:.1f}%" if pct else f"{val:.3f}"

    for r in rows:
        lines.append(
            f"| `{r['provider']}` | {r['status']} | {r['num_boxes']} | "
            f"{r['mean_latency_ms']:.3f} | {r['fallback_rate'] * 100.0:.1f}% | "
            f"{_fmt(r['class_accuracy'], pct=True)} | {_fmt(r['dim_mae_m'])} | "
            f"{_fmt(r['facing_accuracy_known'], pct=True)} | {_fmt(r['facing_coverage'], pct=True)} | "
            f"{r['cache_hits']}/{r['cache_misses']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_vlm_subset_benchmark(
    output_dir: str | Path = "outputs/tables",
    synthetic: bool = False,
    dataset_root: str | Path | None = None,
    split: str = "test",
    vlm_config: str | Path | dict[str, Any] | None = None,
    providers: list[str] | None = None,
    det_cache_path: str | Path | None = None,
    cache_dir: str | Path | None = "outputs/cache/vlm",
    max_frames: int = 50,
    max_boxes: int = 100,
    seed: int = 42,
    dataset: Any | None = None,
    provider_instances: dict[str, BaseVLMProvider] | None = None,
) -> dict[str, Any]:
    """Execute Table 2 VLM prior subset benchmark and write JSON + Markdown artifacts."""
    if dataset is not None:
        ds = dataset
        source_name = getattr(ds, "source_name", "Synthetic" if synthetic else type(ds).__name__)
    elif synthetic:
        from waitlift4d.data.synthetic import SyntheticRadarCameraDataset

        try:
            ds = SyntheticRadarCameraDataset(split=split, seed=seed)
        except TypeError:
            try:
                ds = SyntheticRadarCameraDataset(split=split)
            except TypeError:
                ds = SyntheticRadarCameraDataset()
        source_name = getattr(ds, "source_name", "Synthetic")
    else:
        if not dataset_root:
            raise ValueError("Specify either --synthetic or --dataset-root <path>.")
        from waitlift4d.data.tj4d import TJ4DDataset

        try:
            ds = TJ4DDataset(root=str(dataset_root), split=split)
        except TypeError:
            ds = TJ4DDataset(str(dataset_root), split=split)
        source_name = getattr(ds, "source_name", "TJ4DRadSet")

    items = _collect_subset_items(
        dataset=ds,
        synthetic=synthetic,
        det_cache_path=det_cache_path,
        max_frames=max_frames,
        max_boxes=max_boxes,
        seed=seed,
    )

    base_cfg: dict[str, Any] = {}
    if isinstance(vlm_config, dict):
        base_cfg = dict(vlm_config)
    elif isinstance(vlm_config, (str, Path)) and Path(vlm_config).exists():
        import yaml

        with Path(vlm_config).open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if isinstance(loaded, dict):
            base_cfg = loaded

    eval_providers: list[tuple[str, BaseVLMProvider]] = []
    if provider_instances is not None:
        for name, inst in provider_instances.items():
            eval_providers.append((name, inst))
    else:
        provider_names = providers or ["deterministic_fallback"]
        for raw_name in provider_names:
            pname = raw_name.strip()
            if not pname:
                continue
            cfg = dict(base_cfg)
            cfg["provider"] = pname
            cfg["autosave"] = False
            if cache_dir is not None:
                cfg["cache_path"] = str(Path(cache_dir) / f"{pname}_priors.json")
            else:
                cfg.pop("cache_path", None)
                cfg.pop("cache", None)
                cfg["use_cache"] = False
            inst = build_vlm_provider(cfg)
            eval_providers.append((pname, inst))

    rows = [_evaluate_provider(name, inst, items) for name, inst in eval_providers]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "table2_vlm_subset.json"
    md_path = out_dir / "table2_vlm_subset.md"

    report = {
        "metadata": {
            "dataset_source": source_name,
            "max_boxes": int(max_boxes),
            "max_frames": int(max_frames),
            "num_boxes": len(items),
            "split": split,
            "table": "Table 2 (VLM Subset Prior Benchmark)",
        },
        "outputs": {
            "json_path": str(json_path),
            "markdown_path": str(md_path),
        },
        "rows": rows,
    }

    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_text = format_table2_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run WaitLift-4D Table 2 VLM prior subset benchmark (JSON + Markdown)."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on SyntheticRadarCameraDataset on pure CPU.",
    )
    mode_group.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to local TJ4DRadSet root directory.",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split (default: test).")
    parser.add_argument("--vlm-config", type=str, default="configs/vlm.yaml", help="Optional VLM YAML.")
    parser.add_argument(
        "--providers",
        type=str,
        default="deterministic_fallback",
        help="Comma-separated provider names (e.g. deterministic_fallback,openai_compatible).",
    )
    parser.add_argument("--det-cache", type=str, default=None, help="Optional YOLO-World JSON cache.")
    parser.add_argument("--cache-dir", type=str, default="outputs/cache/vlm", help="VLM disk cache dir.")
    parser.add_argument("--output-dir", type=str, default="outputs/tables", help="Table 2 output dir.")
    parser.add_argument("--max-frames", type=int, default=50, help="Max frames to sample.")
    parser.add_argument("--max-boxes", type=int, default=100, help="Max 2D boxes to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    provider_list = [p.strip() for p in args.providers.split(",") if p.strip()]
    report = run_vlm_subset_benchmark(
        output_dir=args.output_dir,
        synthetic=args.synthetic,
        dataset_root=args.dataset_root,
        split=args.split,
        vlm_config=args.vlm_config,
        providers=provider_list,
        det_cache_path=args.det_cache,
        cache_dir=args.cache_dir,
        max_frames=args.max_frames,
        max_boxes=args.max_boxes,
        seed=args.seed,
    )
    meta = report["metadata"]
    outs = report["outputs"]
    print(
        f"[run_vlm_subset] source={meta['dataset_source']} boxes={meta['num_boxes']} "
        f"providers={len(report['rows'])} -> {outs['json_path']} & {outs['markdown_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
