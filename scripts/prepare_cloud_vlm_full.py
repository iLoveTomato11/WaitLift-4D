"""Export the FULL official 2,040-frame TJ4DRadSet test split for Cloud-GPU VLM Table 2.

Exports all tracked 2D detections across all 11 official test sequences (2,040 frames,
3,632 tracked objects) into `outputs/tj4d/vlm_full_test/` and creates a single
upload-ready zip archive `outputs/tj4d/vlm_full_test_pack.zip`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import zipfile
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from waitlift4d.data.tj4d import TJ4DDataset
from waitlift4d.detection.yolo_world_cache import YOLOWorldCache
from waitlift4d.types import project_radar_to_image, wrap_angle
from waitlift4d.vlm.base import _compute_cache_key


def _bbox_key(label_2d: str, bbox_xyxy: tuple[float, float, float, float]) -> str:
    x1, y1, x2, y2 = [round(float(v), 1) for v in bbox_xyxy]
    return f"{str(label_2d).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"


def _box_iou_2d(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def _project_box3d_to_bbox2d(
    box_7: np.ndarray,
    P2: np.ndarray,
    Tr_radar_to_cam: np.ndarray,
    image_hw: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    x, y, z, l, w, h, yaw = [float(v) for v in box_7]
    dx, dy, dz = l / 2.0, w / 2.0, h / 2.0
    corners_local = np.array(
        [
            [dx, dy, dz],
            [dx, -dy, dz],
            [-dx, -dy, dz],
            [-dx, dy, dz],
            [dx, dy, -dz],
            [dx, -dy, -dz],
            [-dx, -dy, -dz],
            [-dx, dy, -dz],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_radar = (R @ corners_local.T).T + np.array([x, y, z], dtype=np.float64)
    uv, depth = project_radar_to_image(corners_radar, P2, Tr_radar_to_cam)
    valid = depth > 0.5
    if not np.any(valid):
        return None
    uv_v = uv[valid]
    H, W = image_hw
    x1 = float(np.clip(np.min(uv_v[:, 0]), 0.0, W - 1.0))
    y1 = float(np.clip(np.min(uv_v[:, 1]), 0.0, H - 1.0))
    x2 = float(np.clip(np.max(uv_v[:, 0]), 0.0, W - 1.0))
    y2 = float(np.clip(np.max(uv_v[:, 1]), 0.0, H - 1.0))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


def _gt_facing_from_box(box_7: np.ndarray) -> str:
    x, y, _, _, _, _, yaw = [float(v) for v in box_7]
    phi_r = math.atan2(y, x)
    psi = wrap_angle(yaw - phi_r)
    if abs(math.sin(psi)) > 0.7:
        return "broadside"
    if math.cos(psi) >= 0.0:
        return "rear"
    return "front"


def _crop_object(img_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float], max_side: int = 320) -> np.ndarray:
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    ix1 = max(0, min(W - 1, int(math.floor(x1))))
    iy1 = max(0, min(H - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(W, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(H, int(math.ceil(y2))))
    crop = img_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return np.zeros((32, 32, 3), dtype=np.uint8)
    ch, cw = crop.shape[:2]
    longest = max(ch, cw)
    if longest > max_side:
        scale = max_side / float(longest)
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    return crop


def export_full_test_pack(
    dataset_root: Path,
    det_cache_path: Path,
    output_dir: Path,
    max_side: int = 320,
    build_zip: bool = True,
    split: str = "test",
) -> dict[str, Any]:
    ds = TJ4DDataset(root=dataset_root, split=split)
    dets_map = YOLOWorldCache.load(det_cache_path)

    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    test_seqs = ds.get_split_sequences(split)
    all_test_frame_ids: list[str] = []
    frames_with_dets: list[str] = []
    seq_counts: dict[str, int] = {}
    items: list[dict[str, Any]] = []
    total_crop_bytes = 0

    for seq_id in test_seqs:
        samples = ds.get_sequence_samples(seq_id)
        seq_counts[seq_id] = len(samples)
        for sample in samples:
            fid = str(sample.frame_id)
            all_test_frame_ids.append(fid)
            dets = dets_map.get(fid, [])
            if not dets:
                continue
            frames_with_dets.append(fid)

            img_bgr = cv2.imread(sample.image_path)
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read image: {sample.image_path}")

            pts = sample.radar_points
            uv = np.zeros((0, 2), dtype=np.float64)
            depth = np.zeros((0,), dtype=np.float64)
            if pts.shape[0] > 0:
                uv, depth = project_radar_to_image(pts[:, :3], sample.P2, sample.Tr_radar_to_cam)

            # Precompute GT 2D projected boxes for matching
            gt_proj: list[tuple[int, tuple[float, float, float, float]]] = []
            if sample.gt_boxes_3d is not None and len(sample.gt_boxes_3d) > 0:
                for gi, gbox in enumerate(sample.gt_boxes_3d):
                    b2 = _project_box3d_to_bbox2d(gbox, sample.P2, sample.Tr_radar_to_cam, sample.image_hw)
                    if b2 is not None:
                        gt_proj.append((gi, b2))

            for det_idx, det in enumerate(dets):
                item_id = f"{fid}_{det_idx:02d}"
                x1, y1, x2, y2 = [float(v) for v in det.bbox_xyxy]
                bw = max(x2 - x1, 1.0)
                bh = max(y2 - y1, 1.0)

                crop = _crop_object(img_bgr, (x1, y1, x2, y2), max_side=max_side)
                crop_rel = f"crops/{item_id}.png"
                crop_abs = output_dir / crop_rel
                cv2.imwrite(str(crop_abs), crop)
                total_crop_bytes += crop_abs.stat().st_size

                # Frustum radar stats
                if pts.shape[0] > 0:
                    in_f = (
                        (depth > 0.5)
                        & (uv[:, 0] >= x1)
                        & (uv[:, 0] <= x2)
                        & (uv[:, 1] >= y1)
                        & (uv[:, 1] <= y2)
                    )
                    fpts = pts[in_f]
                else:
                    fpts = np.zeros((0, 8), dtype=np.float32)

                if fpts.shape[0] > 0:
                    range_m = round(float(np.median(fpts[:, 4])), 2)
                    med_vr = round(float(np.median(fpts[:, 3])), 3)
                else:
                    range_m = 0.0
                    med_vr = 0.0

                radar_stats = {
                    "frame_id": fid,
                    "bbox_2d": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "aspect_ratio": round(bw / bh, 3),
                    "num_points": int(fpts.shape[0]),
                    "range_m": range_m,
                    "median_vr": med_vr,
                    "median_vr_abs": med_vr,
                }

                # Best GT match by 2D IoU >= 0.30
                gt_info = None
                best_iou = 0.30
                best_gi = -1
                for gi, gb2 in gt_proj:
                    iou = _box_iou_2d((x1, y1, x2, y2), gb2)
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                if best_gi >= 0 and sample.gt_boxes_3d is not None and sample.gt_labels is not None:
                    gbox = sample.gt_boxes_3d[best_gi]
                    gt_info = {
                        "canonical_class": str(sample.gt_labels[best_gi]),
                        "raw_label": str(sample.gt_labels[best_gi]),
                        "dims_lwh": [round(float(gbox[3]), 4), round(float(gbox[4]), 4), round(float(gbox[5]), 4)],
                        "facing": _gt_facing_from_box(gbox),
                        "box_3d_radar": [round(float(v), 4) for v in gbox],
                        "iou_2d": round(float(best_iou), 4),
                    }

                cache_key = _compute_cache_key("local_4bit", crop, det.label, radar_stats)
                items.append(
                    {
                        "item_id": item_id,
                        "frame_id": fid,
                        "seq_id": seq_id,
                        "det_idx": det_idx,
                        "track_id": det.track_id,
                        "label_2d": str(det.label),
                        "score_2d": round(float(det.score), 6),
                        "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                        "bbox_key": _bbox_key(det.label, (x1, y1, x2, y2)),
                        "crop_rel_path": crop_rel,
                        "crop_hw": [int(crop.shape[0]), int(crop.shape[1])],
                        "radar_stats": radar_stats,
                        "gt": gt_info,
                        "cache_key_local_4bit": cache_key,
                    }
                )

    manifest = {
        "schema_version": "1.1",
        "mode": f"full_{split}_split",
        "dataset_source": "TJ4DRadSet",
        "split": split,
        "num_frames": len(all_test_frame_ids),
        "num_frames_with_detections": len(frames_with_dets),
        "num_items": len(items),
        "total_crops_mb": round(total_crop_bytes / (1024.0 * 1024.0), 2),
        "sequences_covered": seq_counts,
        "all_test_frame_ids": all_test_frame_ids,
        "frame_ids": all_test_frame_ids,
        "items": items,
    }
    manifest_path = output_dir / "subset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    zip_path: Path | None = None
    if build_zip:
        arc_prefix = f"vlm_full_{split}"
        zip_path = output_dir.parent / f"{arc_prefix}_pack.zip"
        cloud_script = _REPO_ROOT / "scripts" / "run_cloud_vlm_table2.sh"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(manifest_path, arcname=f"{arc_prefix}/subset_manifest.json")
            readme_p = output_dir / "CLOUD_GPU_README.md"
            if readme_p.is_file():
                zf.write(readme_p, arcname=f"{arc_prefix}/CLOUD_GPU_README.md")
            if cloud_script.is_file():
                zf.write(cloud_script, arcname="run_cloud_vlm_table2.sh")
            for item in items:
                rel = item["crop_rel_path"]
                zf.write(output_dir / rel, arcname=f"{arc_prefix}/{rel}")

    return {
        "output_dir": str(output_dir),
        "num_frames": len(all_test_frame_ids),
        "num_frames_with_detections": len(frames_with_dets),
        "num_items": len(items),
        "total_crops_mb": manifest["total_crops_mb"],
        "zip_path": str(zip_path) if zip_path else None,
        "zip_mb": round(zip_path.stat().st_size / (1024.0 * 1024.0), 2) if zip_path else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export full 2,040-frame TJ4DRadSet test split for Cloud-GPU VLM.")
    parser.add_argument("--dataset-root", type=str, default="/path/to/TJ4DRadSet")
    parser.add_argument("--det-cache", type=str, default="outputs/tj4d/cache/detections_test.json")
    parser.add_argument("--output-dir", type=str, default="outputs/tj4d/vlm_full_test")
    parser.add_argument("--split", type=str, default="test", choices=["test", "train", "train_cal"])
    parser.add_argument("--max-side", type=int, default=320)
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args(argv)

    summary = export_full_test_pack(
        dataset_root=Path(args.dataset_root),
        det_cache_path=Path(args.det_cache),
        output_dir=Path(args.output_dir),
        max_side=args.max_side,
        build_zip=not args.no_zip,
        split=args.split,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
