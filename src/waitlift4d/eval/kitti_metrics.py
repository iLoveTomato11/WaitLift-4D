"""Pure-NumPy rotated BEV/3D IoU, official KITTI/TJ4DRadSet R40 AP, and KITTI label_2 export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from waitlift4d.types import (
    Box3D,
    FrameSample,
    canonicalize_label,
    project_radar_to_image,
    wrap_angle,
)

CANONICAL_EVAL_CLASSES: tuple[str, ...] = ("Car", "Truck", "Cyclist", "Pedestrian")
OFFICIAL_CLASS_IOU_THRESHOLDS: dict[str, float] = {
    "Car": 0.50,
    "Truck": 0.50,
    "Cyclist": 0.50,
    "Pedestrian": 0.25,
}
DEFAULT_RANGES: tuple[float, ...] = (50.0, 70.0)
DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = (0.50, 0.25)

_EPS = 1e-12


def _extract_bev_params(box: np.ndarray | Sequence[float]) -> tuple[float, float, float, float, float]:
    """Return (x, y, l, w, yaw) from a 7-element [x,y,z,l,w,h,yaw] or 5-element [x,y,l,w,yaw] box."""
    arr = np.asarray(box, dtype=np.float64).ravel()
    if arr.size == 7:
        return float(arr[0]), float(arr[1]), float(arr[3]), float(arr[4]), float(arr[6])
    if arr.size == 5:
        return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4])
    raise ValueError(f"Expected 7- or 5-element box, got shape {arr.shape}")


def box_to_bev_corners(box: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute counter-clockwise BEV corners (4, 2) in Radar XY plane."""
    x, y, l, w, yaw = _extract_bev_params(box)
    hl = 0.5 * l
    hw = 0.5 * w
    # Counter-clockwise order: front-right, front-left, rear-left, rear-right
    local = np.array(
        [
            [hl, -hw],
            [hl, hw],
            [-hl, hw],
            [-hl, -hw],
        ],
        dtype=np.float64,
    )
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y], dtype=np.float64)


def box_to_3d_corners(box: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute 8 corners (8, 3) of a 3D Radar-frame box [x, y, z, l, w, h, yaw].

    First 4 corners are bottom face (z - h/2), next 4 are top face (z + h/2),
    each in CCW order: front-right, front-left, rear-left, rear-right.
    """
    arr = np.asarray(box, dtype=np.float64).ravel()
    if arr.size != 7:
        raise ValueError(f"Expected 7-element 3D box, got {arr.size}")
    x, y, z, l, w, h, yaw = (float(v) for v in arr)
    bev = box_to_bev_corners(arr)
    z_bot = np.full((4, 1), z - 0.5 * h, dtype=np.float64)
    z_top = np.full((4, 1), z + 0.5 * h, dtype=np.float64)
    bot = np.concatenate([bev, z_bot], axis=1)
    top = np.concatenate([bev, z_top], axis=1)
    return np.concatenate([bot, top], axis=0)


def box3d_to_array(box: Box3D) -> np.ndarray:
    """Convert a Box3D dataclass to a float64 (7,) array [x, y, z, l, w, h, yaw_rad]."""
    return np.array(
        [
            box.center_xyz[0],
            box.center_xyz[1],
            box.center_xyz[2],
            box.dims_lwh[0],
            box.dims_lwh[1],
            box.dims_lwh[2],
            box.yaw_rad,
        ],
        dtype=np.float64,
    )


def polygon_area(poly: np.ndarray) -> float:
    """Compute area of a 2D polygon using the Shoelace formula."""
    if poly.shape[0] < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_polygon_sutherland_hodgman(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Clip a 2D polygon against a CCW convex clipping polygon using Sutherland-Hodgman."""
    output = [subject[i] for i in range(subject.shape[0])]
    n_clip = clip.shape[0]

    for i in range(n_clip):
        if not output:
            return np.zeros((0, 2), dtype=np.float64)
        e1 = clip[i]
        e2 = clip[(i + 1) % n_clip]
        ex = float(e2[0] - e1[0])
        ey = float(e2[1] - e1[1])

        input_list = output
        output = []
        s = input_list[-1]
        s_cross = ex * (float(s[1]) - float(e1[1])) - ey * (float(s[0]) - float(e1[0]))
        s_inside = s_cross >= -_EPS

        for e in input_list:
            e_cross = ex * (float(e[1]) - float(e1[1])) - ey * (float(e[0]) - float(e1[0]))
            e_inside = e_cross >= -_EPS

            if e_inside:
                if not s_inside:
                    denom = s_cross - e_cross
                    if abs(denom) > _EPS:
                        t = s_cross / denom
                        inter = s + t * (e - s)
                        output.append(inter)
                output.append(e)
            elif s_inside:
                denom = s_cross - e_cross
                if abs(denom) > _EPS:
                    t = s_cross / denom
                    inter = s + t * (e - s)
                    output.append(inter)

            s = e
            s_cross = e_cross
            s_inside = e_inside

    if len(output) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(output, dtype=np.float64)


def intersection_area_bev(
    box_a: np.ndarray | Sequence[float],
    box_b: np.ndarray | Sequence[float],
) -> float:
    """Compute exact rotated 2D BEV intersection area between two oriented rectangles."""
    _, _, l_a, w_a, _ = _extract_bev_params(box_a)
    _, _, l_b, w_b, _ = _extract_bev_params(box_b)
    if l_a <= 0.0 or w_a <= 0.0 or l_b <= 0.0 or w_b <= 0.0:
        return 0.0

    corners_a = box_to_bev_corners(box_a)
    corners_b = box_to_bev_corners(box_b)

    # Fast AABB rejection
    if (
        corners_a[:, 0].max() <= corners_b[:, 0].min() + _EPS
        or corners_b[:, 0].max() <= corners_a[:, 0].min() + _EPS
        or corners_a[:, 1].max() <= corners_b[:, 1].min() + _EPS
        or corners_b[:, 1].max() <= corners_a[:, 1].min() + _EPS
    ):
        return 0.0

    clipped = clip_polygon_sutherland_hodgman(corners_a, corners_b)
    return polygon_area(clipped)


def iou_bev_single(
    box_a: np.ndarray | Sequence[float],
    box_b: np.ndarray | Sequence[float],
) -> float:
    """Compute exact rotated BEV IoU for a pair of boxes ([x,y,z,l,w,h,yaw] or [x,y,l,w,yaw])."""
    _, _, l_a, w_a, _ = _extract_bev_params(box_a)
    _, _, l_b, w_b, _ = _extract_bev_params(box_b)
    area_a = l_a * w_a
    area_b = l_b * w_b
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter = intersection_area_bev(box_a, box_b)
    union = area_a + area_b - inter
    if union <= _EPS:
        return 0.0
    return float(max(0.0, min(1.0, inter / union)))


def iou_bev_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise rotated BEV IoU matrix of shape (M, N)."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.ndim == 1 and a.size > 0:
        a = a.reshape(1, -1)
    if b.ndim == 1 and b.size > 0:
        b = b.reshape(1, -1)
    m = a.shape[0] if a.size > 0 else 0
    n = b.shape[0] if b.size > 0 else 0
    out = np.zeros((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return out

    # Precompute BEV corners and AABBs
    corners_a = [box_to_bev_corners(a[i]) for i in range(m)]
    corners_b = [box_to_bev_corners(b[j]) for j in range(n)]
    aabb_a = np.array(
        [[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c in corners_a],
        dtype=np.float64,
    )
    aabb_b = np.array(
        [[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c in corners_b],
        dtype=np.float64,
    )
    areas_a = np.array([_extract_bev_params(a[i])[2] * _extract_bev_params(a[i])[3] for i in range(m)])
    areas_b = np.array([_extract_bev_params(b[j])[2] * _extract_bev_params(b[j])[3] for j in range(n)])

    for i in range(m):
        if areas_a[i] <= 0.0:
            continue
        ax0, ay0, ax1, ay1 = aabb_a[i]
        for j in range(n):
            if areas_b[j] <= 0.0:
                continue
            bx0, by0, bx1, by1 = aabb_b[j]
            if ax1 <= bx0 + _EPS or bx1 <= ax0 + _EPS or ay1 <= by0 + _EPS or by1 <= ay0 + _EPS:
                continue
            clipped = clip_polygon_sutherland_hodgman(corners_a[i], corners_b[j])
            inter = polygon_area(clipped)
            union = areas_a[i] + areas_b[j] - inter
            if union > _EPS:
                out[i, j] = max(0.0, min(1.0, inter / union))
    return out


def iou_3d_single(
    box_a: np.ndarray | Sequence[float],
    box_b: np.ndarray | Sequence[float],
) -> float:
    """Compute exact rotated 3D IoU for a pair of [x, y, z, l, w, h, yaw] boxes."""
    a = np.asarray(box_a, dtype=np.float64).ravel()
    b = np.asarray(box_b, dtype=np.float64).ravel()
    if a.size != 7 or b.size != 7:
        raise ValueError(f"Expected 7-element 3D boxes, got sizes {a.size} and {b.size}")
    vol_a = float(a[3] * a[4] * a[5])
    vol_b = float(b[3] * b[4] * b[5])
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0

    z_min = max(float(a[2] - 0.5 * a[5]), float(b[2] - 0.5 * b[5]))
    z_max = min(float(a[2] + 0.5 * a[5]), float(b[2] + 0.5 * b[5]))
    inter_z = z_max - z_min
    if inter_z <= 0.0:
        return 0.0

    inter_bev = intersection_area_bev(a, b)
    if inter_bev <= 0.0:
        return 0.0

    inter_3d = inter_bev * inter_z
    union_3d = vol_a + vol_b - inter_3d
    if union_3d <= _EPS:
        return 0.0
    return float(max(0.0, min(1.0, inter_3d / union_3d)))


def iou_3d_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise rotated 3D IoU matrix of shape (M, N)."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.ndim == 1 and a.size > 0:
        a = a.reshape(1, -1)
    if b.ndim == 1 and b.size > 0:
        b = b.reshape(1, -1)
    m = a.shape[0] if a.size > 0 else 0
    n = b.shape[0] if b.size > 0 else 0
    out = np.zeros((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return out

    corners_a = [box_to_bev_corners(a[i]) for i in range(m)]
    corners_b = [box_to_bev_corners(b[j]) for j in range(n)]
    aabb_a = np.array(
        [[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c in corners_a],
        dtype=np.float64,
    )
    aabb_b = np.array(
        [[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c in corners_b],
        dtype=np.float64,
    )
    vols_a = a[:, 3] * a[:, 4] * a[:, 5]
    vols_b = b[:, 3] * b[:, 4] * b[:, 5]
    za_min = a[:, 2] - 0.5 * a[:, 5]
    za_max = a[:, 2] + 0.5 * a[:, 5]
    zb_min = b[:, 2] - 0.5 * b[:, 5]
    zb_max = b[:, 2] + 0.5 * b[:, 5]

    for i in range(m):
        if vols_a[i] <= 0.0:
            continue
        ax0, ay0, ax1, ay1 = aabb_a[i]
        for j in range(n):
            if vols_b[j] <= 0.0:
                continue
            inter_z = min(za_max[i], zb_max[j]) - max(za_min[i], zb_min[j])
            if inter_z <= 0.0:
                continue
            bx0, by0, bx1, by1 = aabb_b[j]
            if ax1 <= bx0 + _EPS or bx1 <= ax0 + _EPS or ay1 <= by0 + _EPS or by1 <= ay0 + _EPS:
                continue
            clipped = clip_polygon_sutherland_hodgman(corners_a[i], corners_b[j])
            inter_bev = polygon_area(clipped)
            if inter_bev <= 0.0:
                continue
            inter_3d = inter_bev * inter_z
            union_3d = vols_a[i] + vols_b[j] - inter_3d
            if union_3d > _EPS:
                out[i, j] = max(0.0, min(1.0, inter_3d / union_3d))
    return out


def count_points_in_boxes_3d(
    points_xyz: np.ndarray,
    boxes_3d: np.ndarray,
    margin: float = 0.0,
) -> np.ndarray:
    """Count radar points falling inside each rotated 3D box [x, y, z, l, w, h, yaw]."""
    boxes = np.asarray(boxes_3d, dtype=np.float64)
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((boxes.shape[0],), dtype=np.int64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    xyz = pts[:, :3]

    counts = np.zeros((boxes.shape[0],), dtype=np.int64)
    for i in range(boxes.shape[0]):
        x, y, z, l, w, h, yaw = boxes[i]
        dx = xyz[:, 0] - x
        dy = xyz[:, 1] - y
        dz = xyz[:, 2] - z
        c = math.cos(-yaw)
        s = math.sin(-yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        inside = (
            (np.abs(lx) <= 0.5 * l + margin)
            & (np.abs(ly) <= 0.5 * w + margin)
            & (np.abs(dz) <= 0.5 * h + margin)
        )
        counts[i] = int(np.sum(inside))
    return counts


def compute_ap_r40(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute official KITTI R40 Average Precision in [0, 100] from precision-recall curve."""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    rec = np.asarray(recalls, dtype=np.float64)
    prec = np.asarray(precisions, dtype=np.float64)
    # Monotonically non-increasing precision envelope from right to left
    prec_env = np.maximum.accumulate(prec[::-1])[::-1]
    recall_positions = np.linspace(1.0 / 40.0, 1.0, 40)
    ap_sum = 0.0
    for r in recall_positions:
        idx = np.searchsorted(rec, r - 1e-12, side="left")
        if idx < prec_env.size:
            ap_sum += float(prec_env[idx])
    return 100.0 * ap_sum / 40.0


def evaluate_class_ap_r40(
    samples: Sequence[FrameSample],
    predictions_by_frame: Mapping[str, Sequence[Box3D]],
    target_class: str,
    iou_threshold: float,
    max_range: float,
    metric: str = "bev",
    radar_supported_only: bool = False,
    support_margin: float = 0.25,
) -> dict[str, float | int]:
    """Evaluate single-class KITTI/TJ4DRadSet R40 AP for BEV or 3D boxes.

    Args:
        samples: Sequence of FrameSample objects with ground truth.
        predictions_by_frame: Mapping from frame_id -> list[Box3D].
        target_class: Canonical class name ('Car', 'Truck', 'Cyclist', 'Pedestrian').
        iou_threshold: IoU threshold (e.g. 0.50 or 0.25).
        max_range: Maximum BEV radial distance in meters (e.g. 50.0 or 70.0).
        metric: 'bev' or '3d'.
        radar_supported_only: If True, evaluate only on GT boxes with >=1 radar point
            inside (or within `support_margin` m of) the 3D GT box; unmatched GT outside
            support are treated as KITTI ignored regions.
        support_margin: Spatial tolerance (m) for radar point support around GT box.

    Returns:
        Dictionary with keys: ap_r40, num_gt, num_pred, tp, fp, precision, recall.
    """
    if metric not in {"bev", "3d"}:
        raise ValueError(f"metric must be 'bev' or '3d', got {metric!r}")
    iou_fn = iou_bev_matrix if metric == "bev" else iou_3d_matrix
    canon_target = canonicalize_label(target_class)

    valid_gt_by_frame: dict[str, np.ndarray] = {}
    ignored_gt_by_frame: dict[str, np.ndarray] = {}
    matched_flags: dict[str, np.ndarray] = {}
    total_valid_gt = 0

    for sample in samples:
        if sample.gt_boxes_3d is None or sample.gt_labels is None or len(sample.gt_labels) == 0:
            valid_gt_by_frame[sample.frame_id] = np.zeros((0, 7), dtype=np.float64)
            ignored_gt_by_frame[sample.frame_id] = np.zeros((0, 7), dtype=np.float64)
            matched_flags[sample.frame_id] = np.zeros((0,), dtype=bool)
            continue

        gt_boxes = np.asarray(sample.gt_boxes_3d, dtype=np.float64)
        gt_labels = [canonicalize_label(lbl) for lbl in sample.gt_labels]
        cls_indices = [i for i, lbl in enumerate(gt_labels) if lbl == canon_target]
        if not cls_indices:
            valid_gt_by_frame[sample.frame_id] = np.zeros((0, 7), dtype=np.float64)
            ignored_gt_by_frame[sample.frame_id] = np.zeros((0, 7), dtype=np.float64)
            matched_flags[sample.frame_id] = np.zeros((0,), dtype=bool)
            continue

        cls_boxes = gt_boxes[cls_indices]
        ranges = np.hypot(cls_boxes[:, 0], cls_boxes[:, 1])
        in_range = ranges <= max_range

        if radar_supported_only:
            pts = sample.radar_points[:, :3] if sample.radar_points.size > 0 else np.zeros((0, 3))
            pt_counts = count_points_in_boxes_3d(pts, cls_boxes, margin=support_margin)
            is_valid = in_range & (pt_counts >= 1)
        else:
            is_valid = in_range

        valid_boxes = cls_boxes[is_valid]
        ignored_boxes = cls_boxes[~is_valid]
        valid_gt_by_frame[sample.frame_id] = valid_boxes
        ignored_gt_by_frame[sample.frame_id] = ignored_boxes
        matched_flags[sample.frame_id] = np.zeros((valid_boxes.shape[0],), dtype=bool)
        total_valid_gt += int(valid_boxes.shape[0])

    # Collect predictions across all frames within max_range
    pred_records: list[tuple[float, int, str, np.ndarray]] = []
    seq_order = 0
    for sample in samples:
        preds = predictions_by_frame.get(sample.frame_id, ())
        for box in preds:
            if canonicalize_label(box.label) != canon_target:
                continue
            arr = box3d_to_array(box)
            if math.hypot(arr[0], arr[1]) > max_range:
                continue
            pred_records.append((float(box.score), seq_order, sample.frame_id, arr))
            seq_order += 1

    # Sort descending by score (stable ascending tie-break by seq_order)
    pred_records.sort(key=lambda item: (-item[0], item[1]))

    if total_valid_gt == 0:
        return {
            "ap_r40": 0.0,
            "num_gt": 0,
            "num_pred": len(pred_records),
            "tp": 0,
            "fp": len(pred_records),
            "precision": 0.0,
            "recall": 0.0,
        }

    tp_list: list[float] = []
    fp_list: list[float] = []

    for _, _, fid, pred_arr in pred_records:
        v_gt = valid_gt_by_frame[fid]
        matched = matched_flags[fid]
        pred_mat = pred_arr.reshape(1, 7)

        best_iou = 0.0
        best_idx = -1
        if v_gt.shape[0] > 0:
            ious = iou_fn(pred_mat, v_gt)[0]
            # Standard KITTI greedy matching against unmatched valid GT
            for j in range(v_gt.shape[0]):
                if not matched[j] and ious[j] > best_iou:
                    best_iou = float(ious[j])
                    best_idx = j

        if best_idx >= 0 and best_iou >= iou_threshold:
            matched[best_idx] = True
            tp_list.append(1.0)
            fp_list.append(0.0)
        else:
            # Check if prediction matches an ignored GT region (outside range/support)
            ign_gt = ignored_gt_by_frame[fid]
            is_ignored = False
            if ign_gt.shape[0] > 0:
                ign_ious = iou_fn(pred_mat, ign_gt)[0]
                if float(np.max(ign_ious)) >= iou_threshold:
                    is_ignored = True
            if not is_ignored:
                tp_list.append(0.0)
                fp_list.append(1.0)

    if not tp_list:
        return {
            "ap_r40": 0.0,
            "num_gt": total_valid_gt,
            "num_pred": len(pred_records),
            "tp": 0,
            "fp": 0,
            "precision": 0.0,
            "recall": 0.0,
        }

    tp_cum = np.cumsum(np.asarray(tp_list, dtype=np.float64))
    fp_cum = np.cumsum(np.asarray(fp_list, dtype=np.float64))
    recalls = tp_cum / float(total_valid_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, _EPS)
    ap_r40 = compute_ap_r40(recalls, precisions)

    return {
        "ap_r40": float(ap_r40),
        "num_gt": total_valid_gt,
        "num_pred": int(tp_cum[-1] + fp_cum[-1]),
        "tp": int(tp_cum[-1]),
        "fp": int(fp_cum[-1]),
        "precision": float(precisions[-1]),
        "recall": float(recalls[-1]),
    }


def evaluate_kitti_suite(
    samples: Sequence[FrameSample],
    predictions_by_frame: Mapping[str, Sequence[Box3D]],
    classes: Sequence[str] = CANONICAL_EVAL_CLASSES,
    ranges: Sequence[float] = DEFAULT_RANGES,
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> dict[str, object]:
    """Run full official KITTI/TJ4DRadSet R40 evaluation suite.

    Evaluates:
      - Subsets: 'Overall' and 'Radar-Supported'
      - Ranges: 50m and 70m
      - Metrics: 'BEV' and '3D'
      - Thresholds: 0.50 and 0.25 (plus 'official' class-specific mean AP:
        0.50 for Car/Truck/Cyclist, 0.25 for Pedestrian)
    """
    results: dict[str, object] = {}
    for subset_name, radar_only in (("Overall", False), ("Radar-Supported", True)):
        subset_dict: dict[str, object] = {}
        for max_range in ranges:
            range_key = f"{int(max_range)}m"
            range_dict: dict[str, object] = {}
            for metric in ("bev", "3d"):
                metric_dict: dict[str, object] = {}
                for thr in iou_thresholds:
                    thr_key = f"iou_{thr:.2f}"
                    per_class: dict[str, dict[str, float | int]] = {}
                    valid_aps: list[float] = []
                    for cls in classes:
                        res = evaluate_class_ap_r40(
                            samples=samples,
                            predictions_by_frame=predictions_by_frame,
                            target_class=cls,
                            iou_threshold=thr,
                            max_range=max_range,
                            metric=metric,
                            radar_supported_only=radar_only,
                        )
                        per_class[cls] = res
                        if int(res["num_gt"]) > 0:
                            valid_aps.append(float(res["ap_r40"]))
                    metric_dict[thr_key] = {
                        "per_class": per_class,
                        "mAP": float(np.mean(valid_aps)) if valid_aps else 0.0,
                    }

                # Official TJ4DRadSet mixed-threshold mAP (0.50 Car/Truck/Cyclist, 0.25 Pedestrian)
                official_aps: list[float] = []
                official_per_class: dict[str, float] = {}
                for cls in classes:
                    thr = OFFICIAL_CLASS_IOU_THRESHOLDS.get(cls, 0.50)
                    thr_key = f"iou_{thr:.2f}"
                    if thr_key in metric_dict:
                        cls_res = metric_dict[thr_key]["per_class"][cls]  # type: ignore[index]
                    else:
                        cls_res = evaluate_class_ap_r40(
                            samples=samples,
                            predictions_by_frame=predictions_by_frame,
                            target_class=cls,
                            iou_threshold=thr,
                            max_range=max_range,
                            metric=metric,
                            radar_supported_only=radar_only,
                        )
                    official_per_class[cls] = float(cls_res["ap_r40"])
                    if int(cls_res["num_gt"]) > 0:
                        official_aps.append(float(cls_res["ap_r40"]))
                metric_dict["official"] = {
                    "per_class": official_per_class,
                    "mAP": float(np.mean(official_aps)) if official_aps else 0.0,
                }
                range_dict[metric] = metric_dict
            subset_dict[range_key] = range_dict
        results[subset_name] = subset_dict
    return results


def radar_box_to_kitti_cam(
    box: Box3D | np.ndarray,
    Tr_radar_to_cam: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Convert Radar-frame geometric-center box to KITTI camera bottom-center params.

    Reverse of the frozen contract:
      - p_cam = Tr_radar_to_cam @ [x, y, z, 1]^T
      - y_c_bot = y_c_center + h / 2.0
      - ry = wrap_angle(-yaw_rad - pi / 2)

    Returns:
        (h, w, l, x_c, y_c_bot, z_c, ry)
    """
    arr = box3d_to_array(box) if isinstance(box, Box3D) else np.asarray(box, dtype=np.float64).ravel()
    x, y, z, l, w, h, yaw_rad = (float(v) for v in arr)
    Tr = np.asarray(Tr_radar_to_cam, dtype=np.float64)
    p_cam = Tr @ np.array([x, y, z, 1.0], dtype=np.float64)
    x_c = float(p_cam[0])
    y_c_center = float(p_cam[1])
    z_c = float(p_cam[2])
    y_c_bot = y_c_center + 0.5 * h
    ry = wrap_angle(-yaw_rad - 0.5 * math.pi)
    return h, w, l, x_c, y_c_bot, z_c, ry


def box3d_to_kitti_line(
    box: Box3D,
    P2: np.ndarray,
    Tr_radar_to_cam: np.ndarray,
    image_hw: tuple[int, int],
) -> str:
    """Format a single Box3D prediction as an official KITTI label_2 prediction line."""
    h, w, l, x_c, y_c_bot, z_c, ry = radar_box_to_kitti_cam(box, Tr_radar_to_cam)
    alpha = wrap_angle(ry - math.atan2(x_c, max(z_c, 1e-6)))

    img_h, img_w = image_hw
    if box.bbox_2d is not None:
        x1, y1, x2, y2 = (float(v) for v in box.bbox_2d)
    else:
        corners_3d = box_to_3d_corners(box3d_to_array(box))
        uv, depth = project_radar_to_image(corners_3d, P2, Tr_radar_to_cam)
        valid = depth > 0.1
        if np.any(valid):
            u_v = uv[valid, 0]
            v_v = uv[valid, 1]
            x1 = float(np.clip(np.min(u_v), 0.0, float(img_w)))
            y1 = float(np.clip(np.min(v_v), 0.0, float(img_h)))
            x2 = float(np.clip(np.max(u_v), 0.0, float(img_w)))
            y2 = float(np.clip(np.max(v_v), 0.0, float(img_h)))
        else:
            x1, y1, x2, y2 = 0.0, 0.0, 0.0, 0.0

    label = canonicalize_label(box.label)
    return (
        f"{label} 0.00 0 {alpha:.2f} "
        f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
        f"{h:.2f} {w:.2f} {l:.2f} "
        f"{x_c:.2f} {y_c_bot:.2f} {z_c:.2f} {ry:.2f} {float(box.score):.4f}"
    )


def export_kitti_predictions(
    predictions_by_frame: Mapping[str, Sequence[Box3D]],
    samples: Sequence[FrameSample],
    output_dir: str | Path,
) -> Path:
    """Export predictions in KITTI label_2 `.txt` format (one file per frame_id)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        preds = predictions_by_frame.get(sample.frame_id, ())
        lines = [
            box3d_to_kitti_line(box, sample.P2, sample.Tr_radar_to_cam, sample.image_hw)
            for box in preds
        ]
        txt_file = out_path / f"{sample.frame_id}.txt"
        txt_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


__all__ = [
    "CANONICAL_EVAL_CLASSES",
    "OFFICIAL_CLASS_IOU_THRESHOLDS",
    "DEFAULT_RANGES",
    "DEFAULT_IOU_THRESHOLDS",
    "box_to_bev_corners",
    "box_to_3d_corners",
    "box3d_to_array",
    "polygon_area",
    "clip_polygon_sutherland_hodgman",
    "intersection_area_bev",
    "iou_bev_single",
    "iou_bev_matrix",
    "iou_3d_single",
    "iou_3d_matrix",
    "count_points_in_boxes_3d",
    "compute_ap_r40",
    "evaluate_class_ap_r40",
    "evaluate_kitti_suite",
    "radar_box_to_kitti_cam",
    "box3d_to_kitti_line",
    "export_kitti_predictions",
]
