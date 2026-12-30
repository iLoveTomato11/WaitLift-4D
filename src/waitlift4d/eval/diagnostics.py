"""Physics-level diagnostic metrics, zero-leakage checks, and failure bucketing for WaitLift-4D."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from waitlift4d.eval.kitti_metrics import (
    CANONICAL_EVAL_CLASSES,
    box3d_to_array,
    box_to_3d_corners,
    count_points_in_boxes_3d,
    evaluate_class_ap_r40,
    iou_bev_single,
)
from waitlift4d.types import (
    Box3D,
    FrameSample,
    canonicalize_label,
    project_radar_to_image,
    wrap_angle,
)

BROADSIDE_SIN_THRESHOLD = 0.7
DEPTH_TOLERANCE_M = 1.4
RADIAL_SPEED_THRESHOLD_MPS = 0.8
LOW_SPEED_THRESHOLD_MPS = 0.8
FAR_RANGE_THRESHOLD_M = 35.0
TURN_YAW_RATE_THRESHOLD_RAD_S = 0.08
TURN_RESIDUAL_THRESHOLD = 0.50


def assert_zero_sequence_overlap(
    train_cal_seqs: Iterable[str],
    test_seqs: Iterable[str],
) -> None:
    """Raise ValueError if any sequence ID appears in both train_cal and test splits."""
    overlap = sorted(set(train_cal_seqs) & set(test_seqs))
    if overlap:
        raise ValueError(
            f"Zero-leakage violation: train_cal and test share sequence(s): {overlap}"
        )


@dataclass
class MatchedPairRecord:
    frame_id: str
    seq_id: str
    label: str
    gt_box: np.ndarray
    pred_box: np.ndarray
    range_gt: float
    delta_d: float
    abs_delta_d: float
    bev_center_err: float
    bev_iou: float
    psi_rad: float
    abs_sin_psi: float
    gt_radial_vel: float
    gt_speed: float
    orientation_err_deg: float
    orientation_err_mod_pi_deg: float
    num_points_raw: int
    num_points_accum: int
    heading_source: str
    is_turning: bool
    effective_k: int


def _gt_box_frustum_point_count(sample: FrameSample, gt_box: np.ndarray) -> int:
    """Count single-frame radar points projecting into the 2D bounding box of a GT 3D box."""
    if sample.radar_points.size == 0:
        return 0
    corners = box_to_3d_corners(gt_box)
    uv_box, depth_box = project_radar_to_image(corners, sample.P2, sample.Tr_radar_to_cam)
    valid_c = depth_box > 0.1
    if not np.any(valid_c):
        return 0
    img_h, img_w = sample.image_hw
    u_min = max(0.0, float(np.min(uv_box[valid_c, 0])))
    u_max = min(float(img_w), float(np.max(uv_box[valid_c, 0])))
    v_min = max(0.0, float(np.min(uv_box[valid_c, 1])))
    v_max = min(float(img_h), float(np.max(uv_box[valid_c, 1])))
    if u_max <= u_min or v_max <= v_min:
        return 0

    pts_xyz = sample.radar_points[:, :3]
    uv_pts, depth_pts = project_radar_to_image(pts_xyz, sample.P2, sample.Tr_radar_to_cam)
    in_frustum = (
        (depth_pts > 0.1)
        & (uv_pts[:, 0] >= u_min)
        & (uv_pts[:, 0] <= u_max)
        & (uv_pts[:, 1] >= v_min)
        & (uv_pts[:, 1] <= v_max)
    )
    return int(np.sum(in_frustum))


def _infer_frame_turning_map(
    samples: Sequence[FrameSample],
    predictions_by_frame: Mapping[str, Sequence[Box3D]],
    pipeline_records: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, bool]:
    """Determine straight vs turning flag per frame from pipeline records, ego_pose, or predictions."""
    turning_map: dict[str, bool] = {}

    if pipeline_records:
        for rec in pipeline_records:
            fid = str(rec.get("frame_id", ""))
            if not fid:
                continue
            if "is_turning" in rec:
                turning_map[fid] = bool(rec["is_turning"])
            elif "ego_turn_residual" in rec:
                turning_map[fid] = float(rec["ego_turn_residual"]) > TURN_RESIDUAL_THRESHOLD

    # Group samples by sequence to infer yaw rate from ego_pose if available
    by_seq: dict[str, list[FrameSample]] = {}
    for s in samples:
        by_seq.setdefault(s.seq_id, []).append(s)

    for seq_samples in by_seq.values():
        seq_samples.sort(key=lambda s: (s.timestamp_s, s.frame_id))
        prev_yaw: float | None = None
        prev_t: float | None = None
        for s in seq_samples:
            pipe_turn = turning_map.get(s.frame_id, False)
            pose_turn = False
            if s.ego_pose is not None:
                cur_yaw = math.atan2(float(s.ego_pose[1, 0]), float(s.ego_pose[0, 0]))
                if prev_yaw is not None and prev_t is not None:
                    dt = max(1e-3, s.timestamp_s - prev_t)
                    dyaw = abs(wrap_angle(cur_yaw - prev_yaw))
                    if dyaw / dt > TURN_YAW_RATE_THRESHOLD_RAD_S:
                        pose_turn = True
                prev_yaw = cur_yaw
                prev_t = s.timestamp_s
            else:
                preds = predictions_by_frame.get(s.frame_id, ())
                if preds and not pipe_turn:
                    max_res = max(float(p.ego_turn_residual) for p in preds)
                    pose_turn = max_res > TURN_RESIDUAL_THRESHOLD
            turning_map[s.frame_id] = bool(pipe_turn or pose_turn)

    return turning_map


def _estimate_gt_velocities_fallback(
    samples: Sequence[FrameSample],
) -> dict[tuple[str, int], tuple[float, float]]:
    """Compute fallback GT XY velocity per (frame_id, gt_index) using gt_track_ids if needed."""
    vel_map: dict[tuple[str, int], tuple[float, float]] = {}
    by_seq: dict[str, list[FrameSample]] = {}
    for s in samples:
        by_seq.setdefault(s.seq_id, []).append(s)

    for seq_samples in by_seq.values():
        seq_samples.sort(key=lambda s: (s.timestamp_s, s.frame_id))
        # Track world (or radar) positions across frames by track_id
        history: dict[int, list[tuple[float, np.ndarray, str, int, np.ndarray | None]]] = {}
        for s in seq_samples:
            if s.gt_boxes_3d is None or s.gt_track_ids is None:
                continue
            gt_boxes = np.asarray(s.gt_boxes_3d, dtype=np.float64)
            for idx, tid in enumerate(s.gt_track_ids):
                if tid is None or idx >= gt_boxes.shape[0]:
                    continue
                pos = gt_boxes[idx, :3].copy()
                if s.ego_pose is not None:
                    pos_w = (s.ego_pose @ np.array([pos[0], pos[1], pos[2], 1.0]))[:3]
                else:
                    pos_w = pos
                history.setdefault(int(tid), []).append(
                    (s.timestamp_s, pos_w, s.frame_id, idx, s.ego_pose)
                )

        for entries in history.values():
            for i, (t_i, pos_i, fid, idx, pose_i) in enumerate(entries):
                if len(entries) < 2:
                    vel_map[(fid, idx)] = (0.0, 0.0)
                    continue
                if i == 0:
                    dt = max(1e-3, entries[1][0] - t_i)
                    v_w = (entries[1][1] - pos_i) / dt
                elif i == len(entries) - 1:
                    dt = max(1e-3, t_i - entries[i - 1][0])
                    v_w = (pos_i - entries[i - 1][1]) / dt
                else:
                    dt = max(1e-3, entries[i + 1][0] - entries[i - 1][0])
                    v_w = (entries[i + 1][1] - entries[i - 1][1]) / dt
                if pose_i is not None:
                    v_r = pose_i[:3, :3].T @ v_w
                else:
                    v_r = v_w
                vel_map[(fid, idx)] = (float(v_r[0]), float(v_r[1]))
    return vel_map


def _summarize_depth_bucket(records: Sequence[MatchedPairRecord]) -> dict[str, float | int]:
    if not records:
        return {
            "count": 0,
            "median_abs_delta_d": float("nan"),
            "mean_abs_delta_d": float("nan"),
            "within_1_4m_rate": 0.0,
        }
    errs = np.array([r.abs_delta_d for r in records], dtype=np.float64)
    return {
        "count": len(records),
        "median_abs_delta_d": float(np.median(errs)),
        "mean_abs_delta_d": float(np.mean(errs)),
        "within_1_4m_rate": float(np.mean(errs <= DEPTH_TOLERANCE_M)),
    }


def _summarize_moe_bucket(records: Sequence[MatchedPairRecord]) -> dict[str, float | int]:
    if not records:
        return {
            "count": 0,
            "moe_deg": float("nan"),
            "median_oe_deg": float("nan"),
            "moe_mod_pi_deg": float("nan"),
        }
    full = np.array([r.orientation_err_deg for r in records], dtype=np.float64)
    mod_pi = np.array([r.orientation_err_mod_pi_deg for r in records], dtype=np.float64)
    return {
        "count": len(records),
        "moe_deg": float(np.mean(full)),
        "median_oe_deg": float(np.median(full)),
        "moe_mod_pi_deg": float(np.mean(mod_pi)),
    }


def _compute_causal_gt_point_counts(
    samples: Sequence[FrameSample],
    window_k: int,
    support_margin: float,
) -> dict[tuple[str, int], int]:
    """Compute causal k-frame radar point counts per (frame_id, gt_idx) along GT track_ids."""
    k = max(1, int(window_k))
    counts_map: dict[tuple[str, int], int] = {}
    by_seq: dict[str, list[FrameSample]] = {}
    for s in samples:
        by_seq.setdefault(s.seq_id, []).append(s)

    for seq_samples in by_seq.values():
        seq_samples.sort(key=lambda s: (s.timestamp_s, s.frame_id))
        track_hist: dict[int, list[int]] = {}
        for s in seq_samples:
            if s.gt_boxes_3d is None or len(s.gt_boxes_3d) == 0:
                continue
            gt_boxes = np.asarray(s.gt_boxes_3d, dtype=np.float64)
            pts_xyz = s.radar_points[:, :3] if s.radar_points.size > 0 else np.zeros((0, 3))
            raw_cnts = count_points_in_boxes_3d(pts_xyz, gt_boxes, margin=support_margin)
            tids = s.gt_track_ids
            for gi in range(gt_boxes.shape[0]):
                c_raw = int(raw_cnts[gi])
                if tids is not None and gi < len(tids) and tids[gi] is not None:
                    tid = int(tids[gi])
                    hist = track_hist.setdefault(tid, [])
                    hist.append(c_raw)
                    counts_map[(s.frame_id, gi)] = int(sum(hist[-k:]))
                else:
                    counts_map[(s.frame_id, gi)] = c_raw
    return counts_map


def compute_diagnostics(
    samples: Sequence[FrameSample],
    predictions_by_frame: Mapping[str, Sequence[Box3D]],
    max_range: float = 50.0,
    max_match_dist: float = 5.0,
    support_margin: float = 0.25,
    pipeline_records: Sequence[Mapping[str, object]] | None = None,
    include_match_records: bool = False,
    window_k: int | None = None,
) -> dict[str, object]:
    """Compute comprehensive physical diagnostics and failure buckets across a dataset split.

    Reports:
      - Sparsity & radar support: Radar Support Rate, Zero-Point Frustum Rate,
        points_per_gt_box (raw vs accumulated), overall and per canonical class.
      - Depth error |Δd| and |Δd| <= 1.4m rate: overall, Rear/Front (|sin ψ| <= 0.7),
        Broadside (|sin ψ| > 0.7), and per class.
      - Orientation error (MOE): Radial (|V_r| >= 0.8 m/s) vs Tangential (|V_r| < 0.8 m/s),
        explicitly separating Pedestrian from Car/Truck/Cyclist.
      - Straight vs Turn buckets (depth, MOE, and BEV@0.25/0.50 AP).
      - Explicit failure buckets: Static-Broadside, Far-Zero-Point, Turning-Smear,
        Low-Speed-Heading.
    """
    turning_map = _infer_frame_turning_map(samples, predictions_by_frame, pipeline_records)
    fallback_vels = _estimate_gt_velocities_fallback(samples)

    inferred_k = window_k
    if inferred_k is None:
        eff_ks: list[int] = []
        if pipeline_records:
            for rec in pipeline_records:
                if "effective_k" in rec:
                    eff_ks.append(int(rec["effective_k"]))
        if not eff_ks:
            for preds in predictions_by_frame.values():
                for p in preds:
                    eff_ks.append(int(p.effective_k))
        inferred_k = max(eff_ks) if eff_ks else 1
    causal_gt_counts = _compute_causal_gt_point_counts(samples, inferred_k, support_margin)

    # Per-class sparsity trackers
    raw_pts_in_box_all: list[int] = []
    raw_frustum_pts_all: list[int] = []
    effective_pts_all: list[int] = []
    raw_pts_by_cls: dict[str, list[int]] = {c: [] for c in CANONICAL_EVAL_CLASSES}
    raw_frustum_by_cls: dict[str, list[int]] = {c: [] for c in CANONICAL_EVAL_CLASSES}
    effective_pts_by_cls: dict[str, list[int]] = {c: [] for c in CANONICAL_EVAL_CLASSES}

    matched_records: list[MatchedPairRecord] = []
    failure_buckets: dict[str, list[dict[str, object]]] = {
        "Static-Broadside": [],
        "Far-Zero-Point": [],
        "Turning-Smear": [],
        "Low-Speed-Heading": [],
    }

    for sample in samples:
        if sample.gt_boxes_3d is None or sample.gt_labels is None or len(sample.gt_labels) == 0:
            continue

        gt_boxes = np.asarray(sample.gt_boxes_3d, dtype=np.float64)
        gt_labels = [canonicalize_label(lbl) for lbl in sample.gt_labels]
        pts_xyz = sample.radar_points[:, :3] if sample.radar_points.size > 0 else np.zeros((0, 3))
        pts_in_box = count_points_in_boxes_3d(pts_xyz, gt_boxes, margin=support_margin)
        is_turning = turning_map.get(sample.frame_id, False)

        preds = list(predictions_by_frame.get(sample.frame_id, ()))
        pred_arrays = [box3d_to_array(p) for p in preds]
        pred_labels = [canonicalize_label(p.label) for p in preds]

        # Match GT to predictions per canonical class using Hungarian on BEV center distance
        gt_to_pred: dict[int, int] = {}
        for cls in set(gt_labels):
            gt_idxs = [
                i
                for i, lbl in enumerate(gt_labels)
                if lbl == cls and math.hypot(gt_boxes[i, 0], gt_boxes[i, 1]) <= max_range
            ]
            pr_idxs = [
                j
                for j, lbl in enumerate(pred_labels)
                if lbl == cls and math.hypot(pred_arrays[j][0], pred_arrays[j][1]) <= max_range
            ]
            if not gt_idxs or not pr_idxs:
                continue
            cost = np.zeros((len(gt_idxs), len(pr_idxs)), dtype=np.float64)
            for r_i, gi in enumerate(gt_idxs):
                for c_j, pj in enumerate(pr_idxs):
                    cost[r_i, c_j] = math.hypot(
                        pred_arrays[pj][0] - gt_boxes[gi, 0],
                        pred_arrays[pj][1] - gt_boxes[gi, 1],
                    )
            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_j in zip(row_ind, col_ind):
                if cost[r_i, c_j] <= max_match_dist:
                    gt_to_pred[gt_idxs[r_i]] = pr_idxs[c_j]

        for gi in range(gt_boxes.shape[0]):
            gt_b = gt_boxes[gi]
            cls = gt_labels[gi]
            r_gt = math.hypot(float(gt_b[0]), float(gt_b[1]))
            if r_gt > max_range:
                continue

            raw_box_cnt = int(pts_in_box[gi])
            raw_frust_cnt = _gt_box_frustum_point_count(sample, gt_b)
            causal_gt_cnt = int(causal_gt_counts.get((sample.frame_id, gi), raw_box_cnt))
            pred_idx = gt_to_pred.get(gi, None)

            if pred_idx is not None:
                pred_obj = preds[pred_idx]
            else:
                pred_obj = None

            # Use physical causal GT-box radar point count over window k to measure
            # true sparsity & zero-point rescue without confounding 2D background clutter.
            eff_pts = causal_gt_cnt

            raw_pts_in_box_all.append(raw_box_cnt)
            raw_frustum_pts_all.append(raw_frust_cnt)
            effective_pts_all.append(eff_pts)
            if cls in raw_pts_by_cls:
                raw_pts_by_cls[cls].append(raw_box_cnt)
                raw_frustum_by_cls[cls].append(raw_frust_cnt)
                effective_pts_by_cls[cls].append(eff_pts)

            # Determine GT velocity & relative viewing angle
            phi_r = math.atan2(float(gt_b[1]), float(gt_b[0]))
            psi = wrap_angle(float(gt_b[6]) - phi_r)
            abs_sin_psi = abs(math.sin(psi))

            if sample.gt_velocities_xy is not None and gi < len(sample.gt_velocities_xy):
                vx_gt = float(sample.gt_velocities_xy[gi, 0])
                vy_gt = float(sample.gt_velocities_xy[gi, 1])
            else:
                vx_gt, vy_gt = fallback_vels.get((sample.frame_id, gi), (0.0, 0.0))

            gt_speed = math.hypot(vx_gt, vy_gt)
            r_hat_x = float(gt_b[0]) / max(r_gt, 1e-6)
            r_hat_y = float(gt_b[1]) / max(r_gt, 1e-6)
            gt_radial_vel = vx_gt * r_hat_x + vy_gt * r_hat_y

            # Far-Zero-Point failure bucket (evaluated on all GT, even if unmatched)
            if r_gt >= FAR_RANGE_THRESHOLD_M and (raw_box_cnt == 0 or eff_pts == 0):
                failure_buckets["Far-Zero-Point"].append(
                    {
                        "frame_id": sample.frame_id,
                        "seq_id": sample.seq_id,
                        "label": cls,
                        "range_gt": round(r_gt, 2),
                        "raw_points_in_box": raw_box_cnt,
                        "num_points_accum": eff_pts,
                        "gt_box": gt_b.tolist(),
                        "pred_box": pred_arrays[pred_idx].tolist() if pred_idx is not None else None,
                        "reason": (
                            f"Far-range ({r_gt:.1f}m) {cls} with "
                            f"{raw_box_cnt} raw / {eff_pts} accum radar points"
                        ),
                    }
                )

            if pred_obj is None:
                # Unmatched static-broadside is also recorded if applicable
                if gt_speed < LOW_SPEED_THRESHOLD_MPS and abs_sin_psi > BROADSIDE_SIN_THRESHOLD:
                    failure_buckets["Static-Broadside"].append(
                        {
                            "frame_id": sample.frame_id,
                            "seq_id": sample.seq_id,
                            "label": cls,
                            "range_gt": round(r_gt, 2),
                            "gt_speed": round(gt_speed, 2),
                            "abs_sin_psi": round(abs_sin_psi, 3),
                            "abs_delta_d": None,
                            "orientation_err_deg": None,
                            "gt_box": gt_b.tolist(),
                            "pred_box": None,
                            "reason": f"Unmatched static broadside {cls} (|sin psi|={abs_sin_psi:.2f})",
                        }
                    )
                continue

            pred_arr = pred_arrays[pred_idx]
            r_pred = math.hypot(float(pred_arr[0]), float(pred_arr[1]))
            delta_d = r_pred - r_gt
            abs_delta_d = abs(delta_d)
            bev_center_err = math.hypot(float(pred_arr[0] - gt_b[0]), float(pred_arr[1] - gt_b[1]))
            bev_iou = iou_bev_single(pred_arr, gt_b)

            oe_rad = abs(wrap_angle(float(pred_arr[6]) - float(gt_b[6])))
            oe_deg = math.degrees(oe_rad)
            oe_mod_pi_deg = min(oe_deg, 180.0 - oe_deg)

            rec = MatchedPairRecord(
                frame_id=sample.frame_id,
                seq_id=sample.seq_id,
                label=cls,
                gt_box=gt_b.copy(),
                pred_box=pred_arr.copy(),
                range_gt=r_gt,
                delta_d=delta_d,
                abs_delta_d=abs_delta_d,
                bev_center_err=bev_center_err,
                bev_iou=bev_iou,
                psi_rad=psi,
                abs_sin_psi=abs_sin_psi,
                gt_radial_vel=gt_radial_vel,
                gt_speed=gt_speed,
                orientation_err_deg=oe_deg,
                orientation_err_mod_pi_deg=oe_mod_pi_deg,
                num_points_raw=int(pred_obj.num_points_raw),
                num_points_accum=int(pred_obj.num_points_accum),
                heading_source=str(pred_obj.heading_source),
                is_turning=is_turning,
                effective_k=int(pred_obj.effective_k),
            )
            matched_records.append(rec)

            # Populate explicit failure buckets
            if gt_speed < LOW_SPEED_THRESHOLD_MPS and abs_sin_psi > BROADSIDE_SIN_THRESHOLD:
                failure_buckets["Static-Broadside"].append(
                    {
                        "frame_id": sample.frame_id,
                        "seq_id": sample.seq_id,
                        "label": cls,
                        "range_gt": round(r_gt, 2),
                        "gt_speed": round(gt_speed, 2),
                        "abs_sin_psi": round(abs_sin_psi, 3),
                        "abs_delta_d": round(abs_delta_d, 3),
                        "orientation_err_deg": round(oe_deg, 1),
                        "bev_iou": round(bev_iou, 3),
                        "heading_source": pred_obj.heading_source,
                        "gt_box": gt_b.tolist(),
                        "pred_box": pred_arr.tolist(),
                        "reason": (
                            f"Static broadside {cls} (v_gt={gt_speed:.2f} m/s, |sin psi|={abs_sin_psi:.2f}): "
                            f"|Δd|={abs_delta_d:.2f}m, OE={oe_deg:.1f}° ({pred_obj.heading_source})"
                        ),
                    }
                )

            if is_turning and (abs_delta_d > DEPTH_TOLERANCE_M or bev_iou < 0.25):
                failure_buckets["Turning-Smear"].append(
                    {
                        "frame_id": sample.frame_id,
                        "seq_id": sample.seq_id,
                        "label": cls,
                        "range_gt": round(r_gt, 2),
                        "abs_delta_d": round(abs_delta_d, 3),
                        "bev_iou": round(bev_iou, 3),
                        "effective_k": int(pred_obj.effective_k),
                        "gt_box": gt_b.tolist(),
                        "pred_box": pred_arr.tolist(),
                        "reason": (
                            f"Turning frame (k_eff={pred_obj.effective_k}) {cls}: "
                            f"|Δd|={abs_delta_d:.2f}m, BEV IoU={bev_iou:.2f}"
                        ),
                    }
                )

            if gt_speed < LOW_SPEED_THRESHOLD_MPS and oe_deg > 30.0:
                failure_buckets["Low-Speed-Heading"].append(
                    {
                        "frame_id": sample.frame_id,
                        "seq_id": sample.seq_id,
                        "label": cls,
                        "range_gt": round(r_gt, 2),
                        "gt_speed": round(gt_speed, 2),
                        "orientation_err_deg": round(oe_deg, 1),
                        "heading_source": pred_obj.heading_source,
                        "num_points_accum": int(pred_obj.num_points_accum),
                        "gt_box": gt_b.tolist(),
                        "pred_box": pred_arr.tolist(),
                        "reason": (
                            f"Low-speed {cls} (v={gt_speed:.2f} m/s, n={pred_obj.num_points_accum}): "
                            f"OE={oe_deg:.1f}° via {pred_obj.heading_source}"
                        ),
                    }
                )

    # Sparsity summaries
    def _sparsity_stats(raw_box: list[int], raw_frust: list[int], eff: list[int]) -> dict[str, float | int]:
        n = len(raw_box)
        if n == 0:
            return {
                "num_gt": 0,
                "radar_support_rate": 0.0,
                "raw_zero_point_box_rate": 0.0,
                "raw_zero_point_frustum_rate": 0.0,
                "zero_point_frustum_rate": 0.0,
                "mean_points_raw_box": 0.0,
                "median_points_raw_box": 0.0,
                "mean_points_accum": 0.0,
                "median_points_accum": 0.0,
                "densification_ratio": 0.0,
            }
        arr_rb = np.asarray(raw_box, dtype=np.float64)
        arr_rf = np.asarray(raw_frust, dtype=np.float64)
        arr_eff = np.asarray(eff, dtype=np.float64)
        mean_raw = float(np.mean(arr_rb))
        mean_eff = float(np.mean(arr_eff))
        return {
            "num_gt": n,
            "radar_support_rate": float(np.mean(arr_eff >= 1.0)),
            "raw_radar_support_rate": float(np.mean(arr_rb >= 1.0)),
            "raw_zero_point_box_rate": float(np.mean(arr_rb == 0.0)),
            "raw_zero_point_frustum_rate": float(np.mean(arr_rf == 0.0)),
            "zero_point_frustum_rate": float(np.mean(arr_eff == 0.0)),
            "mean_points_raw_box": mean_raw,
            "median_points_raw_box": float(np.median(arr_rb)),
            "mean_points_accum": mean_eff,
            "median_points_accum": float(np.median(arr_eff)),
            "densification_ratio": (mean_eff / mean_raw) if mean_raw > 1e-6 else 0.0,
        }

    sparsity_per_class = {
        cls: _sparsity_stats(raw_pts_by_cls[cls], raw_frustum_by_cls[cls], effective_pts_by_cls[cls])
        for cls in CANONICAL_EVAL_CLASSES
    }
    sparsity_summary = {
        "overall": _sparsity_stats(raw_pts_in_box_all, raw_frustum_pts_all, effective_pts_all),
        "per_class": sparsity_per_class,
        "points_per_gt_box": raw_pts_in_box_all,
    }

    # Depth error: Rear/Front vs Oblique (20-70 deg) vs Broadside
    rear_recs = [r for r in matched_records if r.abs_sin_psi <= BROADSIDE_SIN_THRESHOLD]
    broadside_recs = [r for r in matched_records if r.abs_sin_psi > BROADSIDE_SIN_THRESHOLD]
    oblique_recs = [
        r
        for r in matched_records
        if 20.0 < math.degrees(math.asin(min(max(r.abs_sin_psi, 0.0), 1.0))) < 70.0
    ]
    depth_by_class = {
        cls: {
            "overall": _summarize_depth_bucket([r for r in matched_records if r.label == cls]),
            "rear_front": _summarize_depth_bucket([r for r in rear_recs if r.label == cls]),
            "oblique": _summarize_depth_bucket([r for r in oblique_recs if r.label == cls]),
            "broadside": _summarize_depth_bucket([r for r in broadside_recs if r.label == cls]),
        }
        for cls in CANONICAL_EVAL_CLASSES
    }
    depth_summary = {
        "overall": _summarize_depth_bucket(matched_records),
        "rear_front": _summarize_depth_bucket(rear_recs),
        "oblique": _summarize_depth_bucket(oblique_recs),
        "broadside": _summarize_depth_bucket(broadside_recs),
        "per_class": depth_by_class,
    }

    # Orientation MOE: Radial vs Tangential, separating Pedestrian from Car/Truck/Cyclist
    veh_cyc_classes = {"Car", "Truck", "Cyclist"}
    veh_recs = [r for r in matched_records if r.label in veh_cyc_classes]
    ped_recs = [r for r in matched_records if r.label == "Pedestrian"]

    def _radial_tangential_group(recs: list[MatchedPairRecord]) -> dict[str, object]:
        radial = [r for r in recs if abs(r.gt_radial_vel) >= RADIAL_SPEED_THRESHOLD_MPS]
        tangential = [r for r in recs if abs(r.gt_radial_vel) < RADIAL_SPEED_THRESHOLD_MPS]
        tangential_moving = [
            r for r in tangential if r.gt_speed >= LOW_SPEED_THRESHOLD_MPS
        ]
        return {
            "overall": _summarize_moe_bucket(recs),
            "radial": _summarize_moe_bucket(radial),
            "tangential": _summarize_moe_bucket(tangential),
            "tangential_moving": _summarize_moe_bucket(tangential_moving),
        }

    orientation_summary = {
        "overall": _radial_tangential_group(matched_records),
        "vehicles_and_cyclists": _radial_tangential_group(veh_recs),
        "pedestrian": _radial_tangential_group(ped_recs),
        "per_class": {
            cls: _radial_tangential_group([r for r in matched_records if r.label == cls])
            for cls in CANONICAL_EVAL_CLASSES
        },
    }

    # Straight vs Turn buckets (diagnostics + BEV AP@0.25/0.50 on Car/mean)
    straight_samples = [s for s in samples if not turning_map.get(s.frame_id, False)]
    turn_samples = [s for s in samples if turning_map.get(s.frame_id, False)]
    straight_recs = [r for r in matched_records if not r.is_turning]
    turn_recs = [r for r in matched_records if r.is_turning]

    def _motion_regime_summary(
        sub_samples: list[FrameSample],
        sub_recs: list[MatchedPairRecord],
    ) -> dict[str, object]:
        car_bev_05 = evaluate_class_ap_r40(
            sub_samples, predictions_by_frame, "Car", 0.50, max_range, metric="bev"
        )["ap_r40"]
        car_bev_025 = evaluate_class_ap_r40(
            sub_samples, predictions_by_frame, "Car", 0.25, max_range, metric="bev"
        )["ap_r40"]
        return {
            "num_frames": len(sub_samples),
            "depth": _summarize_depth_bucket(sub_recs),
            "orientation": _summarize_moe_bucket(sub_recs),
            "car_bev_ap50": float(car_bev_05),
            "car_bev_ap25": float(car_bev_025),
        }

    ego_motion_summary = {
        "straight": _motion_regime_summary(straight_samples, straight_recs),
        "turn": _motion_regime_summary(turn_samples, turn_recs),
    }

    failure_counts = {k: len(v) for k, v in failure_buckets.items()}

    out: dict[str, object] = {
        "sparsity": sparsity_summary,
        "depth": depth_summary,
        "orientation": orientation_summary,
        "ego_motion": ego_motion_summary,
        "failure_bucket_counts": failure_counts,
        "failure_buckets": failure_buckets,
    }
    if include_match_records:
        out["match_records"] = [
            {
                "frame_id": r.frame_id,
                "seq_id": r.seq_id,
                "label": r.label,
                "abs_delta_d": r.abs_delta_d,
                "delta_d": r.delta_d,
                "abs_sin_psi": r.abs_sin_psi,
                "orientation_err_deg": r.orientation_err_deg,
                "gt_radial_vel": r.gt_radial_vel,
                "gt_speed": r.gt_speed,
                "num_points_raw": r.num_points_raw,
                "num_points_accum": r.num_points_accum,
                "is_turning": r.is_turning,
            }
            for r in matched_records
        ]
    return out


__all__ = [
    "BROADSIDE_SIN_THRESHOLD",
    "DEPTH_TOLERANCE_M",
    "RADIAL_SPEED_THRESHOLD_MPS",
    "LOW_SPEED_THRESHOLD_MPS",
    "FAR_RANGE_THRESHOLD_M",
    "MatchedPairRecord",
    "assert_zero_sequence_overlap",
    "compute_diagnostics",
]
