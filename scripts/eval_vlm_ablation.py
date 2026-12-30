"""Pure-CPU Tier 1 Diagnostic Replays & Root-Cause Audits for WaitLift-4D.

Runs zero-GPU, zero-API-cost diagnostics on the official TJ4DRadSet splits
using the frozen 2D detection cache and cloud-generated Qwen2.5-VL-7B 4-bit cache:

- E1.1: Extended Table 2 on full 2,040-frame `test` split:
  - W5 + {Fallback, Full, Decoupled-Dims, Decoupled-Facing, Decoupled-Class}
  - W3 + {Fallback, Decoupled-Dims, Decoupled-Class}
  - Exact cache hit/miss verification and Table 1 W5 vs Table 2 Fallback diff audit
- E1.2: W5 fixed-height (`kish_shrinkage_lw`) ablation on all 2,040 `test` frames
  (comparing against W4 and W5 with vlm_provider=None, plus W5_lw + Decoupled-Dims)
- E1.3: Five root-cause quantitative audits:
  (a) Table 2 Tangential MOE paradox breakdown by heading_source & facing_hint
  (b) Cyclist BEV@0.5 = 0.00 error decomposition
  (c) W0/W1 Tangential MOE = 3.6 deg bucketing bias audit (static vs moving)
  (d) W2 -> W3_k3 single-variable unconfounding (W2_doppler & W3_k3_prior)
  (e) train_cal vs test distribution & RANSAC turn residual gap audit

Outputs:
  - outputs/tj4d/vlm_ablation/vlm_ablation_report.json
  - outputs/tj4d/vlm_ablation/vlm_ablation_report.md
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_SRC_DIR,):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from waitlift4d.vlm.offline_cache import OfflineCacheVLMProvider  # noqa: E402
from waitlift4d.data.tj4d import TJ4DDataset  # noqa: E402
from waitlift4d.detection.yolo_world_cache import YOLOWorldCache  # noqa: E402
from waitlift4d.eval.diagnostics import (  # noqa: E402
    LOW_SPEED_THRESHOLD_MPS,
    RADIAL_SPEED_THRESHOLD_MPS,
    _estimate_gt_velocities_fallback,
    compute_diagnostics,
)
from waitlift4d.eval.kitti_metrics import (  # noqa: E402
    box3d_to_array,
    box_to_3d_corners,
    evaluate_kitti_suite,
    iou_bev_single,
)
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline  # noqa: E402
from waitlift4d.radar.ego_velocity import estimate_ego_velocity  # noqa: E402
from waitlift4d.types import (  # noqa: E402
    Box3D,
    FrameSample,
    ObjectPrior,
    canonicalize_label,
    project_radar_to_image,
    wrap_angle,
)
from waitlift4d.vlm.base import BaseVLMProvider, DecoupledVLMProvider  # noqa: E402
from waitlift4d.vlm.fallback import DeterministicFallbackProvider  # noqa: E402


def _clean_float(val: Any, dec: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, dec)


def _load_split_samples(
    ds: TJ4DDataset,
    split: str,
) -> tuple[list[str], list[list[FrameSample]], list[FrameSample]]:
    seq_ids = ds.get_split_sequences(split)
    seq_groups: list[list[FrameSample]] = []
    flat: list[FrameSample] = []
    for sid in seq_ids:
        ss = ds.get_sequence_samples(sid)
        seq_groups.append(ss)
        flat.extend(ss)
    return seq_ids, seq_groups, flat


def _run_pipeline_on_loaded(
    cfg: WaitLiftConfig,
    seq_groups: list[list[FrameSample]],
    dets_map: dict[str, list[Any]],
    vlm_provider: BaseVLMProvider | None = None,
) -> tuple[dict[str, list[Box3D]], list[dict[str, Any]], float]:
    pipeline = WaitLiftPipeline(cfg)
    preds: dict[str, list[Box3D]] = {}
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for seq_samples in seq_groups:
        seq_dets = [list(dets_map.get(s.frame_id, ())) for s in seq_samples]
        preds_seq, diag_seq = pipeline.process_sequence(
            seq_samples, seq_dets, vlm_provider=vlm_provider
        )
        preds.update(preds_seq)
        records.extend(diag_seq)
    elapsed_s = time.perf_counter() - t0
    return preds, records, elapsed_s


def _summarize_run(
    name: str,
    cfg: WaitLiftConfig,
    all_samples: list[FrameSample],
    preds: dict[str, list[Box3D]],
    records: list[dict[str, Any]],
    elapsed_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    kitti = evaluate_kitti_suite(all_samples, preds)
    diag = compute_diagnostics(
        all_samples,
        preds,
        pipeline_records=records,
        include_match_records=True,
        window_k=int(cfg.window_k),
    )
    ov50 = kitti["Overall"]["50m"]
    ov70 = kitti["Overall"]["70m"]
    rs50 = kitti["Radar-Supported"]["50m"]
    veh_ori = diag["orientation"]["vehicles_and_cyclists"]
    ped_ori = diag["orientation"]["pedestrian"]
    sp_ov = diag["sparsity"]["overall"]
    sp_ped = diag["sparsity"]["per_class"]["Pedestrian"]
    sp_cyc = diag["sparsity"]["per_class"]["Cyclist"]
    ped_cyc_zero = None
    n_pc = int(sp_ped["num_gt"]) + int(sp_cyc["num_gt"])
    if n_pc > 0:
        z_pc = sp_ped["zero_point_frustum_rate"] * sp_ped["num_gt"] + sp_cyc["zero_point_frustum_rate"] * sp_cyc["num_gt"]
        ped_cyc_zero = 100.0 * z_pc / n_pc

    summary = {
        "name": name,
        "mode": cfg.mode,
        "window_k": int(cfg.window_k),
        "heading_mode": cfg.heading_mode,
        "shrinkage_mode": cfg.shrinkage_mode,
        "car_bev_50_05": _clean_float(ov50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"], 2),
        "car_bev_50_025": _clean_float(ov50["bev"]["iou_0.25"]["per_class"]["Car"]["ap_r40"], 2),
        "car_3d_50_05": _clean_float(ov50["3d"]["iou_0.50"]["per_class"]["Car"]["ap_r40"], 2),
        "truck_bev_50_05": _clean_float(ov50["bev"]["iou_0.50"]["per_class"]["Truck"]["ap_r40"], 2),
        "cyclist_bev_50_05": _clean_float(ov50["bev"]["iou_0.50"]["per_class"]["Cyclist"]["ap_r40"], 2),
        "cyclist_bev_50_025": _clean_float(ov50["bev"]["iou_0.25"]["per_class"]["Cyclist"]["ap_r40"], 2),
        "ped_bev_50_025": _clean_float(ov50["bev"]["iou_0.25"]["per_class"]["Pedestrian"]["ap_r40"], 2),
        "map_bev_50_025": _clean_float(ov50["bev"]["iou_0.25"]["mAP"], 2),
        "map_3d_50_025": _clean_float(ov50["3d"]["iou_0.25"]["mAP"], 2),
        "map_bev_50_official": _clean_float(ov50["bev"]["official"]["mAP"], 2),
        "map_3d_50_official": _clean_float(ov50["3d"]["official"]["mAP"], 2),
        "map_bev_70_official": _clean_float(ov70["bev"]["official"]["mAP"], 2),
        "radar_sup_car_bev_50_05": _clean_float(rs50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"], 2),
        "radar_sup_map_bev_50_official": _clean_float(rs50["bev"]["official"]["mAP"], 2),
        "support_pct": _clean_float(100.0 * sp_ov["radar_support_rate"], 2),
        "ped_cyc_zero_pt_pct": _clean_float(ped_cyc_zero, 2),
        "rear_med_abs_delta_d_m": _clean_float(diag["depth"]["rear_front"]["median_abs_delta_d"], 3),
        "broadside_med_abs_delta_d_m": _clean_float(diag["depth"]["broadside"]["median_abs_delta_d"], 3),
        "within_1_4m_pct": _clean_float(100.0 * diag["depth"]["overall"]["within_1_4m_rate"], 2),
        "radial_moe_veh_deg": _clean_float(veh_ori["radial"]["moe_deg"], 2),
        "tangential_moe_veh_deg": _clean_float(veh_ori["tangential"]["moe_deg"], 2),
        "tangential_moving_moe_veh_deg": _clean_float(veh_ori["tangential_moving"]["moe_deg"], 2),
        "tangential_count": int(veh_ori["tangential"]["count"]),
        "tangential_moving_count": int(veh_ori["tangential_moving"]["count"]),
        "ped_moe_deg": _clean_float(ped_ori["overall"]["moe_deg"], 2),
        "cpu_ms_per_frame": _clean_float(1000.0 * elapsed_s / max(len(all_samples), 1), 2),
    }
    return summary, diag


def _evaluate_prior_metrics_for_variant(
    manifest: dict[str, Any],
    offline_cache: OfflineCacheVLMProvider,
    fb_provider: DeterministicFallbackProvider,
    mode: str,
) -> dict[str, Any]:
    """Compute prior-level accuracy metrics across all 3,632 manifest items."""
    cls_correct = 0
    cls_total = 0
    dim_all: list[float] = []
    dim_l: list[float] = []
    dim_w: list[float] = []
    dim_h: list[float] = []
    fac_correct = 0
    fac_known = 0
    fac_total = 0

    for item in manifest["items"]:
        if mode == "fallback":
            prior = fb_provider.get_object_prior(
                np.zeros((8, 8, 3), dtype=np.uint8), item["label_2d"], item["radar_stats"]
            )
        else:
            hit = offline_cache.get_by_item_id(str(item["item_id"]))
            if hit is None:
                continue
            vlm_p, _ = hit

            class _OneShot(BaseVLMProvider):
                provider_name = vlm_p.provider_name

                def get_object_prior(self, *_args: Any, **_kwargs: Any) -> ObjectPrior:
                    return vlm_p

            dec = DecoupledVLMProvider(_OneShot(), mode=mode, anchor_provider=fb_provider)
            prior = dec.get_object_prior(
                np.zeros((8, 8, 3), dtype=np.uint8), item["label_2d"], item["radar_stats"]
            )

        gt = item.get("gt")
        if gt is not None:
            cls_total += 1
            if prior.canonical_class == gt["canonical_class"]:
                cls_correct += 1
            gl, gw, gh = [float(v) for v in gt["dims_lwh"]]
            pl, pw, ph = [float(v) for v in prior.dims_lwh]
            dl, dw, dh = abs(pl - gl), abs(pw - gw), abs(ph - gh)
            dim_l.append(dl)
            dim_w.append(dw)
            dim_h.append(dh)
            dim_all.append((dl + dw + dh) / 3.0)
            if gt["canonical_class"] != "Pedestrian":
                fac_total += 1
                if prior.facing_hint != "unknown":
                    fac_known += 1
                    if prior.facing_hint == gt["facing"]:
                        fac_correct += 1

    return {
        "num_gt_matched": cls_total,
        "class_acc_pct": _clean_float(100.0 * cls_correct / cls_total, 2) if cls_total else None,
        "dim_mae_m": _clean_float(np.mean(dim_all), 4) if dim_all else None,
        "dim_mae_l_m": _clean_float(np.mean(dim_l), 4) if dim_l else None,
        "dim_mae_w_m": _clean_float(np.mean(dim_w), 4) if dim_w else None,
        "dim_mae_h_m": _clean_float(np.mean(dim_h), 4) if dim_h else None,
        "facing_acc_pct": _clean_float(100.0 * fac_correct / fac_known, 2) if fac_known else None,
        "facing_cov_pct": _clean_float(100.0 * fac_known / fac_total, 2) if fac_total else None,
    }


def _audit_tangential_moe_paradox(
    all_samples: list[FrameSample],
    preds_by_variant: dict[str, dict[str, list[Box3D]]],
) -> dict[str, Any]:
    """Audit E1.3(a): Why does Table 2 Tangential MOE worsen when Facing Acc doubles?"""
    fallback_vels = _estimate_gt_velocities_fallback(all_samples)
    out: dict[str, Any] = {}

    for vname, preds_map in preds_by_variant.items():
        by_source: dict[str, list[tuple[float, float]]] = {}
        by_class: dict[str, list[tuple[float, float]]] = {}
        all_pairs: list[tuple[float, float, str, str, float]] = []

        for sample in all_samples:
            if sample.gt_boxes_3d is None or sample.gt_labels is None:
                continue
            gt_boxes = np.asarray(sample.gt_boxes_3d, dtype=np.float64)
            gt_labels = [canonicalize_label(l) for l in sample.gt_labels]
            preds = list(preds_map.get(sample.frame_id, ()))
            pred_arrays = [box3d_to_array(p) for p in preds]
            pred_labels = [canonicalize_label(p.label) for p in preds]

            for cls in ("Car", "Truck", "Cyclist"):
                g_idx = [i for i, l in enumerate(gt_labels) if l == cls and math.hypot(gt_boxes[i, 0], gt_boxes[i, 1]) <= 50.0]
                p_idx = [j for j, l in enumerate(pred_labels) if l == cls and math.hypot(pred_arrays[j][0], pred_arrays[j][1]) <= 50.0]
                if not g_idx or not p_idx:
                    continue
                cost = np.zeros((len(g_idx), len(p_idx)), dtype=np.float64)
                for ri, gi in enumerate(g_idx):
                    for cj, pj in enumerate(p_idx):
                        cost[ri, cj] = math.hypot(pred_arrays[pj][0] - gt_boxes[gi, 0], pred_arrays[pj][1] - gt_boxes[gi, 1])
                r_ind, c_ind = linear_sum_assignment(cost)
                for ri, cj in zip(r_ind, c_ind):
                    if cost[ri, cj] > 5.0:
                        continue
                    gi = g_idx[ri]
                    pj = p_idx[cj]
                    gb = gt_boxes[gi]
                    pr = preds[pj]
                    r_gt = math.hypot(float(gb[0]), float(gb[1]))
                    vx, vy = fallback_vels.get((sample.frame_id, gi), (0.0, 0.0))
                    vr = vx * (float(gb[0]) / max(r_gt, 1e-6)) + vy * (float(gb[1]) / max(r_gt, 1e-6))
                    spd = math.hypot(vx, vy)
                    if abs(vr) >= RADIAL_SPEED_THRESHOLD_MPS:
                        continue
                    oe = math.degrees(abs(wrap_angle(float(pr.yaw_rad) - float(gb[6]))))
                    oe_mod = min(oe, 180.0 - oe)
                    src = str(pr.heading_source)
                    by_source.setdefault(src, []).append((oe, oe_mod))
                    by_class.setdefault(cls, []).append((oe, oe_mod))
                    all_pairs.append((oe, oe_mod, src, cls, spd))

        src_summary = {}
        for src, vals in sorted(by_source.items()):
            oes = [v[0] for v in vals]
            mods = [v[1] for v in vals]
            src_summary[src] = {
                "count": len(vals),
                "moe_deg": _clean_float(np.mean(oes), 2),
                "median_oe_deg": _clean_float(np.median(oes), 2),
                "moe_mod_pi_deg": _clean_float(np.mean(mods), 2),
                "flip_gt_135_pct": _clean_float(100.0 * np.mean(np.array(oes) > 135.0), 2),
                "ortho_60_120_pct": _clean_float(100.0 * np.mean((np.array(oes) >= 60.0) & (np.array(oes) <= 120.0)), 2),
            }
        cls_summary = {}
        for cls, vals in sorted(by_class.items()):
            oes = [v[0] for v in vals]
            cls_summary[cls] = {
                "count": len(vals),
                "moe_deg": _clean_float(np.mean(oes), 2),
                "moe_mod_pi_deg": _clean_float(np.mean([v[1] for v in vals]), 2),
            }
        oes_all = [p[0] for p in all_pairs]
        out[vname] = {
            "count": len(all_pairs),
            "moe_deg": _clean_float(np.mean(oes_all), 2) if oes_all else None,
            "moe_mod_pi_deg": _clean_float(np.mean([p[1] for p in all_pairs]), 2) if oes_all else None,
            "by_heading_source": src_summary,
            "by_class": cls_summary,
        }
    return out


def _project_gt_2d(sample: FrameSample, gt_box: np.ndarray) -> tuple[float, float, float, float] | None:
    corners = box_to_3d_corners(gt_box)
    uv, depth = project_radar_to_image(corners, sample.P2, sample.Tr_radar_to_cam)
    valid = (depth > 0.2) & np.all(np.isfinite(uv), axis=1)
    if np.count_nonzero(valid) < 2:
        return None
    ih, iw = sample.image_hw
    x1 = float(np.clip(np.min(uv[valid, 0]), 0.0, iw - 1.0))
    y1 = float(np.clip(np.min(uv[valid, 1]), 0.0, ih - 1.0))
    x2 = float(np.clip(np.max(uv[valid, 0]), 0.0, iw - 1.0))
    y2 = float(np.clip(np.max(uv[valid, 1]), 0.0, ih - 1.0))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


def _iou_2d_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _audit_cyclist_zero_ap(
    all_samples: list[FrameSample],
    dets_map: dict[str, list[Any]],
    preds_w5: dict[str, list[Box3D]],
    preds_dec_dims: dict[str, list[Box3D]],
) -> dict[str, Any]:
    """Audit E1.3(b): Decompose Cyclist BEV@0.5 = 0.00 error sources on test (50m)."""
    total_gt = 0
    matched_any_2d = 0
    matched_cls_counts: dict[str, int] = {}

    for sample in all_samples:
        if sample.gt_boxes_3d is None or sample.gt_labels is None:
            continue
        dets = dets_map.get(sample.frame_id, [])
        for gi, (gb, raw_lbl) in enumerate(zip(sample.gt_boxes_3d, sample.gt_labels)):
            if canonicalize_label(raw_lbl) != "Cyclist":
                continue
            if math.hypot(float(gb[0]), float(gb[1])) > 50.0:
                continue
            total_gt += 1
            b2d = _project_gt_2d(sample, np.asarray(gb, dtype=np.float64))
            if b2d is None:
                continue
            best_iou = 0.0
            best_lbl = None
            for d in dets:
                iou = _iou_2d_xyxy(b2d, d.bbox_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_lbl = canonicalize_label(d.label)
            if best_iou >= 0.25 and best_lbl is not None:
                matched_any_2d += 1
                matched_cls_counts[best_lbl] = matched_cls_counts.get(best_lbl, 0) + 1

    def _bev_stats(preds_map: dict[str, list[Box3D]]) -> dict[str, Any]:
        center_errs = []
        oerrs = []
        oerrs_mod = []
        ious = []
        n_pred_cyc = 0
        for sample in all_samples:
            if sample.gt_boxes_3d is None or sample.gt_labels is None:
                continue
            gt_boxes = np.asarray(sample.gt_boxes_3d, dtype=np.float64)
            gt_cyc = [i for i, l in enumerate(sample.gt_labels) if canonicalize_label(l) == "Cyclist" and math.hypot(gt_boxes[i, 0], gt_boxes[i, 1]) <= 50.0]
            pr_cyc = [p for p in preds_map.get(sample.frame_id, ()) if canonicalize_label(p.label) == "Cyclist" and math.hypot(p.center_xyz[0], p.center_xyz[1]) <= 50.0]
            n_pred_cyc += len(pr_cyc)
            if not gt_cyc or not pr_cyc:
                continue
            pr_arr = [box3d_to_array(p) for p in pr_cyc]
            cost = np.zeros((len(gt_cyc), len(pr_cyc)), dtype=np.float64)
            for ri, gi in enumerate(gt_cyc):
                for cj, pa in enumerate(pr_arr):
                    cost[ri, cj] = math.hypot(pa[0] - gt_boxes[gi, 0], pa[1] - gt_boxes[gi, 1])
            r_ind, c_ind = linear_sum_assignment(cost)
            for ri, cj in zip(r_ind, c_ind):
                if cost[ri, cj] > 5.0:
                    continue
                gb = gt_boxes[gt_cyc[ri]]
                pa = pr_arr[cj]
                center_errs.append(cost[ri, cj])
                oe = math.degrees(abs(wrap_angle(float(pa[6]) - float(gb[6]))))
                oerrs.append(oe)
                oerrs_mod.append(min(oe, 180.0 - oe))
                ious.append(iou_bev_single(pa, gb))

        arr_iou = np.array(ious, dtype=np.float64)
        return {
            "num_pred_cyclist_50m": n_pred_cyc,
            "num_matched_5m": len(ious),
            "median_center_err_m": _clean_float(np.median(center_errs), 3) if center_errs else None,
            "median_oe_deg": _clean_float(np.median(oerrs), 2) if oerrs else None,
            "median_oe_mod_pi_deg": _clean_float(np.median(oerrs_mod), 2) if oerrs_mod else None,
            "iou_ge_050": int(np.sum(arr_iou >= 0.50)) if ious else 0,
            "iou_025_to_050": int(np.sum((arr_iou >= 0.25) & (arr_iou < 0.50))) if ious else 0,
            "iou_lt_025": int(np.sum(arr_iou < 0.25)) if ious else 0,
        }

    return {
        "total_gt_cyclist_50m": total_gt,
        "matched_any_2d_det_iou25": matched_any_2d,
        "recall_any_2d_det_pct": _clean_float(100.0 * matched_any_2d / max(total_gt, 1), 2),
        "matched_2d_label_breakdown": matched_cls_counts,
        "w5_fallback_bev": _bev_stats(preds_w5),
        "w5_decoupled_dims_bev": _bev_stats(preds_dec_dims),
    }


def _audit_w0_tangential_bias(
    all_samples: list[FrameSample],
    preds_w0: dict[str, list[Box3D]],
) -> dict[str, Any]:
    """Audit E1.3(c): Why is W0 (yaw=0) Tangential MOE only 3.6 deg?"""
    fallback_vels = _estimate_gt_velocities_fallback(all_samples)
    static_yaws: list[float] = []
    moving_yaws: list[float] = []
    all_yaws: list[float] = []
    static_cnt = 0
    moving_cnt = 0
    total_cnt = 0

    for sample in all_samples:
        if sample.gt_boxes_3d is None or sample.gt_labels is None:
            continue
        gt_boxes = np.asarray(sample.gt_boxes_3d, dtype=np.float64)
        gt_labels = [canonicalize_label(l) for l in sample.gt_labels]
        preds = list(preds_w0.get(sample.frame_id, ()))
        pred_arrays = [box3d_to_array(p) for p in preds]
        pred_labels = [canonicalize_label(p.label) for p in preds]

        for cls in ("Car", "Truck", "Cyclist"):
            g_idx = [i for i, l in enumerate(gt_labels) if l == cls and math.hypot(gt_boxes[i, 0], gt_boxes[i, 1]) <= 50.0]
            p_idx = [j for j, l in enumerate(pred_labels) if l == cls and math.hypot(pred_arrays[j][0], pred_arrays[j][1]) <= 50.0]
            if not g_idx or not p_idx:
                continue
            cost = np.zeros((len(g_idx), len(p_idx)), dtype=np.float64)
            for ri, gi in enumerate(g_idx):
                for cj, pj in enumerate(p_idx):
                    cost[ri, cj] = math.hypot(pred_arrays[pj][0] - gt_boxes[gi, 0], pred_arrays[pj][1] - gt_boxes[gi, 1])
            r_ind, c_ind = linear_sum_assignment(cost)
            for ri, cj in zip(r_ind, c_ind):
                if cost[ri, cj] > 5.0:
                    continue
                gi = g_idx[ri]
                gb = gt_boxes[gi]
                r_gt = math.hypot(float(gb[0]), float(gb[1]))
                vx, vy = fallback_vels.get((sample.frame_id, gi), (0.0, 0.0))
                vr = vx * (float(gb[0]) / max(r_gt, 1e-6)) + vy * (float(gb[1]) / max(r_gt, 1e-6))
                spd = math.hypot(vx, vy)
                if abs(vr) >= RADIAL_SPEED_THRESHOLD_MPS:
                    continue
                total_cnt += 1
                abs_yaw = math.degrees(abs(wrap_angle(float(gb[6]))))
                all_yaws.append(abs_yaw)
                if spd < LOW_SPEED_THRESHOLD_MPS:
                    static_cnt += 1
                    static_yaws.append(abs_yaw)
                else:
                    moving_cnt += 1
                    moving_yaws.append(abs_yaw)

    arr = np.array(all_yaws, dtype=np.float64)
    return {
        "total_tangential_matched": total_cnt,
        "static_count": static_cnt,
        "static_pct": _clean_float(100.0 * static_cnt / max(total_cnt, 1), 2),
        "moving_count": moving_cnt,
        "moving_pct": _clean_float(100.0 * moving_cnt / max(total_cnt, 1), 2),
        "abs_gt_yaw_mean_deg": _clean_float(np.mean(arr), 2) if total_cnt else None,
        "abs_gt_yaw_median_deg": _clean_float(np.median(arr), 2) if total_cnt else None,
        "abs_gt_yaw_lt_10deg_pct": _clean_float(100.0 * np.mean(arr < 10.0), 2) if total_cnt else None,
        "static_abs_gt_yaw_mean_deg": _clean_float(np.mean(static_yaws), 2) if static_yaws else None,
        "moving_abs_gt_yaw_mean_deg": _clean_float(np.mean(moving_yaws), 2) if moving_yaws else None,
    }


def _audit_split_gap(
    ds: TJ4DDataset,
    split: str,
    dets_map: dict[str, list[Any]],
) -> dict[str, Any]:
    """Audit E1.3(e): Summarize GT distribution, 2D recall, and RANSAC turn residuals for a split."""
    seq_ids, seq_groups, all_samples = _load_split_samples(ds, split)
    cls_counts: dict[str, int] = {}
    ranges: list[float] = []
    det_total = 0
    matched_2d_any = 0
    gt_total_50 = 0
    turn_residuals: list[float] = []

    for s in all_samples:
        dets = dets_map.get(s.frame_id, [])
        det_total += len(dets)
        ego_res = estimate_ego_velocity(
            radar_points=np.asarray(s.radar_points, dtype=np.float64),
            inlier_thresh=0.50,
            max_iters=96,
            turn_residual_thresh=0.50,
            seed=42,
        )
        turn_residuals.append(float(ego_res.turn_residual))

        if s.gt_boxes_3d is None or s.gt_labels is None:
            continue
        for gb, raw_lbl in zip(s.gt_boxes_3d, s.gt_labels):
            r = math.hypot(float(gb[0]), float(gb[1]))
            if r > 50.0:
                continue
            gt_total_50 += 1
            cls = canonicalize_label(raw_lbl)
            cls_counts[cls] = cls_counts.get(cls, 0) + 1
            ranges.append(r)
            b2d = _project_gt_2d(s, np.asarray(gb, dtype=np.float64))
            if b2d is not None and any(_iou_2d_xyxy(b2d, d.bbox_xyxy) >= 0.25 for d in dets):
                matched_2d_any += 1

    tr = np.array(turn_residuals, dtype=np.float64)
    return {
        "split": split,
        "num_seqs": len(seq_ids),
        "seq_ids": seq_ids,
        "num_frames": len(all_samples),
        "num_2d_dets": det_total,
        "num_gt_50m": gt_total_50,
        "gt_class_counts_50m": cls_counts,
        "mean_gt_range_m": _clean_float(np.mean(ranges), 2) if ranges else None,
        "median_gt_range_m": _clean_float(np.median(ranges), 2) if ranges else None,
        "recall_any_2d_det_iou25_pct": _clean_float(100.0 * matched_2d_any / max(gt_total_50, 1), 2),
        "turn_res_median": _clean_float(np.median(tr), 3) if tr.size else None,
        "turn_res_p90": _clean_float(np.percentile(tr, 90), 3) if tr.size else None,
        "turn_res_max": _clean_float(np.max(tr), 3) if tr.size else None,
        "turn_res_gt_050_count": int(np.sum(tr > 0.50)) if tr.size else 0,
        "turn_res_gt_050_pct": _clean_float(100.0 * np.mean(tr > 0.50), 2) if tr.size else None,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Tier 1 Zero-GPU Pure-CPU Diagnostic Report (`TJ4DRadSet` Official `test` Split)",
        "",
        "## E1.1 Extended `Table 2` (`W5` & `W3` × Factorized Qwen2.5-VL-7B-4bit Modes)",
        "",
        "| Variant | Class Acc (%) | Dim MAE (m) | Facing Acc / Cov (%) | Car BEV@0.5 | Car 3D@0.5 | mAP BEV@0.25 | mAP BEV-Off | mAP 3D-Off | Broadside \\|Δd\\| (m) | Tangential MOE (°) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["e1_1_extended_table2"]["rows"]:
        p = r.get("prior_metrics", {})
        fc = f"{p.get('facing_acc_pct')} / {p.get('facing_cov_pct')}" if p else "—"
        lines.append(
            f"| `{r['name']}` | {p.get('class_acc_pct', '—')} | {p.get('dim_mae_m', '—')} | {fc} | "
            f"{r['car_bev_50_05']} | {r['car_3d_50_05']} | {r['map_bev_50_025']} | "
            f"{r['map_bev_50_official']} | {r['map_3d_50_official']} | "
            f"{r['broadside_med_abs_delta_d_m']} | {r['tangential_moe_veh_deg']} |"
        )
    lines.extend([
        "",
        f"- Cache verification: `hits={report['e1_1_extended_table2']['cache_hits']}`, `misses={report['e1_1_extended_table2']['cache_misses']}`",
        "",
        "## E1.2 `W5` Fixed-Height (`kish_shrinkage_lw`) Ablation",
        "",
        "| Variant | Car BEV@0.5 | Car 3D@0.5 | mAP BEV-Off | mAP 3D-Off | Broadside \\|Δd\\| (m) | \\|Δd\\|<=1.4m (%) | Tangential MOE (°) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in report["e1_2_fixed_height_ablation"]:
        lines.append(
            f"| `{r['name']}` | {r['car_bev_50_05']} | {r['car_3d_50_05']} | "
            f"{r['map_bev_50_official']} | {r['map_3d_50_official']} | "
            f"{r['broadside_med_abs_delta_d_m']} | {r['within_1_4m_pct']} | {r['tangential_moe_veh_deg']} |"
        )
    lines.extend([
        "",
        "## E1.3(d) `W2 -> W3_k3` Single-Variable Unconfounding",
        "",
        "| Variant | k | heading_mode | Car BEV@0.5 | mAP BEV-Off | mAP 3D-Off | Support (%) | Ped/Cyc Zero-Pt (%) | Broadside \\|Δd\\| | Tangential MOE (°) |",
        "| :--- | :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in report["e1_3d_unconfound_w2_w3k3"]:
        lines.append(
            f"| `{r['name']}` | {r['window_k']} | `{r['heading_mode']}` | {r['car_bev_50_05']} | "
            f"{r['map_bev_50_official']} | {r['map_3d_50_official']} | {r['support_pct']} | "
            f"{r['ped_cyc_zero_pt_pct']} | {r['broadside_med_abs_delta_d_m']} | {r['tangential_moe_veh_deg']} |"
        )
    lines.extend([
        "",
        "## E1.3(a/b/c/e) Root-Cause Audit Highlights",
        "",
        f"- **E1.3(a) Tangential MOE paradox**: see `vlm_ablation_report.json[\"e1_3a_tangential_moe_paradox\"]`.",
        f"- **E1.3(b) Cyclist BEV@0.5 = 0.00**: GT={report['e1_3b_cyclist_decomposition']['total_gt_cyclist_50m']}, "
        f"2D recall (any class, IoU>=0.25)={report['e1_3b_cyclist_decomposition']['recall_any_2d_det_pct']}%, "
        f"labels={report['e1_3b_cyclist_decomposition']['matched_2d_label_breakdown']}.",
        f"- **E1.3(c) W0 Tangential MOE = 3.6° bias**: total={report['e1_3c_w0_tangential_bias']['total_tangential_matched']}, "
        f"static={report['e1_3c_w0_tangential_bias']['static_pct']}%, "
        f"|gt_yaw| mean={report['e1_3c_w0_tangential_bias']['abs_gt_yaw_mean_deg']}°, "
        f"<10°={report['e1_3c_w0_tangential_bias']['abs_gt_yaw_lt_10deg_pct']}%.",
        f"- **E1.3(e) `train_cal` vs `test` gap**: "
        f"`train_cal` mean_range={report['e1_3e_split_gap']['train_cal']['mean_gt_range_m']}m, "
        f"2D recall={report['e1_3e_split_gap']['train_cal']['recall_any_2d_det_iou25_pct']}%, "
        f"turn_res>0.50={report['e1_3e_split_gap']['train_cal']['turn_res_gt_050_count']}/{report['e1_3e_split_gap']['train_cal']['num_frames']}; "
        f"`test` mean_range={report['e1_3e_split_gap']['test']['mean_gt_range_m']}m, "
        f"2D recall={report['e1_3e_split_gap']['test']['recall_any_2d_det_iou25_pct']}%, "
        f"turn_res>0.50={report['e1_3e_split_gap']['test']['turn_res_gt_050_count']}/{report['e1_3e_split_gap']['test']['num_frames']}.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run pure-CPU factorized VLM ablation and diagnostics on TJ4DRadSet.")
    parser.add_argument("--dataset-root", type=str, default="/path/to/TJ4DRadSet")
    parser.add_argument("--det-cache-test", "--det-cache", dest="det_cache_test", type=str, default="outputs/tj4d/cache/detections_test.json")
    parser.add_argument("--det-cache-train-cal", type=str, default="outputs/tj4d/cache/detections_train_cal.json")
    parser.add_argument("--vlm-cache", type=str, default="outputs/tj4d/vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json")
    parser.add_argument("--manifest", type=str, default="outputs/tj4d/vlm_full_test/subset_manifest.json")
    parser.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs/tj4d/vlm_ablation")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ab_cfg = Path(args.ablations_config)

    print("[vlm-ablation] Loading TJ4DRadSet test split & frozen caches...")
    ds_test = TJ4DDataset(root=Path(args.dataset_root), split="test")
    _, seq_groups_test, samples_test = _load_split_samples(ds_test, "test")
    dets_test = YOLOWorldCache.load(args.det_cache_test)
    dets_cal = YOLOWorldCache.load(args.det_cache_train_cal)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    fb = DeterministicFallbackProvider()
    cloud = OfflineCacheVLMProvider(args.vlm_cache, provider_label="Qwen2.5-VL-7B-Instruct (4-bit NF4)")

    # Prior-level accuracy across all 4 modes + fallback
    prior_metrics_map = {
        "fallback": _evaluate_prior_metrics_for_variant(manifest, cloud, fb, "fallback"),
        "full": _evaluate_prior_metrics_for_variant(manifest, cloud, fb, "full"),
        "decoupled_dims": _evaluate_prior_metrics_for_variant(manifest, cloud, fb, "decoupled_dims"),
        "decoupled_facing": _evaluate_prior_metrics_for_variant(manifest, cloud, fb, "decoupled_facing"),
        "decoupled_class": _evaluate_prior_metrics_for_variant(manifest, cloud, fb, "decoupled_class"),
    }
    prior_hits, prior_misses = cloud.cache_hits, cloud.cache_misses
    cloud.cache_hits = 0
    cloud.cache_misses = 0

    cfg_w0 = WaitLiftConfig.from_yaml(str(ab_cfg), "W0")
    cfg_w2 = WaitLiftConfig.from_yaml(str(ab_cfg), "W2")
    cfg_w3_k3 = WaitLiftConfig.from_yaml(str(ab_cfg), "W3_k3")
    cfg_w3 = WaitLiftConfig.from_yaml(str(ab_cfg), "W3")
    cfg_w4 = WaitLiftConfig.from_yaml(str(ab_cfg), "W4")
    cfg_w5 = WaitLiftConfig.from_yaml(str(ab_cfg), "W5")
    cfg_w5_lw = replace(cfg_w5, mode="W5_fixed_h", shrinkage_mode="kish_shrinkage_lw")
    cfg_w2_dop = replace(cfg_w2, mode="W2_doppler", heading_mode="doppler_only")
    cfg_w3k3_pri = replace(cfg_w3_k3, mode="W3_k3_prior", heading_mode="prior_or_doppler")

    # E1.1: Extended Table 2 (W5 & W3)
    print("[vlm-ablation] Running E1.1 Extended Table 2 (W5 & W3)...")
    e1_1_specs = [
        ("W5_Table1_internal_default", cfg_w5, None, None),
        ("W5 + Fallback", cfg_w5, fb, "fallback"),
        ("W5 + Full", cfg_w5, cloud, "full"),
        ("W5 + Decoupled-Dims", cfg_w5, DecoupledVLMProvider(cloud, mode="decoupled_dims", anchor_provider=fb), "decoupled_dims"),
        ("W5 + Decoupled-Facing", cfg_w5, DecoupledVLMProvider(cloud, mode="decoupled_facing", anchor_provider=fb), "decoupled_facing"),
        ("W5 + Decoupled-Class", cfg_w5, DecoupledVLMProvider(cloud, mode="decoupled_class", anchor_provider=fb), "decoupled_class"),
        ("W3 + Fallback", cfg_w3, fb, "fallback"),
        ("W3 + Decoupled-Dims", cfg_w3, DecoupledVLMProvider(cloud, mode="decoupled_dims", anchor_provider=fb), "decoupled_dims"),
        ("W3 + Decoupled-Class", cfg_w3, DecoupledVLMProvider(cloud, mode="decoupled_class", anchor_provider=fb), "decoupled_class"),
    ]
    e1_1_rows: list[dict[str, Any]] = []
    preds_store: dict[str, dict[str, list[Box3D]]] = {}
    for label, cfg, prov, pkey in e1_1_specs:
        preds, recs, dt = _run_pipeline_on_loaded(cfg, seq_groups_test, dets_test, vlm_provider=prov)
        summ, _ = _summarize_run(label, cfg, samples_test, preds, recs, dt)
        if pkey is not None:
            summ["prior_metrics"] = prior_metrics_map[pkey]
        e1_1_rows.append(summ)
        preds_store[label] = preds
        print(f"  -> {label}: Car BEV@0.5={summ['car_bev_50_05']}, mAP BEV-Off={summ['map_bev_50_official']}, mAP 3D-Off={summ['map_3d_50_official']}")

    pipeline_hits, pipeline_misses = cloud.cache_hits, cloud.cache_misses

    # E1.2: W5 fixed-height ablation
    print("[vlm-ablation] Running E1.2 W5 fixed-height (kish_shrinkage_lw) ablation...")
    e1_2_rows: list[dict[str, Any]] = []
    for label, cfg, prov in [
        ("W4 (hard_prior)", cfg_w4, None),
        ("W5 (kish_shrinkage l,w,h)", cfg_w5, None),
        ("W5_fixed_h (kish_shrinkage_lw)", cfg_w5_lw, None),
        ("W5_fixed_h + Decoupled-Dims", cfg_w5_lw, DecoupledVLMProvider(cloud, mode="decoupled_dims", anchor_provider=fb)),
    ]:
        preds, recs, dt = _run_pipeline_on_loaded(cfg, seq_groups_test, dets_test, vlm_provider=prov)
        summ, _ = _summarize_run(label, cfg, samples_test, preds, recs, dt)
        e1_2_rows.append(summ)
        print(f"  -> {label}: Car BEV@0.5={summ['car_bev_50_05']}, Car 3D@0.5={summ['car_3d_50_05']}, Broadside |Δd|={summ['broadside_med_abs_delta_d_m']}")

    # E1.3(d): W2 -> W3_k3 unconfounding
    print("[vlm-ablation] Running E1.3(d) W2 -> W3_k3 unconfounding...")
    e1_3d_rows: list[dict[str, Any]] = []
    for label, cfg in [
        ("W2 (k=1, prior_or_doppler)", cfg_w2),
        ("W2_doppler (k=1, doppler_only)", cfg_w2_dop),
        ("W3_k3_prior (k=3, prior_or_doppler)", cfg_w3k3_pri),
        ("W3_k3 (k=3, doppler_only)", cfg_w3_k3),
        ("W3 (k=5, doppler_only)", cfg_w3),
    ]:
        preds, recs, dt = _run_pipeline_on_loaded(cfg, seq_groups_test, dets_test, vlm_provider=None)
        summ, _ = _summarize_run(label, cfg, samples_test, preds, recs, dt)
        e1_3d_rows.append(summ)
        print(f"  -> {label}: mAP BEV-Off={summ['map_bev_50_official']}, Tangential MOE={summ['tangential_moe_veh_deg']}")

    # E1.3(a): Tangential MOE paradox
    print("[vlm-ablation] Running E1.3(a) Tangential MOE paradox audit...")
    e1_3a = _audit_tangential_moe_paradox(
        samples_test,
        {
            "W5 + Fallback": preds_store["W5 + Fallback"],
            "W5 + Decoupled-Dims": preds_store["W5 + Decoupled-Dims"],
            "W5 + Decoupled-Facing": preds_store["W5 + Decoupled-Facing"],
            "W5 + Decoupled-Class": preds_store["W5 + Decoupled-Class"],
        },
    )

    # E1.3(b): Cyclist decomposition
    print("[vlm-ablation] Running E1.3(b) Cyclist BEV@0.5=0.00 decomposition...")
    e1_3b = _audit_cyclist_zero_ap(
        samples_test,
        dets_test,
        preds_store["W5 + Fallback"],
        preds_store["W5 + Decoupled-Dims"],
    )

    # E1.3(c): W0 Tangential MOE = 3.6 deg bias
    print("[vlm-ablation] Running E1.3(c) W0 Tangential MOE bias audit...")
    preds_w0, _, _ = _run_pipeline_on_loaded(cfg_w0, seq_groups_test, dets_test, vlm_provider=None)
    e1_3c = _audit_w0_tangential_bias(samples_test, preds_w0)

    # E1.3(e): train_cal vs test gap
    print("[vlm-ablation] Running E1.3(e) train_cal vs test gap audit...")
    ds_cal = TJ4DDataset(root=Path(args.dataset_root), split="train_cal")
    e1_3e = {
        "train_cal": _audit_split_gap(ds_cal, "train_cal", dets_cal),
        "test": _audit_split_gap(ds_test, "test", dets_test),
    }

    report = {
        "e1_1_extended_table2": {
            "prior_cache_hits": prior_hits,
            "prior_cache_misses": prior_misses,
            "cache_hits": pipeline_hits,
            "cache_misses": pipeline_misses,
            "table1_vs_table2_fallback_note": (
                "Both Table 1 and Table 2 use the unified DeterministicFallbackProvider() by default "
                "for controlled comparison across all lifting and VLM ablation rows."
            ),
            "rows": e1_1_rows,
        },
        "e1_2_fixed_height_ablation": e1_2_rows,
        "e1_3a_tangential_moe_paradox": e1_3a,
        "e1_3b_cyclist_decomposition": e1_3b,
        "e1_3c_w0_tangential_bias": e1_3c,
        "e1_3d_unconfound_w2_w3k3": e1_3d_rows,
        "e1_3e_split_gap": e1_3e,
    }

    json_path = out_dir / "vlm_ablation_report.json"
    md_path = out_dir / "vlm_ablation_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"[vlm-ablation] Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
