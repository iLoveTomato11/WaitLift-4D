"""Unified physics-refinement and baseline evaluation suite for WaitLift-4D.

Runs strictly local (CPU + optional RTX 3050 for CLIP ViT-B/32 zero-shot):
- Step 0: Unified `DeterministicFallbackProvider()` protocol across Table 1, W5_fixed_h,
          and W2 -> W3_k3 unconfounding (eliminates all cross-table drift).
- E2.0:   Teacher comparison (`W3/W4/W5_fixed_h + Decoupled-Dims`) & principled 180°
          tracklet sign-disambiguation ablation (`heading_disambiguate_vtrk=True`).
- E2.1:   4 univariate physics ablations (`ray_obb` with Oblique 20°-70° bucket,
          `use_anisotropic_map`, `ego_planar_2d`, `kish_shrinkage_lw_decorr`).
- E2.2:   Scan all 33 official TJ4DRadSet `train` sequences for RANSAC turning residuals
          (reporting candidate `train_cal_ext` and `val_turn` sequences).
- E2.3:   Lightweight frozen `CLIP (ViT-B/32)` zero-shot baseline across all 3,632 `test`
          crops (latency `ms/box` vs `Class Acc` vs `mAP`) + `Other`-class analysis.
- E2.4:   2D Oracle ceiling probe (GT-projected 2D boxes -> W3/W4) & `train_cal`
          pseudo-label confidence PR calibration curve.

Outputs:
  - outputs/tj4d/physics_upgrades/physics_upgrades_results.json
  - outputs/tj4d/physics_upgrades/physics_upgrades_results.md
  - outputs/tj4d/physics_upgrades/clip_cache_test.json (when CLIP succeeds)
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
from PIL import Image
from scipy.optimize import linear_sum_assignment

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_SRC_DIR,):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from waitlift4d.vlm.offline_cache import OfflineCacheVLMProvider  # noqa: E402
from waitlift4d.data.tj4d import TJ4DDataset  # noqa: E402
from waitlift4d.detection.yolo_world_cache import YOLOWorldCache  # noqa: E402
from waitlift4d.eval.diagnostics import compute_diagnostics  # noqa: E402
from waitlift4d.eval.kitti_metrics import box3d_to_array, box_to_3d_corners, evaluate_kitti_suite, iou_bev_single  # noqa: E402
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline  # noqa: E402
from waitlift4d.radar.ego_velocity import estimate_ego_velocity  # noqa: E402
from waitlift4d.types import (  # noqa: E402
    Box3D,
    Detection2D,
    FrameSample,
    ObjectPrior,
    canonicalize_label,
    project_radar_to_image,
)
from waitlift4d.vlm.base import BaseVLMProvider, DecoupledVLMProvider  # noqa: E402
from waitlift4d.vlm.fallback import DeterministicFallbackProvider  # noqa: E402


def _cf(val: Any, dec: int = 3) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, dec)


def _load_split(ds: TJ4DDataset, split: str) -> tuple[list[str], list[list[FrameSample]], list[FrameSample]]:
    sids = ds.get_split_sequences(split)
    groups: list[list[FrameSample]] = []
    flat: list[FrameSample] = []
    for sid in sids:
        ss = ds.get_sequence_samples(sid)
        groups.append(ss)
        flat.extend(ss)
    return sids, groups, flat


def _run_and_eval(
    label: str,
    cfg: WaitLiftConfig,
    seq_groups: list[list[FrameSample]],
    all_samples: list[FrameSample],
    dets_map: dict[str, list[Any]],
    provider: BaseVLMProvider,
) -> dict[str, Any]:
    pipe = WaitLiftPipeline(cfg)
    preds: dict[str, list[Box3D]] = {}
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ss in seq_groups:
        sd = [list(dets_map.get(s.frame_id, ())) for s in ss]
        ps, ds = pipe.process_sequence(ss, sd, vlm_provider=provider)
        preds.update(ps)
        records.extend(ds)
    dt = time.perf_counter() - t0
    kitti = evaluate_kitti_suite(all_samples, preds)
    diag = compute_diagnostics(all_samples, preds, pipeline_records=records, window_k=int(cfg.window_k))
    ov50 = kitti["Overall"]["50m"]
    ov70 = kitti["Overall"]["70m"]
    rs50 = kitti["Radar-Supported"]["50m"]
    veh = diag["orientation"]["vehicles_and_cyclists"]
    sp_ov = diag["sparsity"]["overall"]
    sp_ped = diag["sparsity"]["per_class"]["Pedestrian"]
    sp_cyc = diag["sparsity"]["per_class"]["Cyclist"]
    n_pc = int(sp_ped["num_gt"]) + int(sp_cyc["num_gt"])
    zero_pc = (
        100.0
        * (sp_ped["zero_point_frustum_rate"] * sp_ped["num_gt"] + sp_cyc["zero_point_frustum_rate"] * sp_cyc["num_gt"])
        / n_pc
        if n_pc > 0
        else None
    )
    row = {
        "name": label,
        "mode": cfg.mode,
        "k": int(cfg.window_k),
        "offset_mode": cfg.surface_offset_mode,
        "heading_mode": cfg.heading_mode,
        "shrinkage_mode": cfg.shrinkage_mode,
        "car_bev_50_05": _cf(ov50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"], 2),
        "car_bev_50_025": _cf(ov50["bev"]["iou_0.25"]["per_class"]["Car"]["ap_r40"], 2),
        "car_3d_50_05": _cf(ov50["3d"]["iou_0.50"]["per_class"]["Car"]["ap_r40"], 2),
        "truck_bev_50_05": _cf(ov50["bev"]["iou_0.50"]["per_class"]["Truck"]["ap_r40"], 2),
        "cyclist_bev_50_05": _cf(ov50["bev"]["iou_0.50"]["per_class"]["Cyclist"]["ap_r40"], 2),
        "ped_bev_50_025": _cf(ov50["bev"]["iou_0.25"]["per_class"]["Pedestrian"]["ap_r40"], 2),
        "map_bev_50_025": _cf(ov50["bev"]["iou_0.25"]["mAP"], 2),
        "map_3d_50_025": _cf(ov50["3d"]["iou_0.25"]["mAP"], 2),
        "map_bev_50_official": _cf(ov50["bev"]["official"]["mAP"], 2),
        "map_3d_50_official": _cf(ov50["3d"]["official"]["mAP"], 2),
        "map_bev_70_official": _cf(ov70["bev"]["official"]["mAP"], 2),
        "radar_sup_car_bev_50_05": _cf(rs50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"], 2),
        "radar_sup_map_bev_50_official": _cf(rs50["bev"]["official"]["mAP"], 2),
        "support_pct": _cf(100.0 * sp_ov["radar_support_rate"], 2),
        "ped_cyc_zero_pt_pct": _cf(zero_pc, 2),
        "rear_abs_dd": _cf(diag["depth"]["rear_front"]["median_abs_delta_d"], 3),
        "oblique_abs_dd": _cf(diag["depth"]["oblique"]["median_abs_delta_d"], 3),
        "oblique_count": int(diag["depth"]["oblique"]["count"]),
        "broadside_abs_dd": _cf(diag["depth"]["broadside"]["median_abs_delta_d"], 3),
        "within_1_4m_pct": _cf(100.0 * diag["depth"]["overall"]["within_1_4m_rate"], 2),
        "radial_moe_deg": _cf(veh["radial"]["moe_deg"], 2),
        "tangential_moe_deg": _cf(veh["tangential"]["moe_deg"], 2),
        "tang_moving_moe_deg": _cf(veh["tangential_moving"]["moe_deg"], 2),
        "cpu_ms_f": _cf(1000.0 * dt / max(len(all_samples), 1), 2),
    }
    print(
        f"  [{label}] CarBEV@0.5={row['car_bev_50_05']} mAP_BEV={row['map_bev_50_official']} "
        f"mAP_3D={row['map_3d_50_official']} Obl={row['oblique_abs_dd']} "
        f"Broad={row['broadside_abs_dd']} TangMOE={row['tangential_moe_deg']}"
    )
    return row


def _build_oracle_2d_dets(samples: list[FrameSample]) -> dict[str, list[Detection2D]]:
    dets: dict[str, list[Detection2D]] = {}
    for s in samples:
        out: list[Detection2D] = []
        if s.gt_boxes_3d is not None and s.gt_labels is not None:
            ih, iw = s.image_hw
            for gi, (gb, lbl) in enumerate(zip(s.gt_boxes_3d, s.gt_labels)):
                cls = canonicalize_label(lbl)
                if cls == "Other":
                    continue
                if math.hypot(float(gb[0]), float(gb[1])) > 70.0:
                    continue
                corners = box_to_3d_corners(np.asarray(gb, dtype=np.float64))
                uv, depth = project_radar_to_image(corners, s.P2, s.Tr_radar_to_cam)
                valid = (depth > 0.2) & np.all(np.isfinite(uv), axis=1)
                if np.count_nonzero(valid) < 2:
                    continue
                x1 = float(np.clip(np.min(uv[valid, 0]), 0.0, iw - 1.0))
                y1 = float(np.clip(np.min(uv[valid, 1]), 0.0, ih - 1.0))
                x2 = float(np.clip(np.max(uv[valid, 0]), 0.0, iw - 1.0))
                y2 = float(np.clip(np.max(uv[valid, 1]), 0.0, ih - 1.0))
                if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                    continue
                tid = int(s.gt_track_ids[gi]) if (s.gt_track_ids is not None and gi < len(s.gt_track_ids) and s.gt_track_ids[gi] is not None) else None
                out.append(Detection2D(bbox_xyxy=(x1, y1, x2, y2), score=1.0, label=cls, track_id=tid))
        dets[s.frame_id] = out
    return dets


def _run_clip_baseline(
    pack_dir: Path,
    manifest: dict[str, Any],
    clip_cache_path: Path,
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    if clip_cache_path.is_file():
        payload = json.loads(clip_cache_path.read_text(encoding="utf-8"))
        return payload["summary"], payload["by_item_id"]

    try:
        from waitlift4d.vlm.clip_provider import CLIPZeroShotProvider

        prov = CLIPZeroShotProvider(model_name="ViT-B/32")
        items = manifest["items"]
        crops_bgr: list[np.ndarray] = []
        for it in items:
            c = np.asarray(Image.open(pack_dir / it["crop_rel_path"]).convert("RGB"))[:, :, ::-1]
            crops_bgr.append(c if c is not None else np.full((32, 32, 3), 120, dtype=np.uint8))

        preds_by_id: dict[str, str] = {}
        batch_size = 64
        latencies: list[float] = []
        for i in range(0, len(items), batch_size):
            batch_res = prov.classify_batch(crops_bgr[i : i + batch_size])
            for it, (cls_name, conf, lat_ms) in zip(items[i : i + batch_size], batch_res):
                preds_by_id[str(it["item_id"])] = cls_name
                latencies.append(lat_ms)
        prov.unload()

        cls_ok = 0
        cls_tot = 0
        other_tot = 0
        other_pred_dist: dict[str, int] = {}
        for it in items:
            gt = it.get("gt")
            if gt is None:
                continue
            pred_c = preds_by_id[str(it["item_id"])]
            if gt["canonical_class"] == "Other":
                other_tot += 1
                other_pred_dist[pred_c] = other_pred_dist.get(pred_c, 0) + 1
            cls_tot += 1
            if pred_c == gt["canonical_class"]:
                cls_ok += 1

        summary = {
            "model": "CLIP ViT-B/32",
            "device": prov._device,
            "num_boxes": len(items),
            "num_gt_matched": cls_tot,
            "mean_latency_ms_per_box": _cf(np.mean(latencies), 4),
            "class_acc_pct": _cf(100.0 * cls_ok / max(cls_tot, 1), 2),
            "other_gt_matched": other_tot,
            "other_pred_distribution": other_pred_dist,
        }
        clip_cache_path.parent.mkdir(parents=True, exist_ok=True)
        clip_cache_path.write_text(
            json.dumps({"summary": summary, "by_item_id": preds_by_id}, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary, preds_by_id
    except Exception as exc:
        print(f"[physics] CLIP baseline skipped: {exc}")
        return {"error": str(exc)}, None


class _ClipOfflineProvider(BaseVLMProvider):
    """Replays cached CLIP class predictions paired with DeterministicFallback anchors."""

    provider_name = "clip:ViT-B/32"

    def __init__(self, manifest: dict[str, Any], by_item_id: dict[str, str], fb: DeterministicFallbackProvider) -> None:
        self.fb = fb
        self.by_bbox: dict[str, str] = {}
        for it in manifest["items"]:
            b = it["radar_stats"].get("bbox_2d")
            if b is not None and len(b) == 4:
                x1, y1, x2, y2 = [round(float(v), 1) for v in b]
                key = f"{str(it['label_2d']).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"
                self.by_bbox[key] = by_item_id.get(str(it["item_id"]), str(it["label_2d"]))

    def get_object_prior(self, crop_bgr: np.ndarray, label_2d: str, radar_stats: dict) -> ObjectPrior:
        b = radar_stats.get("bbox_2d")
        pred_cls = canonicalize_label(label_2d)
        if b is not None and len(b) == 4:
            x1, y1, x2, y2 = [round(float(v), 1) for v in b]
            key = f"{str(label_2d).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"
            pred_cls = self.by_bbox.get(key, pred_cls)
        fb_cls = self.fb.get_object_prior(crop_bgr, pred_cls, radar_stats)
        fb_orig = self.fb.get_object_prior(crop_bgr, label_2d, radar_stats)
        return ObjectPrior(
            canonical_class=pred_cls,
            dims_lwh=fb_cls.dims_lwh,
            facing_hint=fb_orig.facing_hint,
            confidence=0.7,
            provider_name=self.provider_name,
            raw_reason="clip_cached",
        )


def _pr_calibration_curve(
    samples_cal: list[FrameSample],
    dets_cal: dict[str, list[Any]],
    cfg_teacher: WaitLiftConfig,
    fb: DeterministicFallbackProvider,
) -> list[dict[str, Any]]:
    pipe = WaitLiftPipeline(cfg_teacher)
    scored_preds: list[tuple[float, bool, bool]] = []
    total_gt_50 = 0
    for sid in sorted({s.seq_id for s in samples_cal}):
        ss = [s for s in samples_cal if s.seq_id == sid]
        ps, _ = pipe.process_sequence(ss, [list(dets_cal.get(s.frame_id, ())) for s in ss], vlm_provider=fb)
        for s in ss:
            if s.gt_boxes_3d is None or s.gt_labels is None:
                continue
            gt_b = np.asarray(s.gt_boxes_3d, dtype=np.float64)
            gt_in = [i for i in range(gt_b.shape[0]) if math.hypot(gt_b[i, 0], gt_b[i, 1]) <= 50.0]
            total_gt_50 += len(gt_in)
            pr_list = ps.get(s.frame_id, [])
            for b in pr_list:
                rng = math.hypot(b.center_xyz[0], b.center_xyz[1])
                if rng > 50.0:
                    continue
                pt_factor = 1.0 / (1.0 + math.exp(-(b.num_points_accum - 4.0) / 2.5))
                rng_factor = math.exp(-rng / 60.0)
                comb_score = float(b.score * pt_factor * rng_factor)
                pa = box3d_to_array(b)
                best_iou = 0.0
                for gi in gt_in:
                    if canonicalize_label(s.gt_labels[gi]) == b.label:
                        best_iou = max(best_iou, iou_bev_single(pa, gt_b[gi]))
                scored_preds.append((comb_score, best_iou >= 0.25, best_iou >= 0.50))

    out = []
    for thresh in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        kept = [x for x in scored_preds if x[0] >= thresh]
        n = len(kept)
        if n == 0:
            out.append({"score_thresh": thresh, "kept": 0, "prec_025": None, "rec_025": 0.0, "prec_050": None, "rec_050": 0.0})
            continue
        tp25 = sum(1 for x in kept if x[1])
        tp50 = sum(1 for x in kept if x[2])
        out.append({
            "score_thresh": thresh,
            "kept": n,
            "prec_025": _cf(100.0 * tp25 / n, 2),
            "rec_025": _cf(100.0 * tp25 / max(total_gt_50, 1), 2),
            "prec_050": _cf(100.0 * tp50 / n, 2),
            "rec_050": _cf(100.0 * tp50 / max(total_gt_50, 1), 2),
        })
    return out


def _scan_train_turns(dataset_root: Path) -> list[dict[str, Any]]:
    ds_train = TJ4DDataset(root=dataset_root, split="train")
    rows = []
    for sid in sorted(ds_train.get_split_sequences("train")):
        ss = ds_train.get_sequence_samples(sid)
        res_list = [
            float(estimate_ego_velocity(np.asarray(s.radar_points, dtype=np.float64), inlier_thresh=0.5, max_iters=64, turn_residual_thresh=0.5, seed=42).turn_residual)
            for s in ss
        ]
        arr = np.asarray(res_list, dtype=np.float64)
        rows.append({
            "seq_id": sid,
            "num_frames": len(ss),
            "turn_res_p90": _cf(np.percentile(arr, 90), 3),
            "turn_res_max": _cf(np.max(arr), 3),
            "gt_050_count": int(np.sum(arr > 0.50)),
            "gt_035_count": int(np.sum(arr > 0.35)),
        })
    rows.sort(key=lambda r: r["gt_050_count"], reverse=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run unified physics-refinement evaluation suite.")
    parser.add_argument("--dataset-root", type=str, default="/path/to/TJ4DRadSet")
    parser.add_argument("--det-cache-test", type=str, default="outputs/tj4d/cache/detections_test.json")
    parser.add_argument("--det-cache-train-cal", type=str, default="outputs/tj4d/cache/detections_train_cal.json")
    parser.add_argument("--vlm-cache", type=str, default="outputs/tj4d/vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json")
    parser.add_argument("--pack-dir", type=str, default="outputs/tj4d/vlm_full_test")
    parser.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs/tj4d/physics_upgrades")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ab_cfg = Path(args.ablations_config)
    pack_dir = Path(args.pack_dir)

    print("[physics] Loading TJ4DRadSet test & train_cal splits...")
    ds_test = TJ4DDataset(root=Path(args.dataset_root), split="test")
    _, groups_test, samples_test = _load_split(ds_test, "test")
    ds_cal = TJ4DDataset(root=Path(args.dataset_root), split="train_cal")
    _, _, samples_cal = _load_split(ds_cal, "train_cal")

    dets_test = YOLOWorldCache.load(args.det_cache_test)
    dets_cal = YOLOWorldCache.load(args.det_cache_train_cal)
    manifest = json.loads((pack_dir / "subset_manifest.json").read_text(encoding="utf-8"))

    fb = DeterministicFallbackProvider()
    cloud = OfflineCacheVLMProvider(args.vlm_cache, provider_label="Qwen2.5-VL-7B-Instruct (4-bit NF4)")
    dec_dims = DecoupledVLMProvider(cloud, mode="decoupled_dims", anchor_provider=fb)

    # Step 0: Unified DeterministicFallbackProvider() across Table 1, W5_fixed_h, W2->W3_k3
    print("[physics] Step 0: Unified Table 1 + W4_plus + W5_fixed_h + W2->W3_k3 (DeterministicFallbackProvider)...")
    cfg_w0 = WaitLiftConfig.from_yaml(str(ab_cfg), "W0")
    cfg_w1 = WaitLiftConfig.from_yaml(str(ab_cfg), "W1")
    cfg_w2 = WaitLiftConfig.from_yaml(str(ab_cfg), "W2")
    cfg_w3_k3 = WaitLiftConfig.from_yaml(str(ab_cfg), "W3_k3")
    cfg_w3 = WaitLiftConfig.from_yaml(str(ab_cfg), "W3")
    cfg_w4 = WaitLiftConfig.from_yaml(str(ab_cfg), "W4")
    cfg_w4_plus = WaitLiftConfig.from_yaml(str(ab_cfg), "W4_plus")
    cfg_w5 = WaitLiftConfig.from_yaml(str(ab_cfg), "W5")
    cfg_w5_lw = replace(cfg_w5, mode="W5_fixed_h", shrinkage_mode="kish_shrinkage_lw")
    cfg_w2_dop = replace(cfg_w2, mode="W2_doppler", heading_mode="doppler_only")
    cfg_w3k3_pri = replace(cfg_w3_k3, mode="W3_k3_prior", heading_mode="prior_or_doppler")

    step0_table1 = [
        _run_and_eval("W0", cfg_w0, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W1", cfg_w1, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W2", cfg_w2, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W3_k3", cfg_w3_k3, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W3", cfg_w3, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W4", cfg_w4, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W4_plus", cfg_w4_plus, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W5", cfg_w5, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W5_fixed_h", cfg_w5_lw, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W2_doppler", cfg_w2_dop, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W3_k3_prior", cfg_w3k3_pri, groups_test, samples_test, dets_test, fb),
    ]

    # E2.0: Teacher comparison + principled 180-deg flip disambiguation
    print("[physics] E2.0: Teacher comparison & principled 180-deg flip fix...")
    e2_0_teachers = [
        _run_and_eval("W3 + Decoupled-Dims", cfg_w3, groups_test, samples_test, dets_test, dec_dims),
        _run_and_eval("W4 + Decoupled-Dims", cfg_w4, groups_test, samples_test, dets_test, dec_dims),
        _run_and_eval("W4_plus + Decoupled-Dims", cfg_w4_plus, groups_test, samples_test, dets_test, dec_dims),
        _run_and_eval("W5_fixed_h + Decoupled-Dims", cfg_w5_lw, groups_test, samples_test, dets_test, dec_dims),
        _run_and_eval("W4 + Decoupled-Dims + vtrk_sign", replace(cfg_w4, heading_disambiguate_vtrk=True), groups_test, samples_test, dets_test, dec_dims),
        _run_and_eval("W5 + Decoupled-Dims + vtrk_sign", replace(cfg_w5, heading_disambiguate_vtrk=True), groups_test, samples_test, dets_test, dec_dims),
    ]

    # E2.1: 4 univariate physics ablations (single variable at a time on W4 / W5_fixed_h)
    print("[physics] E2.1: Univariate physics ablations (ray_obb, aniso_map, planar_2d, decorr_kish)...")
    e2_1_physics = [
        _run_and_eval("W4 (baseline view_aware)", cfg_w4, groups_test, samples_test, dets_test, fb),
        _run_and_eval("W4 + ray_obb", replace(cfg_w4, surface_offset_mode="ray_obb"), groups_test, samples_test, dets_test, fb),
        _run_and_eval("W4 + anisotropic_map", replace(cfg_w4, use_anisotropic_map=True), groups_test, samples_test, dets_test, fb),
        _run_and_eval("W4 + planar_2d_ransac", replace(cfg_w4, ego_planar_2d=True), groups_test, samples_test, dets_test, fb),
        _run_and_eval("W5_fixed_h + decorr_kish_lw", replace(cfg_w5_lw, shrinkage_mode="kish_shrinkage_lw_decorr"), groups_test, samples_test, dets_test, fb),
    ]

    # E2.2: Scan all 33 official train sequences for turning residuals
    print("[physics] E2.2: Scanning 33 train sequences for turning residuals...")
    e2_2_turn_scan = _scan_train_turns(Path(args.dataset_root))

    # E2.3: CLIP zero-shot baseline + Other-class analysis
    print("[physics] E2.3: Running lightweight CLIP ViT-B/32 zero-shot baseline...")
    clip_summary, clip_by_id = _run_clip_baseline(pack_dir, manifest, out_dir / "clip_cache_test.json")
    e2_3_clip_rows = []
    if clip_by_id is not None:
        clip_prov = _ClipOfflineProvider(manifest, clip_by_id, fb)
        e2_3_clip_rows = [
            _run_and_eval("W3 + CLIP", cfg_w3, groups_test, samples_test, dets_test, clip_prov),
            _run_and_eval("W4 + CLIP", cfg_w4, groups_test, samples_test, dets_test, clip_prov),
            _run_and_eval("W5_fixed_h + CLIP", cfg_w5_lw, groups_test, samples_test, dets_test, clip_prov),
        ]

    # E2.4: 2D Oracle ceiling probe & train_cal PR calibration curve
    print("[physics] E2.4: Running 2D Oracle ceiling probe & train_cal PR calibration...")
    oracle_dets = _build_oracle_2d_dets(samples_test)
    e2_4_oracle = [
        _run_and_eval("2D-Oracle + W3", cfg_w3, groups_test, samples_test, oracle_dets, fb),
        _run_and_eval("2D-Oracle + W4", cfg_w4, groups_test, samples_test, oracle_dets, fb),
        _run_and_eval("2D-Oracle + W4_plus", cfg_w4_plus, groups_test, samples_test, oracle_dets, fb),
    ]
    e2_4_pr_curve = _pr_calibration_curve(samples_cal, dets_cal, cfg_w4, fb)

    report = {
        "protocol": "Unified DeterministicFallbackProvider() across all Table 1 / W5_fixed_h / W2->W3_k3 rows",
        "step0_unified_table1": step0_table1,
        "e2_0_teacher_and_flip_fix": e2_0_teachers,
        "e2_1_physics_ablations": e2_1_physics,
        "e2_2_train_turn_scan": e2_2_turn_scan,
        "e2_3_clip_summary": clip_summary,
        "e2_3_clip_rows": e2_3_clip_rows,
        "e2_4_oracle_2d": e2_4_oracle,
        "e2_4_pr_calibration": e2_4_pr_curve,
    }
    json_path = out_dir / "physics_upgrades_results.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Physics-Refinement Evaluation Suite (`TJ4DRadSet` Official `test`, 2,040 Frames)",
        "",
        "## Step 0 — Unified Protocol (`DeterministicFallbackProvider()`)",
        "",
        "| Mode | Car BEV@0.5 | Car 3D@0.5 | mAP BEV-Off | mAP 3D-Off | Oblique \\|Δd\\| | Broadside \\|Δd\\| | Tangential MOE (°) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in step0_table1:
        md_lines.append(
            f"| `{r['name']}` | {r['car_bev_50_05']} | {r['car_3d_50_05']} | {r['map_bev_50_official']} | "
            f"{r['map_3d_50_official']} | {r['oblique_abs_dd']} | {r['broadside_abs_dd']} | {r['tangential_moe_deg']} |"
        )
    md_path = out_dir / "physics_upgrades_results.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[physics] Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
