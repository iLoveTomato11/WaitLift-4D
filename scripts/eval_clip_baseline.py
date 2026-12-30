"""Round 3 pure-CPU micro-experiments:
(A) Fill exact Car 3D@0.5 for W5_fixed_h + decorr_kish_lw (DeterministicFallbackProvider).
(B) Fair CLIP ViT-B/32 4-class closed-set + label_2d prior fusion comparison on TJ4DRadSet test.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from waitlift4d.data.tj4d import TJ4DDataset
from waitlift4d.detection.yolo_world_cache import YOLOWorldCache
from waitlift4d.eval.diagnostics import compute_diagnostics
from waitlift4d.eval.kitti_metrics import evaluate_kitti_suite
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline
from waitlift4d.types import ObjectPrior, canonicalize_label
from waitlift4d.vlm.base import BaseVLMProvider
from waitlift4d.vlm.clip_provider import DEFAULT_CLASS_PROMPTS
from waitlift4d.vlm.fallback import DeterministicFallbackProvider


def _run_eval(
    dataset: TJ4DDataset,
    seq_ids: list[str],
    seq_groups: list[list[Any]],
    all_samples: list[Any],
    dets_by_frame: dict[str, list[Any]],
    cfg: WaitLiftConfig,
    vlm_provider: BaseVLMProvider,
) -> dict[str, Any]:
    pipeline = WaitLiftPipeline(cfg)
    preds: dict[str, list[Any]] = {}
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for sid, ss in zip(seq_ids, seq_groups):
        seq_dets = {s.frame_id: dets_by_frame.get(s.frame_id, []) for s in ss}
        ps, rs = pipeline.process_sequence(ss, seq_dets, vlm_provider=vlm_provider)
        preds.update(ps)
        if rs:
            records.extend(rs)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / max(len(all_samples), 1)
    k = evaluate_kitti_suite(all_samples, preds)
    d = compute_diagnostics(all_samples, preds, pipeline_records=records, window_k=int(cfg.window_k))
    ov50 = k["Overall"]["50m"]
    veh = d["orientation"]["vehicles_and_cyclists"]
    return {
        "car_bev_50_05": round(float(ov50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]), 2),
        "car_3d_50_05": round(float(ov50["3d"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]), 2),
        "truck_bev_50_05": round(float(ov50["bev"]["iou_0.50"]["per_class"]["Truck"]["ap_r40"]), 2),
        "cyclist_bev_50_05": round(float(ov50["bev"]["iou_0.50"]["per_class"]["Cyclist"]["ap_r40"]), 2),
        "ped_bev_50_025": round(float(ov50["bev"]["iou_0.25"]["per_class"]["Pedestrian"]["ap_r40"]), 2),
        "map_bev_50_official": round(float(ov50["bev"]["official"]["mAP"]), 2),
        "map_3d_50_official": round(float(ov50["3d"]["official"]["mAP"]), 2),
        "tangential_moe_deg": (
            None if veh["tangential"]["moe_deg"] is None else round(float(veh["tangential"]["moe_deg"]), 2)
        ),
        "cpu_ms_f": round(cpu_ms, 2),
    }


class _ClipDictProvider(BaseVLMProvider):
    def __init__(self, pred_map: dict[str, tuple[str, float]]) -> None:
        self.provider_name = "clip_dict"
        self._map = pred_map
        self._fb = DeterministicFallbackProvider()
        self._fid: str | None = None

    def set_frame_id(self, frame_id: str | None) -> None:
        self._fid = frame_id

    def get_object_prior(self, crop_bgr: np.ndarray, label_2d: str, radar_stats: dict) -> ObjectPrior:
        b = radar_stats.get("bbox_2d")
        key = None
        if self._fid is not None and b is not None and len(b) == 4:
            x1, y1, x2, y2 = [round(float(v), 1) for v in b]
            key = f"{self._fid}|{str(label_2d).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"
        fb_orig = self._fb.get_object_prior(crop_bgr, label_2d, radar_stats)
        if key is not None and key in self._map:
            cls_name, conf = self._map[key]
        else:
            cls_name, conf = fb_orig.canonical_class, fb_orig.confidence
        fb_cls = self._fb.get_object_prior(crop_bgr, cls_name, radar_stats)
        return ObjectPrior(
            canonical_class=cls_name,
            dims_lwh=fb_cls.dims_lwh,
            facing_hint=fb_orig.facing_hint,
            confidence=conf,
            provider_name=self.provider_name,
            raw_reason="clip_fair_eval",
        )


def _eval_class_acc(
    all_samples: list[Any],
    dets_by_frame: dict[str, list[Any]],
    pred_map: dict[str, tuple[str, float]],
) -> tuple[float, int]:
    from scipy.optimize import linear_sum_assignment
    from waitlift4d.eval.kitti_metrics import box_to_3d_corners
    from waitlift4d.types import project_radar_to_image

    correct = 0
    total = 0
    for s in all_samples:
        dets = dets_by_frame.get(s.frame_id, [])
        if not dets or s.gt_boxes_3d is None or len(s.gt_boxes_3d) == 0 or not s.gt_labels:
            continue
        gt_bboxes = []
        gt_labels = []
        for box_arr, lbl in zip(s.gt_boxes_3d, s.gt_labels):
            corners = box_to_3d_corners(np.asarray(box_arr, dtype=np.float64))
            uv, depth = project_radar_to_image(corners, s.P2, s.Tr_radar_to_cam)
            valid = depth > 0.1
            if np.sum(valid) < 2:
                continue
            x1 = float(np.clip(np.min(uv[valid, 0]), 0.0, s.image_hw[1]))
            y1 = float(np.clip(np.min(uv[valid, 1]), 0.0, s.image_hw[0]))
            x2 = float(np.clip(np.max(uv[valid, 0]), 0.0, s.image_hw[1]))
            y2 = float(np.clip(np.max(uv[valid, 1]), 0.0, s.image_hw[0]))
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                gt_bboxes.append((x1, y1, x2, y2))
                gt_labels.append(canonicalize_label(lbl))
        if not gt_bboxes:
            continue
        iou_mat = np.zeros((len(dets), len(gt_bboxes)), dtype=np.float64)
        for i, d in enumerate(dets):
            dx1, dy1, dx2, dy2 = d.bbox_xyxy
            da = max(dx2 - dx1, 0.0) * max(dy2 - dy1, 0.0)
            for j, (gx1, gy1, gx2, gy2) in enumerate(gt_bboxes):
                ga = max(gx2 - gx1, 0.0) * max(gy2 - gy1, 0.0)
                ix = max(0.0, min(dx2, gx2) - max(dx1, gx1))
                iy = max(0.0, min(dy2, gy2) - max(dy1, gy1))
                inter = ix * iy
                iou_mat[i, j] = inter / max(da + ga - inter, 1e-12)
        ri, ci = linear_sum_assignment(-iou_mat)
        for i, j in zip(ri, ci):
            if iou_mat[i, j] < 0.30:
                continue
            b = dets[i].bbox_xyxy
            x1, y1, x2, y2 = [round(float(v), 1) for v in b]
            key = f"{s.frame_id}|{str(dets[i].label).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"
            if key not in pred_map:
                continue
            total += 1
            if pred_map[key][0] == gt_labels[j]:
                correct += 1
    acc = (100.0 * correct / total) if total > 0 else 0.0
    return round(acc, 2), total


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Round 3 pure-CPU/local micro-experiments.")
    parser.add_argument("--dataset-root", type=str, default="/path/to/TJ4DRadSet")
    parser.add_argument("--det-cache", type=str, default="outputs/tj4d/cache/detections_test.json")
    parser.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    parser.add_argument("--output", type=str, default="outputs/tj4d/clip_baseline_results.json")
    args = parser.parse_args()
    dataset_root = Path(args.dataset_root)
    det_cache = Path(args.det_cache)
    ab_cfg = Path(args.ablations_config)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = TJ4DDataset(root=dataset_root, split="test")
    seq_ids = ds.get_split_sequences("test")
    seq_groups = [ds.get_sequence_samples(sid) for sid in seq_ids]
    all_samples = [s for g in seq_groups for s in g]
    dets_by_frame = YOLOWorldCache.load(det_cache)
    fb = DeterministicFallbackProvider()

    # Evaluate W5_fixed_h + decorr_kish_lw baseline
    cfg_a = replace(
        WaitLiftConfig.from_yaml(ab_cfg, "W5_fixed_h"),
        shrinkage_mode="kish_shrinkage_lw_decorr",
        shrinkage_voxel_size_m=0.4,
    )
    res_a = _run_eval(ds, seq_ids, seq_groups, all_samples, dets_by_frame, cfg_a, fb)
    print("W5_fixed_h + decorr_kish_lw:", json.dumps(res_a))

    # Micro-Experiment B: CLIP ViT-B/32 fair 4-class closed-set & 4-class + label_2d prior fusion
    import clip
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    cls4 = ["Car", "Truck", "Cyclist", "Pedestrian"]
    tokens4 = clip.tokenize([DEFAULT_CLASS_PROMPTS[c] for c in cls4]).to(device)
    with torch.no_grad():
        tf4 = model.encode_text(tokens4)
        tf4 = tf4 / tf4.norm(dim=-1, keepdim=True)

    map_4cls: dict[str, tuple[str, float]] = {}
    map_4cls_prior: dict[str, tuple[str, float]] = {}
    keys_batch: list[str] = []
    labels_batch: list[str] = []
    tensors_batch: list[Any] = []
    t_clip0 = time.perf_counter()
    total_boxes = 0

    def _flush() -> None:
        if not tensors_batch:
            return
        batch = torch.stack(tensors_batch, dim=0).to(device)
        with torch.no_grad():
            imf = model.encode_image(batch)
            imf = imf / imf.norm(dim=-1, keepdim=True)
            probs = (100.0 * imf @ tf4.T).softmax(dim=-1).detach().cpu().numpy()
        for k, lbl, pv in zip(keys_batch, labels_batch, probs):
            idx = int(np.argmax(pv))
            map_4cls[k] = (cls4[idx], float(pv[idx]))
            # Soft prior fusion matching label_2d input information (0.5 * CLIP + 0.5 * onehot(label_2d))
            p_fused = 0.5 * pv.copy()
            canon = canonicalize_label(lbl)
            if canon in cls4:
                p_fused[cls4.index(canon)] += 0.5
            idx_f = int(np.argmax(p_fused))
            map_4cls_prior[k] = (cls4[idx_f], float(p_fused[idx_f]))
        keys_batch.clear()
        labels_batch.clear()
        tensors_batch.clear()

    for s in all_samples:
        dets = dets_by_frame.get(s.frame_id, [])
        if not dets:
            continue
        with Image.open(s.image_path) as im:
            img = np.asarray(im.convert("RGB"))[:, :, ::-1]
        if img is None or img.size == 0:
            continue
        ih, iw = img.shape[:2]
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            ix1 = max(0, min(iw - 1, int(np.floor(x1))))
            iy1 = max(0, min(ih - 1, int(np.floor(y1))))
            ix2 = max(ix1 + 1, min(iw, int(np.ceil(x2))))
            iy2 = max(iy1 + 1, min(ih, int(np.ceil(y2))))
            rgb = img[iy1:iy2, ix1:ix2, ::-1]
            tensors_batch.append(preprocess(Image.fromarray(rgb)))
            rx1, ry1, rx2, ry2 = [round(float(v), 1) for v in d.bbox_xyxy]
            keys_batch.append(f"{s.frame_id}|{str(d.label).strip().lower()}|{rx1:.1f},{ry1:.1f},{rx2:.1f},{ry2:.1f}")
            labels_batch.append(d.label)
            total_boxes += 1
            if len(tensors_batch) >= 64:
                _flush()
    _flush()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_per_box = (time.perf_counter() - t_clip0) * 1000.0 / max(total_boxes, 1)

    acc_4, n_m4 = _eval_class_acc(all_samples, dets_by_frame, map_4cls)
    acc_4p, n_m4p = _eval_class_acc(all_samples, dets_by_frame, map_4cls_prior)

    cfg_w4p = WaitLiftConfig.from_yaml(ab_cfg, "W4_plus")
    res_4 = _run_eval(ds, seq_ids, seq_groups, all_samples, dets_by_frame, cfg_w4p, _ClipDictProvider(map_4cls))
    res_4p = _run_eval(ds, seq_ids, seq_groups, all_samples, dets_by_frame, cfg_w4p, _ClipDictProvider(map_4cls_prior))

    out = {
        "micro_exp_a_w5_fixed_h_decorr_kish_lw": res_a,
        "micro_exp_b_clip_fair": {
            "device": device,
            "num_boxes": total_boxes,
            "num_gt_matched": n_m4,
            "mean_latency_ms_per_box": round(ms_per_box, 2),
            "clip_4class_closed_set": {"class_acc_pct": acc_4, "w4_plus": res_4},
            "clip_4class_plus_label2d_prior": {"class_acc_pct": acc_4p, "num_gt_matched": n_m4p, "w4_plus": res_4p},
        },
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Micro-Exp B saved ->", out_path)
    print(json.dumps(out["micro_exp_b_clip_fair"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
