"""Train & evaluate self-contained pure-PyTorch 4D Radar PointPillars distillation student.

Supports all 3 same-codebase ladder regimes:
  - naive_pseudo          (unfiltered W1 pseudo-labels on TJ4D train)
  - waitlift4d_filtered   (filtered/weighted W4_plus + Decoupled-Dims pseudo-labels on TJ4D train)
  - supervised_oracle     (human 3D GT boxes on TJ4D train)

Features:
- Precomputes & caches 5-channel ego-compensated radar point clouds in RAM (fast training)
- 2x oversampling of frames containing Cyclist or Pedestrian (mitigates class imbalance)
- Zero test-set leakage: selects best checkpoint on `val_sub` inside `train`
- One-shot final blind evaluation on official 2,040-frame `test` split via `evaluate_kitti_suite`
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from waitlift4d.data.tj4d import TJ4DDataset  # noqa: E402
from waitlift4d.eval.kitti_metrics import evaluate_kitti_suite  # noqa: E402
from waitlift4d.radar.ego_velocity import compensate_radial_velocity, estimate_ego_velocity  # noqa: E402
from waitlift4d.student.pointpillars import (  # noqa: E402
    PointPillarsConfig,
    RadarPointPillars,
    build_targets_for_frame,
    compute_ignore_aware_loss,
    decode_predictions,
    voxelize_radar_frame,
)
from waitlift4d.types import Box3D, FrameSample, canonicalize_label  # noqa: E402


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _radar_5ch(sample: FrameSample) -> np.ndarray:
    pts = np.asarray(sample.radar_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((0, 5), dtype=np.float32)
    ego = estimate_ego_velocity(pts, inlier_thresh=0.5, max_iters=64, seed=42, planar_2d=True)
    vr_abs = compensate_radial_velocity(pts, ego.velocity_xyz)
    pwr = pts[:, 5] if pts.shape[1] > 5 else np.zeros(pts.shape[0], dtype=np.float64)
    return np.column_stack([pts[:, :3], vr_abs, pwr]).astype(np.float32)


def _load_target_boxes(
    sample: FrameSample,
    regime: str,
    pseudo_map: dict[str, list[dict]] | None,
) -> tuple[list[Box3D], list[float]]:
    if regime == "supervised_oracle":
        boxes: list[Box3D] = []
        if sample.gt_boxes_3d is not None and sample.gt_labels is not None:
            for gb, lbl in zip(sample.gt_boxes_3d, sample.gt_labels):
                boxes.append(
                    Box3D(
                        center_xyz=(float(gb[0]), float(gb[1]), float(gb[2])),
                        dims_lwh=(float(gb[3]), float(gb[4]), float(gb[5])),
                        yaw_rad=float(gb[6]),
                        label=canonicalize_label(lbl),
                        score=1.0,
                        velocity_xy=None,
                        num_points_raw=0,
                        num_points_accum=0,
                        heading_source="gt",
                    )
                )
        return boxes, [1.0] * len(boxes)

    assert pseudo_map is not None
    recs = pseudo_map.get(sample.frame_id, [])
    boxes_p = [
        Box3D(
            center_xyz=tuple(float(v) for v in r["center_xyz"]),
            dims_lwh=tuple(float(v) for v in r["dims_lwh"]),
            yaw_rad=float(r["yaw_rad"]),
            label=str(r["label"]),
            score=float(r["score"]),
            velocity_xy=None,
            num_points_raw=0,
            num_points_accum=int(r.get("num_points_accum", 0)),
            heading_source="pseudo",
        )
        for r in recs
    ]
    weights = [float(r["score"]) for r in recs] if regime == "waitlift4d_filtered" else [1.0] * len(recs)
    return boxes_p, weights


def _eval_split(
    model: RadarPointPillars,
    samples: list[FrameSample],
    voxels: dict[str, tuple[np.ndarray, np.ndarray]],
    cfg: PointPillarsConfig,
    device: torch.device,
) -> tuple[dict, float]:
    model.eval()
    preds_map: dict[str, list[Box3D]] = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in samples:
            pf, pc = voxels[s.frame_id]
            hm_logits, reg_pred = model([torch.from_numpy(pf).to(device)], [torch.from_numpy(pc).to(device)])
            preds_map[s.frame_id] = decode_predictions(hm_logits, reg_pred, cfg)[0]
    inf_s = time.perf_counter() - t0
    kitti_res = evaluate_kitti_suite(samples, preds_map)
    return kitti_res, len(samples) / max(inf_s, 1e-6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train WaitLift-4D RadarPointPillars distillation student.")
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--regime", type=str, required=True, choices=["naive_pseudo", "waitlift4d_filtered", "supervised_oracle"])
    parser.add_argument("--pseudo-json", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/tj4d/student/student_run")
    args = parser.parse_args(argv)

    _seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cfg = PointPillarsConfig()
    model = RadarPointPillars(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pseudo_map = None
    val_sub_set: set[str] = set()
    if args.regime != "supervised_oracle":
        assert args.pseudo_json is not None, "--pseudo-json required for pseudo-label regimes"
        payload = json.loads(Path(args.pseudo_json).read_text(encoding="utf-8"))
        pseudo_map = payload["frames"]
        val_sub_set = set(payload.get("val_sub_seqs", []))

    print(f"[student][{args.regime}] Precomputing 5ch radar voxels on train split...")
    ds_train = TJ4DDataset(root=Path(args.dataset_root), split="train")
    train_seqs = sorted(ds_train.get_split_sequences("train"))
    if not val_sub_set:
        val_sub_set = {s for i, s in enumerate(train_seqs) if i % 6 == 5}

    train_samples: list[FrameSample] = []
    val_samples: list[FrameSample] = []
    voxels_train: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    targets_train: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sid in train_seqs:
        ss = ds_train.get_sequence_samples(sid)
        for s in ss:
            pts5 = _radar_5ch(s)
            voxels_train[s.frame_id] = voxelize_radar_frame(pts5, cfg)
            boxes, wts = _load_target_boxes(s, args.regime, pseudo_map)
            targets_train[s.frame_id] = build_targets_for_frame(
                boxes,
                cfg,
                radar_points=pts5 if args.regime == "waitlift4d_filtered" else None,
                weights=wts,
            )
            if sid in val_sub_set:
                val_samples.append(s)
            else:
                train_samples.append(s)
                # Class-balanced oversampling: 2x weight for frames with Cyclist or Pedestrian
                if any(b.label in ("Cyclist", "Pedestrian") for b in boxes):
                    train_samples.append(s)

    print(f"[student][{args.regime}] Ready: train_entries={len(train_samples)}, val_sub={len(val_samples)}, device={device}")

    t_start = time.perf_counter()
    best_val_map = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_samples)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(train_samples), args.batch_size):
            batch = train_samples[i : i + args.batch_size]
            pf_list = [torch.from_numpy(voxels_train[s.frame_id][0]).to(device) for s in batch]
            pc_list = [torch.from_numpy(voxels_train[s.frame_id][1]).to(device) for s in batch]
            t_tuples = [targets_train[s.frame_id] for s in batch]
            hms = torch.from_numpy(np.stack([t[0] for t in t_tuples])).to(device)
            regs = torch.from_numpy(np.stack([t[1] for t in t_tuples])).to(device)
            rmasks = torch.from_numpy(np.stack([t[2] for t in t_tuples])).to(device)
            imasks = torch.from_numpy(np.stack([t[3] for t in t_tuples])).to(device)
            rwts = torch.from_numpy(np.stack([t[4] for t in t_tuples])).to(device)

            hm_logits, reg_pred = model(pf_list, pc_list)
            loss, _, _ = compute_ignore_aware_loss(
                hm_logits,
                reg_pred,
                hms,
                regs,
                rmasks,
                ignore_mask=imasks if args.regime == "waitlift4d_filtered" else None,
                reg_weight_map=rwts,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        scheduler.step()
        avg_loss = total_loss / max(steps, 1)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_kitti, _ = _eval_split(model, val_samples, voxels_train, cfg, device)
            val_map = float(val_kitti["Overall"]["50m"]["bev"]["official"]["mAP"])
            print(f"[student][{args.regime}] ep={epoch:02d}/{args.epochs} loss={avg_loss:.4f} val_sub_mAP_BEV={val_map:.2f}")
            if val_map >= best_val_map:
                best_val_map = val_map
                best_state = copy.deepcopy(model.state_dict())
        elif epoch == 1:
            print(f"[student][{args.regime}] ep=01/{args.epochs} loss={avg_loss:.4f}")

    train_time_s = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0

    # One-shot final blind evaluation on official 2,040-frame test split
    ds_test = TJ4DDataset(root=Path(args.dataset_root), split="test")
    test_samples = [s for sid in ds_test.get_split_sequences("test") for s in ds_test.get_sequence_samples(sid)]
    voxels_test = {s.frame_id: voxelize_radar_frame(_radar_5ch(s), cfg) for s in test_samples}
    kitti_res, test_fps = _eval_split(model, test_samples, voxels_test, cfg, device)
    ov50 = kitti_res["Overall"]["50m"]
    summary = {
        "regime": args.regime,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "best_val_sub_map_bev": round(best_val_map, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "train_time_s": round(train_time_s, 2),
        "test_fps": round(test_fps, 2),
        "car_bev_50_05": round(float(ov50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]), 2),
        "car_3d_50_05": round(float(ov50["3d"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]), 2),
        "truck_bev_50_05": round(float(ov50["bev"]["iou_0.50"]["per_class"]["Truck"]["ap_r40"]), 2),
        "cyclist_bev_50_05": round(float(ov50["bev"]["iou_0.50"]["per_class"]["Cyclist"]["ap_r40"]), 2),
        "cyclist_bev_50_025": round(float(ov50["bev"]["iou_0.25"]["per_class"]["Cyclist"]["ap_r40"]), 2),
        "ped_bev_50_025": round(float(ov50["bev"]["iou_0.25"]["per_class"]["Pedestrian"]["ap_r40"]), 2),
        "map_bev_50_025": round(float(ov50["bev"]["iou_0.25"]["mAP"]), 2),
        "map_bev_50_official": round(float(ov50["bev"]["official"]["mAP"]), 2),
        "map_3d_50_official": round(float(ov50["3d"]["official"]["mAP"]), 2),
    }
    (out_dir / f"result_{args.regime}_s{args.seed}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    torch.save(best_state, out_dir / f"ckpt_{args.regime}_s{args.seed}.pt")
    print(f"[student] DONE: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
