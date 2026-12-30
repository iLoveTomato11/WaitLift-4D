"""Synthetic CPU smoke test for pure-PyTorch 4D Radar PointPillars."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from waitlift4d.student.pointpillars import (
    PointPillarsConfig,
    RadarPointPillars,
    build_targets_for_frame,
    compute_ignore_aware_loss,
    decode_predictions,
    voxelize_radar_frame,
)
from waitlift4d.types import Box3D


def test_pointpillars_forward_ignore_loss_backward_and_decode() -> None:
    cfg = PointPillarsConfig(x_range=(0.0, 32.0), y_range=(-16.0, 16.0), voxel_xy=0.5, max_pillars=128)
    model = RadarPointPillars(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    rng = np.random.default_rng(0)
    # 25 points near a Car at (12, 0, 0) + 12 unlabeled points near (20, 4, 0) to trigger Ignore Zone
    pts_car = rng.normal(loc=[12.0, 0.0, 0.0, 1.0, 18.0], scale=[0.5, 0.3, 0.2, 0.1, 1.0], size=(25, 5)).astype(np.float32)
    pts_ign = rng.normal(loc=[20.5, 4.5, 0.0, 0.0, 14.0], scale=[0.05, 0.05, 0.1, 0.1, 1.0], size=(12, 5)).astype(np.float32)
    pts = np.concatenate([pts_car, pts_ign], axis=0)

    pf, pc = voxelize_radar_frame(pts, cfg)
    gt_box = Box3D((12.0, 0.0, 0.0), (4.4, 1.85, 1.55), 0.1, "Car", 0.9, None, 25, 25, "pseudo")
    hm_t, reg_t, rm, ig, rw = build_targets_for_frame([gt_box], cfg, radar_points=pts, ignore_points_thresh=8)
    assert ig.sum() >= 1.0  # unlabeled dense cluster marked as ignore

    hm_logits, reg_pred = model([torch.from_numpy(pf)], [torch.from_numpy(pc)])
    loss, l_hm, l_reg = compute_ignore_aware_loss(
        hm_logits,
        reg_pred,
        torch.from_numpy(hm_t).unsqueeze(0),
        torch.from_numpy(reg_t).unsqueeze(0),
        torch.from_numpy(rm).unsqueeze(0),
        ignore_mask=torch.from_numpy(ig).unsqueeze(0),
        reg_weight_map=torch.from_numpy(rw).unsqueeze(0),
    )
    assert torch.isfinite(loss) and torch.isfinite(l_hm) and torch.isfinite(l_reg)
    opt.zero_grad()
    loss.backward()
    opt.step()

    decoded = decode_predictions(hm_logits, reg_pred, cfg, score_thresh=0.01, max_dets=10)
    assert len(decoded) == 1
    assert isinstance(decoded[0], list)


def test_voxelize_max_pillars_and_bev_nms() -> None:
    cfg = PointPillarsConfig(x_range=(0.0, 32.0), y_range=(-16.0, 16.0), voxel_xy=0.5, max_pillars=5)
    xs = np.linspace(1.0, 30.0, 20, dtype=np.float32)
    ys = np.linspace(-10.0, 10.0, 20, dtype=np.float32)
    pts = np.stack([xs, ys, np.zeros_like(xs), np.zeros_like(xs), np.full_like(xs, 15.0)], axis=1)
    feats, coords = voxelize_radar_frame(pts, cfg)
    assert feats.shape[0] == 5
    assert coords.shape[0] == 5

    # Two adjacent high-score peaks representing the same Car should be merged by BEV NMS
    ox, oy = cfg.out_size_xy
    hm_logits = torch.full((1, 4, ox, oy), -10.0)
    reg_pred = torch.zeros((1, 8, ox, oy))
    # Two peaks 2 cells apart (2.0 m < 4.4 m car length) survive 3x3 max-pool and are merged by BEV NMS
    hm_logits[0, 0, 10, 10] = 3.0
    hm_logits[0, 0, 12, 10] = 2.5
    reg_pred[0, 3, :, :] = float(np.log(4.4))
    reg_pred[0, 4, :, :] = float(np.log(1.8))
    reg_pred[0, 5, :, :] = float(np.log(1.5))
    reg_pred[0, 7, :, :] = 1.0

    dedup = decode_predictions(hm_logits, reg_pred, cfg, score_thresh=0.5, nms_iou_thresh=0.3)
    raw = decode_predictions(hm_logits, reg_pred, cfg, score_thresh=0.5, nms_iou_thresh=0.0)
    assert len(raw[0]) == 2
    assert len(dedup[0]) == 1
