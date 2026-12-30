"""Self-contained pure-PyTorch 4D Radar PointPillars distillation student.

Zero external CUDA compilation dependencies (no spconv / mmcv / OpenPCDet required).
Operates directly on 5-channel compensated 4D radar point clouds [X, Y, Z, V_r_comp, Power]
and supports:
- Ignore-Zone / confidence-weighted soft focal loss (prevents missed 2D detections in
  pseudo-labels from poisoning background negatives)
- Multi-class BEV center heatmap + box offset/dimension/heading regression
- Pure-radar single-frame inference returning list[Box3D] compatible with evaluate_kitti_suite
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from waitlift4d.types import Box3D

STUDENT_CLASSES: tuple[str, ...] = ("Car", "Truck", "Cyclist", "Pedestrian")


@dataclass
class PointPillarsConfig:
    """BEV grid & architecture configuration for lightweight 4D radar PointPillars."""

    x_range: tuple[float, float] = (0.0, 51.2)
    y_range: tuple[float, float] = (-25.6, 25.6)
    z_range: tuple[float, float] = (-3.0, 3.0)
    voxel_xy: float = 0.4
    max_points_per_pillar: int = 32
    max_pillars: int = 4096
    in_channels: int = 9  # [x, y, z, vr, power, x-xc, y-yc, z-zc, r]
    pillar_dim: int = 64
    bev_stride: int = 2
    num_classes: int = len(STUDENT_CLASSES)

    @property
    def grid_size_xy(self) -> tuple[int, int]:
        nx = int(round((self.x_range[1] - self.x_range[0]) / self.voxel_xy))
        ny = int(round((self.y_range[1] - self.y_range[0]) / self.voxel_xy))
        return (nx, ny)

    @property
    def out_size_xy(self) -> tuple[int, int]:
        nx, ny = self.grid_size_xy
        return (nx // self.bev_stride, ny // self.bev_stride)


def voxelize_radar_frame(
    points: np.ndarray,
    cfg: PointPillarsConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Voxelize a single (N, >=5) radar frame into dense pillars and 2D coordinates.

    Returns:
        pillar_feats: (P, max_points, 9) float32
        pillar_coords: (P, 2) int64 [ix, iy]
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return (
            np.zeros((1, cfg.max_points_per_pillar, cfg.in_channels), dtype=np.float32),
            np.zeros((1, 2), dtype=np.int64),
        )
    if pts.shape[1] < 5:
        pad = np.zeros((pts.shape[0], 5 - pts.shape[1]), dtype=np.float32)
        pts = np.concatenate([pts, pad], axis=1)

    x, y, z, vr, pwr = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 4]
    mask = (
        (x >= cfg.x_range[0]) & (x < cfg.x_range[1])
        & (y >= cfg.y_range[0]) & (y < cfg.y_range[1])
        & (z >= cfg.z_range[0]) & (z < cfg.z_range[1])
    )
    pts = pts[mask, :5]
    if pts.shape[0] == 0:
        return (
            np.zeros((1, cfg.max_points_per_pillar, cfg.in_channels), dtype=np.float32),
            np.zeros((1, 2), dtype=np.int64),
        )

    nx, ny = cfg.grid_size_xy
    ix = np.clip(((pts[:, 0] - cfg.x_range[0]) / cfg.voxel_xy).astype(np.int64), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - cfg.y_range[0]) / cfg.voxel_xy).astype(np.int64), 0, ny - 1)

    buckets: dict[tuple[int, int], list[int]] = {}
    for i in range(pts.shape[0]):
        key = (int(ix[i]), int(iy[i]))
        if key not in buckets:
            if len(buckets) >= cfg.max_pillars:
                continue
            buckets[key] = [i]
        elif len(buckets[key]) < cfg.max_points_per_pillar:
            buckets[key].append(i)

    keys = list(buckets.keys())[: cfg.max_pillars]
    p_cnt = len(keys)
    feats = np.zeros((p_cnt, cfg.max_points_per_pillar, cfg.in_channels), dtype=np.float32)
    coords = np.zeros((p_cnt, 2), dtype=np.int64)
    for pi, key in enumerate(keys):
        idxs = buckets[key]
        sub = pts[idxs]
        mean = sub[:, :3].mean(axis=0, keepdims=True)
        rng = np.linalg.norm(sub[:, :2], axis=1, keepdims=True)
        k = sub.shape[0]
        feats[pi, :k, :5] = sub
        feats[pi, :k, 5:8] = sub[:, :3] - mean
        feats[pi, :k, 8:9] = rng
        coords[pi, 0] = key[0]
        coords[pi, 1] = key[1]
    return feats, coords


class PillarFeatureNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_channels, out_channels, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, pillar_feats: torch.Tensor) -> torch.Tensor:
        # pillar_feats: (P, M, C)
        p, m, _ = pillar_feats.shape
        x = self.fc(pillar_feats)
        x = self.bn(x.view(p * m, -1)).view(p, m, -1)
        x = F.relu(x, inplace=True)
        return x.max(dim=1).values  # (P, out_channels)


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RadarPointPillars(nn.Module):
    """Lightweight pure-PyTorch PointPillars for 4D imaging radar BEV/3D detection."""

    def __init__(self, cfg: PointPillarsConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PointPillarsConfig()
        c = self.cfg.pillar_dim
        self.pfn = PillarFeatureNet(self.cfg.in_channels, c)
        self.stage1 = _ConvBlock(c, c, stride=2)
        self.stage2 = _ConvBlock(c, c * 2, stride=2)
        self.up2 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.fuse = _ConvBlock(c * 2, c, stride=1)

        # Center heatmap (C) + regression (dx, dy, z, log_l, log_w, log_h, sin_yaw, cos_yaw)
        self.head_hm = nn.Conv2d(c, self.cfg.num_classes, kernel_size=1)
        self.head_reg = nn.Conv2d(c, 8, kernel_size=1)
        nn.init.constant_(self.head_hm.bias, -2.19)

    def forward(
        self,
        pillar_feats_list: Sequence[torch.Tensor],
        pillar_coords_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nx, ny = self.cfg.grid_size_xy
        bsz = len(pillar_feats_list)
        device = pillar_feats_list[0].device
        bev = torch.zeros((bsz, self.cfg.pillar_dim, nx, ny), device=device, dtype=pillar_feats_list[0].dtype)
        for b, (pf, pc) in enumerate(zip(pillar_feats_list, pillar_coords_list)):
            if pf.numel() == 0:
                continue
            enc = self.pfn(pf)  # (P, C)
            ix = pc[:, 0].clamp(0, nx - 1)
            iy = pc[:, 1].clamp(0, ny - 1)
            bev[b, :, ix, iy] = enc.T

        f1 = self.stage1(bev)
        f2 = self.up2(self.stage2(f1))
        feat = self.fuse(torch.cat([f1, f2], dim=1))
        hm_logits = self.head_hm(feat)
        reg = self.head_reg(feat)
        return hm_logits, reg


def compute_ignore_aware_loss(
    hm_logits: torch.Tensor,
    reg_pred: torch.Tensor,
    hm_target: torch.Tensor,
    reg_target: torch.Tensor,
    reg_mask: torch.Tensor,
    ignore_mask: torch.Tensor | None = None,
    reg_weight_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Confidence-weighted focal heatmap + L1 box loss with Ignore-Zone masking.

    Pixels where `ignore_mask == 1` are excluded from negative heatmap supervision
    so missed 2D detections in pseudo-labels do not crush recall on radar clusters.
    """
    prob = torch.sigmoid(hm_logits).clamp(1e-4, 1.0 - 1e-4)
    pos_mask = (hm_target >= 0.99).float()
    neg_mask = (hm_target < 0.99).float()
    if ignore_mask is not None:
        neg_mask = neg_mask * (1.0 - ignore_mask.unsqueeze(1))

    pos_loss = -torch.log(prob) * torch.pow(1.0 - prob, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - prob) * torch.pow(prob, 2.0) * torch.pow(1.0 - hm_target, 4.0) * neg_mask
    num_pos = pos_mask.sum().clamp(min=1.0)
    loss_hm = (pos_loss.sum() + neg_loss.sum()) / num_pos

    if reg_mask.sum() > 0:
        w = reg_mask.unsqueeze(1)
        if reg_weight_map is not None:
            w = w * reg_weight_map.unsqueeze(1)
        l1 = F.smooth_l1_loss(reg_pred, reg_target, reduction="none") * w
        loss_reg = l1.sum() / w.sum().clamp(min=1.0)
    else:
        loss_reg = reg_pred.sum() * 0.0

    total = loss_hm + 0.5 * loss_reg
    return total, loss_hm, loss_reg


def build_targets_for_frame(
    boxes: Sequence[Box3D],
    cfg: PointPillarsConfig,
    radar_points: np.ndarray | None = None,
    ignore_points_thresh: int = 8,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode Box3D targets + optional radar-cluster Ignore Zone for one frame."""
    ox, oy = cfg.out_size_xy
    step = cfg.voxel_xy * cfg.bev_stride
    hm = np.zeros((cfg.num_classes, ox, oy), dtype=np.float32)
    reg = np.zeros((8, ox, oy), dtype=np.float32)
    reg_mask = np.zeros((ox, oy), dtype=np.float32)
    reg_weight = np.ones((ox, oy), dtype=np.float32)
    ignore = np.zeros((ox, oy), dtype=np.float32)

    cls_to_id = {c: i for i, c in enumerate(STUDENT_CLASSES)}
    for idx, b in enumerate(boxes):
        cid = cls_to_id.get(b.label)
        if cid is None:
            continue
        x, y, z = b.center_xyz
        l, w, h = b.dims_lwh
        fx = (x - cfg.x_range[0]) / step
        fy = (y - cfg.y_range[0]) / step
        ix, iy = int(math.floor(fx)), int(math.floor(fy))
        if not (0 <= ix < ox and 0 <= iy < oy):
            continue
        hm[cid, ix, iy] = 1.0
        # 1-cell soft Gaussian halo
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx_i, ny_i = ix + dx, iy + dy
                if 0 <= nx_i < ox and 0 <= ny_i < oy:
                    hm[cid, nx_i, ny_i] = max(hm[cid, nx_i, ny_i], 0.5)
        reg[:, ix, iy] = np.array(
            [
                fx - ix,
                fy - iy,
                float(z),
                math.log(max(float(l), 0.1)),
                math.log(max(float(w), 0.1)),
                math.log(max(float(h), 0.1)),
                math.sin(float(b.yaw_rad)),
                math.cos(float(b.yaw_rad)),
            ],
            dtype=np.float32,
        )
        reg_mask[ix, iy] = 1.0
        reg_weight[ix, iy] = float(weights[idx]) if weights is not None else 1.0

    # Mark high-density radar cells that lack any pseudo-label box as Ignore Zone
    if radar_points is not None and radar_points.shape[0] > 0:
        pts = np.asarray(radar_points, dtype=np.float32)
        in_rng = (
            (pts[:, 0] >= cfg.x_range[0]) & (pts[:, 0] < cfg.x_range[1])
            & (pts[:, 1] >= cfg.y_range[0]) & (pts[:, 1] < cfg.y_range[1])
        )
        sub = pts[in_rng]
        if sub.shape[0] > 0:
            counts = np.zeros((ox, oy), dtype=np.int32)
            px = np.clip(((sub[:, 0] - cfg.x_range[0]) / step).astype(np.int64), 0, ox - 1)
            py = np.clip(((sub[:, 1] - cfg.y_range[0]) / step).astype(np.int64), 0, oy - 1)
            np.add.at(counts, (px, py), 1)
            has_pos = hm.max(axis=0) > 0.1
            ignore[(counts >= ignore_points_thresh) & (~has_pos)] = 1.0

    return hm, reg, reg_mask, ignore, reg_weight


@torch.no_grad()
def decode_predictions(
    hm_logits: torch.Tensor,
    reg_pred: torch.Tensor,
    cfg: PointPillarsConfig,
    score_thresh: float = 0.25,
    max_dets: int = 50,
    nms_iou_thresh: float = 0.3,
) -> list[list[Box3D]]:
    """Decode batched BEV heatmap + regression tensors into list[list[Box3D]]."""
    probs = torch.sigmoid(hm_logits)
    pooled = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
    keep = (probs == pooled) & (probs >= score_thresh)
    step = cfg.voxel_xy * cfg.bev_stride

    if nms_iou_thresh > 0.0:
        from waitlift4d.eval.kitti_metrics import iou_bev_single

    batch_out: list[list[Box3D]] = []
    bsz, num_cls, ox, oy = probs.shape
    for b in range(bsz):
        scores_b = probs[b][keep[b]]
        if scores_b.numel() == 0:
            batch_out.append([])
            continue
        idxs = torch.nonzero(keep[b], as_tuple=False)  # (K, 3) [c, ix, iy]
        order = torch.argsort(scores_b, descending=True)[: max_dets * 3 if nms_iou_thresh > 0.0 else max_dets]
        boxes: list[Box3D] = []
        for k_i in order.tolist():
            cid, ix, iy = int(idxs[k_i, 0]), int(idxs[k_i, 1]), int(idxs[k_i, 2])
            rv = reg_pred[b, :, ix, iy].detach().cpu().numpy()
            x = cfg.x_range[0] + (ix + float(rv[0])) * step
            y = cfg.y_range[0] + (iy + float(rv[1])) * step
            z = float(rv[2])
            l = float(np.clip(math.exp(float(np.clip(rv[3], -3.0, 4.0))), 0.2, 20.0))
            w = float(np.clip(math.exp(float(np.clip(rv[4], -3.0, 4.0))), 0.2, 6.0))
            h = float(np.clip(math.exp(float(np.clip(rv[5], -3.0, 4.0))), 0.3, 6.0))
            yaw = float(math.atan2(float(rv[6]), float(rv[7])))
            cand = Box3D(
                center_xyz=(x, y, z),
                dims_lwh=(l, w, h),
                yaw_rad=yaw,
                label=STUDENT_CLASSES[cid],
                score=float(scores_b[k_i].item()),
                velocity_xy=None,
                num_points_raw=0,
                num_points_accum=0,
                heading_source="student_pointpillars",
            )
            if nms_iou_thresh > 0.0:
                cand_arr = np.array([x, y, z, l, w, h, yaw], dtype=np.float64)
                suppressed = False
                for kept_box in boxes:
                    if kept_box.label != cand.label:
                        continue
                    kept_arr = np.array(
                        [*kept_box.center_xyz, *kept_box.dims_lwh, kept_box.yaw_rad],
                        dtype=np.float64,
                    )
                    if iou_bev_single(cand_arr, kept_arr) >= nms_iou_thresh:
                        suppressed = True
                        break
                if suppressed:
                    continue
            boxes.append(cand)
            if len(boxes) >= max_dets:
                break
        batch_out.append(boxes)
    return batch_out


__all__ = [
    "STUDENT_CLASSES",
    "PointPillarsConfig",
    "RadarPointPillars",
    "voxelize_radar_frame",
    "compute_ignore_aware_loss",
    "build_targets_for_frame",
    "decode_predictions",
]
