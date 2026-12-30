"""End-to-end pure-CPU WaitLift-4D 2D-to-3D radar lifting pipeline and ablation presets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from waitlift4d.lifting.anchor_shrink import estimate_observed_dimensions, shrink_dimensions
from waitlift4d.lifting.surface_offset import estimate_center_xyz
from waitlift4d.radar.accumulator import (
    CausalRadarAccumulator,
    extract_frustum_points,
    extract_main_cluster,
)
from waitlift4d.radar.ego_velocity import compensate_radial_velocity, estimate_ego_velocity
from waitlift4d.radar.heading import estimate_heading
from waitlift4d.types import (
    Box3D,
    Detection2D,
    FrameSample,
    ObjectPrior,
    canonicalize_label,
    project_radar_to_image,
)

# Standalone canonical dimension table used when vlm_provider=None
_DEFAULT_CANONICAL_DIMS: dict[str, tuple[float, float, float]] = {
    "Car": (4.35, 1.84, 1.54),
    "Truck": (7.50, 2.50, 3.10),
    "Pedestrian": (0.75, 0.70, 1.72),
    "Cyclist": (1.80, 0.75, 1.65),
    "Other": (2.00, 1.20, 1.50),
}

_VALID_PRESET_NAMES = ("W0", "W1", "W2", "W3", "W3_k3", "W3_k5", "W4", "W4_plus", "W5", "W5_fixed_h")


def _default_object_prior(
    label_2d: str,
    bbox_xyxy: tuple[float, float, float, float],
    v_r_med: float | None = None,
) -> ObjectPrior:
    """Internal standalone prior map so WaitLiftPipeline runs cleanly with vlm_provider=None."""
    canon = canonicalize_label(label_2d)
    dims = _DEFAULT_CANONICAL_DIMS.get(canon, _DEFAULT_CANONICAL_DIMS["Other"])

    w_px = max(float(bbox_xyxy[2]) - float(bbox_xyxy[0]), 1.0)
    h_px = max(float(bbox_xyxy[3]) - float(bbox_xyxy[1]), 1.0)
    aspect = w_px / h_px

    facing_hint = "unknown"
    if canon in {"Car", "Truck"}:
        broadside_thresh = 1.50 if canon == "Car" else 1.35
        if aspect >= broadside_thresh:
            facing_hint = "broadside"
        elif v_r_med is not None and v_r_med < -1.0:
            facing_hint = "front"
        else:
            facing_hint = "rear"
    elif canon == "Cyclist":
        facing_hint = "broadside" if aspect >= 1.15 else "rear"

    return ObjectPrior(
        canonical_class=canon,
        dims_lwh=dims,
        facing_hint=facing_hint,
        confidence=0.6,
        provider_name="internal_default",
        raw_reason=f"standalone default prior (aspect={aspect:.2f})",
    )


def _make_aspect_preserving_crop(
    bbox_xyxy: tuple[float, float, float, float],
    image_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Return BGR image crop if image_bgr is loaded, else a tiny aspect-preserving placeholder."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if image_bgr is not None and image_bgr.ndim == 3 and image_bgr.size > 0:
        h_img, w_img = image_bgr.shape[:2]
        ix1 = max(0, min(w_img - 1, int(np.floor(x1))))
        iy1 = max(0, min(h_img - 1, int(np.floor(y1))))
        ix2 = max(ix1 + 1, min(w_img, int(np.ceil(x2))))
        iy2 = max(iy1 + 1, min(h_img, int(np.ceil(y2))))
        return image_bgr[iy1:iy2, ix1:ix2]

    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    # Compact placeholder preserving exact 2D width/height aspect ratio for zero-disk synthetic runs
    scale = min(1.0, 48.0 / max(bw, bh))
    cw = max(4, int(round(bw * scale)))
    ch = max(4, int(round(bh * scale)))
    return np.zeros((ch, cw, 3), dtype=np.uint8)


def _try_load_image_bgr(image_path: str) -> np.ndarray | None:
    """Lazily read image from disk only when it actually exists."""
    if not image_path:
        return None
    p = Path(image_path)
    if not p.is_file():
        return None
    try:
        import cv2

        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            return img
    except Exception:
        pass
    try:
        from PIL import Image

        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"))
            return rgb[:, :, ::-1].copy()
    except Exception:
        return None


@dataclass
class WaitLiftConfig:
    """Configuration for WaitLift-4D radar lifting and W0-W5 ablation modes."""

    mode: str = "W5"
    window_k: int = 5
    surface_offset_mode: str = "view_aware"  # "none" | "fixed" | "view_aware" | "ray_obb"
    gamma_surf: float = 0.85
    front_quantile: float = 0.25
    heading_mode: str = "map_fusion"         # "zero" | "prior_or_doppler" | "doppler_only" | "map_fusion"
    shrinkage_mode: str = "kish_shrinkage"   # "hard_prior" | "kish_shrinkage" | "kish_shrinkage_lw" | "kish_shrinkage_lw_decorr"
    shrinkage_n0: float = 25.0
    shrinkage_clip_min: float = 0.70
    shrinkage_clip_max: float = 1.35
    lambda_t: float = 1.5
    mu_power: float = 15.0
    sigma_power: float = 5.0
    vel_gate_mps: float = 2.5
    spatial_gate_m: float = 3.5
    turning_max_k: int = 3
    sigma_trk: float = 1.2
    sigma_doppler: float = 0.25
    min_speed_mps: float = 0.8
    min_l_shape_points: int = 20
    frustum_margin_px: float = 4.0
    cluster_eps_xyz: float = 2.5
    cluster_eps_vr: float = 2.0
    ego_inlier_thresh: float = 0.5
    ego_turn_residual_thresh: float = 0.50
    ego_max_iters: int = 96
    ego_planar_2d: bool = False
    ego_min_inlier_ratio: float = 0.25
    use_anisotropic_map: bool = False
    anisotropic_tang_shrink: float = 0.02
    heading_disambiguate_vtrk: bool = False
    shrinkage_voxel_size_m: float = 0.4
    min_accum_points: int = 1
    seed: int = 42

    @classmethod
    def from_preset(cls, mode: str) -> WaitLiftConfig:
        """Build a canonical ablation preset for W0, W1, W2, W3, W3_k3, W3_k5, W4, or W5."""
        key = str(mode).strip()
        key_upper = key.upper()
        norm_map = {
            "W0": "W0",
            "W1": "W1",
            "W2": "W2",
            "W3": "W3",
            "W3_K3": "W3_k3",
            "W3_K5": "W3_k5",
            "W4": "W4",
            "W4_PLUS": "W4_plus",
            "W5": "W5",
            "W5_FIXED_H": "W5_fixed_h",
        }
        if key_upper not in norm_map:
            raise ValueError(f"Unknown preset mode {mode!r}. Supported: {_VALID_PRESET_NAMES}")
        canon_mode = norm_map[key_upper]

        if canon_mode == "W0":
            return cls(
                mode="W0",
                window_k=1,
                surface_offset_mode="none",
                heading_mode="zero",
                shrinkage_mode="hard_prior",
            )
        if canon_mode == "W1":
            return cls(
                mode="W1",
                window_k=1,
                surface_offset_mode="fixed",
                heading_mode="zero",
                shrinkage_mode="hard_prior",
            )
        if canon_mode == "W2":
            return cls(
                mode="W2",
                window_k=1,
                surface_offset_mode="view_aware",
                heading_mode="prior_or_doppler",
                shrinkage_mode="hard_prior",
            )
        if canon_mode == "W3_k3":
            return cls(
                mode="W3_k3",
                window_k=3,
                surface_offset_mode="view_aware",
                heading_mode="doppler_only",
                shrinkage_mode="hard_prior",
            )
        if canon_mode in {"W3", "W3_k5"}:
            return cls(
                mode=canon_mode,
                window_k=5,
                surface_offset_mode="view_aware",
                heading_mode="doppler_only",
                shrinkage_mode="hard_prior",
            )
        if canon_mode == "W4":
            return cls(
                mode="W4",
                window_k=5,
                surface_offset_mode="view_aware",
                heading_mode="map_fusion",
                shrinkage_mode="hard_prior",
            )
        if canon_mode == "W4_plus":
            return cls(
                mode="W4_plus",
                window_k=5,
                surface_offset_mode="ray_obb",
                heading_mode="map_fusion",
                shrinkage_mode="hard_prior",
                ego_planar_2d=True,
                use_anisotropic_map=True,
                heading_disambiguate_vtrk=True,
            )
        if canon_mode == "W5_fixed_h":
            return cls(
                mode="W5_fixed_h",
                window_k=5,
                surface_offset_mode="view_aware",
                heading_mode="map_fusion",
                shrinkage_mode="kish_shrinkage_lw",
            )
        # W5: Full WaitLift-4D
        return cls(
            mode="W5",
            window_k=5,
            surface_offset_mode="view_aware",
            heading_mode="map_fusion",
            shrinkage_mode="kish_shrinkage",
        )

    @classmethod
    def from_yaml(cls, path: str | Path, mode: str = "W5") -> WaitLiftConfig:
        """Load WaitLiftConfig from an ablation YAML file (e.g., configs/ablations.yaml)."""
        import yaml

        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}")

        base = cls.from_preset(mode)

        merged: dict[str, Any] = {}
        for section in ("defaults", "common"):
            sec = raw.get(section)
            if isinstance(sec, Mapping):
                merged.update(sec)

        mode_cfg: Mapping[str, Any] | None = None
        for container_key in ("modes", "ablations", "presets"):
            container = raw.get(container_key)
            if isinstance(container, Mapping):
                if base.mode in container and isinstance(container[base.mode], Mapping):
                    mode_cfg = container[base.mode]
                    break
                if mode in container and isinstance(container[mode], Mapping):
                    mode_cfg = container[mode]
                    break
        if mode_cfg is None and isinstance(raw.get(base.mode), Mapping):
            mode_cfg = raw[base.mode]

        if mode_cfg is not None:
            merged.update(mode_cfg)

        # Map YAML alias names (e.g., configs/ablations.yaml) to WaitLiftConfig fields
        alias_map = {
            "k": "window_k",
            "window_k": "window_k",
            "offset_mode": "surface_offset_mode",
            "surface_offset_mode": "surface_offset_mode",
            "gamma_surf": "gamma_surf",
            "front_quantile": "front_quantile",
            "heading_mode": "heading_mode",
            "size_mode": "shrinkage_mode",
            "shrinkage_mode": "shrinkage_mode",
            "n0": "shrinkage_n0",
            "n0_shrink": "shrinkage_n0",
            "shrinkage_n0": "shrinkage_n0",
            "shrink_clip_min": "shrinkage_clip_min",
            "shrinkage_clip_min": "shrinkage_clip_min",
            "shrink_clip_max": "shrinkage_clip_max",
            "shrinkage_clip_max": "shrinkage_clip_max",
            "lambda_t": "lambda_t",
            "mu_p": "mu_power",
            "mu_power": "mu_power",
            "sigma_p": "sigma_power",
            "sigma_power": "sigma_power",
            "vel_consistency_gate_mps": "vel_gate_mps",
            "vel_gate_mps": "vel_gate_mps",
            "spatial_gate_m": "spatial_gate_m",
            "adaptive_turn_k": "turning_max_k",
            "turning_max_k": "turning_max_k",
            "sigma_trk": "sigma_trk",
            "sigma_d": "sigma_doppler",
            "sigma_doppler": "sigma_doppler",
            "v_min_heading_mps": "min_speed_mps",
            "min_speed_mps": "min_speed_mps",
            "l_shape_min_pts": "min_l_shape_points",
            "min_l_shape_points": "min_l_shape_points",
            "frustum_margin_px": "frustum_margin_px",
            "cluster_eps_xyz": "cluster_eps_xyz",
            "cluster_eps_vr": "cluster_eps_vr",
            "ransac_inlier_threshold": "ego_inlier_thresh",
            "ego_inlier_thresh": "ego_inlier_thresh",
            "turn_residual_threshold": "ego_turn_residual_thresh",
            "ego_turn_residual_thresh": "ego_turn_residual_thresh",
            "ego_max_iters": "ego_max_iters",
            "ego_planar_2d": "ego_planar_2d",
            "ego_min_inlier_ratio": "ego_min_inlier_ratio",
            "use_anisotropic_map": "use_anisotropic_map",
            "anisotropic_tang_shrink": "anisotropic_tang_shrink",
            "heading_disambiguate_vtrk": "heading_disambiguate_vtrk",
            "shrinkage_voxel_size_m": "shrinkage_voxel_size_m",
            "min_accum_points": "min_accum_points",
            "seed": "seed",
        }

        updates: dict[str, Any] = {}
        for k, v in merged.items():
            target = alias_map.get(str(k))
            if target is not None and v is not None:
                updates[target] = v

        # Handle boolean shortcut flags if present in YAML
        if merged.get("use_temporal_accum") is False:
            updates["window_k"] = 1
        if merged.get("use_map_fusion") is True and "heading_mode" not in merged:
            updates["heading_mode"] = "map_fusion"

        return replace(base, **updates)


class WaitLiftPipeline:
    """Pure-CPU short-horizon causal 4D radar 2D-to-3D lifting pipeline."""

    def __init__(self, config: WaitLiftConfig | None = None) -> None:
        self.config = config if config is not None else WaitLiftConfig.from_preset("W5")

    def _make_accumulator(self) -> CausalRadarAccumulator:
        cfg = self.config
        return CausalRadarAccumulator(
            window_k=cfg.window_k,
            lambda_t=cfg.lambda_t,
            mu_power=cfg.mu_power,
            sigma_power=cfg.sigma_power,
            vel_gate_mps=cfg.vel_gate_mps,
            spatial_gate_m=cfg.spatial_gate_m,
            turning_max_k=cfg.turning_max_k,
            sigma_trk=cfg.sigma_trk,
            sigma_doppler=cfg.sigma_doppler,
        )

    def process_sequence(
        self,
        frames: Sequence[FrameSample],
        detections_per_frame: Sequence[Sequence[Detection2D]] | Mapping[str, Sequence[Detection2D]],
        vlm_provider: Any | None = None,
    ) -> tuple[dict[str, list[Box3D]], list[dict[str, Any]]]:
        """Process an ordered causal sequence of FrameSamples and 2D detections.

        Args:
            frames: Chronologically ordered frames from a single sequence.
            detections_per_frame: Either a sequence aligned with `frames` or a dict
                mapping `frame_id -> list[Detection2D]`.
            vlm_provider: Optional BaseVLMProvider instance. When None, uses the
                internal standalone deterministic prior map.

        Returns:
            (predictions_by_frame, diagnostics_records)
            - predictions_by_frame: dict[frame_id, list[Box3D]]
            - diagnostics_records: list of per-frame diagnostic dicts (latency, ego stats, counts)
        """
        cfg = self.config
        accumulator = self._make_accumulator()
        predictions_by_frame: dict[str, list[Box3D]] = {}
        diagnostics_records: list[dict[str, Any]] = []

        is_det_mapping = isinstance(detections_per_frame, Mapping)
        if not is_det_mapping and len(detections_per_frame) != len(frames):
            raise ValueError(
                f"Length mismatch: {len(frames)} frames vs {len(detections_per_frame)} detection lists"
            )

        ephemeral_track_counter = -1

        for idx, frame in enumerate(frames):
            t0 = time.perf_counter()
            dets: Sequence[Detection2D] = (
                detections_per_frame.get(frame.frame_id, ())
                if is_det_mapping
                else detections_per_frame[idx]
            )

            radar_pts = np.asarray(frame.radar_points, dtype=np.float64)
            if radar_pts.ndim == 1:
                radar_pts = radar_pts.reshape(1, -1) if radar_pts.size > 0 else np.zeros((0, 8), dtype=np.float64)

            # 1. Single-frame RANSAC ego velocity + radial Doppler compensation
            ego_res = estimate_ego_velocity(
                radar_points=radar_pts,
                inlier_thresh=cfg.ego_inlier_thresh,
                max_iters=cfg.ego_max_iters,
                turn_residual_thresh=cfg.ego_turn_residual_thresh,
                seed=cfg.seed,
                planar_2d=cfg.ego_planar_2d,
                min_inlier_ratio=cfg.ego_min_inlier_ratio,
            )
            vr_abs_all = compensate_radial_velocity(radar_pts, ego_res.velocity_xyz)

            frame_idx = accumulator.begin_frame(
                timestamp_s=frame.timestamp_s,
                ego_pose=frame.ego_pose,
                ego_velocity=ego_res.velocity_xyz,
                is_turning=ego_res.is_turning,
            )

            # Project radar points once per frame for all 2D frustums
            if radar_pts.shape[0] > 0:
                precomputed_proj = project_radar_to_image(
                    radar_pts[:, :3],
                    frame.P2,
                    frame.Tr_radar_to_cam,
                )
            else:
                precomputed_proj = (
                    np.zeros((0, 2), dtype=np.float64),
                    np.zeros((0,), dtype=np.float64),
                )

            # Only touch disk image if a real VLM provider is supplied and the file exists
            image_bgr: np.ndarray | None = None
            if vlm_provider is not None and len(dets) > 0:
                image_bgr = _try_load_image_bgr(frame.image_path)

            frame_boxes: list[Box3D] = []
            num_zero_raw = 0
            num_zero_accum = 0
            total_raw_pts = 0
            total_accum_pts = 0
            heading_sources: dict[str, int] = {
                "map_fusion": 0,
                "l_shape": 0,
                "prior_fallback": 0,
            }
            eff_k_values: list[int] = []
            rejected_vel_total = 0
            rejected_spat_total = 0

            for det in dets:
                if det.track_id is not None:
                    tid = int(det.track_id)
                else:
                    tid = ephemeral_track_counter
                    ephemeral_track_counter -= 1

                # Generous pinhole depth sanity corridor from 2D box height and canonical class height
                canon_cls = canonicalize_label(det.label)
                h_prior = _DEFAULT_CANONICAL_DIMS.get(canon_cls, _DEFAULT_CANONICAL_DIMS["Other"])[2]
                fy = float(frame.P2[1, 1]) if frame.P2.shape == (3, 4) else 0.0
                bbox_h_px = max(float(det.bbox_xyxy[3]) - float(det.bbox_xyxy[1]), 1.0)
                if fy > 10.0 and bbox_h_px > 2.0:
                    z_pinhole: float | None = float(fy * h_prior / bbox_h_px)
                    min_depth_frustum = max(0.5, 0.50 * z_pinhole - 1.5)
                    max_depth_frustum = min(100.0, 1.55 * z_pinhole + 3.0)
                else:
                    z_pinhole = None
                    min_depth_frustum = 0.5
                    max_depth_frustum = 100.0

                # 2. Frustum selection + Doppler-spatial main cluster
                frustum_pts, frustum_idx = extract_frustum_points(
                    radar_points=radar_pts,
                    P2=frame.P2,
                    Tr_radar_to_cam=frame.Tr_radar_to_cam,
                    bbox_xyxy=det.bbox_xyxy,
                    image_hw=frame.image_hw,
                    margin_px=cfg.frustum_margin_px,
                    min_depth=min_depth_frustum,
                    max_depth=max_depth_frustum,
                    precomputed_proj=precomputed_proj,
                )
                frustum_vr = vr_abs_all[frustum_idx] if frustum_idx.size > 0 else np.zeros((0,), dtype=np.float64)

                cluster_pts, cluster_vr, _ = extract_main_cluster(
                    points=frustum_pts,
                    v_r_abs=frustum_vr,
                    eps_xyz=cfg.cluster_eps_xyz,
                    eps_vr=cfg.cluster_eps_vr,
                    mu_power=cfg.mu_power,
                    sigma_power=cfg.sigma_power,
                    expected_depth_m=z_pinhole,
                )

                # 3. Causal sliding-window accumulation with anti-ID-switch gating
                accum = accumulator.update_and_accumulate(
                    track_id=tid,
                    frame_idx=frame_idx,
                    timestamp_s=frame.timestamp_s,
                    cluster_points=cluster_pts,
                    cluster_vr_abs=cluster_vr,
                    ego_pose=frame.ego_pose,
                    ego_velocity=ego_res.velocity_xyz,
                    is_turning=ego_res.is_turning,
                    turn_residual=ego_res.turn_residual,
                )

                total_raw_pts += accum.num_points_raw
                total_accum_pts += accum.num_points_accum
                eff_k_values.append(accum.effective_k)
                rejected_vel_total += accum.rejected_velocity_gate
                rejected_spat_total += accum.rejected_spatial_gate

                if accum.num_points_raw == 0:
                    num_zero_raw += 1
                if accum.num_points_accum < cfg.min_accum_points:
                    num_zero_accum += 1
                    continue

                # Approximate line-of-sight ray from weighted cluster XY centroid
                w_sum = max(float(np.sum(accum.weights)), 1e-12)
                mean_xy = np.sum(accum.weights[:, None] * accum.points[:, :2], axis=0) / w_sum
                range_xy = float(np.linalg.norm(mean_xy))
                ray_xy = mean_xy / range_xy if range_xy > 1e-8 else np.array([1.0, 0.0], dtype=np.float64)

                # 4. Semantic & canonical dimension prior (pluggable VLM or standalone default)
                if vlm_provider is not None:
                    x1, y1, x2, y2 = det.bbox_xyxy
                    bw = max(float(x2) - float(x1), 1.0)
                    bh = max(float(y2) - float(y1), 1.0)
                    radar_stats = {
                        "bbox_2d": tuple(float(v) for v in det.bbox_xyxy),
                        "aspect_ratio": bw / bh,
                        "median_vr_abs": float(accum.v_r_med),
                        "num_points_raw": int(accum.num_points_raw),
                        "num_points_accum": int(accum.num_points_accum),
                        "range_m": range_xy,
                    }
                    crop = _make_aspect_preserving_crop(det.bbox_xyxy, image_bgr=image_bgr)
                    if hasattr(vlm_provider, "set_frame_id"):
                        vlm_provider.set_frame_id(str(frame.frame_id))
                    prior = vlm_provider.get_object_prior(crop, det.label, radar_stats)
                else:
                    prior = _default_object_prior(
                        label_2d=det.label,
                        bbox_xyxy=det.bbox_xyxy,
                        v_r_med=accum.v_r_med,
                    )

                # 5. Velocity fusion & 3-tier heading estimation
                heading_res = estimate_heading(
                    points_xy=accum.points[:, :2],
                    weights=accum.weights,
                    centroids_xy=accum.centroids_xy,
                    timestamps_s=accum.timestamps_s,
                    centroid_weights=accum.centroid_weights,
                    v_r_med=accum.v_r_med,
                    ray_xy=ray_xy,
                    facing_hint=prior.facing_hint,
                    heading_mode=cfg.heading_mode,
                    sigma_trk=cfg.sigma_trk,
                    sigma_doppler=cfg.sigma_doppler,
                    min_speed_mps=cfg.min_speed_mps,
                    min_l_shape_points=cfg.min_l_shape_points,
                    use_anisotropic_map=cfg.use_anisotropic_map,
                    range_m=range_xy,
                    disambiguate_with_tracklet=cfg.heading_disambiguate_vtrk,
                    tang_shrink_coeff=cfg.anisotropic_tang_shrink,
                )

                # 6. Kish n_eff canonical anchor dimension shrinkage (W5) or hard prior (W0-W4)
                s_obs = estimate_observed_dimensions(
                    points_xyz=accum.points[:, :3],
                    weights=accum.weights,
                    yaw_rad=heading_res.yaw_rad,
                    s_prior=prior.dims_lwh,
                )
                dims_lwh, _, _ = shrink_dimensions(
                    s_prior=prior.dims_lwh,
                    s_obs=s_obs,
                    weights=accum.weights,
                    mode=cfg.shrinkage_mode,
                    n0=cfg.shrinkage_n0,
                    clip_min=cfg.shrinkage_clip_min,
                    clip_max=cfg.shrinkage_clip_max,
                    points_xyz=accum.points[:, :3],
                    voxel_size_m=cfg.shrinkage_voxel_size_m,
                )

                # 7. View-angle-aware front-surface-to-center geometric offset & robust Z
                center_xyz, _ = estimate_center_xyz(
                    points_xyz=accum.points[:, :3],
                    weights=accum.weights,
                    dims_lwh=dims_lwh,
                    yaw_rad=heading_res.yaw_rad,
                    mode=cfg.surface_offset_mode,
                    gamma_surf=cfg.gamma_surf,
                    front_quantile=cfg.front_quantile,
                )

                heading_sources[heading_res.heading_source] = (
                    heading_sources.get(heading_res.heading_source, 0) + 1
                )

                frame_boxes.append(
                    Box3D(
                        center_xyz=center_xyz,
                        dims_lwh=dims_lwh,
                        yaw_rad=heading_res.yaw_rad,
                        label=prior.canonical_class,
                        score=float(det.score),
                        velocity_xy=heading_res.velocity_xy,
                        num_points_raw=int(accum.num_points_raw),
                        num_points_accum=int(accum.num_points_accum),
                        heading_source=heading_res.heading_source,
                        track_id=det.track_id,
                        bbox_2d=tuple(float(v) for v in det.bbox_xyxy),
                        ego_turn_residual=float(ego_res.turn_residual),
                        effective_k=int(accum.effective_k),
                    )
                )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            predictions_by_frame[frame.frame_id] = frame_boxes
            diagnostics_records.append(
                {
                    "frame_id": frame.frame_id,
                    "seq_id": frame.seq_id,
                    "timestamp_s": float(frame.timestamp_s),
                    "mode": cfg.mode,
                    "latency_ms": float(latency_ms),
                    "ego_velocity_xyz": [float(v) for v in ego_res.velocity_xyz],
                    "ego_turn_residual": float(ego_res.turn_residual),
                    "is_turning": bool(ego_res.is_turning),
                    "effective_k": int(min(eff_k_values)) if eff_k_values else int(cfg.window_k),
                    "num_detections": len(dets),
                    "num_boxes": len(frame_boxes),
                    "num_zero_point_raw": int(num_zero_raw),
                    "num_zero_point_accum": int(num_zero_accum),
                    "total_points_raw": int(total_raw_pts),
                    "total_points_accum": int(total_accum_pts),
                    "rejected_velocity_gate": int(rejected_vel_total),
                    "rejected_spatial_gate": int(rejected_spat_total),
                    "heading_sources": heading_sources,
                }
            )

        return predictions_by_frame, diagnostics_records


__all__ = [
    "WaitLiftConfig",
    "WaitLiftPipeline",
]
