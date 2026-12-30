"""Comprehensive unit & integration tests for WaitLift-4D radar and lifting modules."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest

from waitlift4d.lifting.anchor_shrink import (
    compute_kish_neff,
    estimate_observed_dimensions,
    shrink_dimensions,
)
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline
from waitlift4d.lifting.surface_offset import (
    compute_front_surface_point,
    compute_surface_offset_distance,
    estimate_center_xyz,
    estimate_robust_z_center,
)
from waitlift4d.radar.accumulator import (
    CausalRadarAccumulator,
    compute_time_snr_weights,
    extract_frustum_points,
    extract_main_cluster,
)
from waitlift4d.radar.ego_velocity import (
    compensate_radial_velocity,
    estimate_ego_velocity,
)
from waitlift4d.radar.heading import (
    estimate_heading,
    estimate_l_shape_heading,
    estimate_prior_heading,
    estimate_tracklet_velocity,
    fuse_velocity_map,
)
from waitlift4d.types import Detection2D, FrameSample, wrap_angle


def _pack_points(xyz: np.ndarray, vr: np.ndarray, power: np.ndarray | None = None) -> np.ndarray:
    n = xyz.shape[0]
    if power is None:
        power = np.full(n, 20.0, dtype=np.float64)
    rng = np.linalg.norm(xyz, axis=1)
    xy = np.hypot(xyz[:, 0], xyz[:, 1])
    alpha = np.arctan2(xyz[:, 1], xyz[:, 0])
    beta = np.arctan2(xyz[:, 2], np.maximum(xy, 1e-6))
    return np.column_stack([xyz[:, 0], xyz[:, 1], xyz[:, 2], vr, rng, power, alpha, beta]).astype(np.float64)


# ---------------------------------------------------------------------------
# 1. Ego Velocity & Radial Compensation
# ---------------------------------------------------------------------------


def test_ego_velocity_3d_recovery_and_compensation_sign() -> None:
    rng = np.random.default_rng(123)
    n_static = 90
    n_moving = 20

    xyz_s = np.column_stack(
        [
            rng.uniform(6.0, 55.0, n_static),
            rng.uniform(-22.0, 22.0, n_static),
            rng.uniform(-2.0, 4.0, n_static),
        ]
    )
    v_ego_true = np.array([11.5, -1.2, 0.35], dtype=np.float64)
    r_hat_s = xyz_s / np.linalg.norm(xyz_s, axis=1, keepdims=True)
    vr_s = -(r_hat_s @ v_ego_true) + rng.normal(0.0, 0.03, n_static)

    xyz_m = np.column_stack(
        [
            rng.uniform(10.0, 40.0, n_moving),
            rng.uniform(-10.0, 10.0, n_moving),
            rng.uniform(-0.5, 1.5, n_moving),
        ]
    )
    vr_m = rng.uniform(5.0, 15.0, n_moving)  # moving outliers

    pts = _pack_points(np.vstack([xyz_s, xyz_m]), np.concatenate([vr_s, vr_m]))
    res = estimate_ego_velocity(pts, inlier_thresh=0.4, seed=42)

    assert np.allclose(res.velocity_xyz, v_ego_true, atol=0.12)
    assert int(np.sum(res.inlier_mask[:n_static])) >= int(0.95 * n_static)
    assert int(np.sum(res.inlier_mask[n_static:])) <= 2

    # Verify exact sign convention: V_r_abs = V_r + v_ego . r_hat
    vr_abs = compensate_radial_velocity(pts, v_ego_true)
    assert np.allclose(vr_abs[:n_static], 0.0, atol=0.15)

    # Analytical sign check: stationary at (+10, 0, 0) with v_ego=(+10, 0, 0) has V_r=-10 -> V_r_abs=0
    p_stat = _pack_points(np.array([[10.0, 0.0, 0.0]]), np.array([-10.0]))
    assert compensate_radial_velocity(p_stat, np.array([10.0, 0.0, 0.0]))[0] == pytest.approx(0.0, abs=1e-9)

    # Receding car moving at +15 m/s along +X while ego moves +10 m/s -> V_r = +5 -> V_r_abs = +15
    p_rec = _pack_points(np.array([[20.0, 0.0, 0.0]]), np.array([5.0]))
    assert compensate_radial_velocity(p_rec, np.array([10.0, 0.0, 0.0]))[0] == pytest.approx(15.0, abs=1e-9)


def test_ego_velocity_planar_and_turning_detection() -> None:
    rng = np.random.default_rng(7)
    n = 80
    xyz_planar = np.column_stack(
        [rng.uniform(8.0, 50.0, n), rng.uniform(-20.0, 20.0, n), np.zeros(n)]
    )
    r_hat = xyz_planar / np.linalg.norm(xyz_planar, axis=1, keepdims=True)

    # Straight planar driving: v_z stays 0 and is_turning is False
    v_straight = np.array([9.0, 0.0, 0.0])
    vr_straight = -(r_hat @ v_straight) + rng.normal(0.0, 0.03, n)
    res_straight = estimate_ego_velocity(_pack_points(xyz_planar, vr_straight), turn_residual_thresh=0.18)
    assert abs(res_straight.velocity_xyz[0] - 9.0) < 0.1
    assert abs(res_straight.velocity_xyz[2]) < 1e-6
    assert not res_straight.is_turning

    # Turning with strong lateral lever-arm velocity / yaw-rate distortion
    v_turn = np.array([8.0, 1.4, 0.0])
    vr_turn = -(r_hat @ v_turn) + rng.normal(0.0, 0.12, n)
    res_turn = estimate_ego_velocity(_pack_points(xyz_planar, vr_turn), turn_residual_thresh=0.18)
    assert res_turn.is_turning
    assert res_turn.turn_residual > res_straight.turn_residual

    # Empty input edge case
    res_empty = estimate_ego_velocity(np.zeros((0, 8), dtype=np.float64))
    assert np.allclose(res_empty.velocity_xyz, 0.0)
    assert res_empty.inlier_mask.size == 0
    assert not res_empty.is_turning


# ---------------------------------------------------------------------------
# 2. Frustum Extraction, Main Cluster, Time-SNR Weights & Causal Accumulator
# ---------------------------------------------------------------------------


def test_frustum_selection_and_main_cluster() -> None:
    P2 = np.array([[950.0, 0.0, 640.0, 0.0], [0.0, 950.0, 480.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    Tr = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.3],
            [1.0, 0.0, 0.0, -0.2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    # Foreground car at X=20, Y=0, Z=0 moving at +8 m/s (10 points)
    rng = np.random.default_rng(10)
    fg_xyz = np.column_stack([rng.normal(20.0, 0.2, 10), rng.normal(0.0, 0.4, 10), rng.normal(0.0, 0.2, 10)])
    fg_vr = rng.normal(8.0, 0.2, 10)
    fg_p = np.full(10, 24.0)

    # Background wall behind car in same 2D bbox at X=55, stationary (5 points, lower SNR)
    bg_xyz = np.column_stack([rng.normal(55.0, 0.5, 5), rng.normal(0.0, 0.6, 5), rng.normal(0.0, 0.2, 5)])
    bg_vr = rng.normal(0.0, 0.1, 5)
    bg_p = np.full(5, 12.0)

    # Point behind camera (X=-5) and far off to side (Y=30)
    out_xyz = np.array([[-5.0, 0.0, 0.0], [20.0, 30.0, 0.0]])
    out_vr = np.array([0.0, 0.0])
    out_p = np.array([20.0, 20.0])

    all_xyz = np.vstack([fg_xyz, bg_xyz, out_xyz])
    all_vr = np.concatenate([fg_vr, bg_vr, out_vr])
    all_p = np.concatenate([fg_p, bg_p, out_p])
    pts = _pack_points(all_xyz, all_vr, all_p)

    frustum_pts, frustum_idx = extract_frustum_points(
        pts, P2, Tr, bbox_xyxy=(560.0, 420.0, 720.0, 560.0), image_hw=(960, 1280)
    )
    assert frustum_pts.shape[0] == 15  # 10 fg + 5 bg, excludes behind-cam & side points
    assert 15 not in frustum_idx and 16 not in frustum_idx

    cluster_pts, cluster_vr, _ = extract_main_cluster(frustum_pts, all_vr[frustum_idx])
    assert cluster_pts.shape[0] == 10
    assert abs(float(np.median(cluster_pts[:, 0])) - 20.0) < 0.5
    assert abs(float(np.median(cluster_vr)) - 8.0) < 0.5


def test_time_snr_weight_equation() -> None:
    dt = np.array([0.0, 0.2, 0.4])
    power = np.array([10.0, 15.0, 5.0])
    w = compute_time_snr_weights(dt, power, lambda_t=0.5, mu_power=10.0, sigma_power=5.0)
    expected = np.exp(-0.5 * dt) / (1.0 + np.exp(-(power - 10.0) / 5.0))
    assert np.allclose(w, expected, atol=1e-12)


def test_accumulator_anti_id_switch_gate_adaptive_k_and_zero_point_rescue() -> None:
    acc = CausalRadarAccumulator(window_k=5, vel_gate_mps=2.5, spatial_gate_m=4.5, turning_max_k=3)
    v_ego = np.array([5.0, 0.0, 0.0])

    # Build 3 frames of Car A moving at V_r_abs = +10 m/s around X=20, Y=0
    for f in range(3):
        t = f * 0.1
        fidx = acc.begin_frame(timestamp_s=t, ego_pose=None, ego_velocity=v_ego, is_turning=False)
        # In radar frame, Car A moves at relative vx = 10 - 5 = +5 m/s -> X(t) = 20 + 5*t
        xyz = np.array(
            [
                [20.0 + 5.0 * t, -0.3, 0.0],
                [20.0 + 5.0 * t, 0.0, 0.0],
                [20.0 + 5.0 * t, 0.3, 0.0],
            ]
        )
        vr_abs = np.array([10.0, 10.1, 9.9])
        res = acc.update_and_accumulate(
            track_id=1,
            frame_idx=fidx,
            timestamp_s=t,
            cluster_points=_pack_points(xyz, vr_abs - 5.0),
            cluster_vr_abs=vr_abs,
            ego_pose=None,
            ego_velocity=v_ego,
            is_turning=False,
            turn_residual=0.05,
        )
    assert res.num_points_raw == 3
    assert res.num_points_accum == 9
    assert res.effective_k == 5
    # Verify motion compensation aligns all 9 warped points tightly near X = 21.0 (no smearing!)
    assert np.std(res.points[:, 0]) < 0.05
    assert abs(float(np.mean(res.points[:, 0])) - 21.0) < 0.08

    # Frame 3: Zero-point dropout on track 1 -> rescued by causal history!
    fidx = acc.begin_frame(timestamp_s=0.3, ego_pose=None, ego_velocity=v_ego, is_turning=False)
    res_rescue = acc.update_and_accumulate(
        track_id=1,
        frame_idx=fidx,
        timestamp_s=0.3,
        cluster_points=np.zeros((0, 8)),
        cluster_vr_abs=np.zeros((0,)),
        ego_pose=None,
        ego_velocity=v_ego,
        is_turning=False,
        turn_residual=0.05,
    )
    assert res_rescue.num_points_raw == 0
    assert res_rescue.num_points_accum == 9
    # Constant-velocity prediction warps rescued cluster to X = 21.5
    assert abs(float(np.mean(res_rescue.points[:, 0])) - 21.5) < 0.15

    # Frame 4: ID switch! Track 1 suddenly jumps onto oncoming Car B (V_r_abs = -4.0 m/s, delta=14 > 2.5 m/s)
    fidx = acc.begin_frame(timestamp_s=0.4, ego_pose=None, ego_velocity=v_ego, is_turning=True)
    xyz_b = np.array([[22.0, 0.0, 0.0], [22.1, 0.2, 0.0]])
    vr_b = np.array([-4.0, -4.1])
    res_switch = acc.update_and_accumulate(
        track_id=1,
        frame_idx=fidx,
        timestamp_s=0.4,
        cluster_points=_pack_points(xyz_b, vr_b - 5.0),
        cluster_vr_abs=vr_b,
        ego_pose=None,
        ego_velocity=v_ego,
        is_turning=True,
        turn_residual=0.42,
    )
    # Adaptive turning shrinkage without ego_pose -> effective_k = min(5, 3) = 3
    assert res_switch.effective_k == 3
    # All historical Car A points rejected by 2.5 m/s radial-velocity consistency gate
    assert res_switch.rejected_velocity_gate > 0
    assert res_switch.num_points_accum == 2
    assert abs(res_switch.v_r_med - (-4.05)) < 0.1


def test_accumulator_se3_pose_compensation_keeps_full_k_when_turning() -> None:
    acc = CausalRadarAccumulator(window_k=5, turning_max_k=3)
    # Ego turning in world with exact SE(3) pose provided; stationary object at world (25, 0, 0)
    p_world = np.array([25.0, 0.0, 0.0])
    yaw_rate = 0.25
    for f in range(5):
        t = f * 0.1
        psi = yaw_rate * t
        c, s = math.cos(psi), math.sin(psi)
        T_w_r = np.array(
            [
                [c, -s, 0.0, 5.0 * t],
                [s, c, 0.0, 0.5 * t],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        p_radar = np.linalg.inv(T_w_r)[:3, :3] @ p_world + np.linalg.inv(T_w_r)[:3, 3]
        fidx = acc.begin_frame(timestamp_s=t, ego_pose=T_w_r, ego_velocity=np.array([5.0, 0.0, 0.0]), is_turning=True)
        res = acc.update_and_accumulate(
            track_id=7,
            frame_idx=fidx,
            timestamp_s=t,
            cluster_points=_pack_points(p_radar.reshape(1, 3), np.array([0.0])),
            cluster_vr_abs=np.array([0.0]),
            ego_pose=T_w_r,
            ego_velocity=np.array([5.0, 0.0, 0.0]),
            is_turning=True,
            turn_residual=0.4,
        )
    # With exact SE(3) ego_pose, full window k=5 is retained even during turning
    assert res.effective_k == 5
    assert res.num_points_accum == 5
    # All 5 warped points coincide exactly at the current radar position of p_world
    assert np.max(np.linalg.norm(res.points[:, :3] - res.points[-1:, :3], axis=1)) < 1e-6


# ---------------------------------------------------------------------------
# 3. Tracklet Velocity, Closed-Form MAP Fusion & 3-Tier Heading Fallback
# ---------------------------------------------------------------------------


def test_tracklet_velocity_and_map_fusion_equations() -> None:
    ts = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    v_true = np.array([2.5, -6.0])
    centroids = np.array([20.0, 4.0]) + ts[:, None] * v_true[None, :]
    w = np.array([0.6, 0.7, 0.8, 0.9, 1.0])

    v_trk, valid = estimate_tracklet_velocity(centroids, ts, weights=w)
    assert valid
    assert np.allclose(v_trk, v_true, atol=1e-9)

    # Exact closed-form MAP equation check
    r_hat = np.array([1.0, 0.0])
    v_hat = fuse_velocity_map(
        v_trk_xy=np.array([4.0, 6.0]),
        v_r_med=0.0,
        ray_xy=r_hat,
        sigma_trk=1.5,
        sigma_doppler=0.25,
    )
    gain = (1.5 ** 2) / (1.5 ** 2 + 0.25 ** 2)
    expected = np.array([4.0 + gain * (0.0 - 4.0), 6.0])
    assert np.allclose(v_hat, expected, atol=1e-12)

    # Pure tangential crossing (V_r = 0, v_trk = [0, -6.5]) -> recovers exact -pi/2 heading!
    h_tang = estimate_heading(
        points_xy=np.zeros((10, 2)),
        weights=np.ones(10),
        centroids_xy=np.array([[25.0, 0.0], [25.0, -0.65], [25.0, -1.30]]),
        timestamps_s=np.array([0.0, 0.1, 0.2]),
        centroid_weights=np.ones(3),
        v_r_med=0.0,
        ray_xy=np.array([25.0, 0.0]),
        facing_hint="broadside",
        heading_mode="map_fusion",
    )
    assert h_tang.heading_source == "map_fusion"
    assert abs(wrap_angle(h_tang.yaw_rad - (-math.pi / 2.0))) < 1e-3


def test_heading_three_tier_fallback() -> None:
    # Tier 2: Low speed (||v_hat|| <= 0.8) with >= 20 points on an L-shape at 30 deg -> "l_shape"
    theta_true = math.radians(30.0)
    side_x = np.linspace(-2.2, 2.2, 16)
    side_y = np.full(16, -0.9)
    rear_x = np.full(8, -2.2)
    rear_y = np.linspace(-0.9, 0.9, 8)
    local = np.column_stack([np.concatenate([side_x, rear_x]), np.concatenate([side_y, rear_y])])
    c, s = math.cos(theta_true), math.sin(theta_true)
    pts_l = local @ np.array([[c, s], [-s, c]]) + np.array([20.0, 0.0])

    h_lshape = estimate_heading(
        points_xy=pts_l,
        weights=np.ones(pts_l.shape[0]),
        centroids_xy=np.array([[20.0, 0.0], [20.02, 0.01]]),
        timestamps_s=np.array([0.0, 0.1]),
        centroid_weights=np.ones(2),
        v_r_med=0.05,
        ray_xy=np.array([1.0, 0.0]),
        facing_hint="rear",
        heading_mode="map_fusion",
        min_speed_mps=0.8,
        min_l_shape_points=20,
    )
    assert h_lshape.heading_source == "l_shape"
    assert abs(wrap_angle(h_lshape.yaw_rad - theta_true)) < math.radians(5.0)

    # Tier 3: Low speed with < 20 points -> "prior_fallback" using facing_hint
    h_prior = estimate_heading(
        points_xy=pts_l[:8],
        weights=np.ones(8),
        centroids_xy=np.array([[20.0, 0.0], [20.01, 0.0]]),
        timestamps_s=np.array([0.0, 0.1]),
        centroid_weights=np.ones(2),
        v_r_med=0.0,
        ray_xy=np.array([1.0, 0.0]),
        facing_hint="broadside",
        heading_mode="map_fusion",
        min_speed_mps=0.8,
        min_l_shape_points=20,
    )
    assert h_prior.heading_source == "prior_fallback"
    assert abs(wrap_angle(h_prior.yaw_rad - (math.pi / 2.0))) < 1e-6

    assert abs(wrap_angle(estimate_prior_heading("front", np.array([1.0, 0.0])) - (-math.pi))) < 1e-6
    assert abs(wrap_angle(estimate_prior_heading("rear", np.array([1.0, 0.0])) - 0.0)) < 1e-6


# ---------------------------------------------------------------------------
# 4. View-Angle Surface-to-Center Offset & Robust Z
# ---------------------------------------------------------------------------


def test_surface_offset_broadside_vs_rear_and_robust_z() -> None:
    dims = (4.4, 1.8, 1.5)
    ray = np.array([1.0, 0.0])

    # W0: none -> 0.0
    assert compute_surface_offset_distance(dims, 0.0, ray, mode="none") == 0.0
    # W1: fixed -> 0.5 * l * gamma
    assert compute_surface_offset_distance(dims, math.pi / 2.0, ray, mode="fixed", gamma_surf=0.95) == pytest.approx(
        0.5 * 4.4 * 0.95
    )
    # W2-W5: view_aware -> rear = l/2, broadside = w/2, oblique 45 deg = 0.5*(l+w)/sqrt(2)
    assert compute_surface_offset_distance(dims, 0.0, ray, mode="view_aware", gamma_surf=1.0) == pytest.approx(2.2)
    assert compute_surface_offset_distance(dims, math.pi / 2.0, ray, mode="view_aware", gamma_surf=1.0) == pytest.approx(0.9)
    assert compute_surface_offset_distance(dims, math.pi / 4.0, ray, mode="view_aware", gamma_surf=1.0) == pytest.approx(
        0.5 * (4.4 + 1.8) * math.sqrt(0.5)
    )

    # Broadside car centered at (30.0, 0.0, 0.0), near side surface at X = 30.0 - 0.9 = 29.1
    pts_broad = np.column_stack(
        [
            np.full(16, 29.1) + np.linspace(0.0, 0.05, 16),
            np.linspace(-2.0, 2.0, 16),
            np.zeros(16),
        ]
    )
    c_fixed, _ = estimate_center_xyz(pts_broad, np.ones(16), dims, math.pi / 2.0, mode="fixed")
    c_view, _ = estimate_center_xyz(pts_broad, np.ones(16), dims, math.pi / 2.0, mode="view_aware")
    err_fixed = abs(c_fixed[0] - 30.0)
    err_view = abs(c_view[0] - 30.0)
    assert err_view < 0.15
    assert err_fixed > 1.2  # Fixed l/2 overshoots broadside car by ~1.3m!
    assert err_view < err_fixed

    # Front 25% quantile ignores rear tail reflections
    pts_depth = np.array([[20.0, 0.0, 0.0], [20.1, 0.0, 0.0], [23.5, 0.0, 0.0], [24.0, 0.0, 0.0],
                          [24.1, 0.0, 0.0], [24.2, 0.0, 0.0], [24.3, 0.0, 0.0], [24.4, 0.0, 0.0]])
    p_front = compute_front_surface_point(pts_depth, np.ones(8), front_quantile=0.25)
    assert p_front[0] == pytest.approx(20.05, abs=1e-6)

    # Robust Z ignores gross multipath outlier at +12m
    z_vals = np.array([0.0, 0.1, -0.1, 0.05, -0.05, 12.0])
    z_est = estimate_robust_z_center(z_vals, np.ones(6), height_h=1.5)
    assert abs(z_est) < 0.15


# ---------------------------------------------------------------------------
# 5. Kish n_eff Canonical Anchor Shrinkage
# ---------------------------------------------------------------------------


def test_kish_anchor_shrinkage_exact_equations() -> None:
    # Equal weights -> n_eff = N
    w_eq = np.ones(25, dtype=np.float64)
    assert compute_kish_neff(w_eq) == pytest.approx(25.0)

    # Unequal weights -> exact (sum w)^2 / sum(w^2)
    w_uneq = np.array([1.0, 0.5, 0.25, 0.25])
    expected_neff = (2.0 ** 2) / (1.0 + 0.25 + 0.0625 + 0.0625)
    assert compute_kish_neff(w_uneq) == pytest.approx(expected_neff)

    # hard_prior mode returns prior unchanged (W0-W4)
    s_prior = (4.4, 1.85, 1.55)
    s_obs = (6.5, 2.2, 2.0)
    s_hard, alpha_hard, _ = shrink_dimensions(s_prior, s_obs, w_eq, mode="hard_prior", n0=25.0)
    assert s_hard == pytest.approx(s_prior)
    assert alpha_hard == 0.0

    # kish_shrinkage with n_eff = n0 = 25 -> alpha = 0.5, upper clip at 1.35 * s_prior
    s_hat, alpha, n_eff = shrink_dimensions(s_prior, (10.0, 0.5, 1.55), w_eq, mode="kish_shrinkage", n0=25.0)
    assert n_eff == pytest.approx(25.0)
    assert alpha == pytest.approx(0.5)
    assert s_hat[0] == pytest.approx(0.5 * 4.4 + 0.5 * (1.35 * 4.4))
    assert s_hat[1] == pytest.approx(0.5 * 1.85 + 0.5 * (0.70 * 1.85))
    assert s_hat[2] == pytest.approx(1.55)

    # kish_shrinkage_lw shrinks (l, w) only while locking height h to s_prior[2]
    s_lw, alpha_lw, n_eff_lw = shrink_dimensions(
        s_prior, (10.0, 0.5, 3.0), w_eq, mode="kish_shrinkage_lw", n0=25.0
    )
    assert n_eff_lw == pytest.approx(25.0)
    assert alpha_lw == pytest.approx(0.5)
    assert s_lw[0] == pytest.approx(0.5 * 4.4 + 0.5 * (1.35 * 4.4))
    assert s_lw[1] == pytest.approx(0.5 * 1.85 + 0.5 * (0.70 * 1.85))
    assert s_lw[2] == pytest.approx(s_prior[2])

    # Occluded single-surface axis protection in estimate_observed_dimensions
    pts_rear_only = np.column_stack([np.full(12, 20.0), np.linspace(-0.9, 0.9, 12), np.linspace(-0.5, 0.5, 12)])
    s_obs_occ = estimate_observed_dimensions(pts_rear_only, np.ones(12), yaw_rad=0.0, s_prior=s_prior)
    assert s_obs_occ[0] == pytest.approx(s_prior[0])  # occluded length preserved at prior
    assert abs(s_obs_occ[1] - 1.8) < 0.2


# ---------------------------------------------------------------------------
# 6. WaitLiftConfig Presets, YAML Loading, End-to-End Synthetic Trends & Latency
# ---------------------------------------------------------------------------


def test_config_presets_and_yaml_loading() -> None:
    for preset in ("W0", "W1", "W2", "W3", "W3_k3", "W3_k5", "W4", "W5"):
        cfg = WaitLiftConfig.from_preset(preset)
        assert cfg.mode == preset

    assert WaitLiftConfig.from_preset("W0").surface_offset_mode == "none"
    assert WaitLiftConfig.from_preset("W1").surface_offset_mode == "fixed"
    assert WaitLiftConfig.from_preset("W2").surface_offset_mode == "view_aware"
    assert WaitLiftConfig.from_preset("W3_k3").window_k == 3
    assert WaitLiftConfig.from_preset("W3_k5").window_k == 5
    assert WaitLiftConfig.from_preset("W4").heading_mode == "map_fusion"
    assert WaitLiftConfig.from_preset("W4").shrinkage_mode == "hard_prior"
    assert WaitLiftConfig.from_preset("W5").shrinkage_mode == "kish_shrinkage"

    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "ablations.yaml"
    if yaml_path.exists():
        cfg_y = WaitLiftConfig.from_yaml(yaml_path, "W5")
        assert cfg_y.mode == "W5"
        assert cfg_y.window_k == 5
        assert cfg_y.surface_offset_mode == "view_aware"
        assert cfg_y.heading_mode == "map_fusion"
        assert cfg_y.shrinkage_mode == "kish_shrinkage"


def test_pipeline_end_to_end_ablation_trends_and_latency() -> None:
    from waitlift4d.data.synthetic import SyntheticRadarCameraDataset, generate_synthetic_detections

    ds = SyntheticRadarCameraDataset(split="test", include_ego_pose=True, seed=42)
    seqs = ds.get_split_sequences("test")
    assert len(seqs) >= 2

    # Run W1, W2, W3, W4, W5 standalone (vlm_provider=None) across all test sequences
    results: dict[str, dict[str, list]] = {}
    diags: dict[str, list[dict]] = {}
    latencies_w5: list[float] = []

    for mode in ("W0", "W1", "W2", "W3", "W4", "W5"):
        pipe = WaitLiftPipeline(WaitLiftConfig.from_preset(mode))
        preds_all: dict[str, list] = {}
        diag_all: list[dict] = []
        for seq_id in seqs:
            indices = ds.get_sequence_frames(seq_id)
            frames = [ds[i] for i in indices]
            dets = [generate_synthetic_detections(f, noise_px=1.5, seed=100 + i) for i, f in enumerate(frames)]
            preds, d_recs = pipe.process_sequence(frames, dets, vlm_provider=None)
            preds_all.update(preds)
            diag_all.extend(d_recs)
            if mode == "W5":
                latencies_w5.extend(r["latency_ms"] for r in d_recs)
        results[mode] = preds_all
        diags[mode] = diag_all

    # 1. Pure CPU latency check: strictly < 15 ms/frame on W5
    mean_latency_ms = float(np.mean(latencies_w5))
    assert mean_latency_ms < 15.0, f"Expected < 15 ms/frame on pure CPU, got {mean_latency_ms:.2f} ms"

    # 2. W3 reduces zero-point frustum rate vs W2
    z_w2 = sum(r["num_zero_point_accum"] for r in diags["W2"])
    z_w3 = sum(r["num_zero_point_accum"] for r in diags["W3"])
    assert z_w2 > 0
    assert z_w3 < z_w2 * 0.70, f"Expected W3 zero-point count ({z_w3}) < 70% of W2 ({z_w2})"

    # 3. Helper to match predicted Box3D to GT by track_id and evaluate broadside |Delta d| and tangential MOE
    def _eval_buckets(mode: str) -> tuple[float, float]:
        broadside_depth_errs: list[float] = []
        tangential_yaw_errs: list[float] = []
        for idx in range(len(ds)):
            f = ds[idx]
            if f.gt_boxes_3d is None or f.gt_track_ids is None or f.gt_velocities_xy is None:
                continue
            gt_by_tid = {
                int(tid): (f.gt_boxes_3d[i], f.gt_labels[i], f.gt_velocities_xy[i])
                for i, tid in enumerate(f.gt_track_ids)
            }
            for box in results[mode].get(f.frame_id, []):
                if box.track_id not in gt_by_tid:
                    continue
                gt_box, gt_lbl, gt_vel = gt_by_tid[int(box.track_id)]
                gt_xy = gt_box[:2]
                pred_xy = np.array(box.center_xyz[:2], dtype=np.float64)
                phi_r = math.atan2(gt_xy[1], gt_xy[0])
                psi = wrap_angle(float(gt_box[6]) - phi_r)
                r_hat = gt_xy / max(float(np.linalg.norm(gt_xy)), 1e-6)
                vr_gt = float(np.dot(gt_vel, r_hat))
                speed_gt = float(np.linalg.norm(gt_vel))

                if gt_lbl == "Car" and abs(math.sin(psi)) > 0.7:
                    depth_err = abs(float(np.linalg.norm(pred_xy)) - float(np.linalg.norm(gt_xy)))
                    broadside_depth_errs.append(depth_err)

                if gt_lbl != "Pedestrian" and speed_gt > 1.0 and abs(vr_gt) < 0.8:
                    yaw_err_deg = abs(math.degrees(wrap_angle(box.yaw_rad - float(gt_box[6]))))
                    tangential_yaw_errs.append(yaw_err_deg)

        return float(np.median(broadside_depth_errs)), float(np.mean(tangential_yaw_errs))

    broad_w1, _ = _eval_buckets("W1")
    broad_w2, _ = _eval_buckets("W2")
    _, moe_w3 = _eval_buckets("W3")
    _, moe_w4 = _eval_buckets("W4")

    # W2 beats W1 on broadside |Delta d|
    assert broad_w2 < broad_w1 - 0.5, f"Expected W2 broadside |Delta d| ({broad_w2:.2f}) << W1 ({broad_w1:.2f})"
    # W4 improves tangential MOE vs W3
    assert moe_w4 < moe_w3 - 10.0, f"Expected W4 tangential MOE ({moe_w4:.1f} deg) << W3 ({moe_w3:.1f} deg)"
