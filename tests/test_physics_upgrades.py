"""Unit tests for geometric/velocity-fusion refinements and oblique diagnostic bucket."""

from __future__ import annotations

import math

import numpy as np
import pytest

from waitlift4d.data.synthetic import SyntheticRadarCameraDataset
from waitlift4d.eval.diagnostics import compute_diagnostics
from waitlift4d.lifting.anchor_shrink import compute_decorrelated_kish_neff, shrink_dimensions
from waitlift4d.lifting.surface_offset import compute_surface_offset_distance
from waitlift4d.radar.ego_velocity import estimate_ego_velocity
from waitlift4d.radar.heading import _align_yaw_with_hint, fuse_velocity_map_anisotropic


def test_ray_obb_intersection_exact_values() -> None:
    dims = (4.0, 2.0, 1.5)
    # Rear view (psi = 0): matches l/2 = 2.0
    d_rear = compute_surface_offset_distance(dims, 0.0, np.array([1.0, 0.0]), mode="ray_obb", gamma_surf=1.0)
    assert d_rear == pytest.approx(2.0)

    # Broadside (psi = 90 deg): matches w/2 = 1.0
    d_broad = compute_surface_offset_distance(dims, 0.5 * math.pi, np.array([1.0, 0.0]), mode="ray_obb", gamma_surf=1.0)
    assert d_broad == pytest.approx(1.0)

    # Oblique (psi = 45 deg): min(2 / cos(45), 1 / sin(45)) = sqrt(2)
    d_45_ray = compute_surface_offset_distance(dims, 0.25 * math.pi, np.array([1.0, 0.0]), mode="ray_obb", gamma_surf=1.0)
    d_45_va = compute_surface_offset_distance(dims, 0.25 * math.pi, np.array([1.0, 0.0]), mode="view_aware", gamma_surf=1.0)
    assert d_45_ray == pytest.approx(math.sqrt(2.0), rel=1e-5)
    assert d_45_va == pytest.approx(1.5 * math.sqrt(2.0), rel=1e-5)
    assert d_45_ray < d_45_va


def test_anisotropic_map_fusion_orthogonal_decomposition() -> None:
    ray = np.array([10.0, 0.0])  # r_hat = [1, 0], t_hat = [0, 1]
    v_trk = np.array([3.0, 2.0])
    v_hat_near = fuse_velocity_map_anisotropic(v_trk, v_r_med=5.0, ray_xy=ray, range_m=5.0)
    v_hat_far = fuse_velocity_map_anisotropic(v_trk, v_r_med=5.0, ray_xy=ray, range_m=50.0)

    # Radial component pulled strongly toward Doppler 5.0
    assert abs(v_hat_near[0] - 5.0) < abs(v_trk[0] - 5.0)
    assert v_hat_near[0] == pytest.approx(v_hat_far[0])
    # Far-range tangential variance shrinks noisy tangential velocity more than near-range
    assert abs(v_hat_far[1]) < abs(v_hat_near[1])


def test_planar_2d_ransac_and_dynamic_fallback() -> None:
    rng = np.random.default_rng(7)
    n = 40
    theta = rng.uniform(-0.8, 0.8, size=n)
    r = rng.uniform(5.0, 30.0, size=n)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = rng.uniform(-0.5, 2.5, size=n)
    v_ego_true = np.array([8.0, 0.0, 0.0])
    pts = np.column_stack([x, y, z, np.zeros(n), r, np.full(n, 15.0), np.zeros(n), np.zeros(n)])
    norms = np.linalg.norm(pts[:, :3], axis=1)
    rays = pts[:, :3] / norms[:, None]
    pts[:, 3] = -(rays @ v_ego_true)

    res = estimate_ego_velocity(pts, planar_2d=True, min_inlier_ratio=0.25, seed=7)
    assert res.velocity_xyz[2] == 0.0
    assert abs(res.velocity_xyz[0] - 8.0) < 0.25

    # Dynamic-scene fallback: scramble most Doppler values randomly
    pts_dyn = pts.copy()
    pts_dyn[:, 3] = rng.uniform(-25.0, 25.0, size=n)
    res_dyn = estimate_ego_velocity(pts_dyn, planar_2d=True, min_inlier_ratio=0.50, seed=7)
    assert res_dyn.is_turning is True
    assert np.allclose(res_dyn.velocity_xyz, 0.0)


def test_decorrelated_kish_neff_reduces_specular_cluster_inflation() -> None:
    # 20 points all piled inside a single 0.1m specular patch
    pts_clustered = np.tile(np.array([[10.0, 0.0, 0.0]]), (20, 1))
    w = np.ones(20)
    n_decorr = compute_decorrelated_kish_neff(pts_clustered, w, voxel_size_m=0.4)
    assert n_decorr == pytest.approx(1.0)

    s_hat, alpha, n_eff = shrink_dimensions(
        (4.4, 1.85, 1.55),
        (6.0, 2.2, 2.0),
        w,
        mode="kish_shrinkage_lw_decorr",
        n0=25.0,
        points_xyz=pts_clustered,
        voxel_size_m=0.4,
    )
    assert n_eff == pytest.approx(1.0)
    assert alpha == pytest.approx(1.0 / 26.0)
    assert s_hat[2] == pytest.approx(1.55)


def test_principled_tracklet_sign_disambiguation() -> None:
    # Axis pointing backward (-X) while tracklet moves forward (+X) -> flip by pi
    yaw_fixed = _align_yaw_with_hint(
        math.pi,
        facing_hint="rear",
        ray_xy=np.array([1.0, 0.0]),
        v_trk_xy=np.array([0.8, 0.0]),
        disambiguate_with_tracklet=True,
    )
    assert abs(yaw_fixed) < 1e-6


def test_oblique_depth_bucket_present_in_diagnostics() -> None:
    ds = SyntheticRadarCameraDataset(split="test", seed=42)
    samples = [ds[i] for i in range(min(4, len(ds)))]
    diag = compute_diagnostics(samples, {}, max_range=50.0)
    assert "oblique" in diag["depth"]
    assert "oblique" in diag["depth"]["per_class"]["Car"]
