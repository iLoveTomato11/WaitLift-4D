"""RANSAC 3D ego-velocity estimation and radial Doppler compensation for 4D radar.

Coordinate convention (Radar frame):
- +X forward, +Y left, +Z up.
- Measured radial velocity V_r is positive moving away along unit ray r_hat = p / ||p||_2.
- Stationary background points satisfy V_r ~= -v_ego . r_hat.
- Compensated absolute radial velocity is V_r_abs = V_r + v_ego . r_hat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EgoVelocityResult:
    """Result of single-frame 3D RANSAC ego-velocity estimation."""

    velocity_xyz: np.ndarray     # (3,) float64 in Radar frame [vx, vy, vz] (m/s)
    inlier_mask: np.ndarray      # (N,) bool mask over input radar_points
    turn_residual: float         # Non-translational / turning residual indicator (m/s)
    is_turning: bool             # True when ego motion exhibits significant turning/yaw-rate


def _unit_rays(points_xyz: np.ndarray, min_range: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit direction rays r_hat = p / ||p||_2 and norms."""
    xyz = np.asarray(points_xyz, dtype=np.float64)
    if xyz.ndim == 1:
        xyz = xyz.reshape(1, -1)
    norms = np.linalg.norm(xyz, axis=1)
    valid = norms > min_range
    rays = np.zeros_like(xyz, dtype=np.float64)
    rays[valid] = xyz[valid] / norms[valid, None]
    return rays, norms, valid


def compensate_radial_velocity(points: np.ndarray, v_ego: np.ndarray) -> np.ndarray:
    """Compensate measured radar radial velocity V_r for ego-vehicle velocity.

    Implements:
        V_r_abs = V_r + v_ego . r_hat,   r_hat = p / ||p||_2

    Args:
        points: Radar points of shape (N, >=4) with columns [X, Y, Z, V_r, ...].
        v_ego: Ego velocity vector of shape (3,) (or (2,), padded with vz=0.0).

    Returns:
        Compensated absolute radial velocities of shape (N,) as float64.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        if pts.size == 0:
            return np.zeros((0,), dtype=np.float64)
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    if pts.shape[1] < 4:
        raise ValueError(f"Expected radar points with >=4 columns [X,Y,Z,V_r,...], got {pts.shape}")

    v = np.asarray(v_ego, dtype=np.float64).reshape(-1)
    if v.size == 2:
        v = np.array([v[0], v[1], 0.0], dtype=np.float64)
    elif v.size != 3:
        raise ValueError(f"Expected v_ego of length 2 or 3, got shape {v_ego.shape}")

    rays, _, valid = _unit_rays(pts[:, :3], min_range=1e-6)
    vr = pts[:, 3].copy()
    vr_abs = vr.copy()
    if np.any(valid):
        vr_abs[valid] = vr[valid] + rays[valid] @ v
    return vr_abs


def _solve_ls_velocity(rays: np.ndarray, vr: np.ndarray, max_speed: float) -> np.ndarray:
    """Solve R @ v = -vr with automatic rank check for planar (low-Z-spread) scenes."""
    n = rays.shape[0]
    if n < 2:
        return np.zeros(3, dtype=np.float64)

    rhs = -vr
    if n >= 3:
        _, svals, _ = np.linalg.svd(rays, full_matrices=False)
        if svals.size == 3 and svals[0] > 1e-8 and (svals[2] / svals[0]) > 1e-3:
            v_est, _, _, _ = np.linalg.lstsq(rays, rhs, rcond=None)
            if np.all(np.isfinite(v_est)) and float(np.linalg.norm(v_est)) <= max_speed:
                return v_est.astype(np.float64)

    # Planar fallback: solve 2D (vx, vy) with vz = 0.0
    v2, _, _, _ = np.linalg.lstsq(rays[:, :2], rhs, rcond=None)
    v_est = np.array([v2[0], v2[1], 0.0], dtype=np.float64)
    if not np.all(np.isfinite(v_est)) or float(np.linalg.norm(v_est)) > max_speed:
        return np.zeros(3, dtype=np.float64)
    return v_est


def estimate_ego_velocity(
    radar_points: np.ndarray,
    inlier_thresh: float = 0.5,
    min_points: int = 6,
    max_iters: int = 96,
    min_range: float = 1.5,
    max_speed: float = 45.0,
    turn_residual_thresh: float = 0.30,
    seed: int = 42,
    planar_2d: bool = False,
    min_inlier_ratio: float = 0.25,
) -> EgoVelocityResult:
    """Estimate 3D ego velocity from stationary radar background points via RANSAC.

    Args:
        radar_points: Array of shape (N, 8) (or (N, >=4)) with [X, Y, Z, V_r, ...].
        inlier_thresh: Radial velocity residual threshold (m/s) for static inliers.
        min_points: Minimum valid points required to run RANSAC.
        max_iters: Number of RANSAC minimal-sample hypotheses.
        min_range: Minimum range (m) to filter near-field ego reflections.
        max_speed: Physical plausibility cap on ego speed ||v_ego|| (m/s).
        turn_residual_thresh: Threshold on turn_residual (m/s) to flag is_turning.
        seed: Deterministic RNG seed for reproducibility.

    Returns:
        EgoVelocityResult(velocity_xyz, inlier_mask, turn_residual, is_turning).
    """
    pts = np.asarray(radar_points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1) if pts.size > 0 else np.zeros((0, 8), dtype=np.float64)

    n_total = pts.shape[0]
    if n_total == 0:
        return EgoVelocityResult(
            velocity_xyz=np.zeros(3, dtype=np.float64),
            inlier_mask=np.zeros((0,), dtype=bool),
            turn_residual=0.0,
            is_turning=False,
        )
    if pts.shape[1] < 4:
        raise ValueError(f"Expected radar_points with >=4 columns, got {pts.shape}")

    rays_all, norms, valid_norm = _unit_rays(pts[:, :3], min_range=min_range)
    finite_mask = np.all(np.isfinite(pts[:, :4]), axis=1)
    valid_mask = valid_norm & finite_mask
    valid_idx = np.flatnonzero(valid_mask)
    n_valid = valid_idx.size

    if n_valid < max(3, min_points):
        if n_valid >= 2:
            v_est = _solve_ls_velocity(rays_all[valid_idx], pts[valid_idx, 3], max_speed)
            res_all = np.abs(pts[:, 3] + rays_all @ v_est)
            inlier_mask = valid_mask & (res_all <= inlier_thresh)
            return EgoVelocityResult(
                velocity_xyz=v_est,
                inlier_mask=inlier_mask,
                turn_residual=0.0,
                is_turning=False,
            )
        return EgoVelocityResult(
            velocity_xyz=np.zeros(3, dtype=np.float64),
            inlier_mask=np.zeros(n_total, dtype=bool),
            turn_residual=0.0,
            is_turning=False,
        )

    R = rays_all[valid_idx]     # (M, 3)
    vr = pts[valid_idx, 3]      # (M,)
    rhs = -vr                   # (M,)
    rng = np.random.default_rng(seed)

    # Check if scene has meaningful 3D Z variation (disabled when planar_2d=True)
    z_std = float(np.std(R[:, 2]))
    use_3d_samples = (not planar_2d) and z_std > 1e-3 and n_valid >= 3

    candidates_list: list[np.ndarray] = [np.zeros((1, 3), dtype=np.float64)]

    if use_3d_samples:
        idx3 = rng.integers(0, n_valid, size=(max_iters, 3))
        # Avoid duplicate indices within a triplet
        distinct = (idx3[:, 0] != idx3[:, 1]) & (idx3[:, 0] != idx3[:, 2]) & (idx3[:, 1] != idx3[:, 2])
        idx3 = idx3[distinct]
        if idx3.shape[0] > 0:
            A3 = R[idx3]        # (K, 3, 3)
            b3 = rhs[idx3]      # (K, 3)
            dets = np.linalg.det(A3)
            good = np.abs(dets) > 1e-4
            if np.any(good):
                v3 = np.linalg.solve(A3[good], b3[good][..., None])[..., 0]
                speeds = np.linalg.norm(v3, axis=1)
                ok = np.all(np.isfinite(v3), axis=1) & (speeds <= max_speed)
                if np.any(ok):
                    candidates_list.append(v3[ok])

    # Always include 2D minimal samples as well (fast & robust if Z spread is narrow/noisy)
    idx2 = rng.integers(0, n_valid, size=(max_iters, 2))
    idx2 = idx2[idx2[:, 0] != idx2[:, 1]]
    if idx2.shape[0] > 0:
        A2 = R[idx2, :2]        # (K, 2, 2)
        b2 = rhs[idx2]          # (K, 2)
        dets2 = A2[:, 0, 0] * A2[:, 1, 1] - A2[:, 0, 1] * A2[:, 1, 0]
        good2 = np.abs(dets2) > 1e-4
        if np.any(good2):
            A2g = A2[good2]
            b2g = b2[good2]
            detg = dets2[good2]
            vx = (A2g[:, 1, 1] * b2g[:, 0] - A2g[:, 0, 1] * b2g[:, 1]) / detg
            vy = (-A2g[:, 1, 0] * b2g[:, 0] + A2g[:, 0, 0] * b2g[:, 1]) / detg
            v2 = np.stack([vx, vy, np.zeros_like(vx)], axis=1)
            speeds2 = np.linalg.norm(v2, axis=1)
            ok2 = np.all(np.isfinite(v2), axis=1) & (speeds2 <= max_speed)
            if np.any(ok2):
                candidates_list.append(v2[ok2])

    candidates = np.concatenate(candidates_list, axis=0)  # (C, 3)

    # Vectorized consensus evaluation: residuals shape (C, M)
    residuals = np.abs(candidates @ R.T + vr[None, :])
    inliers_mat = residuals <= inlier_thresh
    counts = np.sum(inliers_mat, axis=1)

    max_count = int(np.max(counts))
    # Tie-break among best-count hypotheses using MSAC truncated squared error
    top_mask = counts >= max(max_count - 1, 0)
    top_indices = np.flatnonzero(top_mask)
    clipped_err = np.minimum(residuals[top_indices], inlier_thresh) ** 2
    msac_scores = np.sum(clipped_err, axis=1)
    best_cand_idx = int(top_indices[int(np.argmin(msac_scores))])

    best_inliers_local = inliers_mat[best_cand_idx]
    if int(np.sum(best_inliers_local)) >= 3:
        if planar_2d:
            v2, _, _, _ = np.linalg.lstsq(R[best_inliers_local, :2], -vr[best_inliers_local], rcond=None)
            v_refined = np.array([v2[0], v2[1], 0.0], dtype=np.float64)
            if not np.all(np.isfinite(v_refined)) or float(np.linalg.norm(v_refined)) > max_speed:
                v_refined = np.zeros(3, dtype=np.float64)
            res_ref = np.abs(vr + R @ v_refined)
            inliers_ref = res_ref <= inlier_thresh
            if int(np.sum(inliers_ref)) >= 3:
                v2r, _, _, _ = np.linalg.lstsq(R[inliers_ref, :2], -vr[inliers_ref], rcond=None)
                v_cand = np.array([v2r[0], v2r[1], 0.0], dtype=np.float64)
                if np.all(np.isfinite(v_cand)) and float(np.linalg.norm(v_cand)) <= max_speed:
                    v_refined = v_cand
        else:
            v_refined = _solve_ls_velocity(R[best_inliers_local], vr[best_inliers_local], max_speed)
            # One IRLS/refit pass on updated inliers for tight convergence
            res_ref = np.abs(vr + R @ v_refined)
            inliers_ref = res_ref <= inlier_thresh
            if int(np.sum(inliers_ref)) >= 3:
                v_refined = _solve_ls_velocity(R[inliers_ref], vr[inliers_ref], max_speed)
    else:
        v_refined = candidates[best_cand_idx].copy()

    # Final inlier mask over all N points
    res_valid = vr + R @ v_refined
    inliers_valid = np.abs(res_valid) <= inlier_thresh
    inlier_mask = np.zeros(n_total, dtype=bool)
    inlier_mask[valid_idx] = inliers_valid

    # Dynamic-scene fallback protection when static background ratio drops too low
    inlier_ratio = float(np.sum(inliers_valid)) / max(float(n_valid), 1.0)
    dynamic_fallback = bool(planar_2d and inlier_ratio < float(min_inlier_ratio))
    if dynamic_fallback:
        v_refined = np.zeros(3, dtype=np.float64)
        turn_residual = float(max(turn_residual_thresh, inlier_thresh)) + 1e-3
        is_turning = True
    elif np.any(inliers_valid):
        # Turning residual proxy:
        # Combines inlier RMS residual (yaw-rate Doppler dispersion) with lateral velocity
        # magnitude |v_y| induced by non-longitudinal / front-bumper lever-arm turning motion.
        rms_3d = float(np.sqrt(np.mean(res_valid[inliers_valid] ** 2)))
        turn_residual = float(rms_3d + abs(float(v_refined[1])))
        is_turning = bool(turn_residual > turn_residual_thresh)
    else:
        turn_residual = float(inlier_thresh)
        is_turning = bool(turn_residual > turn_residual_thresh)

    return EgoVelocityResult(
        velocity_xyz=v_refined.astype(np.float64),
        inlier_mask=inlier_mask,
        turn_residual=turn_residual,
        is_turning=is_turning,
    )


__all__ = [
    "EgoVelocityResult",
    "estimate_ego_velocity",
    "compensate_radial_velocity",
]
