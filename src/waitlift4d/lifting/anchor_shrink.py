"""VLM canonical dimension anchor shrinkage using Kish effective sample size.

Implements WaitLift-4D Eq. (4):
    n_eff = (sum w_i)^2 / sum(w_i^2)
    alpha = n_eff / (n_eff + n0)
    s_hat = (1 - alpha) * s_prior + alpha * clip(s_obs, 0.7 * s_prior, 1.35 * s_prior)

Supports:
- "hard_prior"     (W0-W4): Returns s_prior unchanged (alpha = 0).
- "kish_shrinkage" (W5):    Shrinks between VLM/canonical prior and clipped multi-frame extent.
"""

from __future__ import annotations

import numpy as np

from waitlift4d.lifting.surface_offset import weighted_quantile


def compute_kish_neff(weights: np.ndarray) -> float:
    """Compute Kish effective sample size n_eff = (sum w)^2 / sum(w^2)."""
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    if w.size == 0:
        return 0.0
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w ** 2))
    if sum_w <= 1e-12 or sum_w2 <= 1e-12:
        return 0.0
    return float((sum_w ** 2) / sum_w2)


def estimate_observed_dimensions(
    points_xyz: np.ndarray,
    weights: np.ndarray | None,
    yaw_rad: float,
    s_prior: tuple[float, float, float] | None = None,
    min_visible_ratio: float = 0.40,
) -> tuple[float, float, float]:
    """Estimate observed (l_obs, w_obs, h_obs) from accumulated radar points in object yaw frame.

    When s_prior is provided, any axis whose observed span falls below
    min_visible_ratio * s_prior_axis (indicating single-surface self-occlusion, e.g.,
    only the rear bumper of a rear-facing car is visible) falls back to s_prior_axis
    so occluded axes are not artificially collapsed.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    n = pts.shape[0]
    if n < 2:
        if s_prior is not None:
            return (float(s_prior[0]), float(s_prior[1]), float(s_prior[2]))
        return (0.0, 0.0, 0.0)

    cos_y = float(np.cos(yaw_rad))
    sin_y = float(np.sin(yaw_rad))
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]

    proj_l = x * cos_y + y * sin_y
    proj_w = -x * sin_y + y * cos_y

    if n < 8:
        l_obs = float(np.max(proj_l) - np.min(proj_l))
        w_obs = float(np.max(proj_w) - np.min(proj_w))
        h_obs = float(np.max(z) - np.min(z))
    else:
        # Mildly trimmed quantile span resists single-point multipath outliers
        l_obs = float(weighted_quantile(proj_l, weights, 0.98) - weighted_quantile(proj_l, weights, 0.02))
        w_obs = float(weighted_quantile(proj_w, weights, 0.98) - weighted_quantile(proj_w, weights, 0.02))
        h_obs = float(weighted_quantile(z, weights, 0.95) - weighted_quantile(z, weights, 0.05))

    if s_prior is not None:
        lp, wp, hp = (float(s_prior[0]), float(s_prior[1]), float(s_prior[2]))
        if l_obs < min_visible_ratio * lp:
            l_obs = lp
        if w_obs < min_visible_ratio * wp:
            w_obs = wp
        if h_obs < min_visible_ratio * hp:
            h_obs = hp

    return (float(l_obs), float(w_obs), float(h_obs))


def compute_decorrelated_kish_neff(
    points_xyz: np.ndarray,
    weights: np.ndarray,
    voxel_size_m: float = 0.4,
) -> float:
    """Compute spatially decorrelated Kish n_eff by aggregating weights per voxel.

    Prevents tightly clustered specular bumper/side-panel returns from inflating
    the effective sample size under the i.i.d. Kish formula.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    if pts.shape[0] == 0 or w.size == 0:
        return 0.0
    vs = max(float(voxel_size_m), 1e-3)
    vox = np.floor(pts[:, :3] / vs).astype(np.int64)
    vox_weights: dict[tuple[int, int, int], float] = {}
    for i in range(min(vox.shape[0], w.size)):
        key = (int(vox[i, 0]), int(vox[i, 1]), int(vox[i, 2]))
        vox_weights[key] = vox_weights.get(key, 0.0) + float(w[i])
    return compute_kish_neff(np.fromiter(vox_weights.values(), dtype=np.float64))


def shrink_dimensions(
    s_prior: tuple[float, float, float],
    s_obs: tuple[float, float, float],
    weights: np.ndarray,
    mode: str = "kish_shrinkage",
    n0: float = 25.0,
    clip_min: float = 0.7,
    clip_max: float = 1.35,
    points_xyz: np.ndarray | None = None,
    voxel_size_m: float = 0.4,
) -> tuple[tuple[float, float, float], float, float]:
    """Shrink prior dimensions toward clipped observed multi-frame extent.

    Args:
        s_prior: Canonical/VLM prior dimensions (l, w, h) in meters.
        s_obs: Observed point-cloud dimensions (l_obs, w_obs, h_obs) in meters.
        weights: Point weights (K,) used to compute Kish n_eff.
        mode: "hard_prior" (W0-W4), "kish_shrinkage" (W5), "kish_shrinkage_lw",
            "kish_shrinkage_decorr", or "kish_shrinkage_lw_decorr".
        n0: Effective sample size half-weight constant (default 25.0).
        clip_min: Lower relative bound on observed extent (default 0.7).
        clip_max: Upper relative bound on observed extent (default 1.35).
        points_xyz: Optional (K, 3) point coordinates for decorrelated voxel Kish n_eff.
        voxel_size_m: Voxel edge length (m) for spatial decorrelation.

    Returns:
        (s_hat_lwh, alpha, n_eff)
    """
    prior = np.asarray(s_prior, dtype=np.float64).reshape(3)
    m = mode.strip().lower()
    use_decorr = m in {"kish_shrinkage_decorr", "kish_shrinkage_lw_decorr"}
    if use_decorr and points_xyz is not None:
        n_eff = compute_decorrelated_kish_neff(points_xyz, weights, voxel_size_m=voxel_size_m)
    else:
        n_eff = compute_kish_neff(weights)

    if m == "hard_prior":
        return (float(prior[0]), float(prior[1]), float(prior[2])), 0.0, n_eff

    if m in {"kish_shrinkage_lw", "anchor_shrink_lw", "kish_shrinkage_lw_decorr"}:
        n0_val = max(float(n0), 1e-6)
        alpha = float(n_eff / (n_eff + n0_val)) if n_eff > 0.0 else 0.0
        obs = np.asarray(s_obs, dtype=np.float64).reshape(3)
        obs_clipped = np.clip(obs, float(clip_min) * prior, float(clip_max) * prior)
        l_hat = float((1.0 - alpha) * prior[0] + alpha * obs_clipped[0])
        w_hat = float((1.0 - alpha) * prior[1] + alpha * obs_clipped[1])
        return (l_hat, w_hat, float(prior[2])), alpha, n_eff

    if m not in {"kish_shrinkage", "anchor_shrink", "shrinkage", "vlm_shrinkage", "kish_shrinkage_decorr"}:
        raise ValueError(
            f"Unknown shrinkage mode: {mode!r}. Expected 'hard_prior', 'kish_shrinkage', "
            "'kish_shrinkage_lw', 'kish_shrinkage_decorr', 'kish_shrinkage_lw_decorr', "
            "'anchor_shrink', or 'anchor_shrink_lw'."
        )

    n0_val = max(float(n0), 1e-6)
    alpha = float(n_eff / (n_eff + n0_val)) if n_eff > 0.0 else 0.0

    obs = np.asarray(s_obs, dtype=np.float64).reshape(3)
    obs_clipped = np.clip(obs, float(clip_min) * prior, float(clip_max) * prior)
    s_hat = (1.0 - alpha) * prior + alpha * obs_clipped
    return (float(s_hat[0]), float(s_hat[1]), float(s_hat[2])), alpha, n_eff


__all__ = [
    "compute_kish_neff",
    "compute_decorrelated_kish_neff",
    "estimate_observed_dimensions",
    "shrink_dimensions",
]
