"""View-angle-aware front-surface-to-center geometric offset and robust Z estimation.

Implements WaitLift-4D Eq. (3):
    d_off(psi; l, w) = 0.5 * (l * |cos(psi)| + w * |sin(psi)|) * gamma_surf
    c_hat_xy = p_front_xy + d_off(psi; l, w) * r_hat_xy

Supports ablation modes:
- "none"       (W0): Weighted median cluster XY center (d_off = 0).
- "fixed"      (W1): Fixed longitudinal offset 0.5 * l * gamma_surf along r_hat_xy.
- "view_aware" (W2-W5): Continuous view-angle interpolation between l/2 and w/2.
"""

from __future__ import annotations

import numpy as np

from waitlift4d.types import wrap_angle


def weighted_quantile(values: np.ndarray, weights: np.ndarray | None, q: float) -> float:
    """Compute weighted quantile q in [0, 1] of a 1D array."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        raise ValueError("Cannot compute weighted quantile of an empty array")
    if v.size == 1:
        return float(v[0])

    if weights is None:
        w = np.ones(v.size, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
        if w.size != v.size:
            raise ValueError(f"weights length {w.size} does not match values length {v.size}")
        if float(np.sum(w)) <= 1e-12:
            w = np.ones(v.size, dtype=np.float64)

    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) - 0.5 * w_s
    cdf /= float(np.sum(w_s))
    q_clamped = float(np.clip(q, 0.0, 1.0))
    return float(np.interp(q_clamped, cdf, v_s))


def weighted_median(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute weighted median of a 1D array."""
    return weighted_quantile(values, weights, 0.5)


def compute_front_surface_point(
    points_xyz: np.ndarray,
    weights: np.ndarray | None = None,
    front_quantile: float = 0.25,
) -> np.ndarray:
    """Compute weighted front-surface representative point p_front (3,).

    Selects the closest front_quantile (default 25%) of points by horizontal range
    using cumulative weights, and returns their weighted mean XYZ position.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    n = pts.shape[0]
    if n == 0:
        raise ValueError("Cannot compute front surface point of an empty point set")
    if n == 1:
        return pts[0, :3].copy()

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
        if w.size != n or float(np.sum(w)) <= 1e-12:
            w = np.ones(n, dtype=np.float64)

    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    order = np.argsort(r_xy)
    pts_s = pts[order, :3]
    w_s = w[order]
    w_total = float(np.sum(w_s))
    cdf_prev = np.concatenate([[0.0], np.cumsum(w_s[:-1])]) / w_total

    q = float(np.clip(front_quantile, 1e-3, 1.0))
    # Include all points whose cumulative weight starts below q (always at least index 0)
    front_mask = cdf_prev < q
    front_mask[0] = True

    w_front = w_s[front_mask]
    p_front = np.sum(w_front[:, None] * pts_s[front_mask], axis=0) / float(np.sum(w_front))
    return p_front.astype(np.float64)


def compute_surface_offset_distance(
    dims_lwh: tuple[float, float, float],
    yaw_rad: float,
    ray_xy: np.ndarray,
    mode: str = "view_aware",
    gamma_surf: float = 1.0,
) -> float:
    """Compute radial front-surface-to-center offset distance d_off (meters).

    Args:
        dims_lwh: Object dimensions (l, w, h) in meters.
        yaw_rad: Estimated object yaw in Radar XY plane (radians).
        ray_xy: Horizontal line-of-sight vector [x, y] from radar to object.
        mode: One of "none" (W0), "fixed" (W1), "view_aware" (W2-W5).
        gamma_surf: Radar micro-penetration calibration factor in [0.85, 1.0].

    Returns:
        Scalar offset distance d_off >= 0 (meters).
    """
    length, width, _ = (float(dims_lwh[0]), float(dims_lwh[1]), float(dims_lwh[2]))
    gamma = float(gamma_surf)
    m = mode.strip().lower()

    if m == "none":
        return 0.0
    if m == "fixed":
        return float(0.5 * length * gamma)
    if m == "view_aware":
        ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
        if float(np.linalg.norm(ray)) <= 1e-8:
            psi = wrap_angle(float(yaw_rad))
        else:
            phi_r = float(np.arctan2(ray[1], ray[0]))
            psi = wrap_angle(float(yaw_rad) - phi_r)
        return float(0.5 * (length * abs(np.cos(psi)) + width * abs(np.sin(psi))) * gamma)
    if m == "ray_obb":
        ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
        if float(np.linalg.norm(ray)) <= 1e-8:
            psi = wrap_angle(float(yaw_rad))
        else:
            phi_r = float(np.arctan2(ray[1], ray[0]))
            psi = wrap_angle(float(yaw_rad) - phi_r)
        denom_l = max(abs(float(np.cos(psi))), 1e-6)
        denom_w = max(abs(float(np.sin(psi))), 1e-6)
        d_ray = min(0.5 * length / denom_l, 0.5 * width / denom_w)
        return float(d_ray * gamma)

    raise ValueError(
        f"Unknown surface offset mode: {mode!r}. Expected 'none', 'fixed', 'view_aware', or 'ray_obb'."
    )


def estimate_robust_z_center(
    points_z: np.ndarray,
    weights: np.ndarray | None = None,
    height_h: float | None = None,
) -> float:
    """Estimate robust 3D geometric Z center from radar cluster elevations.

    Uses weighted median to suppress ground/overhead multipath reflections;
    when elevation spread spans a substantial fraction of height_h, blends
    gently with the trimmed midpoint (q10 + q90) / 2.
    """
    z = np.asarray(points_z, dtype=np.float64).reshape(-1)
    if z.size == 0:
        return 0.0
    if z.size == 1:
        return float(z[0])

    z_med = weighted_median(z, weights)
    if z.size < 4 or height_h is None or height_h <= 1e-3:
        return z_med

    z_q10 = weighted_quantile(z, weights, 0.10)
    z_q90 = weighted_quantile(z, weights, 0.90)
    span = z_q90 - z_q10
    if 0.35 * height_h <= span <= 1.35 * height_h:
        z_mid = 0.5 * (z_q10 + z_q90)
        return float(0.6 * z_med + 0.4 * z_mid)
    return z_med


def estimate_center_xyz(
    points_xyz: np.ndarray,
    weights: np.ndarray | None,
    dims_lwh: tuple[float, float, float],
    yaw_rad: float,
    mode: str = "view_aware",
    gamma_surf: float = 1.0,
    front_quantile: float = 0.25,
) -> tuple[tuple[float, float, float], float]:
    """Estimate 3D box geometric center (x, y, z) in Radar frame and applied offset d_off.

    Returns:
        (center_xyz, d_off)
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        raise ValueError("Cannot estimate 3D center from empty points")

    m = mode.strip().lower()
    z_center = estimate_robust_z_center(pts[:, 2], weights=weights, height_h=float(dims_lwh[2]))

    if m == "none":
        cx = weighted_median(pts[:, 0], weights)
        cy = weighted_median(pts[:, 1], weights)
        return (cx, cy, z_center), 0.0

    p_front = compute_front_surface_point(pts[:, :3], weights=weights, front_quantile=front_quantile)
    ray_xy = p_front[:2]
    ray_norm = float(np.linalg.norm(ray_xy))
    r_hat_xy = ray_xy / ray_norm if ray_norm > 1e-8 else np.array([1.0, 0.0], dtype=np.float64)

    d_off = compute_surface_offset_distance(
        dims_lwh=dims_lwh,
        yaw_rad=yaw_rad,
        ray_xy=r_hat_xy,
        mode=m,
        gamma_surf=gamma_surf,
    )
    center_xy = p_front[:2] + d_off * r_hat_xy
    return (float(center_xy[0]), float(center_xy[1]), float(z_center)), float(d_off)


__all__ = [
    "weighted_quantile",
    "weighted_median",
    "compute_front_surface_point",
    "compute_surface_offset_distance",
    "estimate_robust_z_center",
    "estimate_center_xyz",
]
