"""Tangential-safe velocity fusion and 3-tier heading estimation for 4D radar.

Implements WaitLift-4D Eq. (2):
1. Weighted least-squares tracklet centroid velocity v_trk.
2. Closed-form MAP orthogonal fusion of v_trk and median absolute radial velocity V_r_med:
       v_hat = v_trk + (sigma_trk^2 / (sigma_trk^2 + sigma_D^2)) * (V_r_med - v_trk . r_hat) * r_hat
3. 3-tier heading fallback:
   - "map_fusion":     atan2(v_hat_y, v_hat_x)  if ||v_hat||_2 > min_speed_mps (0.8 m/s)
   - "l_shape":        L-shape / PCA principal axis  if n_pts >= min_l_shape_points (20)
   - "prior_fallback": facing_hint / road orientation fallback otherwise
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from waitlift4d.types import wrap_angle


@dataclass
class HeadingResult:
    """Estimated heading, fused velocity, and active fallback tier."""

    yaw_rad: float
    velocity_xy: tuple[float, float] | None
    heading_source: str  # "map_fusion" | "l_shape" | "prior_fallback"
    speed_mps: float


def estimate_tracklet_velocity(
    centroids_xy: np.ndarray,
    timestamps_s: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Compute weighted least-squares 2D tracklet velocity v_trk (m/s).

    Formula:
        v_trk = sum_tau w_tau * (c_tau - c_bar) * (t_tau - t_bar) / sum_tau w_tau * (t_tau - t_bar)^2

    Args:
        centroids_xy: Array of shape (T, 2) of ego-compensated centroids in current radar XY frame.
        timestamps_s: Array of shape (T,) of timestamps in seconds.
        weights: Optional non-negative temporal/confidence weights of shape (T,).

    Returns:
        (v_trk_xy, valid): 2D velocity vector (float64, shape (2,)) and validity flag.
    """
    c = np.asarray(centroids_xy, dtype=np.float64)
    t = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    if c.ndim == 1:
        c = c.reshape(-1, 2) if c.size >= 2 else np.zeros((0, 2), dtype=np.float64)

    n = c.shape[0]
    if n < 2 or t.size != n:
        return np.zeros(2, dtype=np.float64), False

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != n:
            raise ValueError(f"weights length {w.size} does not match centroids length {n}")
        w = np.maximum(w, 0.0)

    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return np.zeros(2, dtype=np.float64), False

    t_bar = float(np.sum(w * t) / w_sum)
    c_bar = np.sum(w[:, None] * c, axis=0) / w_sum

    dt = t - t_bar
    denom = float(np.sum(w * (dt ** 2)))
    if denom <= 1e-8:
        return np.zeros(2, dtype=np.float64), False

    numer = np.sum((w * dt)[:, None] * (c - c_bar[None, :]), axis=0)
    v_trk = numer / denom
    if not np.all(np.isfinite(v_trk)):
        return np.zeros(2, dtype=np.float64), False
    return v_trk.astype(np.float64), True


def fuse_velocity_map(
    v_trk_xy: np.ndarray,
    v_r_med: float,
    ray_xy: np.ndarray,
    sigma_trk: float = 1.5,
    sigma_doppler: float = 0.25,
) -> np.ndarray:
    """Closed-form MAP orthogonal fusion of tracklet velocity and radial Doppler.

    Formula:
        v_hat = v_trk + (sigma_trk^2 / (sigma_trk^2 + sigma_D^2)) * (V_r_med - v_trk . r_hat) * r_hat

    Preserves the tangential component of v_trk while updating the radial component
    toward high-precision Doppler measurement V_r_med.
    """
    v_trk = np.asarray(v_trk_xy, dtype=np.float64).reshape(2)
    ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
    ray_norm = float(np.linalg.norm(ray))
    if ray_norm <= 1e-8:
        return v_trk.copy()

    r_hat = ray / ray_norm
    var_trk = float(sigma_trk) ** 2
    var_d = float(sigma_doppler) ** 2
    denom = var_trk + var_d
    if denom <= 1e-12:
        return v_trk.copy()

    gain = var_trk / denom
    radial_innovation = float(v_r_med) - float(np.dot(v_trk, r_hat))
    v_hat = v_trk + gain * radial_innovation * r_hat
    return v_hat.astype(np.float64)


def fuse_velocity_map_anisotropic(
    v_trk_xy: np.ndarray,
    v_r_med: float,
    ray_xy: np.ndarray,
    range_m: float,
    sigma_trk_r: float = 0.8,
    sigma_trk_t_base: float = 0.4,
    sigma_trk_t_per_m: float = 0.05,
    sigma_doppler: float = 0.25,
    tang_shrink_coeff: float = 0.02,
) -> np.ndarray:
    """Closed-form anisotropic MAP orthogonal fusion in polar (r_hat, t_hat) coordinates.

    Models radar polar uncertainty explicitly:
        Sigma_trk = sigma_r^2 * (r_hat r_hat^T) + sigma_t(range)^2 * (t_hat t_hat^T)
    where sigma_t(range) = sigma_trk_t_base + sigma_trk_t_per_m * max(range_m, 0).
    """
    v_trk = np.asarray(v_trk_xy, dtype=np.float64).reshape(2)
    ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
    ray_norm = float(np.linalg.norm(ray))
    if ray_norm <= 1e-8:
        return v_trk.copy()

    r_hat = ray / ray_norm
    t_hat = np.array([-r_hat[1], r_hat[0]], dtype=np.float64)

    var_r = float(sigma_trk_r) ** 2
    sigma_t = float(sigma_trk_t_base) + float(sigma_trk_t_per_m) * max(float(range_m), 0.0)
    var_t = sigma_t ** 2
    var_d = float(sigma_doppler) ** 2

    # Radial component updated via Kalman/MAP gain; tangential component retains tracklet estimate
    # (covariance cross-term is zero in orthogonal polar basis (r_hat, t_hat)).
    gain_r = var_r / max(var_r + var_d, 1e-12)
    v_r_trk = float(np.dot(v_trk, r_hat))
    v_t_trk = float(np.dot(v_trk, t_hat))
    v_r_hat = v_r_trk + gain_r * (float(v_r_med) - v_r_trk)

    # Mildly regularize high-uncertainty far-range tangential noise toward zero only when
    # tangential std dominates radial Doppler precision heavily.
    tang_shrink = float(np.clip(1.0 / (1.0 + float(tang_shrink_coeff) * var_t), 0.5, 1.0))
    v_t_hat = v_t_trk * tang_shrink
    return (v_r_hat * r_hat + v_t_hat * t_hat).astype(np.float64)


def _align_yaw_with_hint(
    yaw: float,
    facing_hint: str,
    ray_xy: np.ndarray | None,
    v_trk_xy: np.ndarray | None = None,
    disambiguate_with_tracklet: bool = False,
) -> float:
    """Resolve +-pi ambiguity of an undirected principal axis using facing_hint / motion vector."""
    yaw = wrap_angle(yaw)

    # Principled geometric disambiguation: if a non-trivial tracklet displacement vector
    # exists, align the undirected axis sign with the direction of motion (dot product >= 0).
    if disambiguate_with_tracklet and v_trk_xy is not None:
        v = np.asarray(v_trk_xy, dtype=np.float64).reshape(2)
        if np.all(np.isfinite(v)) and float(np.linalg.norm(v)) > 0.15:
            axis = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
            if float(np.dot(axis, v)) < 0.0:
                yaw = wrap_angle(yaw + np.pi)
            return yaw

    if ray_xy is None:
        return yaw
    ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
    if float(np.linalg.norm(ray)) <= 1e-8:
        return yaw

    phi_r = float(np.arctan2(ray[1], ray[0]))
    hint = (facing_hint or "unknown").strip().lower()
    if hint == "rear":
        target = phi_r
    elif hint == "front":
        target = wrap_angle(phi_r + np.pi)
    elif hint == "broadside":
        target = wrap_angle(phi_r + 0.5 * np.pi)
    else:
        return yaw

    diff = abs(wrap_angle(yaw - target))
    if diff > 0.5 * np.pi:
        yaw = wrap_angle(yaw + np.pi)
    return yaw


def estimate_l_shape_heading(
    points_xy: np.ndarray,
    weights: np.ndarray | None = None,
    facing_hint: str = "unknown",
    ray_xy: np.ndarray | None = None,
    num_angles: int = 36,
    v_trk_xy: np.ndarray | None = None,
    disambiguate_with_tracklet: bool = False,
) -> float:
    """Estimate principal heading angle via weighted L-shape edge-closeness fitting.

    Evaluates candidate orientations in [0, pi/2) minimizing weighted squared distance
    to the closer bounding edge (L-shape criterion), then picks the longer extent axis
    as the longitudinal heading. Falls back to weighted PCA if span is degenerate.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    n = pts.shape[0]
    if n < 2:
        return estimate_prior_heading(facing_hint=facing_hint, ray_xy=ray_xy)

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
        if float(np.sum(w)) <= 1e-12:
            w = np.ones(n, dtype=np.float64)
    w_norm = w / float(np.sum(w))

    mean = np.sum(w_norm[:, None] * pts, axis=0)
    centered = pts - mean[None, :]

    # Quick spread check
    cov = (centered * w_norm[:, None]).T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] <= 1e-8:
        return estimate_prior_heading(facing_hint=facing_hint, ray_xy=ray_xy)

    # Vectorized L-shape edge-closeness search over [0, pi/2)
    angles = np.linspace(0.0, 0.5 * np.pi, num_angles, endpoint=False)
    cos_a = np.cos(angles)  # (A,)
    sin_a = np.sin(angles)  # (A,)

    x = centered[:, 0]      # (N,)
    y = centered[:, 1]      # (N,)

    c1 = cos_a[:, None] * x[None, :] + sin_a[:, None] * y[None, :]     # (A, N)
    c2 = -sin_a[:, None] * x[None, :] + cos_a[:, None] * y[None, :]    # (A, N)

    c1_min = np.min(c1, axis=1, keepdims=True)
    c1_max = np.max(c1, axis=1, keepdims=True)
    c2_min = np.min(c2, axis=1, keepdims=True)
    c2_max = np.max(c2, axis=1, keepdims=True)

    d1 = np.minimum(c1_max - c1, c1 - c1_min)
    d2 = np.minimum(c2_max - c2, c2 - c2_min)
    d_edge = np.minimum(d1, d2)

    losses = np.sum(w_norm[None, :] * (d_edge ** 2), axis=1)
    best_i = int(np.argmin(losses))
    theta_best = float(angles[best_i])

    # Choose the longer bounding-box axis between theta_best and theta_best + pi/2
    span1 = float(c1_max[best_i, 0] - c1_min[best_i, 0])
    span2 = float(c2_max[best_i, 0] - c2_min[best_i, 0])
    yaw = theta_best if span1 >= span2 else theta_best + 0.5 * np.pi
    return _align_yaw_with_hint(
        yaw,
        facing_hint=facing_hint,
        ray_xy=ray_xy,
        v_trk_xy=v_trk_xy,
        disambiguate_with_tracklet=disambiguate_with_tracklet,
    )


def estimate_prior_heading(
    facing_hint: str = "unknown",
    ray_xy: np.ndarray | None = None,
    road_yaw: float = 0.0,
) -> float:
    """Fallback heading from VLM/heuristic facing_hint and line-of-sight ray."""
    hint = (facing_hint or "unknown").strip().lower()
    if ray_xy is not None:
        ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
        if float(np.linalg.norm(ray)) > 1e-8:
            phi_r = float(np.arctan2(ray[1], ray[0]))
            if hint == "rear":
                return wrap_angle(phi_r)
            if hint == "front":
                return wrap_angle(phi_r + np.pi)
            if hint == "broadside":
                return wrap_angle(phi_r + 0.5 * np.pi)
    return wrap_angle(road_yaw)


def estimate_heading(
    points_xy: np.ndarray,
    weights: np.ndarray | None,
    centroids_xy: np.ndarray | None,
    timestamps_s: np.ndarray | None,
    centroid_weights: np.ndarray | None,
    v_r_med: float,
    ray_xy: np.ndarray,
    facing_hint: str = "unknown",
    heading_mode: str = "map_fusion",
    sigma_trk: float = 1.5,
    sigma_doppler: float = 0.25,
    min_speed_mps: float = 0.8,
    min_l_shape_points: int = 20,
    road_yaw: float = 0.0,
    use_anisotropic_map: bool = False,
    range_m: float | None = None,
    disambiguate_with_tracklet: bool = False,
    tang_shrink_coeff: float = 0.02,
) -> HeadingResult:
    """Unified heading estimation supporting ablation modes and 3-tier fallback.

    Modes:
        - "zero":         Fixed zero yaw (W0, W1).
        - "doppler_only": Single-frame radial Doppler if |V_r_med| > min_speed_mps,
                          else L-shape if n_pts >= min_l_shape_points,
                          else prior_fallback (W2, W3).
        - "map_fusion":   Full 3-tier fallback (W4, W5):
                          1) MAP fusion of v_trk + V_r_med if ||v_hat|| > min_speed_mps
                          2) L-shape / PCA principal axis if n_pts >= min_l_shape_points
                          3) prior_fallback from facing_hint / road_yaw
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2) if pts.size >= 2 else np.zeros((0, 2), dtype=np.float64)
    n_pts = pts.shape[0]

    ray = np.asarray(ray_xy, dtype=np.float64).reshape(2)
    ray_norm = float(np.linalg.norm(ray))
    r_hat = ray / ray_norm if ray_norm > 1e-8 else np.array([1.0, 0.0], dtype=np.float64)

    mode = heading_mode.strip().lower()
    if mode == "zero":
        return HeadingResult(
            yaw_rad=0.0,
            velocity_xy=None,
            heading_source="prior_fallback",
            speed_mps=0.0,
        )

    if mode in {"doppler_only", "prior_or_doppler"}:
        v_radial = float(v_r_med) * r_hat
        speed_r = abs(float(v_r_med))
        if speed_r > min_speed_mps:
            yaw_d = float(np.arctan2(v_radial[1], v_radial[0]))
            return HeadingResult(
                yaw_rad=wrap_angle(yaw_d),
                velocity_xy=(float(v_radial[0]), float(v_radial[1])),
                heading_source="prior_fallback",
                speed_mps=speed_r,
            )
        if n_pts >= min_l_shape_points:
            yaw_l = estimate_l_shape_heading(pts, weights=weights, facing_hint=facing_hint, ray_xy=r_hat)
            return HeadingResult(
                yaw_rad=yaw_l,
                velocity_xy=(float(v_radial[0]), float(v_radial[1])),
                heading_source="l_shape",
                speed_mps=speed_r,
            )
        yaw_p = estimate_prior_heading(facing_hint=facing_hint, ray_xy=r_hat, road_yaw=road_yaw)
        return HeadingResult(
            yaw_rad=yaw_p,
            velocity_xy=(float(v_radial[0]), float(v_radial[1])),
            heading_source="prior_fallback",
            speed_mps=speed_r,
        )

    if mode != "map_fusion":
        raise ValueError(f"Unknown heading_mode: {heading_mode!r}")

    # Tier 1: MAP velocity fusion (tracklet displacement + Doppler)
    v_trk = np.zeros(2, dtype=np.float64)
    trk_valid = False
    if centroids_xy is not None and timestamps_s is not None:
        v_trk, trk_valid = estimate_tracklet_velocity(
            centroids_xy=centroids_xy,
            timestamps_s=timestamps_s,
            weights=centroid_weights,
        )

    if trk_valid:
        if use_anisotropic_map:
            r_val = float(range_m) if range_m is not None else float(ray_norm)
            v_hat = fuse_velocity_map_anisotropic(
                v_trk_xy=v_trk,
                v_r_med=v_r_med,
                ray_xy=r_hat,
                range_m=r_val,
                sigma_doppler=sigma_doppler,
                tang_shrink_coeff=tang_shrink_coeff,
            )
        else:
            v_hat = fuse_velocity_map(
                v_trk_xy=v_trk,
                v_r_med=v_r_med,
                ray_xy=r_hat,
                sigma_trk=sigma_trk,
                sigma_doppler=sigma_doppler,
            )
    else:
        # Single-frame degenerate fallback before tracklet history builds up
        v_hat = float(v_r_med) * r_hat

    speed = float(np.linalg.norm(v_hat))
    vel_tuple = (float(v_hat[0]), float(v_hat[1]))

    if speed > min_speed_mps:
        yaw = wrap_angle(float(np.arctan2(v_hat[1], v_hat[0])))
        return HeadingResult(
            yaw_rad=yaw,
            velocity_xy=vel_tuple,
            heading_source="map_fusion",
            speed_mps=speed,
        )

    # Tier 2: L-shape / PCA principal axis when enough accumulated points exist
    if n_pts >= min_l_shape_points:
        yaw_l = estimate_l_shape_heading(
            pts,
            weights=weights,
            facing_hint=facing_hint,
            ray_xy=r_hat,
            v_trk_xy=v_trk if trk_valid else None,
            disambiguate_with_tracklet=disambiguate_with_tracklet,
        )
        return HeadingResult(
            yaw_rad=yaw_l,
            velocity_xy=vel_tuple,
            heading_source="l_shape",
            speed_mps=speed,
        )

    # Tier 3: Prior / facing_hint fallback (with optional tracklet sign consistency)
    yaw_p = estimate_prior_heading(facing_hint=facing_hint, ray_xy=r_hat, road_yaw=road_yaw)
    if disambiguate_with_tracklet and trk_valid:
        yaw_p = _align_yaw_with_hint(
            yaw_p,
            facing_hint=facing_hint,
            ray_xy=r_hat,
            v_trk_xy=v_trk,
            disambiguate_with_tracklet=True,
        )
    return HeadingResult(
        yaw_rad=yaw_p,
        velocity_xy=vel_tuple,
        heading_source="prior_fallback",
        speed_mps=speed,
    )


__all__ = [
    "HeadingResult",
    "estimate_tracklet_velocity",
    "fuse_velocity_map",
    "fuse_velocity_map_anisotropic",
    "estimate_l_shape_heading",
    "estimate_prior_heading",
    "estimate_heading",
]
