"""Frustum selection, Doppler-spatial clustering, and causal tracklet accumulation.

Implements WaitLift-4D Eq. (1):
- Frustum point extraction using camera projection (P2, Tr_radar_to_cam)
- Doppler-spatial main-cluster extraction
- Causal sliding window k with adaptive shrinkage to min(k, 3) when ego_pose is None and is_turning
- Exact SE(3) or RANSAC-integrated ego compensation + constant-velocity object motion compensation
- Anti-ID-switch radial-velocity consistency gate (|V_r_abs - median(V_r_abs)| <= 2.5 m/s) & spatial gate
- Time-SNR weighting: w_i = exp(-lambda_t * |dt|) * sigmoid((P_i - mu_P) / sigma_P)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from waitlift4d.radar.heading import estimate_tracklet_velocity, fuse_velocity_map
from waitlift4d.types import project_radar_to_image


def compute_time_snr_weights(
    dt_abs: np.ndarray | float,
    power: np.ndarray,
    lambda_t: float = 0.5,
    mu_power: float = 10.0,
    sigma_power: float = 5.0,
) -> np.ndarray:
    """Compute time-decay x SNR sigmoid point weights.

    Formula:
        w_i = exp(-lambda_t * |dt_i|) * sigmoid((P_i - mu_P) / sigma_P)
    """
    p = np.asarray(power, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return np.zeros((0,), dtype=np.float64)
    dt = np.abs(np.asarray(dt_abs, dtype=np.float64))
    if dt.ndim == 0:
        dt = np.full(p.shape, float(dt), dtype=np.float64)
    else:
        dt = dt.reshape(-1)

    sigma_safe = max(float(sigma_power), 1e-6)
    z = np.clip((p - float(mu_power)) / sigma_safe, -30.0, 30.0)
    snr_w = 1.0 / (1.0 + np.exp(-z))
    time_w = np.exp(-float(lambda_t) * dt)
    return (time_w * snr_w).astype(np.float64)


def extract_frustum_points(
    radar_points: np.ndarray,
    P2: np.ndarray,
    Tr_radar_to_cam: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    image_hw: tuple[int, int] | None = None,
    margin_px: float = 4.0,
    min_depth: float = 0.5,
    max_depth: float = 100.0,
    precomputed_proj: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select radar points projecting into a 2D bounding-box frustum.

    Args:
        radar_points: Array of shape (N, 8) [X, Y, Z, V_r, Range, Power, Alpha, Beta].
        P2: Camera projection matrix (3, 4).
        Tr_radar_to_cam: Radar-to-camera rigid transform (4, 4).
        bbox_xyxy: 2D detection bounding box (x1, y1, x2, y2).
        image_hw: Optional (H, W) image dimensions for clamping bounds.
        margin_px: Pixel expansion around bbox edges for calibration tolerance.
        min_depth: Minimum valid camera Z depth (m).
        max_depth: Maximum valid camera Z depth (m).
        precomputed_proj: Optional cached (uv, depth_cam) from project_radar_to_image.

    Returns:
        (frustum_points, frustum_indices): Selected (M, 8) points and their integer indices.
    """
    pts = np.asarray(radar_points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1) if pts.size > 0 else np.zeros((0, 8), dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((0, pts.shape[1] if pts.ndim == 2 else 8), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    if precomputed_proj is not None:
        uv, depth_cam = precomputed_proj
    else:
        uv, depth_cam = project_radar_to_image(pts[:, :3], P2, Tr_radar_to_cam)

    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    x_lo = x1 - float(margin_px)
    x_hi = x2 + float(margin_px)
    y_lo = y1 - float(margin_px)
    y_hi = y2 + float(margin_px)

    if image_hw is not None:
        h_img, w_img = int(image_hw[0]), int(image_hw[1])
        x_lo = max(0.0, x_lo)
        y_lo = max(0.0, y_lo)
        x_hi = min(float(w_img), x_hi)
        y_hi = min(float(h_img), y_hi)

    valid = (
        np.isfinite(uv[:, 0])
        & np.isfinite(uv[:, 1])
        & (depth_cam > float(min_depth))
        & (depth_cam <= float(max_depth))
        & (uv[:, 0] >= x_lo)
        & (uv[:, 0] <= x_hi)
        & (uv[:, 1] >= y_lo)
        & (uv[:, 1] <= y_hi)
    )
    indices = np.flatnonzero(valid).astype(np.int64)
    return pts[indices], indices


def extract_main_cluster(
    points: np.ndarray,
    v_r_abs: np.ndarray,
    eps_xyz: float = 2.5,
    eps_vr: float = 2.0,
    mu_power: float = 10.0,
    sigma_power: float = 5.0,
    expected_depth_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract the dominant Doppler-spatial cluster inside a 2D frustum.

    Uses connected components on the joint spatial + radial-velocity graph
    (pure NumPy/Python, zero external clustering dependencies).

    Args:
        points: Frustum radar points (M, 8).
        v_r_abs: Compensated absolute radial velocities (M,).
        eps_xyz: Spatial neighborhood radius (m), with Z gently downweighted (0.5x).
        eps_vr: Radial-velocity neighborhood threshold (m/s).
        mu_power: SNR sigmoid center (dB) for cluster scoring.
        sigma_power: SNR sigmoid scale (dB).
        expected_depth_m: Optional pinhole depth prior (m) to disambiguate
            overlapping foreground/background clusters inside the same 2D bbox.

    Returns:
        (cluster_points, cluster_vr_abs, local_indices)
    """
    pts = np.asarray(points, dtype=np.float64)
    vr = np.asarray(v_r_abs, dtype=np.float64).reshape(-1)
    m = pts.shape[0]
    if m == 0:
        return (
            np.zeros((0, pts.shape[1] if pts.ndim == 2 else 8), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    if m <= 2:
        idx = np.arange(m, dtype=np.int64)
        return pts, vr, idx

    # Pairwise weighted spatial distance and radial velocity distance
    scaled_xyz = pts[:, :3].copy()
    scaled_xyz[:, 2] *= 0.5
    diff = scaled_xyz[:, None, :] - scaled_xyz[None, :, :]
    dist_sq = np.sum(diff ** 2, axis=2)
    vr_diff = np.abs(vr[:, None] - vr[None, :])

    adj = (dist_sq <= float(eps_xyz) ** 2) & (vr_diff <= float(eps_vr))

    # Connected components via lightweight BFS
    visited = np.zeros(m, dtype=bool)
    components: list[np.ndarray] = []
    for start in range(m):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            neighbors = np.flatnonzero(adj[u] & (~visited))
            for nb in neighbors:
                visited[nb] = True
                queue.append(int(nb))
        components.append(np.asarray(comp, dtype=np.int64))

    power = pts[:, 5] if pts.shape[1] > 5 else np.full(m, mu_power, dtype=np.float64)
    snr_w = compute_time_snr_weights(0.0, power, lambda_t=0.0, mu_power=mu_power, sigma_power=sigma_power)
    ranges = np.linalg.norm(pts[:, :2], axis=1)

    # Score each component: favor dense high-SNR clusters consistent with expected pinhole depth
    best_comp = components[0]
    best_score = -1.0
    for comp in components:
        w_sum = float(np.sum(snr_w[comp]))
        med_range = float(np.median(ranges[comp]))
        if expected_depth_m is not None and expected_depth_m > 1.0:
            depth_sigma = max(0.22 * float(expected_depth_m), 2.5)
            depth_prior = float(np.exp(-0.5 * ((med_range - float(expected_depth_m)) / depth_sigma) ** 2))
            score = w_sum * depth_prior
        else:
            score = w_sum / (1.0 + 0.015 * med_range)
        if score > best_score:
            best_score = score
            best_comp = comp

    best_comp = np.sort(best_comp)
    return pts[best_comp], vr[best_comp], best_comp


@dataclass
class _TrackObservation:
    """Single-frame cluster snapshot stored in causal tracklet ring buffer."""

    frame_idx: int
    timestamp_s: float
    points: np.ndarray          # (M, 8) in frame_idx radar coords
    v_r_abs: np.ndarray         # (M,) compensated absolute radial velocity
    ego_pose: np.ndarray | None
    ego_velocity: np.ndarray    # (3,)
    is_turning: bool
    turn_residual: float


@dataclass
class AccumulatedCluster:
    """Output of causal multi-frame accumulation for one tracked object."""

    points: np.ndarray                 # (K, 8) warped to current radar frame
    v_r_abs: np.ndarray                # (K,) compensated absolute radial velocities
    weights: np.ndarray                # (K,) time-SNR weights
    num_points_raw: int                # Current-frame main-cluster point count
    num_points_accum: int              # Total accumulated point count after gating
    effective_k: int                   # Effective causal window length used
    centroids_xy: np.ndarray           # (T, 2) gated ego-compensated per-frame centroids in current frame
    timestamps_s: np.ndarray           # (T,) corresponding timestamps
    centroid_weights: np.ndarray       # (T,) corresponding per-frame weights
    v_r_med: float                     # Weighted/median absolute radial velocity
    rejected_velocity_gate: int        # Count of historical points dropped by velocity gate
    rejected_spatial_gate: int         # Count of historical points dropped by spatial gate


def _transform_points_ego(
    points_xyz: np.ndarray,
    hist_frame_idx: int,
    curr_frame_idx: int,
    frame_history: dict[int, tuple[float, np.ndarray | None, np.ndarray]],
) -> np.ndarray:
    """Transform historical radar points from hist_frame_idx into curr_frame_idx radar frame.

    Uses exact SE(3) relative pose T_{tau->t} = inv(T_ego(t)) @ T_ego(tau) when both
    ego poses are available; otherwise integrates RANSAC ego-velocity translations.
    """
    xyz = np.asarray(points_xyz, dtype=np.float64)
    if xyz.shape[0] == 0 or hist_frame_idx == curr_frame_idx:
        return xyz.copy()

    _, pose_hist, _ = frame_history[hist_frame_idx]
    _, pose_curr, _ = frame_history[curr_frame_idx]

    if pose_hist is not None and pose_curr is not None:
        T_rel = np.linalg.inv(pose_curr) @ pose_hist
        R_rel = T_rel[:3, :3]
        t_rel = T_rel[:3, 3]
        return (xyz @ R_rel.T) + t_rel[None, :]

    # RANSAC ego-velocity translation integration:
    # A stationary point shifts by -integral(v_ego dt) in the radar frame.
    delta_ego = np.zeros(3, dtype=np.float64)
    for idx in range(hist_frame_idx, curr_frame_idx):
        if idx in frame_history and (idx + 1) in frame_history:
            t0, _, v0 = frame_history[idx]
            t1, _, v1 = frame_history[idx + 1]
            dt = max(float(t1 - t0), 0.0)
            delta_ego += 0.5 * (v0 + v1) * dt
    return xyz - delta_ego[None, :]


class CausalRadarAccumulator:
    """Short-horizon causal tracklet radar point accumulator (k = 1..5).

    Maintains per-sequence causal history with zero future lookahead.
    """

    def __init__(
        self,
        window_k: int = 5,
        lambda_t: float = 0.5,
        mu_power: float = 10.0,
        sigma_power: float = 5.0,
        vel_gate_mps: float = 2.5,
        spatial_gate_m: float = 4.5,
        turning_max_k: int = 3,
        sigma_trk: float = 1.5,
        sigma_doppler: float = 0.25,
    ) -> None:
        self.window_k = max(1, int(window_k))
        self.lambda_t = float(lambda_t)
        self.mu_power = float(mu_power)
        self.sigma_power = float(sigma_power)
        self.vel_gate_mps = float(vel_gate_mps)
        self.spatial_gate_m = float(spatial_gate_m)
        self.turning_max_k = max(1, int(turning_max_k))
        self.sigma_trk = float(sigma_trk)
        self.sigma_doppler = float(sigma_doppler)

        self._frame_counter: int = -1
        self._frame_history: dict[int, tuple[float, np.ndarray | None, np.ndarray]] = {}
        self._frame_turning: dict[int, bool] = {}
        self._track_buffers: dict[int, deque[_TrackObservation]] = {}

    def reset(self) -> None:
        """Clear all sequence state (call between independent sequences)."""
        self._frame_counter = -1
        self._frame_history.clear()
        self._frame_turning.clear()
        self._track_buffers.clear()

    def begin_frame(
        self,
        timestamp_s: float,
        ego_pose: np.ndarray | None,
        ego_velocity: np.ndarray,
        is_turning: bool,
    ) -> int:
        """Register current frame ego state and prune stale frame metadata."""
        self._frame_counter += 1
        fidx = self._frame_counter
        pose_copy = None if ego_pose is None else np.asarray(ego_pose, dtype=np.float64).copy()
        vel_copy = np.asarray(ego_velocity, dtype=np.float64).reshape(3).copy()
        self._frame_history[fidx] = (float(timestamp_s), pose_copy, vel_copy)
        self._frame_turning[fidx] = bool(is_turning)

        # Keep slightly more than window_k frames for safe indexing
        cutoff = fidx - max(self.window_k + 2, 10)
        stale_keys = [k for k in self._frame_history if k < cutoff]
        for k in stale_keys:
            self._frame_history.pop(k, None)
            self._frame_turning.pop(k, None)
        return fidx

    def update_and_accumulate(
        self,
        track_id: int,
        frame_idx: int,
        timestamp_s: float,
        cluster_points: np.ndarray,
        cluster_vr_abs: np.ndarray,
        ego_pose: np.ndarray | None,
        ego_velocity: np.ndarray,
        is_turning: bool,
        turn_residual: float,
    ) -> AccumulatedCluster:
        """Record current frame's main cluster for track_id and return causally accumulated cluster."""
        pts_curr = np.asarray(cluster_points, dtype=np.float64)
        vr_curr = np.asarray(cluster_vr_abs, dtype=np.float64).reshape(-1)
        if pts_curr.ndim == 1:
            pts_curr = pts_curr.reshape(1, -1) if pts_curr.size > 0 else np.zeros((0, 8), dtype=np.float64)
        num_raw = int(pts_curr.shape[0])

        # Adaptive window shrinkage when ego_pose is unavailable during turning
        effective_k = self.window_k
        if ego_pose is None and is_turning:
            effective_k = min(self.window_k, self.turning_max_k)

        obs = _TrackObservation(
            frame_idx=int(frame_idx),
            timestamp_s=float(timestamp_s),
            points=pts_curr.copy(),
            v_r_abs=vr_curr.copy(),
            ego_pose=None if ego_pose is None else np.asarray(ego_pose, dtype=np.float64).copy(),
            ego_velocity=np.asarray(ego_velocity, dtype=np.float64).reshape(3).copy(),
            is_turning=bool(is_turning),
            turn_residual=float(turn_residual),
        )

        buf = self._track_buffers.get(track_id)
        if buf is None:
            buf = deque(maxlen=max(self.window_k, 1))
            self._track_buffers[track_id] = buf
        buf.append(obs)

        # Select causal observations strictly within [frame_idx - effective_k + 1, frame_idx]
        min_frame_idx = frame_idx - effective_k + 1
        window_obs = [o for o in buf if min_frame_idx <= o.frame_idx <= frame_idx]

        # Also check if any historical frame in window lacked ego_pose during turning
        if effective_k > self.turning_max_k:
            any_unposed_turn = any((o.ego_pose is None and o.is_turning) for o in window_obs)
            if any_unposed_turn:
                effective_k = min(self.window_k, self.turning_max_k)
                min_frame_idx = frame_idx - effective_k + 1
                window_obs = [o for o in buf if min_frame_idx <= o.frame_idx <= frame_idx]

        # Fast path for k=1
        if effective_k == 1:
            if num_raw == 0:
                return AccumulatedCluster(
                    points=np.zeros((0, 8), dtype=np.float64),
                    v_r_abs=np.zeros((0,), dtype=np.float64),
                    weights=np.zeros((0,), dtype=np.float64),
                    num_points_raw=0,
                    num_points_accum=0,
                    effective_k=1,
                    centroids_xy=np.zeros((0, 2), dtype=np.float64),
                    timestamps_s=np.zeros((0,), dtype=np.float64),
                    centroid_weights=np.zeros((0,), dtype=np.float64),
                    v_r_med=0.0,
                    rejected_velocity_gate=0,
                    rejected_spatial_gate=0,
                )
            power = pts_curr[:, 5] if pts_curr.shape[1] > 5 else np.full(num_raw, self.mu_power)
            w_curr = compute_time_snr_weights(0.0, power, self.lambda_t, self.mu_power, self.sigma_power)
            c_xy = np.sum(w_curr[:, None] * pts_curr[:, :2], axis=0) / max(float(np.sum(w_curr)), 1e-12)
            return AccumulatedCluster(
                points=pts_curr.copy(),
                v_r_abs=vr_curr.copy(),
                weights=w_curr,
                num_points_raw=num_raw,
                num_points_accum=num_raw,
                effective_k=1,
                centroids_xy=c_xy.reshape(1, 2),
                timestamps_s=np.array([timestamp_s], dtype=np.float64),
                centroid_weights=np.array([float(np.sum(w_curr))], dtype=np.float64),
                v_r_med=float(np.median(vr_curr)),
                rejected_velocity_gate=0,
                rejected_spatial_gate=0,
            )

        # Find reference frame (current frame if non-empty, else most recent non-empty frame for zero-point rescue)
        non_empty_obs = [o for o in window_obs if o.points.shape[0] > 0]
        if not non_empty_obs:
            return AccumulatedCluster(
                points=np.zeros((0, 8), dtype=np.float64),
                v_r_abs=np.zeros((0,), dtype=np.float64),
                weights=np.zeros((0,), dtype=np.float64),
                num_points_raw=0,
                num_points_accum=0,
                effective_k=effective_k,
                centroids_xy=np.zeros((0, 2), dtype=np.float64),
                timestamps_s=np.zeros((0,), dtype=np.float64),
                centroid_weights=np.zeros((0,), dtype=np.float64),
                v_r_med=0.0,
                rejected_velocity_gate=0,
                rejected_spatial_gate=0,
            )

        ref_obs = non_empty_obs[-1]
        v_r_ref = float(np.median(ref_obs.v_r_abs))

        # Step 1: Ego-compensate all non-empty historical frames into current radar frame
        ego_comp_list: list[tuple[_TrackObservation, np.ndarray, np.ndarray, np.ndarray]] = []
        for o in non_empty_obs:
            xyz_ego = _transform_points_ego(
                o.points[:, :3],
                hist_frame_idx=o.frame_idx,
                curr_frame_idx=frame_idx,
                frame_history=self._frame_history,
            )
            dt_abs = max(float(timestamp_s - o.timestamp_s), 0.0)
            power = o.points[:, 5] if o.points.shape[1] > 5 else np.full(o.points.shape[0], self.mu_power)
            w_o = compute_time_snr_weights(dt_abs, power, self.lambda_t, self.mu_power, self.sigma_power)
            ego_comp_list.append((o, xyz_ego, o.v_r_abs, w_o))

        # Reference XY center in current ego-compensated frame
        ref_xyz_ego = ego_comp_list[-1][1]
        ref_w = ego_comp_list[-1][3]
        ref_center_xy = np.sum(ref_w[:, None] * ref_xyz_ego[:, :2], axis=0) / max(float(np.sum(ref_w)), 1e-12)

        # Step 2: Estimate velocity-gated per-frame centroids for constant-velocity motion compensation
        centroids_list: list[np.ndarray] = []
        ts_list: list[float] = []
        cw_list: list[float] = []

        for o, xyz_ego, vr_o, w_o in ego_comp_list:
            # Anti-ID-switch velocity gate on historical frames
            if o.frame_idx < ref_obs.frame_idx:
                v_keep = np.abs(vr_o - v_r_ref) <= self.vel_gate_mps
                if not np.any(v_keep):
                    continue
                xyz_v = xyz_ego[v_keep]
                w_v = w_o[v_keep]
            else:
                xyz_v = xyz_ego
                w_v = w_o

            w_sum = float(np.sum(w_v))
            if w_sum <= 1e-12:
                continue
            c_xy = np.sum(w_v[:, None] * xyz_v[:, :2], axis=0) / w_sum

            # Rough kinematic reachability check against ref_center_xy before velocity estimation
            dt_ref = max(float(ref_obs.timestamp_s - o.timestamp_s), 0.0)
            max_disp = self.spatial_gate_m + 35.0 * dt_ref
            if float(np.linalg.norm(c_xy - ref_center_xy)) > max_disp:
                continue

            centroids_list.append(c_xy)
            ts_list.append(o.timestamp_s)
            cw_list.append(w_sum)

        centroids_xy = (
            np.asarray(centroids_list, dtype=np.float64)
            if centroids_list
            else np.zeros((0, 2), dtype=np.float64)
        )
        timestamps_arr = np.asarray(ts_list, dtype=np.float64)
        centroid_weights = np.asarray(cw_list, dtype=np.float64)

        # Estimate object world velocity (expressed in current radar XY frame) for motion compensation
        ref_ray_norm = float(np.linalg.norm(ref_center_xy))
        ref_ray = ref_center_xy / ref_ray_norm if ref_ray_norm > 1e-8 else np.array([1.0, 0.0])

        v_trk, trk_valid = estimate_tracklet_velocity(centroids_xy, timestamps_arr, centroid_weights)
        if trk_valid:
            v_comp_xy = fuse_velocity_map(
                v_trk_xy=v_trk,
                v_r_med=v_r_ref,
                ray_xy=ref_ray,
                sigma_trk=self.sigma_trk,
                sigma_doppler=self.sigma_doppler,
            )
        else:
            v_comp_xy = v_r_ref * ref_ray

        # Predict target reference XY at current timestamp (handles zero-point rescue where ref_obs < current)
        dt_from_ref = max(float(timestamp_s - ref_obs.timestamp_s), 0.0)
        pred_curr_center_xy = ref_center_xy + v_comp_xy * dt_from_ref

        # Step 3: Warp all historical points by constant velocity & apply velocity + spatial gates
        accum_pts_list: list[np.ndarray] = []
        accum_vr_list: list[np.ndarray] = []
        accum_w_list: list[np.ndarray] = []
        rejected_vel = 0
        rejected_spatial = 0

        for o, xyz_ego, vr_o, w_o in ego_comp_list:
            dt_pos = max(float(timestamp_s - o.timestamp_s), 0.0)  # -Delta tau >= 0
            warped_xyz = xyz_ego.copy()
            if dt_pos > 0.0:
                warped_xyz[:, 0] += v_comp_xy[0] * dt_pos
                warped_xyz[:, 1] += v_comp_xy[1] * dt_pos

            if o.frame_idx < frame_idx:
                vel_ok = np.abs(vr_o - v_r_ref) <= self.vel_gate_mps
                rejected_vel += int(np.sum(~vel_ok))
                dists = np.linalg.norm(warped_xyz[:, :2] - pred_curr_center_xy[None, :], axis=1)
                spat_ok = dists <= self.spatial_gate_m
                rejected_spatial += int(np.sum(vel_ok & (~spat_ok)))
                keep = vel_ok & spat_ok
            else:
                keep = np.ones(o.points.shape[0], dtype=bool)

            if not np.any(keep):
                continue

            warped_pts = o.points[keep].copy()
            warped_pts[:, :3] = warped_xyz[keep]
            if warped_pts.shape[1] > 4:
                warped_pts[:, 4] = np.linalg.norm(warped_pts[:, :3], axis=1)
            accum_pts_list.append(warped_pts)
            accum_vr_list.append(vr_o[keep])
            accum_w_list.append(w_o[keep])

        if not accum_pts_list:
            return AccumulatedCluster(
                points=np.zeros((0, 8), dtype=np.float64),
                v_r_abs=np.zeros((0,), dtype=np.float64),
                weights=np.zeros((0,), dtype=np.float64),
                num_points_raw=num_raw,
                num_points_accum=0,
                effective_k=effective_k,
                centroids_xy=centroids_xy,
                timestamps_s=timestamps_arr,
                centroid_weights=centroid_weights,
                v_r_med=v_r_ref,
                rejected_velocity_gate=rejected_vel,
                rejected_spatial_gate=rejected_spatial,
            )

        pts_all = np.concatenate(accum_pts_list, axis=0)
        vr_all = np.concatenate(accum_vr_list, axis=0)
        w_all = np.concatenate(accum_w_list, axis=0)
        v_r_med = float(np.median(vr_all))

        return AccumulatedCluster(
            points=pts_all,
            v_r_abs=vr_all,
            weights=w_all,
            num_points_raw=num_raw,
            num_points_accum=int(pts_all.shape[0]),
            effective_k=effective_k,
            centroids_xy=centroids_xy,
            timestamps_s=timestamps_arr,
            centroid_weights=centroid_weights,
            v_r_med=v_r_med,
            rejected_velocity_gate=rejected_vel,
            rejected_spatial_gate=rejected_spatial,
        )


__all__ = [
    "AccumulatedCluster",
    "CausalRadarAccumulator",
    "compute_time_snr_weights",
    "extract_frustum_points",
    "extract_main_cluster",
]
