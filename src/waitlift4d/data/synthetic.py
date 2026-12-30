"""Physically realistic synthetic multi-frame 4D radar + camera dataset for WaitLift-4D."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.types import Detection2D, FrameSample, project_radar_to_image, wrap_angle

_GROUND_Z = -0.80  # Radar sensor mounted 0.80 m above road surface
_DEFAULT_IMAGE_HW = (960, 1280)


def _default_calibration() -> tuple[np.ndarray, np.ndarray]:
    """Return realistic TJ4DRadSet-like (P2, Tr_radar_to_cam)."""
    P2 = np.array(
        [
            [950.0, 0.0, 640.0, 0.0],
            [0.0, 950.0, 480.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Radar (+X fwd, +Y left, +Z up) -> Camera (+x right, +y down, +z fwd)
    Tr_radar_to_cam = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.3],
            [1.0, 0.0, 0.0, -0.2],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return P2, Tr_radar_to_cam


@dataclass
class _ActorSpec:
    """World-frame constant-velocity actor specification."""

    track_id: int
    label: str
    dims_lwh: tuple[float, float, float]
    init_xy: tuple[float, float]
    yaw_world: float
    speed_mps: float
    min_pts: int
    max_pts: int
    dropout_prob: float = 0.0
    power_mean_db: float = 22.0


@dataclass
class _SequenceSpec:
    seq_id: str
    split: str  # "train_cal" or "test"
    num_frames: int
    ego_speed_mps: float
    ego_yaw_rate_rps: float
    actors: list[_ActorSpec]
    num_bg_points: int = 80
    clutter_ratio: float = 0.10


def _rot2d(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _ego_pose_at(t: float, speed: float, yaw_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-from-radar SE(3) pose and radar-frame ego velocity at time t."""
    if abs(yaw_rate) < 1e-6:
        x_w = speed * t
        y_w = 0.0
        psi = 0.0
    else:
        psi = yaw_rate * t
        radius = speed / yaw_rate
        x_w = radius * math.sin(psi)
        y_w = radius * (1.0 - math.cos(psi))

    c, s = math.cos(psi), math.sin(psi)
    T_w_r = np.array(
        [
            [c, -s, 0.0, x_w],
            [s, c, 0.0, y_w],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Ego linear velocity expressed in radar frame (+X forward)
    v_ego_radar = np.array([speed, 0.0, 0.0], dtype=np.float64)
    return T_w_r, v_ego_radar


def _box_corners_3d(box_7: np.ndarray) -> np.ndarray:
    """Return (8, 3) 3D corners of a Radar-frame box [x, y, z, l, w, h, yaw]."""
    x, y, z, l, w, h, yaw = [float(v) for v in box_7]
    hl, hw, hh = l / 2.0, w / 2.0, h / 2.0
    local = np.array(
        [
            [-hl, -hw, -hh],
            [-hl, hw, -hh],
            [hl, hw, -hh],
            [hl, -hw, -hh],
            [-hl, -hw, hh],
            [-hl, hw, hh],
            [hl, hw, hh],
            [hl, -hw, hh],
        ],
        dtype=np.float64,
    )
    R = np.eye(3, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    R[0, 0], R[0, 1] = c, -s
    R[1, 0], R[1, 1] = s, c
    return local @ R.T + np.array([x, y, z], dtype=np.float64)


def _sample_visible_surface_points(
    center_xyz: np.ndarray,
    dims_lwh: tuple[float, float, float],
    yaw_rad: float,
    n_pts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample radar scatterers strictly on the near visible surface(s) of a 3D box."""
    if n_pts <= 0:
        return np.zeros((0, 3), dtype=np.float64)

    l, w, h = dims_lwh
    hl, hw, hh = l / 2.0, w / 2.0, h / 2.0
    R = _rot2d(yaw_rad)
    # Radar origin in box local XY coordinates
    o_local_xy = R.T @ (-center_xyz[:2])
    r_local_xy = o_local_xy / max(float(np.linalg.norm(o_local_xy)), 1e-6)

    faces: list[tuple[str, float]] = []
    # Longitudinal faces (length w along local Y, normal along +/- local X)
    if o_local_xy[0] < -hl:
        weight = w * max(0.0, float(-r_local_xy[0]))
        if weight > 1e-4:
            faces.append(("x_neg", weight))
    elif o_local_xy[0] > hl:
        weight = w * max(0.0, float(r_local_xy[0]))
        if weight > 1e-4:
            faces.append(("x_pos", weight))

    # Lateral faces (length l along local X, normal along +/- local Y)
    if o_local_xy[1] < -hw:
        weight = l * max(0.0, float(-r_local_xy[1]))
        if weight > 1e-4:
            faces.append(("y_neg", weight))
    elif o_local_xy[1] > hw:
        weight = l * max(0.0, float(r_local_xy[1]))
        if weight > 1e-4:
            faces.append(("y_pos", weight))

    if not faces:
        faces = [("x_neg", 1.0)]

    total_w = sum(fw for _, fw in faces)
    probs = np.array([fw / total_w for _, fw in faces], dtype=np.float64)
    face_choices = rng.choice(len(faces), size=n_pts, p=probs)

    pts_local = np.zeros((n_pts, 3), dtype=np.float64)
    for i, f_idx in enumerate(face_choices):
        fname = faces[int(f_idx)][0]
        if fname == "x_neg":
            pts_local[i, 0] = -hl + rng.normal(0.0, 0.06)
            pts_local[i, 1] = rng.uniform(-0.85 * hw, 0.85 * hw)
        elif fname == "x_pos":
            pts_local[i, 0] = hl + rng.normal(0.0, 0.06)
            pts_local[i, 1] = rng.uniform(-0.85 * hw, 0.85 * hw)
        elif fname == "y_neg":
            pts_local[i, 0] = rng.uniform(-0.85 * hl, 0.85 * hl)
            pts_local[i, 1] = -hw + rng.normal(0.0, 0.06)
        else:  # y_pos
            pts_local[i, 0] = rng.uniform(-0.85 * hl, 0.85 * hl)
            pts_local[i, 1] = hw + rng.normal(0.0, 0.06)
        pts_local[i, 2] = rng.uniform(-0.35 * hh, 0.25 * hh)

    pts_radar = np.zeros((n_pts, 3), dtype=np.float64)
    pts_radar[:, :2] = pts_local[:, :2] @ R.T + center_xyz[:2]
    pts_radar[:, 2] = pts_local[:, 2] + center_xyz[2]
    return pts_radar


def _pack_radar_points(
    xyz: np.ndarray,
    v_r: np.ndarray,
    power_db: np.ndarray,
) -> np.ndarray:
    """Pack [X, Y, Z, V_r, Range, Power, Alpha, Beta] as (N, 8) float32."""
    n = xyz.shape[0]
    if n == 0:
        return np.zeros((0, 8), dtype=np.float32)
    rng_dist = np.linalg.norm(xyz, axis=1)
    xy_dist = np.hypot(xyz[:, 0], xyz[:, 1])
    alpha = np.arctan2(xyz[:, 1], xyz[:, 0])
    beta = np.arctan2(xyz[:, 2], np.maximum(xy_dist, 1e-6))
    arr = np.column_stack([xyz[:, 0], xyz[:, 1], xyz[:, 2], v_r, rng_dist, power_db, alpha, beta])
    return arr.astype(np.float32)


def _build_default_sequence_specs() -> list[_SequenceSpec]:
    """Define 2 train_cal + 4 test multi-frame sequences covering all W0-W5 archetypes."""
    return [
        # --- train_cal sequence 1: straight ego ---
        _SequenceSpec(
            seq_id="syn_cal_01",
            split="train_cal",
            num_frames=14,
            ego_speed_mps=8.0,
            ego_yaw_rate_rps=0.0,
            num_bg_points=80,
            actors=[
                # Rear-facing moving Car (front-surface points)
                _ActorSpec(
                    track_id=1,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.55),
                    init_xy=(22.0, 0.5),
                    yaw_world=0.0,
                    speed_mps=10.5,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=23.0,
                ),
                # Broadside crossing Car (V_r_abs ~ 0, |sin(psi)| ~ 1)
                _ActorSpec(
                    track_id=2,
                    label="Car",
                    dims_lwh=(4.3, 1.85, 1.50),
                    init_xy=(34.0, -4.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=6.2,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=22.0,
                ),
                # Oblique large Truck
                _ActorSpec(
                    track_id=3,
                    label="Truck",
                    dims_lwh=(8.4, 2.55, 3.20),
                    init_xy=(36.0, -5.5),
                    yaw_world=0.45,
                    speed_mps=7.5,
                    min_pts=18,
                    max_pts=28,
                    power_mean_db=26.0,
                ),
                # Sparse moving Pedestrian (~40% single-frame zero-point dropout)
                _ActorSpec(
                    track_id=4,
                    label="Pedestrian",
                    dims_lwh=(0.75, 0.70, 1.72),
                    init_xy=(25.0, -2.8),
                    yaw_world=math.pi / 2.0,
                    speed_mps=1.4,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.42,
                    power_mean_db=14.0,
                ),
                # Sparse moving Cyclist (~40% single-frame zero-point dropout)
                _ActorSpec(
                    track_id=5,
                    label="Cyclist",
                    dims_lwh=(1.80, 0.75, 1.70),
                    init_xy=(28.0, 3.5),
                    yaw_world=-0.20,
                    speed_mps=4.5,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.38,
                    power_mean_db=16.0,
                ),
            ],
        ),
        # --- train_cal sequence 2: turning ego ---
        _SequenceSpec(
            seq_id="syn_cal_02",
            split="train_cal",
            num_frames=14,
            ego_speed_mps=6.0,
            ego_yaw_rate_rps=0.20,
            num_bg_points=85,
            actors=[
                _ActorSpec(
                    track_id=11,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.55),
                    init_xy=(21.0, 2.5),
                    yaw_world=0.15,
                    speed_mps=8.0,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=23.0,
                ),
                _ActorSpec(
                    track_id=12,
                    label="Car",
                    dims_lwh=(4.3, 1.85, 1.50),
                    init_xy=(30.0, -1.0),
                    yaw_world=math.pi / 2.0,
                    speed_mps=5.5,
                    min_pts=9,
                    max_pts=15,
                    power_mean_db=22.0,
                ),
                # Static broadside Car
                _ActorSpec(
                    track_id=13,
                    label="Car",
                    dims_lwh=(4.2, 1.80, 1.50),
                    init_xy=(26.0, 6.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=0.0,
                    min_pts=6,
                    max_pts=11,
                    power_mean_db=21.0,
                ),
                _ActorSpec(
                    track_id=14,
                    label="Pedestrian",
                    dims_lwh=(0.75, 0.70, 1.70),
                    init_xy=(20.0, 1.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=1.3,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.40,
                    power_mean_db=14.0,
                ),
                _ActorSpec(
                    track_id=15,
                    label="Cyclist",
                    dims_lwh=(1.80, 0.75, 1.70),
                    init_xy=(24.0, -1.5),
                    yaw_world=0.35,
                    speed_mps=4.8,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.40,
                    power_mean_db=16.0,
                ),
            ],
        ),
        # --- test sequence 1: straight urban/arterial ---
        _SequenceSpec(
            seq_id="syn_test_01",
            split="test",
            num_frames=14,
            ego_speed_mps=8.5,
            ego_yaw_rate_rps=0.0,
            num_bg_points=85,
            actors=[
                # Rear-facing moving Car
                _ActorSpec(
                    track_id=101,
                    label="Car",
                    dims_lwh=(4.5, 1.88, 1.55),
                    init_xy=(21.0, 0.3),
                    yaw_world=0.0,
                    speed_mps=11.0,
                    min_pts=11,
                    max_pts=18,
                    power_mean_db=24.0,
                ),
                # Broadside crossing Car (V_r_abs ~ 0, |sin(psi)| ~ 1)
                _ActorSpec(
                    track_id=102,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.52),
                    init_xy=(34.0, -4.8),
                    yaw_world=math.pi / 2.0,
                    speed_mps=6.5,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=22.0,
                ),
                # Oblique large Truck
                _ActorSpec(
                    track_id=103,
                    label="Truck",
                    dims_lwh=(8.6, 2.55, 3.25),
                    init_xy=(37.0, -5.8),
                    yaw_world=0.42,
                    speed_mps=7.8,
                    min_pts=18,
                    max_pts=28,
                    power_mean_db=27.0,
                ),
                # Sparse moving Pedestrian
                _ActorSpec(
                    track_id=104,
                    label="Pedestrian",
                    dims_lwh=(0.75, 0.70, 1.72),
                    init_xy=(25.0, -2.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=1.4,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.42,
                    power_mean_db=14.0,
                ),
                # Sparse moving Cyclist
                _ActorSpec(
                    track_id=105,
                    label="Cyclist",
                    dims_lwh=(1.82, 0.75, 1.72),
                    init_xy=(27.0, 3.8),
                    yaw_world=-0.30,
                    speed_mps=5.0,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.38,
                    power_mean_db=16.0,
                ),
            ],
        ),
        # --- test sequence 2: straight intersection (broadside + static-broadside + far sparse) ---
        _SequenceSpec(
            seq_id="syn_test_02",
            split="test",
            num_frames=14,
            ego_speed_mps=5.5,
            ego_yaw_rate_rps=0.0,
            num_bg_points=90,
            actors=[
                # Broadside crossing Car #1 (right-to-left)
                _ActorSpec(
                    track_id=201,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.50),
                    init_xy=(28.0, -4.2),
                    yaw_world=math.pi / 2.0,
                    speed_mps=6.0,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=22.0,
                ),
                # Broadside crossing Car #2 (left-to-right)
                _ActorSpec(
                    track_id=202,
                    label="Car",
                    dims_lwh=(4.3, 1.82, 1.52),
                    init_xy=(36.0, 5.2),
                    yaw_world=-math.pi / 2.0,
                    speed_mps=5.8,
                    min_pts=10,
                    max_pts=15,
                    power_mean_db=22.0,
                ),
                # Rear-facing moving Car
                _ActorSpec(
                    track_id=203,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.55),
                    init_xy=(19.0, -0.5),
                    yaw_world=0.0,
                    speed_mps=8.0,
                    min_pts=11,
                    max_pts=17,
                    power_mean_db=24.0,
                ),
                # Static broadside Car (explicit Static-Broadside failure bucket)
                _ActorSpec(
                    track_id=204,
                    label="Car",
                    dims_lwh=(4.3, 1.85, 1.50),
                    init_xy=(25.0, 5.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=0.0,
                    min_pts=6,
                    max_pts=10,
                    power_mean_db=21.0,
                ),
                # Far sparse Pedestrian (Far-Zero-Point bucket)
                _ActorSpec(
                    track_id=205,
                    label="Pedestrian",
                    dims_lwh=(0.75, 0.70, 1.72),
                    init_xy=(52.0, -1.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=1.3,
                    min_pts=1,
                    max_pts=2,
                    dropout_prob=0.65,
                    power_mean_db=11.5,
                ),
                # Tangential sparse Cyclist
                _ActorSpec(
                    track_id=206,
                    label="Cyclist",
                    dims_lwh=(1.80, 0.75, 1.70),
                    init_xy=(23.0, -3.5),
                    yaw_world=math.pi / 2.0,
                    speed_mps=4.6,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.40,
                    power_mean_db=16.0,
                ),
            ],
        ),
        # --- test sequence 3: left-turning ego ---
        _SequenceSpec(
            seq_id="syn_test_03",
            split="test",
            num_frames=14,
            ego_speed_mps=6.5,
            ego_yaw_rate_rps=0.24,
            num_bg_points=85,
            actors=[
                _ActorSpec(
                    track_id=301,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.55),
                    init_xy=(22.0, 3.0),
                    yaw_world=0.20,
                    speed_mps=8.5,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=23.0,
                ),
                _ActorSpec(
                    track_id=302,
                    label="Truck",
                    dims_lwh=(8.2, 2.50, 3.15),
                    init_xy=(35.0, 1.0),
                    yaw_world=0.60,
                    speed_mps=6.5,
                    min_pts=16,
                    max_pts=26,
                    power_mean_db=26.0,
                ),
                _ActorSpec(
                    track_id=303,
                    label="Car",
                    dims_lwh=(4.3, 1.85, 1.50),
                    init_xy=(30.0, -2.0),
                    yaw_world=math.pi / 2.0,
                    speed_mps=5.5,
                    min_pts=9,
                    max_pts=15,
                    power_mean_db=22.0,
                ),
                _ActorSpec(
                    track_id=304,
                    label="Pedestrian",
                    dims_lwh=(0.75, 0.70, 1.70),
                    init_xy=(21.0, 2.0),
                    yaw_world=math.pi / 2.0,
                    speed_mps=1.35,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.42,
                    power_mean_db=14.0,
                ),
                _ActorSpec(
                    track_id=305,
                    label="Cyclist",
                    dims_lwh=(1.80, 0.75, 1.70),
                    init_xy=(26.0, 4.5),
                    yaw_world=0.10,
                    speed_mps=4.5,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.40,
                    power_mean_db=16.0,
                ),
            ],
        ),
        # --- test sequence 4: right-turning ego + low-speed & static-broadside buckets ---
        _SequenceSpec(
            seq_id="syn_test_04",
            split="test",
            num_frames=14,
            ego_speed_mps=5.5,
            ego_yaw_rate_rps=-0.22,
            num_bg_points=80,
            actors=[
                _ActorSpec(
                    track_id=401,
                    label="Car",
                    dims_lwh=(4.4, 1.85, 1.55),
                    init_xy=(21.0, -2.5),
                    yaw_world=-0.18,
                    speed_mps=7.5,
                    min_pts=10,
                    max_pts=16,
                    power_mean_db=23.0,
                ),
                _ActorSpec(
                    track_id=402,
                    label="Car",
                    dims_lwh=(4.3, 1.85, 1.50),
                    init_xy=(31.0, 1.5),
                    yaw_world=-math.pi / 2.0,
                    speed_mps=5.8,
                    min_pts=9,
                    max_pts=15,
                    power_mean_db=22.0,
                ),
                # Static broadside Car
                _ActorSpec(
                    track_id=403,
                    label="Car",
                    dims_lwh=(4.2, 1.82, 1.50),
                    init_xy=(26.0, -5.0),
                    yaw_world=math.pi / 2.0,
                    speed_mps=0.0,
                    min_pts=6,
                    max_pts=10,
                    power_mean_db=21.0,
                ),
                # Low-speed moving Car (< 0.8 m/s -> Low-Speed-Heading bucket)
                _ActorSpec(
                    track_id=404,
                    label="Car",
                    dims_lwh=(4.3, 1.85, 1.52),
                    init_xy=(24.0, 0.5),
                    yaw_world=0.25,
                    speed_mps=0.40,
                    min_pts=9,
                    max_pts=14,
                    power_mean_db=22.0,
                ),
                _ActorSpec(
                    track_id=405,
                    label="Pedestrian",
                    dims_lwh=(0.75, 0.70, 1.72),
                    init_xy=(19.0, -1.5),
                    yaw_world=-math.pi / 2.0,
                    speed_mps=1.3,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.40,
                    power_mean_db=14.0,
                ),
                _ActorSpec(
                    track_id=406,
                    label="Cyclist",
                    dims_lwh=(1.80, 0.75, 1.70),
                    init_xy=(25.0, -3.5),
                    yaw_world=-0.30,
                    speed_mps=4.2,
                    min_pts=1,
                    max_pts=3,
                    dropout_prob=0.40,
                    power_mean_db=16.0,
                ),
            ],
        ),
    ]


class SyntheticRadarCameraDataset(BaseRadarCameraDataset):
    """Deterministic multi-frame synthetic 4D radar + camera benchmark dataset.

    Contains 2 `train_cal` and 4 `test` sequences (14 frames each at 10 Hz),
    covering straight & turning ego motions, rear-facing & broadside crossing
    cars, oblique trucks, sparse pedestrians/cyclists (~40% single-frame zero-point
    dropout), static broadside failure cases, and 60-100 static background points
    with realistic Doppler + 10% clutter.
    """

    source_name: str = "Synthetic"

    def __init__(
        self,
        split: str = "all",
        include_ego_pose: bool = True,
        seed: int = 42,
        fps: float = 10.0,
    ) -> None:
        self.split = split
        self.include_ego_pose = bool(include_ego_pose)
        self.seed = int(seed)
        self.fps = float(fps)
        self.P2, self.Tr_radar_to_cam = _default_calibration()
        self.image_hw = _DEFAULT_IMAGE_HW

        specs = _build_default_sequence_specs()
        self._train_cal_seqs = [s.seq_id for s in specs if s.split == "train_cal"]
        self._test_seqs = [s.seq_id for s in specs if s.split == "test"]
        self._all_seqs = [s.seq_id for s in specs]
        assert_zero_split_leakage(self._train_cal_seqs, self._test_seqs)

        if split == "all":
            active_specs = specs
        elif split == "train_cal":
            active_specs = [s for s in specs if s.split == "train_cal"]
        elif split == "test":
            active_specs = [s for s in specs if s.split == "test"]
        else:
            raise ValueError(f"Unknown split '{split}'. Expected one of 'all', 'train_cal', 'test'.")

        self._samples: list[FrameSample] = []
        self._seq_to_indices: dict[str, list[int]] = {}
        self._seq_metadata: dict[str, dict[str, float | bool | str]] = {}

        rng = np.random.default_rng(self.seed)
        for spec in active_specs:
            self._seq_metadata[spec.seq_id] = {
                "split": spec.split,
                "ego_speed_mps": spec.ego_speed_mps,
                "ego_yaw_rate_rps": spec.ego_yaw_rate_rps,
                "is_turning": abs(spec.ego_yaw_rate_rps) > 0.05,
            }
            seq_samples = self._generate_sequence(spec, rng)
            for sample in seq_samples:
                idx = len(self._samples)
                self._samples.append(sample)
                self._seq_to_indices.setdefault(spec.seq_id, []).append(idx)

    def _generate_sequence(
        self,
        spec: _SequenceSpec,
        rng: np.random.Generator,
    ) -> list[FrameSample]:
        dt = 1.0 / self.fps
        H, W = self.image_hw

        # Persistent world-frame static background scatterers (guardrails, buildings, poles)
        n_world_bg = spec.num_bg_points * 2
        bg_world = np.column_stack(
            [
                rng.uniform(8.0, 85.0, size=n_world_bg),
                rng.uniform(-24.0, 24.0, size=n_world_bg),
                rng.uniform(_GROUND_Z + 0.1, _GROUND_Z + 2.8, size=n_world_bg),
            ]
        )
        bg_power_world = rng.uniform(13.0, 24.0, size=n_world_bg)

        frames: list[FrameSample] = []
        is_turning = abs(spec.ego_yaw_rate_rps) > 0.05

        for k in range(spec.num_frames):
            t = k * dt
            T_w_r, v_ego_radar = _ego_pose_at(t, spec.ego_speed_mps, spec.ego_yaw_rate_rps)
            R_w_r = T_w_r[:3, :3]
            t_w_r = T_w_r[:3, 3]
            R_r_w = R_w_r.T
            ego_yaw_w = math.atan2(R_w_r[1, 0], R_w_r[0, 0])

            all_xyz: list[np.ndarray] = []
            all_vr: list[np.ndarray] = []
            all_pwr: list[np.ndarray] = []

            # 1. Static background points visible in front of radar
            bg_radar = (bg_world - t_w_r[None, :]) @ R_w_r
            in_front = (bg_radar[:, 0] > 4.0) & (bg_radar[:, 0] < 65.0) & (np.abs(bg_radar[:, 1]) < 26.0)
            vis_bg = bg_radar[in_front]
            vis_pwr = bg_power_world[in_front]
            target_bg = int(round(spec.num_bg_points * (1.0 - spec.clutter_ratio)))
            if vis_bg.shape[0] > target_bg:
                pick = rng.choice(vis_bg.shape[0], size=target_bg, replace=False)
                vis_bg = vis_bg[pick]
                vis_pwr = vis_pwr[pick]
            elif vis_bg.shape[0] < target_bg:
                extra_n = target_bg - vis_bg.shape[0]
                extra_xyz = np.column_stack(
                    [
                        rng.uniform(6.0, 60.0, size=extra_n),
                        rng.uniform(-20.0, 20.0, size=extra_n),
                        rng.uniform(_GROUND_Z + 0.1, _GROUND_Z + 2.4, size=extra_n),
                    ]
                )
                extra_pwr = rng.uniform(13.0, 24.0, size=extra_n)
                vis_bg = np.vstack([vis_bg, extra_xyz]) if vis_bg.size else extra_xyz
                vis_pwr = np.concatenate([vis_pwr, extra_pwr]) if vis_pwr.size else extra_pwr

            bg_norms = np.maximum(np.linalg.norm(vis_bg, axis=1, keepdims=True), 1e-6)
            bg_rhat = vis_bg / bg_norms
            # Stationary background: V_r = -v_ego · r_hat (+ slight turn dispersion when turning)
            vr_sigma = 0.14 if is_turning else 0.04
            bg_vr = -(bg_rhat @ v_ego_radar) + rng.normal(0.0, vr_sigma, size=vis_bg.shape[0])
            if is_turning:
                # Subtle beam-scan/lever-arm residual proportional to yaw rate during turn
                bg_vr += 0.04 * spec.ego_yaw_rate_rps * vis_bg[:, 1]
            all_xyz.append(vis_bg)
            all_vr.append(bg_vr)
            all_pwr.append(vis_pwr)

            # 2. ~10% multipath/random clutter points
            n_clutter = max(6, int(round(spec.num_bg_points * spec.clutter_ratio)))
            clutter_xyz = np.column_stack(
                [
                    rng.uniform(5.0, 58.0, size=n_clutter),
                    rng.uniform(-18.0, 18.0, size=n_clutter),
                    rng.uniform(_GROUND_Z, _GROUND_Z + 2.5, size=n_clutter),
                ]
            )
            clutter_vr = rng.uniform(-14.0, 14.0, size=n_clutter)
            clutter_pwr = rng.uniform(6.0, 13.0, size=n_clutter)
            all_xyz.append(clutter_xyz)
            all_vr.append(clutter_vr)
            all_pwr.append(clutter_pwr)

            # 3. Actors (GT 3D boxes + visible-surface radar scatterers)
            gt_boxes: list[np.ndarray] = []
            gt_labels: list[str] = []
            gt_track_ids: list[int] = []
            gt_vels_xy: list[np.ndarray] = []

            for actor in spec.actors:
                vx_w = actor.speed_mps * math.cos(actor.yaw_world)
                vy_w = actor.speed_mps * math.sin(actor.yaw_world)
                pos_w = np.array(
                    [
                        actor.init_xy[0] + vx_w * t,
                        actor.init_xy[1] + vy_w * t,
                        _GROUND_Z + actor.dims_lwh[2] / 2.0,
                    ],
                    dtype=np.float64,
                )
                center_r = R_r_w @ (pos_w - t_w_r)
                vel_w = np.array([vx_w, vy_w, 0.0], dtype=np.float64)
                vel_r = R_r_w @ vel_w
                yaw_r = wrap_angle(actor.yaw_world - ego_yaw_w)

                box_7 = np.array(
                    [
                        center_r[0],
                        center_r[1],
                        center_r[2],
                        actor.dims_lwh[0],
                        actor.dims_lwh[1],
                        actor.dims_lwh[2],
                        yaw_r,
                    ],
                    dtype=np.float64,
                )

                # Keep actors visible in front of camera and within image bounds
                uv_c, depth_c = project_radar_to_image(
                    center_r.reshape(1, 3), self.P2, self.Tr_radar_to_cam
                )
                if depth_c[0] <= 2.0:
                    continue
                if not (-40.0 <= uv_c[0, 0] <= W + 40.0 and -40.0 <= uv_c[0, 1] <= H + 40.0):
                    continue

                gt_boxes.append(box_7)
                gt_labels.append(actor.label)
                gt_track_ids.append(actor.track_id)
                gt_vels_xy.append(vel_r[:2])

                # Sample radar points on visible near surface(s)
                if rng.random() < actor.dropout_prob:
                    n_pts = 0
                else:
                    n_pts = int(rng.integers(actor.min_pts, actor.max_pts + 1))

                if n_pts > 0:
                    pts_xyz = _sample_visible_surface_points(
                        center_xyz=center_r,
                        dims_lwh=actor.dims_lwh,
                        yaw_rad=yaw_r,
                        n_pts=n_pts,
                        rng=rng,
                    )
                    norms = np.maximum(np.linalg.norm(pts_xyz, axis=1, keepdims=True), 1e-6)
                    rhat = pts_xyz / norms
                    v_rel = vel_r - v_ego_radar
                    pts_vr = (rhat @ v_rel) + rng.normal(0.0, 0.08, size=n_pts)
                    pts_pwr = np.clip(
                        rng.normal(actor.power_mean_db, 2.5, size=n_pts), 6.0, 35.0
                    )
                    all_xyz.append(pts_xyz)
                    all_vr.append(pts_vr)
                    all_pwr.append(pts_pwr)

            xyz_cat = np.vstack(all_xyz) if all_xyz else np.zeros((0, 3), dtype=np.float64)
            vr_cat = np.concatenate(all_vr) if all_vr else np.zeros((0,), dtype=np.float64)
            pwr_cat = np.concatenate(all_pwr) if all_pwr else np.zeros((0,), dtype=np.float64)
            radar_points = _pack_radar_points(xyz_cat, vr_cat, pwr_cat)

            gt_boxes_arr = (
                np.stack(gt_boxes, axis=0).astype(np.float64)
                if gt_boxes
                else np.zeros((0, 7), dtype=np.float64)
            )
            gt_vels_arr = (
                np.stack(gt_vels_xy, axis=0).astype(np.float64)
                if gt_vels_xy
                else np.zeros((0, 2), dtype=np.float64)
            )

            frames.append(
                FrameSample(
                    frame_id=f"{spec.seq_id}_{k:04d}",
                    seq_id=spec.seq_id,
                    timestamp_s=round(t, 4),
                    image_path="",
                    image_hw=self.image_hw,
                    radar_points=radar_points,
                    P2=self.P2.copy(),
                    Tr_radar_to_cam=self.Tr_radar_to_cam.copy(),
                    ego_pose=T_w_r.copy() if self.include_ego_pose else None,
                    gt_boxes_3d=gt_boxes_arr,
                    gt_labels=gt_labels,
                    gt_track_ids=gt_track_ids,
                    gt_velocities_xy=gt_vels_arr,
                )
            )
        return frames

    def get_sequence_metadata(self, seq_id: str) -> dict[str, float | bool | str]:
        """Return synthetic ground-truth sequence metadata (turning status, ego speed)."""
        return dict(self._seq_metadata[seq_id])

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> FrameSample:
        return self._samples[idx]

    def get_sequence_frames(self, seq_id: str) -> list[int]:
        if seq_id not in self._seq_to_indices:
            raise KeyError(f"Unknown sequence ID '{seq_id}' in split '{self.split}'.")
        return list(self._seq_to_indices[seq_id])

    def get_split_sequences(self, split: str) -> list[str]:
        if split == "train_cal":
            return list(self._train_cal_seqs)
        if split == "test":
            return list(self._test_seqs)
        if split == "all":
            return list(self._all_seqs)
        raise ValueError(f"Unknown split '{split}'. Expected one of 'train_cal', 'test', 'all'.")


def generate_synthetic_detections(
    sample: FrameSample,
    noise_px: float = 2.0,
    seed: int | np.random.Generator | None = 42,
    include_track_ids: bool = True,
) -> list[Detection2D]:
    """Project GT 3D boxes in `sample` into noisy 2D Detection2D boxes.

    Args:
        sample: FrameSample with `gt_boxes_3d` and `gt_labels`.
        noise_px: Standard deviation of Gaussian pixel noise on (x1, y1, x2, y2).
        seed: Deterministic integer seed (mixed with frame_id) or numpy Generator.
        include_track_ids: If True and `sample.gt_track_ids` is present, attach track IDs.

    Returns:
        List of Detection2D instances clipped to `sample.image_hw`.
    """
    if sample.gt_boxes_3d is None or len(sample.gt_boxes_3d) == 0:
        return []

    if isinstance(seed, np.random.Generator):
        rng = seed
    else:
        base_seed = 42 if seed is None else int(seed)
        frame_hash = zlib.crc32(sample.frame_id.encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng((base_seed * 1000003 + frame_hash) & 0xFFFFFFFF)

    H, W = sample.image_hw
    labels = sample.gt_labels or ["Other"] * len(sample.gt_boxes_3d)
    track_ids = sample.gt_track_ids

    detections: list[Detection2D] = []
    for i, box in enumerate(sample.gt_boxes_3d):
        corners = _box_corners_3d(box)
        uv, depth = project_radar_to_image(corners, sample.P2, sample.Tr_radar_to_cam)
        valid = depth > 0.2
        if int(np.sum(valid)) < 4:
            continue

        uv_valid = uv[valid]
        x1 = float(np.min(uv_valid[:, 0]))
        y1 = float(np.min(uv_valid[:, 1]))
        x2 = float(np.max(uv_valid[:, 0]))
        y2 = float(np.max(uv_valid[:, 1]))

        if noise_px > 0.0:
            dx1, dy1, dx2, dy2 = rng.normal(0.0, float(noise_px), size=4)
            x1 += float(dx1)
            y1 += float(dy1)
            x2 += float(dx2)
            y2 += float(dy2)

        x1 = float(np.clip(x1, 0.0, W - 2.0))
        y1 = float(np.clip(y1, 0.0, H - 2.0))
        x2 = float(np.clip(x2, x1 + 2.0, W - 1.0))
        y2 = float(np.clip(y2, y1 + 2.0, H - 1.0))

        if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
            continue

        label = str(labels[i])
        base_score = 0.92 if label in {"Car", "Truck"} else 0.84
        score = float(np.clip(base_score + rng.normal(0.0, 0.03), 0.55, 0.99))
        tid = int(track_ids[i]) if (include_track_ids and track_ids is not None) else None

        detections.append(
            Detection2D(
                bbox_xyxy=(x1, y1, x2, y2),
                score=score,
                label=label,
                track_id=tid,
            )
        )

    return detections


__all__ = [
    "SyntheticRadarCameraDataset",
    "generate_synthetic_detections",
]
