"""Frozen core data structures and coordinate/label helpers for WaitLift-4D."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameSample:
    frame_id: str
    seq_id: str
    timestamp_s: float
    image_path: str
    image_hw: tuple[int, int]
    radar_points: np.ndarray              # (N, 8): [X, Y, Z, V_r, Range, Power, Alpha, Beta]
    P2: np.ndarray                        # (3, 4)
    Tr_radar_to_cam: np.ndarray           # (4, 4)
    ego_pose: np.ndarray | None = None    # (4, 4) optional SE(3) radar-to-world pose
    gt_boxes_3d: np.ndarray | None = None # (M, 7): [x, y, z, l, w, h, yaw_rad] in radar frame
    gt_labels: list[str] | None = None
    gt_track_ids: list[int] | None = None
    gt_velocities_xy: np.ndarray | None = None # (M, 2) optional GT velocity in radar frame


@dataclass
class Detection2D:
    bbox_xyxy: tuple[float, float, float, float]
    score: float
    label: str
    track_id: int | None = None


@dataclass
class ObjectPrior:
    canonical_class: str
    dims_lwh: tuple[float, float, float]
    facing_hint: str                      # "rear" | "front" | "broadside" | "unknown"
    confidence: float
    provider_name: str
    raw_reason: str = ""


@dataclass
class Box3D:
    center_xyz: tuple[float, float, float]
    dims_lwh: tuple[float, float, float]
    yaw_rad: float
    label: str
    score: float
    velocity_xy: tuple[float, float] | None
    num_points_raw: int
    num_points_accum: int
    heading_source: str                   # "map_fusion" | "l_shape" | "prior_fallback"
    track_id: int | None = None
    bbox_2d: tuple[float, float, float, float] | None = None
    ego_turn_residual: float = 0.0
    effective_k: int = 1


def wrap_angle(rad: float) -> float:
    """Wrap an angle in radians into the canonical half-open interval [-pi, pi)."""
    wrapped = float((float(rad) + np.pi) % (2.0 * np.pi) - np.pi)
    if wrapped >= np.pi:
        wrapped -= 2.0 * np.pi
    return wrapped


def project_radar_to_image(
    points_xyz: np.ndarray,
    P2: np.ndarray,
    Tr_radar_to_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Radar-frame 3D points into rectified camera image coordinates.

    Args:
        points_xyz: Array of shape (N, 3) (or (N, >=3)) in Radar coordinates
            (+X forward, +Y left, +Z up).
        P2: Camera projection matrix of shape (3, 4).
        Tr_radar_to_cam: Rigid transform from Radar to Camera frame of shape (4, 4).

    Returns:
        uv: Pixel coordinates (N, 2) as float64.
        depth_cam: Camera-frame Z depth (N,) as float64 (valid when depth_cam > 0).
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim == 1:
        if pts.size == 0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if pts.shape[1] < 3:
        raise ValueError(f"Expected points_xyz with at least 3 columns, got shape {pts.shape}")

    xyz = pts[:, :3]
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    pts_hom = np.concatenate([xyz, ones], axis=1)  # (N, 4)

    Tr = np.asarray(Tr_radar_to_cam, dtype=np.float64)
    P = np.asarray(P2, dtype=np.float64)
    if Tr.shape != (4, 4):
        raise ValueError(f"Expected Tr_radar_to_cam of shape (4, 4), got {Tr.shape}")
    if P.shape != (3, 4):
        raise ValueError(f"Expected P2 of shape (3, 4), got {P.shape}")

    p_cam = pts_hom @ Tr.T  # (N, 4)
    depth_cam = p_cam[:, 2].copy()
    proj = p_cam @ P.T      # (N, 3)

    denom = proj[:, 2]
    uv = np.full((xyz.shape[0], 2), np.nan, dtype=np.float64)
    valid = np.abs(denom) > 1e-8
    uv[valid, 0] = proj[valid, 0] / denom[valid]
    uv[valid, 1] = proj[valid, 1] / denom[valid]
    return uv, depth_cam


_CYCLIST_KEYWORDS = (
    "cyclist",
    "bicyclist",
    "bicycle",
    "bike",
    "e-bike",
    "ebike",
    "motorbike",
    "motorcycle",
    "motorcyclist",
    "scooter",
    "moped",
    "tricycle",
    "rider",
)

_PEDESTRIAN_KEYWORDS = (
    "pedestrian",
    "person",
    "human",
    "walker",
    "man",
    "woman",
    "child",
    "people",
)

_TRUCK_KEYWORDS = (
    "truck",
    "bus",
    "lorry",
    "trailer",
    "semi",
    "tractor",
    "tanker",
    "coach",
    "tram",
    "pickup",
    "heavy vehicle",
    "engineering vehicle",
    "construction vehicle",
    "fire engine",
    "ambulance",
)

_CAR_KEYWORDS = (
    "car",
    "sedan",
    "suv",
    "taxi",
    "cab",
    "hatchback",
    "coupe",
    "wagon",
    "minivan",
    "van",
    "mpv",
    "jeep",
    "crossover",
    "automobile",
    "vehicle",
)


def canonicalize_label(raw_label: str) -> str:
    """Map an open-vocabulary label string to a canonical TJ4DRadSet/KITTI class.

    Returns one of: 'Car', 'Truck', 'Pedestrian', 'Cyclist', 'Other'.
    """
    if raw_label is None:
        return "Other"
    norm = " ".join(str(raw_label).strip().lower().replace("_", " ").replace("-", " ").split())
    if not norm or norm in {"dontcare", "misc", "other", "unknown", "background"}:
        return "Other"

    # Direct exact checks first
    if norm == "car":
        return "Car"
    if norm == "truck":
        return "Truck"
    if norm == "pedestrian":
        return "Pedestrian"
    if norm == "cyclist":
        return "Cyclist"

    # Order matters: cyclist/motorbike before car, truck/pickup before car/vehicle
    for kw in _CYCLIST_KEYWORDS:
        if kw in norm:
            return "Cyclist"
    for kw in _PEDESTRIAN_KEYWORDS:
        if kw in norm:
            return "Pedestrian"
    for kw in _TRUCK_KEYWORDS:
        if kw in norm:
            return "Truck"
    for kw in _CAR_KEYWORDS:
        if kw in norm:
            return "Car"
    return "Other"


__all__ = [
    "FrameSample",
    "Detection2D",
    "ObjectPrior",
    "Box3D",
    "wrap_angle",
    "project_radar_to_image",
    "canonicalize_label",
]
