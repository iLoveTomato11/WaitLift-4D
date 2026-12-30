"""Dataset abstractions and loaders for WaitLift-4D."""

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.data.synthetic import SyntheticRadarCameraDataset, generate_synthetic_detections
from waitlift4d.data.tj4d import (
    TJ4DDataset,
    kitti_cam_box_to_radar,
    load_radar_bin,
    parse_kitti_calib,
    parse_kitti_labels,
    radar_box_to_kitti_cam,
)

__all__ = [
    "BaseRadarCameraDataset",
    "assert_zero_split_leakage",
    "TJ4DDataset",
    "SyntheticRadarCameraDataset",
    "generate_synthetic_detections",
    "parse_kitti_calib",
    "parse_kitti_labels",
    "load_radar_bin",
    "kitti_cam_box_to_radar",
    "radar_box_to_kitti_cam",
]
