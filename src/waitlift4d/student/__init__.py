"""Pure-PyTorch 4D Radar PointPillars distillation student package."""

from waitlift4d.student.pointpillars import (
    STUDENT_CLASSES,
    PointPillarsConfig,
    RadarPointPillars,
    build_targets_for_frame,
    compute_ignore_aware_loss,
    decode_predictions,
    voxelize_radar_frame,
)

__all__ = [
    "STUDENT_CLASSES",
    "PointPillarsConfig",
    "RadarPointPillars",
    "build_targets_for_frame",
    "compute_ignore_aware_loss",
    "decode_predictions",
    "voxelize_radar_frame",
]
