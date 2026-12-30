"""2D open-vocabulary detection caching and pure-CPU tracklet association."""

from waitlift4d.detection.tracker import IoUByteTracker, compute_iou_matrix
from waitlift4d.detection.yolo_world_cache import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_OPEN_VOCAB_PROMPTS,
    YOLOWorldCache,
    detection_to_dict,
    dict_to_detection,
)

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_OPEN_VOCAB_PROMPTS",
    "YOLOWorldCache",
    "IoUByteTracker",
    "compute_iou_matrix",
    "detection_to_dict",
    "dict_to_detection",
]
