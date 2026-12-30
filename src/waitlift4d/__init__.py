"""WaitLift-4D: Training-free semantic-guided 3D lifting for sparse 4D radar + camera."""

from waitlift4d.types import (
    Box3D,
    Detection2D,
    FrameSample,
    ObjectPrior,
    canonicalize_label,
    project_radar_to_image,
    wrap_angle,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FrameSample",
    "Detection2D",
    "ObjectPrior",
    "Box3D",
    "wrap_angle",
    "project_radar_to_image",
    "canonicalize_label",
]
