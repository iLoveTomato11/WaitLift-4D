"""2D-to-3D radar box lifting modules: surface offset, anchor shrinkage, and WaitLiftPipeline."""

from waitlift4d.lifting.anchor_shrink import (
    compute_kish_neff,
    estimate_observed_dimensions,
    shrink_dimensions,
)
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline
from waitlift4d.lifting.surface_offset import (
    compute_front_surface_point,
    compute_surface_offset_distance,
    estimate_center_xyz,
    estimate_robust_z_center,
    weighted_median,
    weighted_quantile,
)

__all__ = [
    "weighted_quantile",
    "weighted_median",
    "compute_front_surface_point",
    "compute_surface_offset_distance",
    "estimate_robust_z_center",
    "estimate_center_xyz",
    "compute_kish_neff",
    "estimate_observed_dimensions",
    "shrink_dimensions",
    "WaitLiftConfig",
    "WaitLiftPipeline",
]
