"""4D imaging radar physics modules: ego velocity, causal accumulation, and heading fusion."""

from waitlift4d.radar.accumulator import (
    AccumulatedCluster,
    CausalRadarAccumulator,
    compute_time_snr_weights,
    extract_frustum_points,
    extract_main_cluster,
)
from waitlift4d.radar.ego_velocity import (
    EgoVelocityResult,
    compensate_radial_velocity,
    estimate_ego_velocity,
)
from waitlift4d.radar.heading import (
    HeadingResult,
    estimate_heading,
    estimate_l_shape_heading,
    estimate_prior_heading,
    estimate_tracklet_velocity,
    fuse_velocity_map,
)

__all__ = [
    "EgoVelocityResult",
    "estimate_ego_velocity",
    "compensate_radial_velocity",
    "AccumulatedCluster",
    "CausalRadarAccumulator",
    "compute_time_snr_weights",
    "extract_frustum_points",
    "extract_main_cluster",
    "HeadingResult",
    "estimate_tracklet_velocity",
    "fuse_velocity_map",
    "estimate_l_shape_heading",
    "estimate_prior_heading",
    "estimate_heading",
]
