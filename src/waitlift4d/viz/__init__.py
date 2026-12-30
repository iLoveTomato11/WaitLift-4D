"""Publication-grade headless Matplotlib visualization tools for WaitLift-4D."""

from waitlift4d.viz.plots import (
    plot_bev_and_projection,
    plot_failure_gallery,
    plot_sparsity_rescue,
    plot_surface_offset_ablation,
)

__all__ = [
    "plot_sparsity_rescue",
    "plot_surface_offset_ablation",
    "plot_bev_and_projection",
    "plot_failure_gallery",
]
