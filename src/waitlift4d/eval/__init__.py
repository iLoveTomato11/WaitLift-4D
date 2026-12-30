"""Evaluation metrics, physical diagnostics, and ablation suite runner for WaitLift-4D."""

from waitlift4d.eval.kitti_metrics import (
    CANONICAL_EVAL_CLASSES,
    OFFICIAL_CLASS_IOU_THRESHOLDS,
    box3d_to_array,
    box3d_to_kitti_line,
    box_to_3d_corners,
    box_to_bev_corners,
    compute_ap_r40,
    count_points_in_boxes_3d,
    evaluate_class_ap_r40,
    evaluate_kitti_suite,
    export_kitti_predictions,
    iou_3d_matrix,
    iou_3d_single,
    iou_bev_matrix,
    iou_bev_single,
    radar_box_to_kitti_cam,
)

# Optional scipy-dependent exports (lazy-safe for minimal PyTorch training containers)
try:
    from waitlift4d.eval.diagnostics import (
        assert_zero_sequence_overlap,
        compute_diagnostics,
    )
    from waitlift4d.eval.runner import (
        export_table1,
        export_table2_vlm_comparison,
        run_ablation_suite,
    )
except ImportError:
    assert_zero_sequence_overlap = None  # type: ignore[assignment]
    compute_diagnostics = None  # type: ignore[assignment]
    export_table1 = None  # type: ignore[assignment]
    export_table2_vlm_comparison = None  # type: ignore[assignment]
    run_ablation_suite = None  # type: ignore[assignment]

__all__ = [
    "CANONICAL_EVAL_CLASSES",
    "OFFICIAL_CLASS_IOU_THRESHOLDS",
    "assert_zero_sequence_overlap",
    "box3d_to_array",
    "box3d_to_kitti_line",
    "box_to_3d_corners",
    "box_to_bev_corners",
    "compute_ap_r40",
    "compute_diagnostics",
    "count_points_in_boxes_3d",
    "evaluate_class_ap_r40",
    "evaluate_kitti_suite",
    "export_kitti_predictions",
    "export_table1",
    "export_table2_vlm_comparison",
    "iou_3d_matrix",
    "iou_3d_single",
    "iou_bev_matrix",
    "iou_bev_single",
    "radar_box_to_kitti_cam",
    "run_ablation_suite",
]
