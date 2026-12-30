"""Unit and smoke tests for WaitLift-4D evaluation metrics, diagnostics, exports, and plots."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from waitlift4d.eval.diagnostics import (
    assert_zero_sequence_overlap,
    compute_diagnostics,
)
from waitlift4d.eval.kitti_metrics import (
    box3d_to_kitti_line,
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
from waitlift4d.eval.runner import export_table1, export_table2_vlm_comparison
from waitlift4d.types import Box3D, FrameSample, wrap_angle
from waitlift4d.viz.plots import (
    plot_bev_and_projection,
    plot_failure_gallery,
    plot_sparsity_rescue,
    plot_surface_offset_ablation,
)


def _default_calib() -> tuple[np.ndarray, np.ndarray]:
    """Return a clean KITTI-like radar-to-camera extrinsic and projection matrix."""
    # Radar: +X fwd, +Y left, +Z up -> Camera: +x right (-Y), +y down (-Z), +z fwd (+X)
    Tr = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    P2 = np.array(
        [
            [700.0, 0.0, 640.0, 0.0],
            [0.0, 700.0, 360.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return P2, Tr


def _make_sample(
    frame_id: str = "000001",
    seq_id: str = "seq_01",
    gt_boxes: np.ndarray | None = None,
    gt_labels: list[str] | None = None,
    gt_vels: np.ndarray | None = None,
    radar_points: np.ndarray | None = None,
    ego_pose: np.ndarray | None = None,
    timestamp_s: float = 0.0,
) -> FrameSample:
    P2, Tr = _default_calib()
    if radar_points is None:
        radar_points = np.zeros((0, 8), dtype=np.float64)
    return FrameSample(
        frame_id=frame_id,
        seq_id=seq_id,
        timestamp_s=timestamp_s,
        image_path="",
        image_hw=(720, 1280),
        radar_points=radar_points,
        P2=P2,
        Tr_radar_to_cam=Tr,
        ego_pose=ego_pose,
        gt_boxes_3d=gt_boxes,
        gt_labels=gt_labels,
        gt_velocities_xy=gt_vels,
    )


# ---------------------------------------------------------------------------
# 1. Analytical Rotated BEV & 3D IoU Tests
# ---------------------------------------------------------------------------


def test_iou_bev_analytical_45deg_unit_square() -> None:
    """Two co-centered unit squares rotated by 45 degrees have exact IoU = sqrt(2)/2."""
    sq_a = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    sq_b = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, math.pi / 4.0], dtype=np.float64)
    expected = math.sqrt(2.0) / 2.0
    assert iou_bev_single(sq_a, sq_b) == pytest.approx(expected, abs=1e-9)
    assert iou_bev_single(sq_b, sq_a) == pytest.approx(expected, abs=1e-9)
    assert iou_3d_single(sq_a, sq_b) == pytest.approx(expected, abs=1e-9)


def test_iou_bev_and_3d_exact_cases() -> None:
    """Verify identical, disjoint, half-overlap, and vertical Z-offset 3D IoU."""
    b0 = np.array([10.0, 2.0, 0.0, 4.0, 2.0, 2.0, 0.3], dtype=np.float64)
    assert iou_bev_single(b0, b0) == pytest.approx(1.0, abs=1e-9)
    assert iou_3d_single(b0, b0) == pytest.approx(1.0, abs=1e-9)

    b_far = np.array([30.0, 2.0, 0.0, 4.0, 2.0, 2.0, 0.3], dtype=np.float64)
    assert iou_bev_single(b0, b_far) == pytest.approx(0.0, abs=1e-9)
    assert iou_3d_single(b0, b_far) == pytest.approx(0.0, abs=1e-9)

    # Half-overlapping axis-aligned boxes -> BEV IoU = 1/3
    a = np.array([0.0, 0.0, 0.0, 4.0, 2.0, 2.0, 0.0], dtype=np.float64)
    b = np.array([2.0, 0.0, 0.0, 4.0, 2.0, 2.0, 0.0], dtype=np.float64)
    assert iou_bev_single(a, b) == pytest.approx(1.0 / 3.0, abs=1e-9)
    assert iou_3d_single(a, b) == pytest.approx(1.0 / 3.0, abs=1e-9)

    # Identical in BEV, shifted by dz=1.0 on h=2.0 -> Z overlap = 1.0 -> 3D IoU = 1/3
    c = np.array([0.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0], dtype=np.float64)
    assert iou_bev_single(a, c) == pytest.approx(1.0, abs=1e-9)
    assert iou_3d_single(a, c) == pytest.approx(1.0 / 3.0, abs=1e-9)

    # Disjoint vertically -> BEV IoU = 1.0, 3D IoU = 0.0
    d = np.array([0.0, 0.0, 5.0, 4.0, 2.0, 2.0, 0.0], dtype=np.float64)
    assert iou_bev_single(a, d) == pytest.approx(1.0, abs=1e-9)
    assert iou_3d_single(a, d) == pytest.approx(0.0, abs=1e-9)


def test_iou_matrices_and_empty_inputs() -> None:
    boxes_a = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    boxes_b = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, math.pi / 4.0],
            [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    m_bev = iou_bev_matrix(boxes_a, boxes_b)
    m_3d = iou_3d_matrix(boxes_a, boxes_b)
    assert m_bev.shape == (2, 2)
    assert m_3d.shape == (2, 2)
    assert m_bev[0, 0] == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-9)
    assert m_bev[1, 1] == pytest.approx(1.0, abs=1e-9)
    assert m_bev[0, 1] == pytest.approx(0.0, abs=1e-9)
    assert m_3d[0, 0] == pytest.approx(math.sqrt(2.0) / 2.0, abs=1e-9)
    assert iou_bev_matrix(np.zeros((0, 7)), boxes_b).shape == (0, 2)
    assert iou_3d_matrix(boxes_a, np.zeros((0, 7))).shape == (2, 0)


# ---------------------------------------------------------------------------
# 2. KITTI R40 AP & Label Export Tests
# ---------------------------------------------------------------------------


def test_kitti_r40_ap_analytical() -> None:
    # Perfect precision-recall -> AP = 100.0
    assert compute_ap_r40(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(100.0, abs=1e-9)
    # Empty -> AP = 0.0
    assert compute_ap_r40(np.array([]), np.array([])) == pytest.approx(0.0, abs=1e-9)
    # 50% recall at 100% precision -> 20 / 40 recall positions = 50.0
    assert compute_ap_r40(np.array([0.5]), np.array([1.0])) == pytest.approx(50.0, abs=1e-9)

    gt = np.array(
        [
            [20.0, 0.0, 0.0, 4.2, 1.8, 1.5, 0.0],   # supported (has radar point)
            [45.0, 2.0, 0.0, 4.2, 1.8, 1.5, 0.0],   # unsupported (0 points)
            [60.0, 0.0, 0.0, 4.2, 1.8, 1.5, 0.0],   # outside 50m, inside 70m
        ],
        dtype=np.float64,
    )
    pts = np.array([[20.0, 0.0, 0.0, 0.0, 20.0, 15.0, 0.0, 0.0]], dtype=np.float64)
    sample = _make_sample(gt_boxes=gt, gt_labels=["Car", "Car", "Car"], radar_points=pts)

    pred_exact = Box3D(
        center_xyz=(20.0, 0.0, 0.0),
        dims_lwh=(4.2, 1.8, 1.5),
        yaw_rad=0.0,
        label="Car",
        score=0.95,
        velocity_xy=(0.0, 0.0),
        num_points_raw=1,
        num_points_accum=1,
        heading_source="prior_fallback",
    )
    preds = {"000001": [pred_exact]}

    # Overall 50m has 2 GT (at 20m and 45m), 1 detected -> 50% recall @ 100% prec -> AP = 50.0
    res_ov_50 = evaluate_class_ap_r40([sample], preds, "Car", 0.50, 50.0, metric="bev", radar_supported_only=False)
    assert res_ov_50["num_gt"] == 2
    assert res_ov_50["ap_r40"] == pytest.approx(50.0, abs=1e-9)

    # Radar-Supported 50m has 1 GT (at 20m), 1 detected -> AP = 100.0
    res_rs_50 = evaluate_class_ap_r40([sample], preds, "Car", 0.50, 50.0, metric="bev", radar_supported_only=True)
    assert res_rs_50["num_gt"] == 1
    assert res_rs_50["ap_r40"] == pytest.approx(100.0, abs=1e-9)

    # Full suite structure check
    suite = evaluate_kitti_suite([sample], preds)
    assert "Overall" in suite and "Radar-Supported" in suite
    assert "50m" in suite["Overall"] and "70m" in suite["Overall"]
    assert suite["Overall"]["50m"]["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"] == pytest.approx(50.0)
    assert suite["Radar-Supported"]["50m"]["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"] == pytest.approx(100.0)


def test_kitti_camera_export_roundtrip(tmp_path: Path) -> None:
    P2, Tr = _default_calib()
    box = Box3D(
        center_xyz=(25.0, -3.5, 0.2),
        dims_lwh=(4.4, 1.9, 1.6),
        yaw_rad=0.65,
        label="Car",
        score=0.88,
        velocity_xy=(2.0, 1.0),
        num_points_raw=5,
        num_points_accum=18,
        heading_source="map_fusion",
        bbox_2d=(500.0, 300.0, 620.0, 410.0),
    )
    h, w, l, x_c, y_c_bot, z_c, ry = radar_box_to_kitti_cam(box, Tr)
    # Invert KITTI camera -> Radar
    y_c_center = y_c_bot - 0.5 * h
    p_radar = np.linalg.inv(Tr) @ np.array([x_c, y_c_center, z_c, 1.0])
    yaw_recovered = wrap_angle(-ry - 0.5 * math.pi)
    assert np.allclose(p_radar[:3], box.center_xyz, atol=1e-9)
    assert (l, w, h) == pytest.approx(box.dims_lwh, abs=1e-9)
    assert yaw_recovered == pytest.approx(box.yaw_rad, abs=1e-9)

    line = box3d_to_kitti_line(box, P2, Tr, (720, 1280))
    tokens = line.split()
    assert len(tokens) == 16
    assert tokens[0] == "Car"

    sample = _make_sample(frame_id="000123")
    out_dir = export_kitti_predictions({"000123": [box]}, [sample], tmp_path / "kitti_out")
    txt_file = out_dir / "000123.txt"
    assert txt_file.is_file()
    assert len(txt_file.read_text(encoding="utf-8").strip().splitlines()) == 1


# ---------------------------------------------------------------------------
# 3. Zero-Leakage & Diagnostics Bucketing Tests
# ---------------------------------------------------------------------------


def test_assert_zero_sequence_overlap_raises() -> None:
    assert_zero_sequence_overlap(["seq_01", "seq_02"], ["seq_03", "seq_04"])
    with pytest.raises(ValueError, match="seq_02"):
        assert_zero_sequence_overlap(["seq_01", "seq_02"], ["seq_02", "seq_03"])


def test_diagnostics_bucketing_and_failure_buckets() -> None:
    # Construct 1 frame with:
    #  0: Rear-facing radial moving Car (20m, yaw=0, vx=5.0)
    #  1: Broadside static Car (18m, yaw=pi/2, v=0) -> triggers Static-Broadside + Low-Speed-Heading
    #  2: Tangential moving Pedestrian (15m, yaw=pi/2, vy=1.5) -> separated from Car/Truck/Cyclist
    #  3: Far zero-point Car (42m, 0 radar points) -> triggers Far-Zero-Point
    gt_boxes = np.array(
        [
            [20.0, 0.0, 0.0, 4.2, 1.8, 1.5, 0.0],
            [18.0, 0.0, 0.0, 4.2, 1.8, 1.5, math.pi / 2.0],
            [15.0, 0.0, 0.0, 0.8, 0.7, 1.7, math.pi / 2.0],
            [42.0, 5.0, 0.0, 4.2, 1.8, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    gt_labels = ["Car", "Car", "Pedestrian", "Car"]
    gt_vels = np.array(
        [
            [5.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.5],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    pts = np.array(
        [
            [19.0, 0.0, 0.0, 5.0, 19.0, 15.0, 0.0, 0.0],
            [17.5, 0.0, 0.0, 0.0, 17.5, 14.0, 0.0, 0.0],
            [15.0, 0.0, 0.0, 0.0, 15.0, 10.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sample = _make_sample(
        frame_id="000010",
        gt_boxes=gt_boxes,
        gt_labels=gt_labels,
        gt_vels=gt_vels,
        radar_points=pts,
    )
    assert count_points_in_boxes_3d(pts[:, :3], gt_boxes).tolist() == [1, 1, 1, 0]

    preds = {
        "000010": [
            # Rear car: small depth error (0.5m), small heading error (5 deg)
            Box3D((20.5, 0.0, 0.0), (4.2, 1.8, 1.5), math.radians(5.0), "Car", 0.9, (5.0, 0.0), 1, 4, "map_fusion", ego_turn_residual=0.5, effective_k=3),
            # Static broadside car: large depth overshoot (2.0m) + 90 deg heading error -> triggers Static-Broadside, Turning-Smear, Low-Speed-Heading
            Box3D((20.0, 0.0, 0.0), (4.2, 1.8, 1.5), 0.0, "Car", 0.85, (0.0, 0.0), 1, 3, "prior_fallback", ego_turn_residual=0.5, effective_k=3),
            # Pedestrian: 20 deg heading error
            Box3D((15.2, 0.0, 0.0), (0.8, 0.7, 1.7), math.pi / 2.0 - math.radians(20.0), "Pedestrian", 0.8, (0.0, 1.5), 1, 4, "map_fusion", ego_turn_residual=0.5, effective_k=3),
        ]
    }
    diag = compute_diagnostics(
        [sample],
        preds,
        pipeline_records=[{"frame_id": "000010", "is_turning": True}],
    )

    assert diag["depth"]["rear_front"]["count"] == 1
    assert diag["depth"]["broadside"]["count"] == 2  # Static broadside Car + tangential Pedestrian
    assert diag["orientation"]["vehicles_and_cyclists"]["radial"]["count"] == 1
    assert diag["orientation"]["vehicles_and_cyclists"]["tangential"]["count"] == 1
    assert diag["orientation"]["pedestrian"]["tangential"]["count"] == 1
    assert diag["orientation"]["pedestrian"]["overall"]["moe_deg"] == pytest.approx(20.0, abs=1e-6)
    assert diag["ego_motion"]["turn"]["num_frames"] == 1
    assert diag["ego_motion"]["straight"]["num_frames"] == 0

    fb = diag["failure_bucket_counts"]
    assert fb["Static-Broadside"] >= 1
    assert fb["Far-Zero-Point"] >= 1
    assert fb["Turning-Smear"] >= 1
    assert fb["Low-Speed-Heading"] >= 1


# ---------------------------------------------------------------------------
# 4. Table Export & Headless Plot Smoke Tests
# ---------------------------------------------------------------------------


def test_table_exports_and_plots_smoke(tmp_path: Path) -> None:
    gt = np.array([[20.0, 0.0, 0.0, 4.2, 1.8, 1.5, 0.0]], dtype=np.float64)
    pts = np.array(
        [
            [18.2, 0.0, 0.0, 3.0, 18.2, 16.0, 0.0, 0.0],
            [18.5, 0.5, 0.1, 2.8, 18.5, 14.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sample = _make_sample(frame_id="000001", gt_boxes=gt, gt_labels=["Car"], radar_points=pts)
    pred = Box3D(
        center_xyz=(20.2, 0.1, 0.0),
        dims_lwh=(4.2, 1.8, 1.5),
        yaw_rad=0.05,
        label="Car",
        score=0.92,
        velocity_xy=(3.0, 0.2),
        num_points_raw=2,
        num_points_accum=8,
        heading_source="map_fusion",
        bbox_2d=(580.0, 330.0, 700.0, 420.0),
    )
    diag_w0 = compute_diagnostics([sample], {"000001": [pred]})
    diag_by_mode = {"W0": diag_w0, "W1": diag_w0, "W2": diag_w0, "W3_k3": diag_w0, "W3": diag_w0}

    p1 = plot_sparsity_rescue(diag_by_mode, tmp_path / "fig1.png", dataset_label="Synthetic")
    p2 = plot_surface_offset_ablation(diag_by_mode, tmp_path / "fig2.png", dataset_label="Synthetic")
    p3 = plot_bev_and_projection(sample, [pred], tmp_path / "fig3.png")
    p4 = plot_failure_gallery({"000001": sample}, {"000001": [pred]}, diag_w0["failure_buckets"], tmp_path / "fig4.png")

    for png in (p1, p2, p3, p4):
        assert png.is_file()
        assert png.stat().st_size > 2000

    # Table 1 & Table 2 export checks
    row1 = {
        "mode": "W5",
        "dataset_source": "Synthetic",
        "car_bev_50_05": 80.0,
        "car_bev_50_025": 95.0,
        "car_3d_50_05": 70.0,
        "map_bev_50_025": 90.0,
        "map_bev_50_official": 82.0,
        "map_3d_50_official": 72.0,
        "map_bev_70_official": 80.0,
        "radar_sup_car_bev_50_05": 85.0,
        "radar_support_rate_pct": 95.0,
        "vru_zero_point_rate_pct": 10.0,
        "mean_points_accum": 12.4,
        "rear_med_abs_delta_d_m": 0.35,
        "broadside_med_abs_delta_d_m": 0.42,
        "within_1_4m_rate_pct": 96.0,
        "radial_moe_veh_deg": 6.5,
        "tangential_moe_veh_deg": 11.2,
        "tangential_moving_moe_veh_deg": 8.0,
        "ped_moe_deg": 18.0,
        "cpu_ms_per_frame": 2.4,
    }
    t1_paths = export_table1([row1], tmp_path / "tables", dataset_source="Synthetic")
    assert t1_paths["markdown"].is_file()
    assert t1_paths["csv"].is_file()
    assert t1_paths["json"].is_file()
    assert "Synthetic" in t1_paths["markdown"].read_text(encoding="utf-8")
    t1_json = json.loads(t1_paths["json"].read_text(encoding="utf-8"))
    assert t1_json["dataset_source"] == "Synthetic"

    t2_paths = export_table2_vlm_comparison(
        [{"provider": "DeterministicFallback", "dataset_source": "Synthetic", "num_frames": 10, "num_boxes": 25}],
        tmp_path / "tables",
        dataset_source="Synthetic",
    )
    assert t2_paths["markdown"].is_file()
    assert "Synthetic" in t2_paths["markdown"].read_text(encoding="utf-8")


def test_run_ablation_suite_synthetic_trends(tmp_path: Path) -> None:
    """End-to-end synthetic ablation suite check: zero-leakage, W2<W1 broadside |Δd|, W3<W2 zero-pt."""
    from waitlift4d.data.synthetic import SyntheticRadarCameraDataset
    from waitlift4d.eval.runner import run_ablation_suite

    ds = SyntheticRadarCameraDataset()
    res = run_ablation_suite(
        dataset=ds,
        modes=("W1", "W2", "W3", "W4"),
        split="test",
        output_dir=tmp_path / "ablation_out",
    )
    assert res["dataset_source"] == "Synthetic"
    rows = {r["mode"]: r for r in res["table1_rows"]}
    # W2 view-aware offset beats W1 fixed offset on broadside depth error
    assert rows["W2"]["broadside_med_abs_delta_d_m"] < rows["W1"]["broadside_med_abs_delta_d_m"]
    # W3 causal accumulation sharply reduces Ped/Cyc zero-point rate vs single-frame W2
    assert rows["W3"]["vru_zero_point_rate_pct"] < rows["W2"]["vru_zero_point_rate_pct"]
    # W4 MAP fusion beats W3 on tangential MOE
    assert rows["W4"]["tangential_moe_veh_deg"] < rows["W3"]["tangential_moe_veh_deg"]
    # Pure CPU latency well under 15 ms/frame
    assert rows["W4"]["cpu_ms_per_frame"] < 15.0
    assert Path(res["exported_paths"]["table1"]["markdown"]).is_file()

