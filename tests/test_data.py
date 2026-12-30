"""Unit tests for waitlift4d types, dataset loaders, synthetic generator, configs, and EDA."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.data.synthetic import SyntheticRadarCameraDataset, generate_synthetic_detections
from waitlift4d.data.tj4d import (
    TJ4DDataset,
    kitti_cam_box_to_radar,
    load_radar_bin,
    radar_box_to_kitti_cam,
)
from waitlift4d.types import (
    Box3D,
    Detection2D,
    FrameSample,
    ObjectPrior,
    canonicalize_label,
    project_radar_to_image,
    wrap_angle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Frozen types & helper contract tests
# ---------------------------------------------------------------------------


def test_wrap_angle_canonical_interval() -> None:
    assert wrap_angle(0.0) == pytest.approx(0.0)
    assert wrap_angle(math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(-math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(3.0 * math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(-1.5 * math.pi) == pytest.approx(0.5 * math.pi)
    assert wrap_angle(1.5 * math.pi) == pytest.approx(-0.5 * math.pi)
    for ang in np.linspace(-10.0, 10.0, 50):
        w = wrap_angle(float(ang))
        assert -math.pi <= w < math.pi


def test_project_radar_to_image_exact_and_edge_cases() -> None:
    P2 = np.array(
        [
            [1000.0, 0.0, 640.0, 0.0],
            [0.0, 1000.0, 480.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    Tr = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts = np.array(
        [
            [20.0, 0.0, 0.0],     # straight ahead -> (640, 480), depth 20
            [20.0, 2.0, 1.0],     # left (+Y) -> x_c=-2 -> u=540; up (+Z) -> y_c=-1 -> v=430
            [-5.0, 0.0, 0.0],     # behind radar -> depth -5
        ],
        dtype=np.float64,
    )
    uv, depth = project_radar_to_image(pts, P2, Tr)
    assert uv.shape == (3, 2)
    assert depth.shape == (3,)
    assert np.allclose(uv[0], [640.0, 480.0], atol=1e-9)
    assert np.allclose(uv[1], [540.0, 430.0], atol=1e-9)
    assert depth[0] == pytest.approx(20.0)
    assert depth[2] == pytest.approx(-5.0)

    # Empty input handled cleanly
    uv_e, d_e = project_radar_to_image(np.zeros((0, 3), dtype=np.float32), P2, Tr)
    assert uv_e.shape == (0, 2)
    assert d_e.shape == (0,)


def test_canonicalize_label_mappings() -> None:
    assert canonicalize_label("Car") == "Car"
    assert canonicalize_label("sedan") == "Car"
    assert canonicalize_label("SUV") == "Car"
    assert canonicalize_label("minivan") == "Car"
    assert canonicalize_label("Truck") == "Truck"
    assert canonicalize_label("box truck") == "Truck"
    assert canonicalize_label("pickup truck") == "Truck"
    assert canonicalize_label("bus") == "Truck"
    assert canonicalize_label("Pedestrian") == "Pedestrian"
    assert canonicalize_label("person") == "Pedestrian"
    assert canonicalize_label("Person_sitting") == "Pedestrian"
    assert canonicalize_label("Cyclist") == "Cyclist"
    assert canonicalize_label("bicycle") == "Cyclist"
    assert canonicalize_label("motorbike rider") == "Cyclist"
    assert canonicalize_label("e-bike") == "Cyclist"
    assert canonicalize_label("DontCare") == "Other"
    assert canonicalize_label("traffic cone") == "Other"


def test_frozen_dataclass_instantiation() -> None:
    det = Detection2D(bbox_xyxy=(10.0, 20.0, 100.0, 200.0), score=0.9, label="Car")
    assert det.track_id is None
    prior = ObjectPrior(
        canonical_class="Car",
        dims_lwh=(4.4, 1.85, 1.55),
        facing_hint="rear",
        confidence=0.9,
        provider_name="test",
    )
    assert prior.raw_reason == ""
    box = Box3D(
        center_xyz=(20.0, 0.0, 0.0),
        dims_lwh=(4.4, 1.85, 1.55),
        yaw_rad=0.0,
        label="Car",
        score=0.9,
        velocity_xy=(5.0, 0.0),
        num_points_raw=10,
        num_points_accum=40,
        heading_source="map_fusion",
    )
    assert box.effective_k == 1
    assert box.ego_turn_residual == 0.0


def test_assert_zero_split_leakage() -> None:
    assert_zero_split_leakage(["seq_a", "seq_b"], ["seq_c", "seq_d"])
    with pytest.raises(ValueError, match="leakage|overlap"):
        assert_zero_split_leakage(["seq_a", "seq_b"], ["seq_b", "seq_c"])


# ---------------------------------------------------------------------------
# 2. TJ4DDataset & KITTI coordinate conversion tests
# ---------------------------------------------------------------------------


def test_kitti_radar_box_conversion_roundtrip() -> None:
    Tr = np.array(
        [
            [0.0, -1.0, 0.0, 0.05],
            [0.0, 0.0, -1.0, 0.30],
            [1.0, 0.0, 0.0, -0.20],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Check standard orientation mappings
    for ry, expected_yaw in [
        (-math.pi / 2.0, 0.0),          # camera +z_c -> radar +X
        (0.0, -math.pi / 2.0),          # camera +x_c -> radar -Y
        (math.pi / 2.0, -math.pi),      # camera -z_c -> radar -X
        (math.pi, math.pi / 2.0),       # camera -x_c -> radar +Y
        (0.35, wrap_angle(-0.35 - math.pi / 2.0)),
    ]:
        h, w, l = 1.60, 1.85, 4.40
        x_c, y_c_bot, z_c = 1.5, 1.2, 24.0
        box_r = kitti_cam_box_to_radar(h, w, l, x_c, y_c_bot, z_c, ry, Tr)
        assert box_r.shape == (7,)
        assert box_r[3:6] == pytest.approx([l, w, h])
        assert box_r[6] == pytest.approx(expected_yaw, abs=1e-9)

        h2, w2, l2, xc2, ybot2, zc2, ry2 = radar_box_to_kitti_cam(box_r, Tr)
        assert (h2, w2, l2) == pytest.approx((h, w, l), abs=1e-9)
        assert (xc2, ybot2, zc2) == pytest.approx((x_c, y_c_bot, z_c), abs=1e-9)
        assert wrap_angle(ry2 - ry) == pytest.approx(0.0, abs=1e-9)


def test_tj4d_missing_path_raises_graceful_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="--synthetic"):
        TJ4DDataset(missing)


def _create_mock_tj4d_root(root: Path, with_poses: bool = True) -> Path:
    train_dir = root / "training"
    for sub in ("image_2", "calib", "label_2", "velodyne"):
        (train_dir / sub).mkdir(parents=True, exist_ok=True)
    if with_poses:
        (train_dir / "poses").mkdir(parents=True, exist_ok=True)

    P2_str = " ".join(
        str(v)
        for v in [950.0, 0.0, 640.0, 0.0, 0.0, 950.0, 480.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    )
    Tr_str = " ".join(
        str(v)
        for v in [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.3, 1.0, 0.0, 0.0, -0.2]
    )
    R0_str = "1 0 0 0 1 0 0 0 1"

    # 10 sequences x 2 frames each -> deterministic 10% train_cal (1 seq) vs 9 test seqs
    for s in range(10):
        for f in range(2):
            fid = f"seq{s:02d}_{f:04d}"
            # Tiny valid image
            Image.new("RGB", (1280, 960), color=(20, 20, 20)).save(
                train_dir / "image_2" / f"{fid}.png"
            )
            (train_dir / "calib" / f"{fid}.txt").write_text(
                f"P2: {P2_str}\nR0_rect: {R0_str}\nTr_velo_to_cam: {Tr_str}\n",
                encoding="utf-8",
            )
            # N=12 x 8 float32 radar points
            pts = np.zeros((12, 8), dtype=np.float32)
            pts[:, 0] = np.linspace(15.0, 30.0, 12)
            pts[:, 4] = pts[:, 0]
            pts[:, 5] = 20.0
            pts.tofile(train_dir / "velodyne" / f"{fid}.bin")

            # KITTI label_2 line (1 Car + 1 DontCare)
            (train_dir / "label_2" / f"{fid}.txt").write_text(
                "Car 0.0 0 0.0 500 400 700 550 1.50 1.85 4.40 0.0 1.05 20.0 -1.5707963 7\n"
                "DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n",
                encoding="utf-8",
            )
            if with_poses:
                pose = np.eye(4, dtype=np.float64)
                pose[0, 3] = f * 0.8
                (train_dir / "poses" / f"{fid}.txt").write_text(
                    " ".join(f"{v:.6f}" for v in pose.reshape(-1)),
                    encoding="utf-8",
                )
    return root


def test_tj4d_loader_splits_and_parsing(tmp_path: Path) -> None:
    mock_root = _create_mock_tj4d_root(tmp_path / "tj4d_with_pose", with_poses=True)
    ds1 = TJ4DDataset(mock_root, split="all", cal_fraction=0.10, split_seed=42)
    ds2 = TJ4DDataset(mock_root, split="all", cal_fraction=0.10, split_seed=42)

    assert isinstance(ds1, BaseRadarCameraDataset)
    assert len(ds1) == 20
    assert ds1.has_ego_pose is True

    cal_seqs = ds1.get_split_sequences("train_cal")
    test_seqs = ds1.get_split_sequences("test")
    assert len(cal_seqs) == 1
    assert len(test_seqs) == 9
    assert cal_seqs == ds2.get_split_sequences("train_cal")
    assert test_seqs == ds2.get_split_sequences("test")
    assert_zero_split_leakage(cal_seqs, test_seqs)

    sample = ds1[0]
    assert isinstance(sample, FrameSample)
    assert sample.image_hw == (960, 1280)
    assert sample.radar_points.shape == (12, 8)
    assert sample.P2.shape == (3, 4)
    assert sample.Tr_radar_to_cam.shape == (4, 4)
    assert sample.ego_pose is not None and sample.ego_pose.shape == (4, 4)
    assert sample.gt_boxes_3d is not None and sample.gt_boxes_3d.shape == (1, 7)
    assert sample.gt_labels == ["Car"]
    assert sample.gt_track_ids == [7]
    # Verify KITTI bottom-center y_c_bot=1.05, h=1.50 -> y_c_center=0.30 -> radar Z=0.0
    assert sample.gt_boxes_3d[0, 0] == pytest.approx(20.2, abs=1e-5)
    assert sample.gt_boxes_3d[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert sample.gt_boxes_3d[0, 2] == pytest.approx(0.0, abs=1e-5)
    assert sample.gt_boxes_3d[0, 6] == pytest.approx(0.0, abs=1e-5)

    # Without poses directory
    mock_no_pose = _create_mock_tj4d_root(tmp_path / "tj4d_no_pose", with_poses=False)
    ds_no_pose = TJ4DDataset(mock_no_pose)
    assert ds_no_pose.has_ego_pose is False
    assert ds_no_pose[0].ego_pose is None


def test_load_radar_bin_rejects_bad_column_count(tmp_path: Path) -> None:
    bad_bin = tmp_path / "bad.bin"
    np.zeros((10,), dtype=np.float32).tofile(bad_bin)
    with pytest.raises(ValueError, match="not divisible by 8"):
        load_radar_bin(bad_bin)


# ---------------------------------------------------------------------------
# 3. SyntheticRadarCameraDataset & generate_synthetic_detections tests
# ---------------------------------------------------------------------------


def test_synthetic_dataset_structure_splits_and_poses() -> None:
    ds_pose = SyntheticRadarCameraDataset(split="all", include_ego_pose=True, seed=42)
    ds_nopose = SyntheticRadarCameraDataset(split="all", include_ego_pose=False, seed=42)

    cal_seqs = ds_pose.get_split_sequences("train_cal")
    test_seqs = ds_pose.get_split_sequences("test")
    assert len(cal_seqs) == 2
    assert len(test_seqs) == 4
    assert_zero_split_leakage(cal_seqs, test_seqs)

    # Check sequence frame counts (12-15 frames, 10 Hz) and turning diversity
    turning_flags = []
    for sid in cal_seqs + test_seqs:
        f_idxs = ds_pose.get_sequence_frames(sid)
        assert 12 <= len(f_idxs) <= 15
        meta = ds_pose.get_sequence_metadata(sid)
        turning_flags.append(bool(meta["is_turning"]))
        samples = ds_pose.get_sequence_samples(sid)
        dts = np.diff([s.timestamp_s for s in samples])
        assert np.allclose(dts, 0.1, atol=1e-4)

    assert any(turning_flags) and not all(turning_flags)

    # Pose toggle check
    s_pose = ds_pose[0]
    assert s_pose.ego_pose is not None and s_pose.ego_pose.shape == (4, 4)
    R = s_pose.ego_pose[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert ds_nopose[0].ego_pose is None


def test_synthetic_physics_archetypes_doppler_and_sparsity() -> None:
    ds = SyntheticRadarCameraDataset(split="all", include_ego_pose=True, seed=42)

    has_rear_car = False
    has_broadside_moving_car = False
    has_static_broadside_car = False
    has_oblique_truck = False
    ped_cyc_k1_zeros = 0
    ped_cyc_k1_total = 0
    ped_cyc_k5_zeros = 0

    for sid in ds.get_split_sequences("test"):
        samples = ds.get_sequence_samples(sid)
        meta = ds.get_sequence_metadata(sid)
        hist_pts: dict[int, list[int]] = {}

        for sample in samples:
            pts = sample.radar_points
            assert pts.shape[1] == 8
            assert pts.shape[0] >= 60  # 60-100 background + clutter + targets

            # Verify stationary background Doppler on straight frames: V_r ~ -v_ego · r_hat
            if not meta["is_turning"]:
                v_ego = np.array([float(meta["ego_speed_mps"]), 0.0, 0.0])
                xyz = pts[:, :3].astype(np.float64)
                r_hat = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-6)
                v_r_abs = pts[:, 3].astype(np.float64) + r_hat @ v_ego
                # Majority of points are static background with |V_r_abs| < 0.25 m/s
                assert float(np.median(np.abs(v_r_abs))) < 0.25

            assert sample.gt_boxes_3d is not None
            assert sample.gt_labels is not None
            assert sample.gt_velocities_xy is not None
            assert sample.gt_track_ids is not None

            for i, box in enumerate(sample.gt_boxes_3d):
                lbl = sample.gt_labels[i]
                vel = sample.gt_velocities_xy[i]
                speed = float(np.hypot(vel[0], vel[1]))
                phi_r = math.atan2(box[1], box[0])
                psi = wrap_angle(float(box[6]) - phi_r)
                r_xy = np.array([math.cos(phi_r), math.sin(phi_r)])
                v_r_gt = float(np.dot(vel, r_xy))

                if lbl == "Car" and speed > 3.0 and abs(math.cos(psi)) > 0.8:
                    has_rear_car = True
                if lbl == "Car" and speed > 3.0 and abs(math.sin(psi)) > 0.8 and abs(v_r_gt) < 1.2:
                    has_broadside_moving_car = True
                if lbl == "Car" and speed < 0.1 and abs(math.sin(psi)) > 0.8:
                    has_static_broadside_car = True
                if lbl == "Truck" and box[3] > 7.5:
                    has_oblique_truck = True

                if lbl in {"Pedestrian", "Cyclist"}:
                    # Count points inside box
                    rel = pts[:, :3] - box[:3]
                    c, s = math.cos(-box[6]), math.sin(-box[6])
                    lx = c * rel[:, 0] - s * rel[:, 1]
                    ly = s * rel[:, 0] + c * rel[:, 1]
                    lz = rel[:, 2]
                    inside = (
                        (np.abs(lx) <= box[3] / 2.0 + 0.25)
                        & (np.abs(ly) <= box[4] / 2.0 + 0.25)
                        & (np.abs(lz) <= box[5] / 2.0 + 0.25)
                    )
                    n_k1 = int(np.sum(inside))
                    tid = sample.gt_track_ids[i]
                    hist = hist_pts.setdefault(tid, [])
                    hist.append(n_k1)
                    n_k5 = sum(hist[-5:])
                    ped_cyc_k1_total += 1
                    if n_k1 == 0:
                        ped_cyc_k1_zeros += 1
                    if n_k5 == 0:
                        ped_cyc_k5_zeros += 1

    assert has_rear_car
    assert has_broadside_moving_car
    assert has_static_broadside_car
    assert has_oblique_truck
    # Sparse dropout (~40%) rescued dramatically by k=5 causal accumulation
    k1_zero_rate = ped_cyc_k1_zeros / max(ped_cyc_k1_total, 1)
    k5_zero_rate = ped_cyc_k5_zeros / max(ped_cyc_k1_total, 1)
    assert 0.20 <= k1_zero_rate <= 0.70
    assert k5_zero_rate < k1_zero_rate * 0.5


def test_generate_synthetic_detections_deterministic_and_valid() -> None:
    ds = SyntheticRadarCameraDataset(split="test", seed=42)
    sample = ds[0]
    dets_a = generate_synthetic_detections(sample, noise_px=2.0, seed=123)
    dets_b = generate_synthetic_detections(sample, noise_px=2.0, seed=123)
    dets_notrk = generate_synthetic_detections(sample, noise_px=0.0, seed=123, include_track_ids=False)

    assert len(dets_a) == len(sample.gt_boxes_3d)
    assert dets_a == dets_b
    H, W = sample.image_hw
    for d, d_nt in zip(dets_a, dets_notrk):
        x1, y1, x2, y2 = d.bbox_xyxy
        assert 0.0 <= x1 < x2 <= W
        assert 0.0 <= y1 < y2 <= H
        assert 0.0 < d.score <= 1.0
        assert d.track_id is not None
        assert d_nt.track_id is None


# ---------------------------------------------------------------------------
# 4. Config YAML & EDA smoke tests
# ---------------------------------------------------------------------------


def test_config_yamls_valid_schema() -> None:
    ds_cfg = yaml.safe_load((REPO_ROOT / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    abl_cfg = yaml.safe_load((REPO_ROOT / "configs" / "ablations.yaml").read_text(encoding="utf-8"))
    vlm_cfg = yaml.safe_load((REPO_ROOT / "configs" / "vlm.yaml").read_text(encoding="utf-8"))

    assert ds_cfg["split"]["cal_fraction"] == pytest.approx(0.10)
    assert len(ds_cfg["dataset"]["radar_columns"]) == 8

    for mode in ("W0", "W1", "W2", "W3", "W3_k3", "W3_k5", "W4", "W5"):
        assert mode in abl_cfg["modes"]

    assert vlm_cfg["provider"] == "deterministic_fallback"
    assert vlm_cfg["local_4bit"]["max_vram_gb"] <= 10.0


def test_run_eda_script_synthetic(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_eda", REPO_ROOT / "scripts" / "run_eda.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "eda_out"
    rc = mod.main(["--synthetic", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "eda_summary.json").is_file()
    assert (out_dir / "eda_points_per_gt_box.png").is_file()
