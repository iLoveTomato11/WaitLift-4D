"""Unified W0-W5 ablation suite runner and Table 1 / Table 2 exporters for WaitLift-4D."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.eval.diagnostics import assert_zero_sequence_overlap, compute_diagnostics
from waitlift4d.eval.kitti_metrics import evaluate_kitti_suite, export_kitti_predictions
from waitlift4d.types import Box3D, Detection2D, FrameSample

DEFAULT_ABLATION_MODES: tuple[str, ...] = ("W0", "W1", "W2", "W3_k3", "W3", "W4", "W4_plus", "W5")


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and NaN/Inf floats into strict JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _fmt_num(val: Any, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(f) or math.isinf(f):
        return "N/A"
    return f"{f:.{decimals}f}{suffix}"


def _infer_dataset_source(dataset: BaseRadarCameraDataset, override: str | None = None) -> str:
    if override:
        return str(override)
    src = getattr(dataset, "source_name", None)
    if src and str(src) != "Unknown":
        return str(src)
    cls_name = type(dataset).__name__
    if "Synthetic" in cls_name:
        return "Synthetic"
    if "TJ4D" in cls_name:
        return "TJ4DRadSet"
    return cls_name


def _assign_tracks_for_sequence(
    seq_dets: Sequence[Sequence[Detection2D]],
) -> list[list[Detection2D]]:
    """Assign CPU 2D IoU/ByteTrack IDs per sequence if detections lack track_ids."""
    needs_tracking = any(
        d.track_id is None for frame_dets in seq_dets for d in frame_dets
    )
    if not needs_tracking:
        return [list(fd) for fd in seq_dets]

    from waitlift4d.detection.tracker import IoUByteTracker

    tracker = IoUByteTracker()
    tracked_seq: list[list[Detection2D]] = []
    for frame_dets in seq_dets:
        tracked = tracker.update(list(frame_dets))
        tracked_seq.append(list(tracked))
    return tracked_seq


def _extract_table1_row(
    mode: str,
    dataset_source: str,
    kitti_res: Mapping[str, Any],
    diag_res: Mapping[str, Any],
    latency_ms_per_frame: float,
) -> dict[str, Any]:
    ov50 = kitti_res["Overall"]["50m"]
    ov70 = kitti_res["Overall"]["70m"]
    rs50 = kitti_res["Radar-Supported"]["50m"]

    sp_ov = diag_res["sparsity"]["overall"]
    sp_cls = diag_res["sparsity"]["per_class"]
    ped_z = sp_cls.get("Pedestrian", {}).get("zero_point_frustum_rate", 0.0)
    cyc_z = sp_cls.get("Cyclist", {}).get("zero_point_frustum_rate", 0.0)
    ped_n = int(sp_cls.get("Pedestrian", {}).get("num_gt", 0))
    cyc_n = int(sp_cls.get("Cyclist", {}).get("num_gt", 0))
    if ped_n + cyc_n > 0:
        vru_zero_rate = (ped_z * ped_n + cyc_z * cyc_n) / float(ped_n + cyc_n)
    else:
        vru_zero_rate = float(sp_ov.get("zero_point_frustum_rate", 0.0))

    depth = diag_res["depth"]
    orient_veh = diag_res["orientation"]["vehicles_and_cyclists"]
    orient_ped = diag_res["orientation"]["pedestrian"]

    return {
        "mode": mode,
        "dataset_source": dataset_source,
        "car_bev_50_05": float(ov50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]),
        "car_bev_50_025": float(ov50["bev"]["iou_0.25"]["per_class"]["Car"]["ap_r40"]),
        "car_3d_50_05": float(ov50["3d"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]),
        "map_bev_50_025": float(ov50["bev"]["iou_0.25"]["mAP"]),
        "map_bev_50_official": float(ov50["bev"]["official"]["mAP"]),
        "map_3d_50_official": float(ov50["3d"]["official"]["mAP"]),
        "map_bev_70_official": float(ov70["bev"]["official"]["mAP"]),
        "radar_sup_car_bev_50_05": float(rs50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]),
        "radar_support_rate_pct": 100.0 * float(sp_ov.get("radar_support_rate", 0.0)),
        "vru_zero_point_rate_pct": 100.0 * float(vru_zero_rate),
        "mean_points_accum": float(sp_ov.get("mean_points_accum", 0.0)),
        "rear_med_abs_delta_d_m": depth["rear_front"]["median_abs_delta_d"],
        "broadside_med_abs_delta_d_m": depth["broadside"]["median_abs_delta_d"],
        "within_1_4m_rate_pct": 100.0 * float(depth["overall"]["within_1_4m_rate"]),
        "radial_moe_veh_deg": orient_veh["radial"]["moe_deg"],
        "tangential_moe_veh_deg": orient_veh["tangential"]["moe_deg"],
        "tangential_moving_moe_veh_deg": orient_veh["tangential_moving"]["moe_deg"],
        "ped_moe_deg": orient_ped["overall"]["moe_deg"],
        "cpu_ms_per_frame": float(latency_ms_per_frame),
    }


def export_table1(
    rows: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    dataset_source: str,
    split: str = "test",
) -> dict[str, Path]:
    """Export Table 1 (W0-W5 ablation matrix) to Markdown, CSV, and JSON with explicit source tag."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "table1_ablation.json"
    csv_path = out / "table1_ablation.csv"
    md_path = out / "table1_ablation.md"

    payload = {
        "table": "Table 1: WaitLift-4D W0-W5 Controlled Ablation Suite",
        "dataset_source": dataset_source,
        "split": split,
        "rows": _sanitize_json(list(rows)),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = [
        "mode",
        "dataset_source",
        "car_bev_50_05",
        "car_bev_50_025",
        "car_3d_50_05",
        "map_bev_50_025",
        "map_bev_50_official",
        "map_3d_50_official",
        "map_bev_70_official",
        "radar_sup_car_bev_50_05",
        "radar_support_rate_pct",
        "vru_zero_point_rate_pct",
        "mean_points_accum",
        "rear_med_abs_delta_d_m",
        "broadside_med_abs_delta_d_m",
        "within_1_4m_rate_pct",
        "radial_moe_veh_deg",
        "tangential_moe_veh_deg",
        "tangential_moving_moe_veh_deg",
        "ped_moe_deg",
        "cpu_ms_per_frame",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _sanitize_json(row.get(k)) for k in fieldnames})

    md_lines = [
        f"# Table 1: WaitLift-4D Ablation Suite (`{dataset_source}` — `{split}` split)",
        "",
        f"> **Dataset Source**: `{dataset_source}` | **Evaluation Protocol**: KITTI/TJ4DRadSet R40 AP (`[0, 100]`), Zero-Leakage Sequence Split Verified.",
        "",
        "| Mode | Source | Car BEV@0.5 (50m) | Car BEV@0.25 (50m) | Car 3D@0.5 (50m) | mAP BEV-Off (50m) | mAP BEV-Off (70m) | Radar-Sup Car BEV@0.5 | Support (%) | Ped/Cyc Zero-Pt (%) | Rear \\|Δd\\| (m) | Broadside \\|Δd\\| (m) | \\|Δd\\|≤1.4m (%) | Radial MOE (°) | Tangential MOE (°) | CPU (ms/f) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            "| "
            + " | ".join(
                [
                    f"**{r['mode']}**",
                    str(r["dataset_source"]),
                    _fmt_num(r["car_bev_50_05"]),
                    _fmt_num(r["car_bev_50_025"]),
                    _fmt_num(r["car_3d_50_05"]),
                    _fmt_num(r["map_bev_50_official"]),
                    _fmt_num(r["map_bev_70_official"]),
                    _fmt_num(r["radar_sup_car_bev_50_05"]),
                    _fmt_num(r["radar_support_rate_pct"], 1),
                    _fmt_num(r["vru_zero_point_rate_pct"], 1),
                    _fmt_num(r["rear_med_abs_delta_d_m"], 2),
                    _fmt_num(r["broadside_med_abs_delta_d_m"], 2),
                    _fmt_num(r["within_1_4m_rate_pct"], 1),
                    _fmt_num(r["radial_moe_veh_deg"], 1),
                    _fmt_num(r["tangential_moe_veh_deg"], 1),
                    _fmt_num(r["cpu_ms_per_frame"], 2),
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"markdown": md_path, "csv": csv_path, "json": json_path}


def export_table2_vlm_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    dataset_source: str,
    subset_description: str = "50-100 frame long-tail / oblique subset",
) -> dict[str, Path]:
    """Export Table 2 (Real VLM vs DeterministicFallbackProvider) to Markdown, CSV, and JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "table2_vlm_subset.json"
    csv_path = out / "table2_vlm_subset.csv"
    md_path = out / "table2_vlm_subset.md"

    payload = {
        "table": "Table 2: Pluggable BaseVLMProvider Comparison (Real VLM vs Static Fallback)",
        "dataset_source": dataset_source,
        "subset_description": subset_description,
        "rows": _sanitize_json(list(rows)),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = [
        "provider",
        "dataset_source",
        "num_frames",
        "num_boxes",
        "class_match_rate_pct",
        "dim_mae_l_m",
        "dim_mae_w_m",
        "dim_mae_h_m",
        "facing_hint_acc_pct",
        "map_bev_50_official",
        "map_3d_50_official",
        "broadside_med_abs_delta_d_m",
        "tangential_moe_veh_deg",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _sanitize_json(r.get(k)) for k in fieldnames})

    md_lines = [
        f"# Table 2: VLM Provider Comparison (`{dataset_source}` — {subset_description})",
        "",
        f"> **Dataset Source**: `{dataset_source}`",
        "",
        "| Provider | Source | Frames | Boxes | Class Match (%) | Δl MAE (m) | Δw MAE (m) | Δh MAE (m) | Facing Acc (%) | mAP BEV-Off (50m) | mAP 3D-Off (50m) | Broadside \\|Δd\\| (m) | Tangential MOE (°) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            "| "
            + " | ".join(
                [
                    f"**{r.get('provider', 'unknown')}**",
                    str(r.get("dataset_source", dataset_source)),
                    str(r.get("num_frames", 0)),
                    str(r.get("num_boxes", 0)),
                    _fmt_num(r.get("class_match_rate_pct"), 1),
                    _fmt_num(r.get("dim_mae_l_m"), 2),
                    _fmt_num(r.get("dim_mae_w_m"), 2),
                    _fmt_num(r.get("dim_mae_h_m"), 2),
                    _fmt_num(r.get("facing_hint_acc_pct"), 1),
                    _fmt_num(r.get("map_bev_50_official"), 2),
                    _fmt_num(r.get("map_3d_50_official"), 2),
                    _fmt_num(r.get("broadside_med_abs_delta_d_m"), 2),
                    _fmt_num(r.get("tangential_moe_veh_deg"), 1),
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"markdown": md_path, "csv": csv_path, "json": json_path}


def run_ablation_suite(
    dataset: BaseRadarCameraDataset,
    modes: Sequence[str] = DEFAULT_ABLATION_MODES,
    split: str = "test",
    detections_by_frame: Mapping[str, Sequence[Detection2D]] | None = None,
    vlm_provider: Any | None = None,
    ablations_yaml: str | Path | None = None,
    output_dir: str | Path | None = None,
    use_tracker: bool = True,
    export_kitti_mode: str | None = None,
    dataset_source: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run controlled W0-W5 ablation suite with strict zero-leakage verification.

    Args:
        dataset: BaseRadarCameraDataset instance (Synthetic or TJ4DDataset).
        modes: Sequence of ablation mode presets (e.g. W0, W1, W2, W3_k3, W3, W4, W5).
        split: Split to evaluate ('test' by default; 'train_cal' for calibration checks).
        detections_by_frame: Optional precomputed 2D detections keyed by frame_id.
            When omitted on SyntheticRadarCameraDataset, synthetic 2D detections are generated.
        vlm_provider: Optional BaseVLMProvider instance (defaults to DeterministicFallbackProvider).
        ablations_yaml: Optional path to configs/ablations.yaml.
        output_dir: If set, exports Table 1 (Markdown/CSV/JSON) and full metrics JSON.
        use_tracker: Whether to run CPU IoUByteTracker when detections lack track_id.
        export_kitti_mode: Optional mode name (e.g. 'W5') whose predictions are exported in KITTI format.
        dataset_source: Explicit dataset source label ('Synthetic' or 'TJ4DRadSet').
        seed: Deterministic seed for synthetic 2D detection noise when applicable.

    Returns:
        Dictionary containing dataset_source, split, table1_rows, kitti_by_mode,
        diagnostics_by_mode, predictions_by_mode, latency_ms_by_mode, samples_by_frame,
        and exported file paths (if output_dir is set).
    """
    # Enforce strict zero-leakage between train_cal and test sequences
    train_cal_seqs = list(dataset.get_split_sequences("train_cal"))
    test_seqs = list(dataset.get_split_sequences("test"))
    assert_zero_split_leakage(train_cal_seqs, test_seqs)
    assert_zero_sequence_overlap(train_cal_seqs, test_seqs)

    resolved_source = _infer_dataset_source(dataset, dataset_source)
    eval_seqs = list(dataset.get_split_sequences(split))
    if not eval_seqs:
        raise ValueError(f"Split {split!r} contains no sequences in dataset {resolved_source!r}")

    from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline

    if vlm_provider is None:
        try:
            from waitlift4d.vlm.fallback import DeterministicFallbackProvider

            vlm_provider = DeterministicFallbackProvider()
        except Exception:
            vlm_provider = None

    # Load sequences and prepare 2D detections (with CPU tracking)
    seq_samples_map: dict[str, list[FrameSample]] = {}
    seq_dets_map: dict[str, list[list[Detection2D]]] = {}
    all_samples: list[FrameSample] = []
    samples_by_frame: dict[str, FrameSample] = {}

    synth_det_fn = None
    if detections_by_frame is None:
        try:
            from waitlift4d.data.synthetic import generate_synthetic_detections

            synth_det_fn = generate_synthetic_detections
        except Exception:
            synth_det_fn = None

    det_counter = 0
    for seq_id in eval_seqs:
        frames = dataset.get_sequence_samples(seq_id)
        seq_samples_map[seq_id] = frames
        raw_seq_dets: list[list[Detection2D]] = []
        for sample in frames:
            all_samples.append(sample)
            samples_by_frame[sample.frame_id] = sample
            if detections_by_frame is not None:
                raw_seq_dets.append(list(detections_by_frame.get(sample.frame_id, ())))
            elif synth_det_fn is not None and sample.gt_boxes_3d is not None:
                raw_seq_dets.append(list(synth_det_fn(sample, noise_px=2.0, seed=seed + det_counter)))
            else:
                raw_seq_dets.append([])
            det_counter += 1

        if use_tracker:
            seq_dets_map[seq_id] = _assign_tracks_for_sequence(raw_seq_dets)
        else:
            seq_dets_map[seq_id] = raw_seq_dets

    yaml_path = Path(ablations_yaml) if ablations_yaml is not None else None
    use_yaml = yaml_path is not None and yaml_path.is_file()

    table1_rows: list[dict[str, Any]] = []
    kitti_by_mode: dict[str, dict[str, Any]] = {}
    diagnostics_by_mode: dict[str, dict[str, Any]] = {}
    predictions_by_mode: dict[str, dict[str, list[Box3D]]] = {}
    latency_ms_by_mode: dict[str, float] = {}

    for mode in modes:
        if use_yaml and hasattr(WaitLiftConfig, "from_yaml") and yaml_path is not None and Path(yaml_path).is_file():
            cfg = WaitLiftConfig.from_yaml(str(yaml_path), mode)
        else:
            cfg = WaitLiftConfig.from_preset(mode)

        pipeline = WaitLiftPipeline(cfg)
        mode_preds: dict[str, list[Box3D]] = {}
        mode_records: list[Mapping[str, Any]] = []

        t0 = time.perf_counter()
        for seq_id in eval_seqs:
            frames = seq_samples_map[seq_id]
            seq_dets = seq_dets_map[seq_id]
            preds_seq, diag_seq = pipeline.process_sequence(
                frames, seq_dets, vlm_provider=vlm_provider
            )
            for fid, boxes in preds_seq.items():
                mode_preds[str(fid)] = list(boxes)
            if diag_seq:
                mode_records.extend(diag_seq)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_frame = elapsed_ms / max(len(all_samples), 1)

        kitti_res = evaluate_kitti_suite(all_samples, mode_preds)
        diag_res = compute_diagnostics(
            all_samples,
            mode_preds,
            pipeline_records=mode_records,
            window_k=int(getattr(cfg, "window_k", 1)),
        )

        row = _extract_table1_row(mode, resolved_source, kitti_res, diag_res, ms_per_frame)
        table1_rows.append(row)
        kitti_by_mode[mode] = kitti_res
        diagnostics_by_mode[mode] = diag_res
        predictions_by_mode[mode] = mode_preds
        latency_ms_by_mode[mode] = ms_per_frame

    exported_paths: dict[str, Any] = {}
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        t1_paths = export_table1(table1_rows, out_p, resolved_source, split=split)
        exported_paths["table1"] = {k: str(v) for k, v in t1_paths.items()}

        full_json_path = out_p / "ablation_full_metrics.json"
        full_payload = {
            "dataset_source": resolved_source,
            "split": split,
            "train_cal_sequences": train_cal_seqs,
            "test_sequences": test_seqs,
            "num_eval_frames": len(all_samples),
            "table1_rows": table1_rows,
            "latency_ms_by_mode": latency_ms_by_mode,
            "kitti_by_mode": kitti_by_mode,
            "diagnostics_by_mode": diagnostics_by_mode,
        }
        full_json_path.write_text(
            json.dumps(_sanitize_json(full_payload), indent=2),
            encoding="utf-8",
        )
        exported_paths["full_metrics_json"] = str(full_json_path)

        if export_kitti_mode and export_kitti_mode in predictions_by_mode:
            kitti_dir = export_kitti_predictions(
                predictions_by_mode[export_kitti_mode],
                all_samples,
                out_p / f"kitti_preds_{export_kitti_mode}",
            )
            exported_paths["kitti_predictions_dir"] = str(kitti_dir)

    return {
        "dataset_source": resolved_source,
        "split": split,
        "num_eval_frames": len(all_samples),
        "table1_rows": table1_rows,
        "kitti_by_mode": kitti_by_mode,
        "diagnostics_by_mode": diagnostics_by_mode,
        "predictions_by_mode": predictions_by_mode,
        "latency_ms_by_mode": latency_ms_by_mode,
        "samples_by_frame": samples_by_frame,
        "exported_paths": exported_paths,
    }


__all__ = [
    "DEFAULT_ABLATION_MODES",
    "export_table1",
    "export_table2_vlm_comparison",
    "run_ablation_suite",
]
