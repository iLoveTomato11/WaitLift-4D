"""Strictly train_cal-only physical hyperparameter calibration for WaitLift-4D.

Enforces zero test-set leakage via assert_zero_split_leakage and
assert_zero_sequence_overlap, sweeps a concise physical grid
(gamma_surf, n0_shrink, turn_residual_threshold) exclusively on the
`train_cal` split, writes a full audit report to
`outputs/tj4d/calibration/train_cal_report.json`, and locks the winning
parameters into `configs/ablations.yaml`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.eval.diagnostics import assert_zero_sequence_overlap, compute_diagnostics
from waitlift4d.eval.kitti_metrics import evaluate_kitti_suite
from waitlift4d.eval.runner import _assign_tracks_for_sequence, _sanitize_json
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline
from waitlift4d.types import Box3D, Detection2D, FrameSample
from waitlift4d.vlm.fallback import DeterministicFallbackProvider

GAMMA_SURF_GRID: tuple[float, ...] = (0.85, 0.92, 1.0)
N0_SHRINK_GRID: tuple[float, ...] = (15.0, 25.0, 40.0)
TURN_RESIDUAL_GRID: tuple[float, ...] = (0.25, 0.35, 0.50)

DEFAULT_GAMMA_SURF = 1.0
DEFAULT_N0_SHRINK = 25.0
DEFAULT_TURN_RESIDUAL = 0.35


def _load_dataset(args: argparse.Namespace) -> tuple[BaseRadarCameraDataset, str]:
    if args.synthetic or not args.dataset_root:
        from waitlift4d.data.synthetic import SyntheticRadarCameraDataset

        return SyntheticRadarCameraDataset(), "Synthetic"
    from waitlift4d.data.tj4d import TJ4DDataset

    return TJ4DDataset(root=args.dataset_root, split="all"), "TJ4DRadSet"


def _load_detections_cache(cache_path: str | Path | None) -> dict[str, list[Detection2D]] | None:
    if not cache_path:
        return None
    p = Path(cache_path)
    if not p.is_file():
        raise FileNotFoundError(f"train_cal detection cache not found: {p}")
    from waitlift4d.detection.yolo_world_cache import YOLOWorldCache

    return YOLOWorldCache.load(p)


def _finite_or_default(val: Any, default: float) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _selection_key(trial: dict[str, Any]) -> tuple[float, ...]:
    """Deterministic lexicographic objective evaluated strictly on train_cal."""
    return (
        round(_finite_or_default(trial["map_bev_50_official"], 0.0), 6),
        round(_finite_or_default(trial["car_bev_50_05"], 0.0), 6),
        round(_finite_or_default(trial["map_3d_50_official"], 0.0), 6),
        round(_finite_or_default(trial["within_1_4m_rate_pct"], 0.0), 6),
        -round(_finite_or_default(trial["broadside_med_abs_delta_d_m"], 99.0), 6),
        # Prefer canonical physical defaults on exact ties
        -abs(float(trial["gamma_surf"]) - DEFAULT_GAMMA_SURF),
        -abs(float(trial["n0_shrink"]) - DEFAULT_N0_SHRINK),
        -abs(float(trial["turn_residual_threshold"]) - DEFAULT_TURN_RESIDUAL),
    )


def _update_ablations_yaml_defaults(
    yaml_path: Path,
    gamma_surf: float,
    n0_shrink: float,
    turn_residual_threshold: float,
    dataset_source: str,
    train_cal_seqs: Sequence[str],
) -> None:
    """Lock calibrated hyperparameters into defaults section of configs/ablations.yaml."""
    text = yaml_path.read_text(encoding="utf-8")

    replacements = {
        "gamma_surf": f"{float(gamma_surf):.4g}",
        "n0_shrink": f"{float(n0_shrink):.4g}",
        "turn_residual_threshold": f"{float(turn_residual_threshold):.4g}",
    }

    # Replace keys only inside the `defaults:` block before `modes:`
    lines = text.splitlines()
    in_defaults = False
    replaced_keys: set[str] = set()
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if re.match(r"^defaults\s*:", stripped):
            in_defaults = True
            new_lines.append(line)
            continue
        if in_defaults and re.match(r"^[A-Za-z0-9_-]+\s*:", line) and not line.startswith(" "):
            in_defaults = False

        if in_defaults:
            matched_key = None
            for k, val_str in replacements.items():
                if re.match(rf"^\s+{re.escape(k)}\s*:", line):
                    indent = line[: len(line) - len(line.lstrip(" "))]
                    new_lines.append(f"{indent}{k}: {val_str}")
                    replaced_keys.add(k)
                    matched_key = k
                    break
            if matched_key is not None:
                continue

        new_lines.append(line)

    if replaced_keys != set(replacements.keys()):
        # Fallback: structured YAML update if any key was missing
        raw = yaml.safe_load(text) or {}
        defaults = raw.setdefault("defaults", {})
        defaults["gamma_surf"] = float(gamma_surf)
        defaults["n0_shrink"] = float(n0_shrink)
        defaults["turn_residual_threshold"] = float(turn_residual_threshold)
        out_text = (
            f"# Falsifiable ablation matrix (W0 -> W5) for WaitLift-4D\n"
            f"# Calibrated strictly on {dataset_source} train_cal sequences ({len(train_cal_seqs)} seqs).\n\n"
            + yaml.safe_dump(raw, sort_keys=False)
        )
    else:
        out_text = "\n".join(new_lines) + "\n"

    yaml_path.write_text(out_text, encoding="utf-8")

    # Verify round-trip parsing through WaitLiftConfig.from_yaml
    verified_cfg = WaitLiftConfig.from_yaml(yaml_path, "W5")
    if (
        abs(verified_cfg.gamma_surf - float(gamma_surf)) > 1e-6
        or abs(verified_cfg.shrinkage_n0 - float(n0_shrink)) > 1e-6
        or abs(verified_cfg.ego_turn_residual_thresh - float(turn_residual_threshold)) > 1e-6
    ):
        raise RuntimeError(
            f"Verification failed after locking {yaml_path}: got "
            f"gamma_surf={verified_cfg.gamma_surf}, shrinkage_n0={verified_cfg.shrinkage_n0}, "
            f"ego_turn_residual_thresh={verified_cfg.ego_turn_residual_thresh}"
        )


def run_train_cal_calibration(
    dataset: BaseRadarCameraDataset,
    dataset_source: str,
    detections_by_frame: dict[str, list[Detection2D]] | None,
    ablations_yaml: Path,
    output_dir: Path,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run grid sweep strictly on train_cal sequences and lock best params."""
    train_cal_seqs = list(dataset.get_split_sequences("train_cal"))
    test_seqs = list(dataset.get_split_sequences("test"))

    # Mandatory zero-leakage assertions before loading any frames
    assert_zero_split_leakage(train_cal_seqs, test_seqs)
    assert_zero_sequence_overlap(train_cal_seqs, test_seqs)
    overlap = sorted(set(train_cal_seqs) & set(test_seqs))
    if overlap:
        raise ValueError(f"Split leakage detected: {overlap}")
    if not train_cal_seqs:
        raise ValueError(f"train_cal split is empty for dataset {dataset_source!r}")

    # Load ONLY train_cal frames into memory once
    t_load0 = time.perf_counter()
    seq_samples_map: dict[str, list[FrameSample]] = {}
    seq_dets_map: dict[str, list[list[Detection2D]]] = {}
    all_train_cal_samples: list[FrameSample] = []

    synth_det_fn = None
    if detections_by_frame is None:
        from waitlift4d.data.synthetic import generate_synthetic_detections

        synth_det_fn = generate_synthetic_detections

    det_counter = 0
    for seq_id in train_cal_seqs:
        frames = dataset.get_sequence_samples(seq_id)
        seq_samples_map[seq_id] = frames
        raw_seq_dets: list[list[Detection2D]] = []
        for sample in frames:
            all_train_cal_samples.append(sample)
            if detections_by_frame is not None:
                raw_seq_dets.append(list(detections_by_frame.get(sample.frame_id, ())))
            elif synth_det_fn is not None and sample.gt_boxes_3d is not None:
                raw_seq_dets.append(list(synth_det_fn(sample, noise_px=2.0, seed=seed + det_counter)))
            else:
                raw_seq_dets.append([])
            det_counter += 1
        seq_dets_map[seq_id] = _assign_tracks_for_sequence(raw_seq_dets)

    load_s = time.perf_counter() - t_load0
    print(
        f"[calibrate] Loaded {len(all_train_cal_samples)} frames across "
        f"{len(train_cal_seqs)} train_cal sequences in {load_s:.1f}s "
        f"(test overlap = {len(overlap)}, verified 0)."
    )

    base_w5_cfg = (
        WaitLiftConfig.from_yaml(ablations_yaml, "W5")
        if ablations_yaml.is_file()
        else WaitLiftConfig.from_preset("W5")
    )
    vlm_provider = DeterministicFallbackProvider()

    grid_combos = list(
        itertools.product(GAMMA_SURF_GRID, N0_SHRINK_GRID, TURN_RESIDUAL_GRID)
    )
    trials: list[dict[str, Any]] = []
    t_sweep0 = time.perf_counter()

    for idx, (gamma_surf, n0_shrink, turn_thresh) in enumerate(grid_combos, start=1):
        cfg = replace(
            base_w5_cfg,
            gamma_surf=float(gamma_surf),
            shrinkage_n0=float(n0_shrink),
            ego_turn_residual_thresh=float(turn_thresh),
        )
        pipeline = WaitLiftPipeline(cfg)
        preds_by_frame: dict[str, list[Box3D]] = {}
        diag_records: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        for seq_id in train_cal_seqs:
            preds_seq, recs_seq = pipeline.process_sequence(
                seq_samples_map[seq_id],
                seq_dets_map[seq_id],
                vlm_provider=vlm_provider,
            )
            preds_by_frame.update(preds_seq)
            diag_records.extend(recs_seq)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_frame = elapsed_ms / max(len(all_train_cal_samples), 1)

        kitti_res = evaluate_kitti_suite(
            all_train_cal_samples,
            preds_by_frame,
            ranges=(50.0,),
            iou_thresholds=(0.50, 0.25),
        )
        diag_res = compute_diagnostics(
            all_train_cal_samples,
            preds_by_frame,
            pipeline_records=diag_records,
            window_k=int(cfg.window_k),
        )

        ov50 = kitti_res["Overall"]["50m"]
        rs50 = kitti_res["Radar-Supported"]["50m"]
        depth = diag_res["depth"]
        ego_motion = diag_res["ego_motion"]

        trial_row: dict[str, Any] = {
            "trial_index": idx,
            "gamma_surf": float(gamma_surf),
            "n0_shrink": float(n0_shrink),
            "turn_residual_threshold": float(turn_thresh),
            "map_bev_50_official": float(ov50["bev"]["official"]["mAP"]),
            "map_3d_50_official": float(ov50["3d"]["official"]["mAP"]),
            "car_bev_50_05": float(ov50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]),
            "car_bev_50_025": float(ov50["bev"]["iou_0.25"]["per_class"]["Car"]["ap_r40"]),
            "car_3d_50_05": float(ov50["3d"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]),
            "radar_sup_car_bev_50_05": float(rs50["bev"]["iou_0.50"]["per_class"]["Car"]["ap_r40"]),
            "rear_med_abs_delta_d_m": depth["rear_front"]["median_abs_delta_d"],
            "broadside_med_abs_delta_d_m": depth["broadside"]["median_abs_delta_d"],
            "within_1_4m_rate_pct": 100.0 * float(depth["overall"]["within_1_4m_rate"]),
            "straight_frames": int(ego_motion["straight"]["num_frames"]),
            "turn_frames": int(ego_motion["turn"]["num_frames"]),
            "straight_car_bev_ap50": float(ego_motion["straight"]["car_bev_ap50"]),
            "turn_car_bev_ap50": float(ego_motion["turn"]["car_bev_ap50"]),
            "cpu_ms_per_frame": float(ms_per_frame),
        }
        trials.append(trial_row)
        print(
            f"  [{idx:2d}/{len(grid_combos)}] gamma={gamma_surf:.2f} n0={n0_shrink:4.1f} "
            f"turn_thr={turn_thresh:.2f} | mAP_BEV50={trial_row['map_bev_50_official']:5.2f} "
            f"| Car_BEV@0.5={trial_row['car_bev_50_05']:5.2f} "
            f"| |Δd|<=1.4m={trial_row['within_1_4m_rate_pct']:5.1f}% "
            f"| turn_f={trial_row['turn_frames']:3d} | {ms_per_frame:4.2f} ms/f"
        )

    sweep_s = time.perf_counter() - t_sweep0
    ranked_trials = sorted(trials, key=_selection_key, reverse=True)
    best_trial = ranked_trials[0]

    default_trial = next(
        (
            t
            for t in trials
            if abs(t["gamma_surf"] - DEFAULT_GAMMA_SURF) < 1e-6
            and abs(t["n0_shrink"] - DEFAULT_N0_SHRINK) < 1e-6
            and abs(t["turn_residual_threshold"] - DEFAULT_TURN_RESIDUAL) < 1e-6
        ),
        None,
    )

    locked_to_yaml = False
    if not dry_run:
        _update_ablations_yaml_defaults(
            yaml_path=ablations_yaml,
            gamma_surf=best_trial["gamma_surf"],
            n0_shrink=best_trial["n0_shrink"],
            turn_residual_threshold=best_trial["turn_residual_threshold"],
            dataset_source=dataset_source,
            train_cal_seqs=train_cal_seqs,
        )
        locked_to_yaml = True

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "train_cal_report.json"

    report: dict[str, Any] = {
        "dataset_source": dataset_source,
        "split_used": "train_cal",
        "zero_leakage_verified": True,
        "train_cal_sequences": train_cal_seqs,
        "test_sequences": test_seqs,
        "overlap_sequences": overlap,
        "num_train_cal_sequences": len(train_cal_seqs),
        "num_train_cal_frames": len(all_train_cal_samples),
        "num_test_sequences_excluded": len(test_seqs),
        "calibration_mode": "W5",
        "grid": {
            "gamma_surf": list(GAMMA_SURF_GRID),
            "n0_shrink": list(N0_SHRINK_GRID),
            "turn_residual_threshold": list(TURN_RESIDUAL_GRID),
        },
        "num_trials": len(trials),
        "sweep_runtime_s": round(sweep_s, 2),
        "selection_criterion": (
            "Maximize train_cal W5 official 50m BEV mAP, tie-breaking by "
            "Car BEV@0.5 (50m), official 50m 3D mAP, |Δd|<=1.4m rate, "
            "lower Broadside median |Δd|, and closeness to physical defaults (1.0, 25.0, 0.35)."
        ),
        "locked_hyperparameters": {
            "gamma_surf": best_trial["gamma_surf"],
            "n0_shrink": best_trial["n0_shrink"],
            "turn_residual_threshold": best_trial["turn_residual_threshold"],
        },
        "best_trial": best_trial,
        "default_baseline_trial": default_trial,
        "ablations_yaml_path": str(ablations_yaml),
        "ablations_yaml_locked": locked_to_yaml,
        "ranked_trials": ranked_trials,
    }
    report_path.write_text(json.dumps(_sanitize_json(report), indent=2), encoding="utf-8")
    print(
        f"[calibrate] Winner on train_cal ({len(all_train_cal_samples)} frames): "
        f"gamma_surf={best_trial['gamma_surf']}, n0_shrink={best_trial['n0_shrink']}, "
        f"turn_residual_threshold={best_trial['turn_residual_threshold']} "
        f"(mAP_BEV50={best_trial['map_bev_50_official']:.2f}, Car_BEV@0.5={best_trial['car_bev_50_05']:.2f})"
    )
    print(f"[calibrate] Report saved -> {report_path} | ablations.yaml locked={locked_to_yaml}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate WaitLift-4D physical hyperparameters strictly on train_cal split."
    )
    parser.add_argument("--synthetic", action="store_true", help="Use SyntheticRadarCameraDataset.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to local TJ4DRadSet root directory (e.g. /path/to/TJ4DRadSet).",
    )
    parser.add_argument(
        "--det-cache",
        type=str,
        default=None,
        help="Path to train_cal 2D detection JSON cache (e.g. outputs/tj4d/cache/detections_train_cal.json).",
    )
    parser.add_argument(
        "--ablations-config",
        type=str,
        default="configs/ablations.yaml",
        help="Path to configs/ablations.yaml to read defaults and lock chosen parameters.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/tj4d/calibration",
        help="Directory to write train_cal_report.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run calibration and save report without modifying configs/ablations.yaml.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args(argv)

    dataset, source = _load_dataset(args)
    dets = _load_detections_cache(args.det_cache)
    run_train_cal_calibration(
        dataset=dataset,
        dataset_source=source,
        detections_by_frame=dets,
        ablations_yaml=Path(args.ablations_config),
        output_dir=Path(args.output_dir),
        dry_run=args.dry_run,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
