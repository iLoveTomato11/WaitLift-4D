"""Unified command-line interface (`waitlift4d`) for EDA, caching, ablation, eval, viz, and VLM subset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.eval.diagnostics import assert_zero_sequence_overlap, compute_diagnostics
from waitlift4d.eval.kitti_metrics import evaluate_kitti_suite, export_kitti_predictions
from waitlift4d.eval.runner import (
    DEFAULT_ABLATION_MODES,
    export_table2_vlm_comparison,
    run_ablation_suite,
)
from waitlift4d.viz.plots import (
    plot_bev_and_projection,
    plot_failure_gallery,
    plot_sparsity_rescue,
    plot_surface_offset_ablation,
)


def _load_dataset(args: argparse.Namespace) -> tuple[BaseRadarCameraDataset, str]:
    if getattr(args, "synthetic", False) or not getattr(args, "dataset_root", None):
        from waitlift4d.data.synthetic import SyntheticRadarCameraDataset

        ds = SyntheticRadarCameraDataset()
        return ds, "Synthetic"
    from waitlift4d.data.tj4d import TJ4DDataset

    ds = TJ4DDataset(root=args.dataset_root)
    return ds, "TJ4DRadSet"


def _load_detections_cache(cache_path: str | Path | None) -> dict[str, list[Any]] | None:
    if not cache_path:
        return None
    p = Path(cache_path)
    if not p.is_file():
        return None
    from waitlift4d.detection.yolo_world_cache import YOLOWorldCache

    return YOLOWorldCache.load(p)


def _load_vlm_provider(vlm_config_path: str | Path | None, provider_override: str | None = None) -> Any:
    cfg: dict[str, Any] = {}
    if vlm_config_path and Path(vlm_config_path).is_file():
        cfg = yaml.safe_load(Path(vlm_config_path).read_text(encoding="utf-8")) or {}
    if provider_override:
        cfg["provider"] = provider_override
    prov_name = str(cfg.get("provider", "deterministic_fallback")).strip().lower().replace("-", "_")
    # Never wrap the 0.05ms in-memory DeterministicFallbackProvider in disk-autosaving cache
    if prov_name in {"deterministic_fallback", "fallback", "deterministic", "none"}:
        cfg["use_cache"] = False
    try:
        from waitlift4d.vlm.base import build_vlm_provider

        return build_vlm_provider(cfg)
    except Exception:
        from waitlift4d.vlm.fallback import DeterministicFallbackProvider

        return DeterministicFallbackProvider()


def _cmd_eda(args: argparse.Namespace) -> int:
    dataset, source = _load_dataset(args)
    train_cal = dataset.get_split_sequences("train_cal")
    test_seqs = dataset.get_split_sequences("test")
    assert_zero_split_leakage(train_cal, test_seqs)
    assert_zero_sequence_overlap(train_cal, test_seqs)

    split = args.split
    eval_seqs = dataset.get_split_sequences(split)
    samples = [s for seq in eval_seqs for s in dataset.get_sequence_samples(seq)]
    has_pose = sum(1 for s in samples if s.ego_pose is not None)
    diag = compute_diagnostics(samples, {})
    sp = diag["sparsity"]

    summary = {
        "dataset_source": source,
        "split": split,
        "num_sequences": len(eval_seqs),
        "num_frames": len(samples),
        "train_cal_sequences": train_cal,
        "test_sequences": test_seqs,
        "frames_with_ego_pose": has_pose,
        "sparsity_overall": sp["overall"],
        "sparsity_per_class": sp["per_class"],
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"eda_{source.lower()}_{split}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[waitlift4d eda] Source={source} | split={split} | frames={len(samples)} | ego_pose={has_pose}/{len(samples)}")
    print(f"[waitlift4d eda] Raw mean pts/GT={sp['overall']['mean_points_raw_box']:.2f} | Raw zero-pt frustum={100.0 * sp['overall']['raw_zero_point_frustum_rate']:.1f}%")
    print(f"[waitlift4d eda] Saved summary -> {out_file}")
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    dataset, source = _load_dataset(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seqs = dataset.get_split_sequences(args.split)
    samples = [s for seq in seqs for s in dataset.get_sequence_samples(seq)]

    from waitlift4d.detection.yolo_world_cache import YOLOWorldCache

    if source == "Synthetic":
        from waitlift4d.data.synthetic import generate_synthetic_detections

        dets_map = {
            s.frame_id: generate_synthetic_detections(s, noise_px=2.0, seed=args.seed + i)
            for i, s in enumerate(samples)
        }
        YOLOWorldCache.save(out_path, dets_map)
        print(f"[waitlift4d cache] Saved synthetic 2D detection cache ({len(dets_map)} frames) -> {out_path}")
        return 0

    cache_runner = YOLOWorldCache(model_name=args.model)
    dets_map = cache_runner.generate_cache(samples, output_path=out_path)
    print(f"[waitlift4d cache] Cached YOLO-World 2D detections ({len(dets_map)} frames) -> {out_path}")
    return 0


def _cmd_ablate(args: argparse.Namespace) -> int:
    dataset, source = _load_dataset(args)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    dets = _load_detections_cache(args.det_cache)
    vlm = _load_vlm_provider(args.vlm_config, args.vlm_provider)

    res = run_ablation_suite(
        dataset=dataset,
        modes=modes,
        split=args.split,
        detections_by_frame=dets,
        vlm_provider=vlm,
        ablations_yaml=args.ablations_config,
        output_dir=args.output_dir,
        export_kitti_mode=args.export_kitti_mode,
        dataset_source=source,
        seed=args.seed,
    )
    print(f"[waitlift4d ablate] Completed {len(modes)} modes on {source} ({args.split}, {res['num_eval_frames']} frames)")
    for row in res["table1_rows"]:
        print(
            f"  {row['mode']:6s} | Car BEV@0.5={row['car_bev_50_05']:5.2f} "
            f"| Broadside |Δd|={row['broadside_med_abs_delta_d_m'] or 0.0:4.2f}m "
            f"| Ped/Cyc ZeroPt={row['vru_zero_point_rate_pct']:5.1f}% "
            f"| TangMOE={row['tangential_moe_veh_deg'] or 0.0:5.1f}° "
            f"| {row['cpu_ms_per_frame']:5.2f} ms/f"
        )
    print(f"[waitlift4d ablate] Table 1 -> {res['exported_paths']['table1']['markdown']}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    dataset, source = _load_dataset(args)
    dets = _load_detections_cache(args.det_cache)
    vlm = _load_vlm_provider(args.vlm_config, args.vlm_provider)

    res = run_ablation_suite(
        dataset=dataset,
        modes=[args.mode],
        split=args.split,
        detections_by_frame=dets,
        vlm_provider=vlm,
        ablations_yaml=args.ablations_config,
        output_dir=args.output_dir,
        export_kitti_mode=args.mode if args.export_kitti else None,
        dataset_source=source,
        seed=args.seed,
    )
    row = res["table1_rows"][0]
    print(
        f"[waitlift4d eval] {args.mode} on {source} ({args.split}): "
        f"Car BEV@0.5={row['car_bev_50_05']:.2f}, mAP BEV-Off(50m)={row['map_bev_50_official']:.2f}, "
        f"mAP BEV-Off(70m)={row['map_bev_70_official']:.2f}, CPU={row['cpu_ms_per_frame']:.2f} ms/f"
    )
    return 0


def _cmd_viz(args: argparse.Namespace) -> int:
    dataset, source = _load_dataset(args)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    dets = _load_detections_cache(args.det_cache)
    vlm = _load_vlm_provider(args.vlm_config, args.vlm_provider)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = run_ablation_suite(
        dataset=dataset,
        modes=modes,
        split=args.split,
        detections_by_frame=dets,
        vlm_provider=vlm,
        ablations_yaml=args.ablations_config,
        output_dir=out_dir,
        dataset_source=source,
        seed=args.seed,
    )

    fig1 = plot_sparsity_rescue(
        res["diagnostics_by_mode"],
        out_dir / "fig1_sparsity_rescue.png",
        dataset_label=source,
    )
    fig2 = plot_surface_offset_ablation(
        res["diagnostics_by_mode"],
        out_dir / "fig2_surface_offset_ablation.png",
        dataset_label=source,
    )

    hero_mode = (
        "W4_plus"
        if "W4_plus" in res["predictions_by_mode"]
        else ("W5" if "W5" in res["predictions_by_mode"] else modes[-1])
    )
    preds_hero = res["predictions_by_mode"][hero_mode]
    samples_map = res["samples_by_frame"]

    # Pick a mid/late frame (after causal warm-up) with the richest predictions & GT boxes
    def _hero_score(fid: str) -> tuple[int, int, int]:
        s = samples_map[fid]
        preds_f = preds_hero.get(fid, ())
        warm = 1 if any(p.effective_k >= 3 or p.num_points_accum > p.num_points_raw for p in preds_f) else 0
        return (warm, len(preds_f), len(s.gt_labels or ()))

    best_fid = max(samples_map.keys(), key=_hero_score)
    fig3 = plot_bev_and_projection(
        samples_map[best_fid],
        preds_hero.get(best_fid, ()),
        out_dir / "fig3_bev_and_projection.png",
        title=f"WaitLift-4D ({hero_mode}, {source}) | Frame {best_fid}",
    )

    failure_buckets = res["diagnostics_by_mode"][hero_mode]["failure_buckets"]
    fig4 = plot_failure_gallery(
        samples_map,
        preds_hero,
        failure_buckets,
        out_dir / "fig4_failure_gallery.png",
        dataset_label=source,
    )

    print(f"[waitlift4d viz] Generated figures in {out_dir}:")
    for p in (fig1, fig2, fig3, fig4):
        print(f"  - {p}")
    return 0


def _cmd_vlm_subset(args: argparse.Namespace) -> int:
    dataset, source = _load_dataset(args)
    dets = _load_detections_cache(args.det_cache)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Apply --max-frames cap if specified by restricting the detection dictionary to the first N frames
    max_frames = getattr(args, "max_frames", None)
    eval_split = args.split
    if max_frames is not None and int(max_frames) > 0:
        cap = int(max_frames)
        selected_ids: list[str] = []
        for sid in dataset.get_split_sequences(eval_split):
            for sample in dataset.get_sequence_samples(sid):
                selected_ids.append(str(sample.frame_id))
                if len(selected_ids) >= cap:
                    break
            if len(selected_ids) >= cap:
                break
        if dets is not None:
            keep_set = set(selected_ids)
            dets = {k: v for k, v in dets.items() if str(k) in keep_set}
        subset_desc = f"{eval_split} split (capped to {len(selected_ids)} frames)"
    else:
        subset_desc = f"{eval_split} split (full)"

    from waitlift4d.vlm.fallback import DeterministicFallbackProvider

    fallback_provider = DeterministicFallbackProvider()
    target_provider = _load_vlm_provider(args.vlm_config, args.vlm_provider)

    providers = [("DeterministicFallback", fallback_provider)]
    target_name = type(target_provider).__name__
    if target_name != "DeterministicFallbackProvider":
        providers.append((target_name, target_provider))
    else:
        providers.append(("DeterministicFallback (Configured)", target_provider))

    rows: list[dict[str, Any]] = []
    for label_name, prov in providers:
        res = run_ablation_suite(
            dataset=dataset,
            modes=["W5"],
            split=eval_split,
            detections_by_frame=dets,
            vlm_provider=prov,
            ablations_yaml=args.ablations_config,
            output_dir=None,
            dataset_source=source,
            seed=args.seed,
        )
        t1 = res["table1_rows"][0]
        preds_w5 = res["predictions_by_mode"]["W5"]
        n_boxes = sum(len(v) for v in preds_w5.values())
        rows.append(
            {
                "provider": label_name,
                "dataset_source": source,
                "num_frames": res["num_eval_frames"],
                "num_boxes": n_boxes,
                "class_match_rate_pct": None,
                "dim_mae_l_m": None,
                "dim_mae_w_m": None,
                "dim_mae_h_m": None,
                "facing_hint_acc_pct": None,
                "map_bev_50_official": t1["map_bev_50_official"],
                "map_3d_50_official": t1["map_3d_50_official"],
                "broadside_med_abs_delta_d_m": t1["broadside_med_abs_delta_d_m"],
                "tangential_moe_veh_deg": t1["tangential_moe_veh_deg"],
            }
        )

    paths = export_table2_vlm_comparison(
        rows,
        out_dir,
        dataset_source=source,
        subset_description=subset_desc,
    )
    print(f"[waitlift4d vlm-subset] Exported Table 2 -> {paths['markdown']}")
    return 0


def _add_common_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--synthetic", action="store_true", help="Use built-in SyntheticRadarCameraDataset.")
    parser.add_argument("--dataset-root", type=str, default=None, help="Path to local TJ4DRadSet root directory.")
    parser.add_argument("--split", type=str, default="test", help="Dataset split ('test', 'train_cal', 'all').")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="waitlift4d",
        description="WaitLift-4D: Short-Horizon Causal Tracklet Densification & Surface-Aware 2D-to-3D 4D Radar Lifting",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # eda
    p_eda = sub.add_parser("eda", help="Run dataset sanity checks, ego-pose probe, and sparsity EDA.")
    _add_common_dataset_args(p_eda)
    p_eda.add_argument("--output-dir", type=str, default="outputs/eda")
    p_eda.set_defaults(func=_cmd_eda)

    # cache
    p_cache = sub.add_parser("cache", help="Generate offline 2D detection JSON cache (YOLO-World FP16 or synthetic).")
    _add_common_dataset_args(p_cache)
    p_cache.add_argument("--model", type=str, default="yolov8s-worldv2.pt")
    p_cache.add_argument("--output", type=str, default="outputs/cache/detections_2d.json")
    p_cache.set_defaults(func=_cmd_cache)

    # ablate
    p_ablate = sub.add_parser("ablate", help="Run controlled W0-W5 ablation suite and export Table 1.")
    _add_common_dataset_args(p_ablate)
    p_ablate.add_argument("--modes", type=str, default=",".join(DEFAULT_ABLATION_MODES))
    p_ablate.add_argument("--det-cache", type=str, default=None)
    p_ablate.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    p_ablate.add_argument("--vlm-config", type=str, default="configs/vlm.yaml")
    p_ablate.add_argument("--vlm-provider", type=str, default=None)
    p_ablate.add_argument("--export-kitti-mode", type=str, default="W4_plus")
    p_ablate.add_argument("--output-dir", type=str, default="outputs/ablations")
    p_ablate.set_defaults(func=_cmd_ablate)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate a single WaitLift-4D mode (default W4_plus).")
    _add_common_dataset_args(p_eval)
    p_eval.add_argument("--mode", type=str, default="W4_plus")
    p_eval.add_argument("--det-cache", type=str, default=None)
    p_eval.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    p_eval.add_argument("--vlm-config", type=str, default="configs/vlm.yaml")
    p_eval.add_argument("--vlm-provider", type=str, default=None)
    p_eval.add_argument("--export-kitti", action="store_true")
    p_eval.add_argument("--output-dir", type=str, default="outputs/eval")
    p_eval.set_defaults(func=_cmd_eval)

    # viz
    p_viz = sub.add_parser("viz", help="Generate all 3 signature figures and the failure gallery.")
    _add_common_dataset_args(p_viz)
    p_viz.add_argument("--modes", type=str, default=",".join(DEFAULT_ABLATION_MODES))
    p_viz.add_argument("--det-cache", type=str, default=None)
    p_viz.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    p_viz.add_argument("--vlm-config", type=str, default="configs/vlm.yaml")
    p_viz.add_argument("--vlm-provider", type=str, default=None)
    p_viz.add_argument("--output-dir", type=str, default="outputs/figures")
    p_viz.set_defaults(func=_cmd_viz)

    # vlm-subset
    p_vlm = sub.add_parser("vlm-subset", help="Run Table 2 Real VLM vs DeterministicFallback comparison subset.")
    _add_common_dataset_args(p_vlm)
    p_vlm.add_argument("--det-cache", type=str, default=None)
    p_vlm.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    p_vlm.add_argument("--vlm-config", type=str, default="configs/vlm.yaml")
    p_vlm.add_argument("--vlm-provider", type=str, default="fallback")
    p_vlm.add_argument("--max-frames", type=int, default=80)
    p_vlm.add_argument("--output-dir", type=str, default="outputs/vlm_subset")
    p_vlm.set_defaults(func=_cmd_vlm_subset)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
