"""Generate and save deterministic 2D YOLO-World detection JSON cache.

Supports both pure-CPU `--synthetic` mode (zero GPU/weights required) and
real `--dataset-root` TJ4DRadSet mode (lazy FP16 `yolov8s-worldv2.pt`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

# Ensure src/ layout is importable even before editable install completes
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from waitlift4d.detection.tracker import IoUByteTracker
from waitlift4d.detection.yolo_world_cache import DEFAULT_OPEN_VOCAB_PROMPTS, YOLOWorldCache
from waitlift4d.types import Detection2D, FrameSample


def _build_dataset(
    synthetic: bool,
    dataset_root: str | Path | None,
    split: str,
    seed: int,
) -> tuple[Any, str]:
    if synthetic:
        from waitlift4d.data.synthetic import SyntheticRadarCameraDataset

        try:
            ds = SyntheticRadarCameraDataset(split=split, seed=seed)
        except TypeError:
            try:
                ds = SyntheticRadarCameraDataset(split=split)
            except TypeError:
                ds = SyntheticRadarCameraDataset()
        return ds, getattr(ds, "source_name", "Synthetic")

    if not dataset_root:
        raise ValueError("Specify either --synthetic or --dataset-root <path>.")

    from waitlift4d.data.tj4d import TJ4DDataset

    try:
        ds = TJ4DDataset(root=str(dataset_root), split=split)
    except TypeError:
        ds = TJ4DDataset(str(dataset_root), split=split)
    return ds, getattr(ds, "source_name", "TJ4DRadSet")


def _apply_sequence_tracking(
    dataset: Any,
    detections_by_frame: dict[str, list[Detection2D]],
    split: str,
) -> dict[str, list[Detection2D]]:
    """Run IoUByteTracker independently per sequence so track IDs never leak across sequences."""
    tracked: dict[str, list[Detection2D]] = {}
    tracker = IoUByteTracker()

    seq_ids: list[str]
    try:
        seq_ids = list(dataset.get_split_sequences(split))
    except Exception:
        seq_ids = []

    if seq_ids:
        for seq_id in seq_ids:
            frame_indices = dataset.get_sequence_frames(seq_id)
            seq_dets: dict[str, list[Detection2D]] = {}
            for idx in frame_indices:
                sample: FrameSample = dataset[idx]
                fid = str(sample.frame_id)
                if fid in detections_by_frame:
                    seq_dets[fid] = detections_by_frame[fid]
            if seq_dets:
                seq_tracked = tracker.track_sequence(seq_dets)
                assert isinstance(seq_tracked, dict)
                tracked.update(seq_tracked)
        return tracked

    # Fallback: single sequence order
    result = tracker.track_sequence(detections_by_frame)
    assert isinstance(result, dict)
    return result


def run_cache_generation(
    output_path: str | Path,
    synthetic: bool = False,
    dataset_root: str | Path | None = None,
    split: str = "test",
    model_name: str = "yolov8s-worldv2.pt",
    prompts: list[str] | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    fp16: bool = True,
    max_frames: int | None = None,
    track: bool = False,
    resume: bool = False,
    seed: int = 42,
    dataset: Any | None = None,
) -> dict[str, Any]:
    """Generate deterministic 2D detection JSON cache and return summary statistics."""
    if dataset is not None:
        ds = dataset
        source_name = getattr(ds, "source_name", "Synthetic" if synthetic else type(ds).__name__)
    else:
        ds, source_name = _build_dataset(
            synthetic=synthetic,
            dataset_root=dataset_root,
            split=split,
            seed=seed,
        )

    cache = YOLOWorldCache(
        cache_path=output_path,
        model_name=model_name,
        prompts=prompts or list(DEFAULT_OPEN_VOCAB_PROMPTS),
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        fp16=fp16,
    )

    detector_fn = None
    if synthetic:
        from waitlift4d.data.synthetic import generate_synthetic_detections

        frame_counter = {"i": 0}

        def _synth_det(sample: FrameSample) -> list[Detection2D]:
            cur = frame_counter["i"]
            frame_counter["i"] += 1
            return generate_synthetic_detections(sample, noise_px=2.0, seed=seed + cur)

        detector_fn = _synth_det

    detections_by_frame = cache.generate_from_dataset(
        dataset=ds,
        output_path=output_path,
        detector_fn=detector_fn,
        max_frames=max_frames,
        resume=resume,
        metadata={
            "dataset_source": source_name,
            "split": split,
            "tracked": bool(track),
        },
    )

    if track and detections_by_frame:
        detections_by_frame = _apply_sequence_tracking(ds, detections_by_frame, split=split)
        cache.save(
            detections_by_frame=detections_by_frame,
            path=output_path,
            metadata={
                "dataset_source": source_name,
                "split": split,
                "tracked": True,
            },
        )

    num_boxes = sum(len(v) for v in detections_by_frame.values())
    return {
        "dataset_source": source_name,
        "split": split,
        "num_frames": len(detections_by_frame),
        "num_detections": num_boxes,
        "tracked": bool(track),
        "output_path": str(Path(output_path)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic 2D YOLO-World detection JSON cache for WaitLift-4D."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on SyntheticRadarCameraDataset on pure CPU (no GPU/weights required).",
    )
    mode_group.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to local TJ4DRadSet root directory.",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split (default: test).")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/cache/yolo_world_detections.json",
        help="Output JSON cache file path.",
    )
    parser.add_argument("--model", type=str, default="yolov8s-worldv2.pt", help="YOLO-World weights.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable FP16 inference on GPU.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on frames processed.")
    parser.add_argument(
        "--track",
        action="store_true",
        help="Also run IoUByteTracker per sequence and persist track_id in the cache.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing cache file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic detections.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_cache_generation(
        output_path=args.output,
        synthetic=args.synthetic,
        dataset_root=args.dataset_root,
        split=args.split,
        model_name=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        fp16=not args.no_fp16,
        max_frames=args.max_frames,
        track=args.track,
        resume=args.resume,
        seed=args.seed,
    )
    print(
        f"[cache_yolo_world] source={summary['dataset_source']} split={summary['split']} "
        f"frames={summary['num_frames']} detections={summary['num_detections']} "
        f"tracked={summary['tracked']} -> {summary['output_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
