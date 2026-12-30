"""Export zero-3D-label pseudo-labels strictly on TJ4DRadSet `train` split for distillation.

Supports:
- `naive` mode (W1 baseline, unfiltered, DeterministicFallbackProvider)
- `waitlift4d_filtered` mode (W4_plus teacher + optional Decoupled-Dims VLM cache +
  PR-calibrated score threshold comb_score >= 0.25 and n_accum >= 2)

Guarantees zero test-set leakage by restricting exports exclusively to the 33 official
`train` sequences (with deterministic `train_sub` / `val_sub` sequence manifest).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from waitlift4d.data.tj4d import TJ4DDataset  # noqa: E402
from waitlift4d.detection.yolo_world_cache import YOLOWorldCache  # noqa: E402
from waitlift4d.lifting.pipeline import WaitLiftConfig, WaitLiftPipeline  # noqa: E402
from waitlift4d.types import ObjectPrior  # noqa: E402
from waitlift4d.vlm.base import BaseVLMProvider, DecoupledVLMProvider, _compute_cache_key, _dict_to_prior  # noqa: E402
from waitlift4d.vlm.fallback import DeterministicFallbackProvider  # noqa: E402


def _make_bbox_key(label_2d: str, bbox_2d: Any) -> str | None:
    if bbox_2d is None or len(bbox_2d) != 4:
        return None
    x1, y1, x2, y2 = [round(float(v), 1) for v in bbox_2d]
    return f"{str(label_2d).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"


class _OfflineVLMCache(BaseVLMProvider):
    def __init__(self, cache_path: Path, fallback: DeterministicFallbackProvider) -> None:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        self.provider_name = str(payload.get("provider_name", "local_4bit"))
        self._entries = dict(payload.get("entries", {}))
        self._by_frame_bbox = dict(payload.get("by_bbox_key", {}))
        self._by_plain_bbox: dict[str, dict[str, Any]] = {}
        for k, v in self._by_frame_bbox.items():
            if "|" in k:
                _, rest = k.split("|", 1)
                self._by_plain_bbox.setdefault(rest, v)
        self._fallback = fallback
        self.cache_hits = 0
        self.cache_misses = 0

    def get_object_prior(self, crop_bgr: np.ndarray, label_2d: str, radar_stats: dict) -> ObjectPrior:
        bkey = _make_bbox_key(label_2d, radar_stats.get("bbox_2d"))
        fid = radar_stats.get("frame_id")
        if bkey is not None and fid is not None and f"{fid}|{bkey}" in self._by_frame_bbox:
            self.cache_hits += 1
            return _dict_to_prior(self._by_frame_bbox[f"{fid}|{bkey}"])
        if bkey is not None and bkey in self._by_plain_bbox:
            self.cache_hits += 1
            return _dict_to_prior(self._by_plain_bbox[bkey])
        key = _compute_cache_key(self.provider_name, crop_bgr, label_2d, radar_stats)
        if key in self._entries:
            self.cache_hits += 1
            return _dict_to_prior(self._entries[key])
        self.cache_misses += 1
        return self._fallback.get_object_prior(crop_bgr, label_2d, radar_stats)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export zero-3D-label pseudo-labels on TJ4D train split.")
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--det-cache", type=str, required=True)
    parser.add_argument("--mode", type=str, default="W4_plus", choices=["W1", "W3", "W4", "W4_plus", "W5"])
    parser.add_argument("--label-tag", type=str, default="waitlift4d_filtered", choices=["naive", "waitlift4d_filtered"])
    parser.add_argument("--vlm-cache", type=str, default=None)
    parser.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    parser.add_argument("--min-accum-points", type=int, default=2)
    parser.add_argument("--min-comb-score", type=float, default=0.25)
    parser.add_argument("--max-range-m", type=float, default=50.0)
    parser.add_argument("--output-json", type=str, default="outputs/tj4d/student/pseudo_labels_train.json")
    args = parser.parse_args(argv)

    ds = TJ4DDataset(root=Path(args.dataset_root), split="train")
    train_seqs = sorted(ds.get_split_sequences("train"))
    val_sub = [s for i, s in enumerate(train_seqs) if i % 6 == 5]
    train_sub = [s for s in train_seqs if s not in set(val_sub)]

    dets_map = YOLOWorldCache.load(args.det_cache)
    if args.mode == "W4_plus":
        cfg = replace(
            WaitLiftConfig.from_yaml(args.ablations_config, "W4"),
            mode="W4_plus",
            surface_offset_mode="ray_obb",
            use_anisotropic_map=True,
            heading_disambiguate_vtrk=True,
            ego_planar_2d=True,
        )
    else:
        cfg = WaitLiftConfig.from_yaml(args.ablations_config, args.mode)

    pipe = WaitLiftPipeline(cfg)
    fb = DeterministicFallbackProvider()
    cache_prov: _OfflineVLMCache | None = None
    if args.vlm_cache and Path(args.vlm_cache).is_file():
        cache_prov = _OfflineVLMCache(Path(args.vlm_cache), fb)
        provider: BaseVLMProvider = DecoupledVLMProvider(cache_prov, mode="decoupled_dims", anchor_provider=fb)
    else:
        provider = fb

    exported: dict[str, list[dict[str, Any]]] = {}
    total_raw = 0
    total_kept = 0
    for sid in train_seqs:
        samples = ds.get_sequence_samples(sid)
        seq_dets = [list(dets_map.get(s.frame_id, ())) for s in samples]
        preds_seq, _ = pipe.process_sequence(samples, seq_dets, vlm_provider=provider)
        for fid, boxes in preds_seq.items():
            kept = []
            for b in boxes:
                total_raw += 1
                rng = math.hypot(b.center_xyz[0], b.center_xyz[1])
                pt_factor = 1.0 / (1.0 + math.exp(-(b.num_points_accum - 4.0) / 2.5))
                rng_factor = math.exp(-rng / 60.0)
                comb_score = float(b.score * pt_factor * rng_factor)
                if args.label_tag == "waitlift4d_filtered":
                    if b.num_points_accum < args.min_accum_points or comb_score < args.min_comb_score or rng > args.max_range_m:
                        continue
                total_kept += 1
                kept.append(
                    {
                        "center_xyz": [float(v) for v in b.center_xyz],
                        "dims_lwh": [float(v) for v in b.dims_lwh],
                        "yaw_rad": float(b.yaw_rad),
                        "label": str(b.label),
                        "score": float(comb_score if args.label_tag == "waitlift4d_filtered" else b.score),
                        "num_points_accum": int(b.num_points_accum),
                    }
                )
            exported[fid] = kept

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label_tag": args.label_tag,
        "teacher_mode": args.mode,
        "vlm_cache_used": bool(cache_prov is not None),
        "vlm_cache_hits": int(cache_prov.cache_hits) if cache_prov else 0,
        "vlm_cache_misses": int(cache_prov.cache_misses) if cache_prov else 0,
        "split": "train",
        "train_sub_seqs": train_sub,
        "val_sub_seqs": val_sub,
        "total_raw_boxes": total_raw,
        "total_kept_boxes": total_kept,
        "frames": exported,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export_pseudolabels] Wrote {out_path}: kept {total_kept}/{total_raw} boxes "
        f"({len(train_sub)} train_sub, {len(val_sub)} val_sub) "
        f"vlm_hits={payload['vlm_cache_hits']} misses={payload['vlm_cache_misses']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
