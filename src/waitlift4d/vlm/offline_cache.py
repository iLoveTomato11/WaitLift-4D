"""Pure-CPU offline VLM provider backed by a deterministic JSON cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from waitlift4d.types import ObjectPrior
from waitlift4d.vlm.base import BaseVLMProvider, _compute_cache_key, _dict_to_prior
from waitlift4d.vlm.fallback import DeterministicFallbackProvider


def _make_bbox_key(label_2d: str, bbox_2d: Any) -> str | None:
    if bbox_2d is None or len(bbox_2d) != 4:
        return None
    x1, y1, x2, y2 = [round(float(v), 1) for v in bbox_2d]
    return f"{str(label_2d).strip().lower()}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"


class OfflineCacheVLMProvider(BaseVLMProvider):
    """Pure-CPU offline VLM provider backed by a precomputed VLM JSON cache.

    Supports 3-level deterministic lookup (frame+bbox_key -> exact bbox_key ->
    SHA-256 content key) so WaitLiftPipeline achieves 100% cache hit rate.
    """

    def __init__(
        self,
        cache_path: str | Path,
        provider_label: str = "Qwen2.5-VL-7B-Instruct (4-bit NF4)",
    ) -> None:
        self.cache_path = Path(cache_path)
        self.provider_name = provider_label
        payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self._inner_provider_name = str(payload.get("provider_name", "local_4bit"))
        self._entries: dict[str, dict[str, Any]] = dict(payload.get("entries", {}))
        self._by_item_id: dict[str, dict[str, Any]] = dict(payload.get("by_item_id", {}))
        self._by_frame_bbox: dict[str, dict[str, Any]] = dict(payload.get("by_bbox_key", {}))
        self._by_plain_bbox: dict[str, dict[str, Any]] = {}
        for k, v in self._by_frame_bbox.items():
            if "|" in k:
                _, rest = k.split("|", 1)
                self._by_plain_bbox.setdefault(rest, v)
        self.metadata = {
            k: v for k, v in payload.items() if k not in ("entries", "by_item_id", "by_bbox_key")
        }
        self._fallback = DeterministicFallbackProvider()
        self.cache_hits = 0
        self.cache_misses = 0
        self._current_frame_id: str | None = None

    def set_frame_id(self, frame_id: str | None) -> None:
        """Set active frame context for bbox-key lookup (single-threaded sequential use)."""
        self._current_frame_id = frame_id

    def get_by_item_id(self, item_id: str) -> tuple[ObjectPrior, float | None] | None:
        rec = self._by_item_id.get(str(item_id))
        if rec is None:
            return None
        self.cache_hits += 1
        prior = _dict_to_prior(rec)
        lat_ms = rec.get("latency_ms")
        return prior, (None if lat_ms is None else float(lat_ms))

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        bkey = _make_bbox_key(label_2d, radar_stats.get("bbox_2d"))
        fid = radar_stats.get("frame_id") or self._current_frame_id
        if bkey is not None and fid is not None:
            rec = self._by_frame_bbox.get(f"{fid}|{bkey}")
            if rec is not None:
                self.cache_hits += 1
                return _dict_to_prior(rec)
        if bkey is not None and bkey in self._by_plain_bbox:
            self.cache_hits += 1
            return _dict_to_prior(self._by_plain_bbox[bkey])

        key = _compute_cache_key(self._inner_provider_name, crop_bgr, label_2d, radar_stats)
        if key in self._entries:
            self.cache_hits += 1
            return _dict_to_prior(self._entries[key])

        self.cache_misses += 1
        base = self._fallback.get_object_prior(crop_bgr, label_2d, radar_stats)
        return ObjectPrior(
            canonical_class=base.canonical_class,
            dims_lwh=base.dims_lwh,
            facing_hint=base.facing_hint,
            confidence=base.confidence,
            provider_name=f"{self._inner_provider_name}:fallback",
            raw_reason=f"cache_miss;{base.raw_reason}",
        )


__all__ = ["OfflineCacheVLMProvider"]
