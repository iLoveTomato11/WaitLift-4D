"""Zero-API deterministic open-vocabulary VLM fallback provider (< 0.1 ms/box)."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from waitlift4d.types import ObjectPrior, canonicalize_label
from waitlift4d.vlm.base import BaseVLMProvider

# Fine-grained open-vocabulary dimension priors: normalized label -> (canonical_class, (l, w, h) in meters)
# Canonical classes are strictly aligned with waitlift4d.types.canonicalize_label().
FINE_GRAINED_DIM_TABLE: dict[str, tuple[str, tuple[float, float, float]]] = {
    # Cars & passenger vehicles
    "car": ("Car", (4.35, 1.84, 1.54)),
    "sedan": ("Car", (4.50, 1.82, 1.48)),
    "hatchback": ("Car", (4.05, 1.78, 1.50)),
    "compact car": ("Car", (3.90, 1.74, 1.48)),
    "coupe": ("Car", (4.40, 1.86, 1.36)),
    "sports car": ("Car", (4.40, 1.92, 1.28)),
    "wagon": ("Car", (4.70, 1.84, 1.50)),
    "suv": ("Car", (4.68, 1.92, 1.72)),
    "crossover": ("Car", (4.45, 1.85, 1.62)),
    "jeep": ("Car", (4.60, 1.90, 1.82)),
    "mpv": ("Car", (4.85, 1.90, 1.78)),
    "minivan": ("Car", (4.95, 1.92, 1.80)),
    "van": ("Car", (5.15, 2.02, 2.15)),
    "taxi": ("Car", (4.50, 1.82, 1.54)),
    "cab": ("Car", (4.50, 1.82, 1.54)),
    "police car": ("Car", (4.70, 1.88, 1.62)),
    "automobile": ("Car", (4.35, 1.84, 1.54)),
    "vehicle": ("Car", (4.40, 1.85, 1.58)),
    # Trucks, buses & heavy vehicles
    "truck": ("Truck", (7.50, 2.50, 3.10)),
    "pickup": ("Truck", (5.35, 1.98, 1.86)),
    "pickup truck": ("Truck", (5.35, 1.98, 1.86)),
    "box truck": ("Truck", (6.80, 2.40, 2.95)),
    "delivery truck": ("Truck", (6.50, 2.35, 2.85)),
    "lorry": ("Truck", (7.60, 2.50, 3.15)),
    "semi": ("Truck", (12.00, 2.55, 3.60)),
    "semi truck": ("Truck", (12.00, 2.55, 3.60)),
    "tractor": ("Truck", (6.20, 2.50, 3.20)),
    "trailer": ("Truck", (11.50, 2.55, 3.55)),
    "tanker": ("Truck", (9.80, 2.55, 3.40)),
    "bus": ("Truck", (11.20, 2.55, 3.20)),
    "coach": ("Truck", (11.80, 2.55, 3.45)),
    "minibus": ("Truck", (6.50, 2.25, 2.65)),
    "tram": ("Truck", (14.00, 2.60, 3.50)),
    "heavy vehicle": ("Truck", (8.20, 2.52, 3.20)),
    "construction vehicle": ("Truck", (7.80, 2.60, 3.20)),
    "engineering vehicle": ("Truck", (7.60, 2.55, 3.15)),
    "fire engine": ("Truck", (8.40, 2.50, 3.25)),
    "ambulance": ("Truck", (5.90, 2.20, 2.65)),
    # Pedestrians
    "pedestrian": ("Pedestrian", (0.75, 0.70, 1.72)),
    "person": ("Pedestrian", (0.75, 0.70, 1.72)),
    "human": ("Pedestrian", (0.75, 0.70, 1.72)),
    "walker": ("Pedestrian", (0.75, 0.70, 1.72)),
    "man": ("Pedestrian", (0.78, 0.72, 1.75)),
    "woman": ("Pedestrian", (0.72, 0.68, 1.65)),
    "child": ("Pedestrian", (0.60, 0.55, 1.25)),
    "people": ("Pedestrian", (0.85, 0.80, 1.70)),
    # Cyclists & two-wheelers
    "cyclist": ("Cyclist", (1.80, 0.75, 1.65)),
    "bicyclist": ("Cyclist", (1.80, 0.75, 1.65)),
    "bicycle": ("Cyclist", (1.75, 0.68, 1.35)),
    "bike": ("Cyclist", (1.80, 0.75, 1.60)),
    "e bike": ("Cyclist", (1.82, 0.75, 1.62)),
    "ebike": ("Cyclist", (1.82, 0.75, 1.62)),
    "electric scooter": ("Cyclist", (1.65, 0.70, 1.55)),
    "scooter": ("Cyclist", (1.75, 0.74, 1.55)),
    "moped": ("Cyclist", (1.88, 0.78, 1.58)),
    "motorcycle": ("Cyclist", (2.10, 0.85, 1.58)),
    "motorbike": ("Cyclist", (2.10, 0.85, 1.58)),
    "motorcyclist": ("Cyclist", (2.10, 0.85, 1.65)),
    "tricycle": ("Cyclist", (2.40, 1.15, 1.68)),
    "rider": ("Cyclist", (1.85, 0.78, 1.65)),
    # Open-vocab static / long-tail obstacles
    "traffic cone": ("Other", (0.45, 0.45, 0.75)),
    "cone": ("Other", (0.45, 0.45, 0.75)),
    "barrier": ("Other", (1.60, 0.55, 1.00)),
    "barricade": ("Other", (1.80, 0.60, 1.05)),
    "bollard": ("Other", (0.35, 0.35, 0.90)),
    "shopping cart": ("Other", (1.05, 0.60, 1.05)),
    "stroller": ("Other", (1.05, 0.65, 1.15)),
    "wheelchair": ("Other", (1.10, 0.72, 1.35)),
    "trash bin": ("Other", (1.10, 0.85, 1.20)),
    "dumpster": ("Other", (1.80, 1.25, 1.40)),
    "dog": ("Other", (0.95, 0.45, 0.70)),
    "other": ("Other", (2.00, 1.20, 1.50)),
}

CANONICAL_DEFAULT_DIMS: dict[str, tuple[float, float, float]] = {
    "Car": (4.35, 1.84, 1.54),
    "Truck": (7.50, 2.50, 3.10),
    "Pedestrian": (0.75, 0.70, 1.72),
    "Cyclist": (1.80, 0.75, 1.65),
    "Other": (2.00, 1.20, 1.50),
}


def _normalize_label(raw: str) -> str:
    return " ".join(str(raw or "").strip().lower().replace("_", " ").replace("-", " ").split())


def _extract_aspect_ratio(crop_bgr: np.ndarray | None, radar_stats: Mapping | None) -> float | None:
    """Compute width/height aspect ratio from crop shape or bbox_2d in radar_stats."""
    if crop_bgr is not None and isinstance(crop_bgr, np.ndarray) and crop_bgr.ndim >= 2:
        h, w = int(crop_bgr.shape[0]), int(crop_bgr.shape[1])
        if h > 0 and w > 0:
            return float(w) / float(h)

    if radar_stats:
        bbox = radar_stats.get("bbox_2d") or radar_stats.get("bbox_xyxy")
        if bbox is not None and len(bbox) == 4:
            w = float(bbox[2]) - float(bbox[0])
            h = float(bbox[3]) - float(bbox[1])
            if h > 1e-6 and w > 1e-6:
                return w / h
        ar = radar_stats.get("aspect_ratio")
        if ar is not None and float(ar) > 0.0:
            return float(ar)
    return None


def _extract_median_vr(radar_stats: Mapping | None) -> float | None:
    if not radar_stats:
        return None
    for key in ("median_vr_abs", "vr_abs_median", "median_vr", "v_r_abs", "vr"):
        val = radar_stats.get(key)
        if val is not None:
            fval = float(val)
            if np.isfinite(fval):
                return fval
    return None


class DeterministicFallbackProvider(BaseVLMProvider):
    """Zero-API, <0.1 ms/box deterministic semantic & geometric prior provider.

    Uses a fine-grained open-vocabulary dimension table paired with a 2D bbox
    aspect-ratio + optional Doppler sign heuristic for `facing_hint`.
    """

    provider_name: str = "deterministic_fallback"

    def __init__(
        self,
        custom_priors: Mapping[str, tuple[str, tuple[float, float, float]]] | None = None,
    ) -> None:
        self._table: dict[str, tuple[str, tuple[float, float, float]]] = dict(FINE_GRAINED_DIM_TABLE)
        if custom_priors:
            for k, v in custom_priors.items():
                norm_k = _normalize_label(k)
                canon = canonicalize_label(v[0])
                dims = (float(v[1][0]), float(v[1][1]), float(v[1][2]))
                self._table[norm_k] = (canon, dims)
        # Pre-sort keys by descending length for deterministic longest-substring fallback
        self._sorted_keys = sorted(self._table.keys(), key=lambda s: (-len(s), s))

    def _lookup_class_and_dims(self, label_2d: str) -> tuple[str, tuple[float, float, float], str, float]:
        norm = _normalize_label(label_2d)
        if norm in self._table:
            canon, dims = self._table[norm]
            return canon, dims, f"exact:{norm}", 0.85

        for key in self._sorted_keys:
            if key and key in norm:
                canon, dims = self._table[key]
                return canon, dims, f"substr:{key}", 0.78

        canon = canonicalize_label(label_2d)
        dims = CANONICAL_DEFAULT_DIMS.get(canon, CANONICAL_DEFAULT_DIMS["Other"])
        return canon, dims, f"canonical:{canon}", 0.65

    @staticmethod
    def _estimate_facing_hint(
        canonical_class: str,
        aspect_ratio: float | None,
        median_vr: float | None,
    ) -> tuple[str, str]:
        """Estimate coarse facing hint from 2D aspect ratio (w/h) and optional radial velocity."""
        if canonical_class in {"Pedestrian", "Other"} or aspect_ratio is None:
            return "unknown", "aspect=na"

        if canonical_class == "Car":
            broadside_th, end_on_th = 1.55, 1.25
        elif canonical_class == "Truck":
            broadside_th, end_on_th = 1.65, 1.30
        elif canonical_class == "Cyclist":
            broadside_th, end_on_th = 1.15, 0.72
        else:
            return "unknown", f"aspect={aspect_ratio:.2f}"

        if aspect_ratio >= broadside_th:
            return "broadside", f"aspect={aspect_ratio:.2f}>={broadside_th:.2f}"

        if aspect_ratio <= end_on_th:
            if median_vr is not None and median_vr <= -1.0:
                return "front", f"aspect={aspect_ratio:.2f}<=end_on,vr={median_vr:.2f}"
            if median_vr is not None and median_vr >= 0.5:
                return "rear", f"aspect={aspect_ratio:.2f}<=end_on,vr={median_vr:.2f}"
            return "rear", f"aspect={aspect_ratio:.2f}<=end_on,default_rear"

        return "unknown", f"aspect={aspect_ratio:.2f}_ambiguous"

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        canon, dims, match_reason, base_conf = self._lookup_class_and_dims(label_2d)
        aspect = _extract_aspect_ratio(crop_bgr, radar_stats)
        median_vr = _extract_median_vr(radar_stats)
        facing_hint, face_reason = self._estimate_facing_hint(canon, aspect, median_vr)

        conf = base_conf if facing_hint != "unknown" else max(0.50, base_conf - 0.10)
        return ObjectPrior(
            canonical_class=canon,
            dims_lwh=dims,
            facing_hint=facing_hint,
            confidence=round(float(conf), 4),
            provider_name=self.provider_name,
            raw_reason=f"{match_reason};{face_reason}",
        )


__all__ = [
    "CANONICAL_DEFAULT_DIMS",
    "FINE_GRAINED_DIM_TABLE",
    "DeterministicFallbackProvider",
]
