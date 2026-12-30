"""Lightweight zero-shot CLIP vision-language classifier provider for WaitLift-4D."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from waitlift4d.types import ObjectPrior
from waitlift4d.vlm.base import BaseVLMProvider
from waitlift4d.vlm.fallback import DeterministicFallbackProvider

DEFAULT_CLASS_PROMPTS: dict[str, str] = {
    "Car": "a photo of a car, sedan, SUV, van, or passenger automobile on a road",
    "Truck": "a photo of a truck, bus, lorry, or large commercial vehicle on a road",
    "Cyclist": "a photo of a cyclist riding a bicycle, electric bike, or motorcycle",
    "Pedestrian": "a photo of a pedestrian or person walking on a street",
    "Other": "a photo of a traffic object, barrier, trailer, cart, or other obstacle",
}


class CLIPZeroShotProvider(BaseVLMProvider):
    """Lightweight frozen CLIP (ViT-B/32) zero-shot classifier paired with canonical anchors.

    Provides a fast (~ms/box) lightweight baseline for direct latency-vs-accuracy Pareto
    comparison against 7B VLMs (e.g., Qwen2.5-VL-7B-Instruct).
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str | None = None,
        class_prompts: dict[str, str] | None = None,
        anchor_provider: BaseVLMProvider | None = None,
        closed_set_4class: bool = False,
        prior_weight: float = 0.0,
    ) -> None:
        self.model_name = str(model_name)
        self.provider_name = f"clip:{self.model_name}"
        self.device_override = device
        self.closed_set_4class = bool(closed_set_4class)
        self.prior_weight = float(prior_weight)
        base_prompts = dict(class_prompts or DEFAULT_CLASS_PROMPTS)
        if self.closed_set_4class and class_prompts is None:
            base_prompts.pop("Other", None)
        self.class_prompts = base_prompts
        self.class_names = list(self.class_prompts.keys())
        self.anchor_provider = anchor_provider or DeterministicFallbackProvider()

        self._model: Any = None
        self._preprocess: Any = None
        self._text_features: Any = None
        self._device: str = "cpu"
        self.latencies_ms: list[float] = []

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import clip
        import torch

        if self.device_override is not None:
            self._device = str(self.device_override)
        else:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        model, preprocess = clip.load(self.model_name, device=self._device)
        model.eval()
        tokens = clip.tokenize([self.class_prompts[c] for c in self.class_names]).to(self._device)
        with torch.no_grad():
            text_feat = model.encode_text(tokens)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        self._model = model
        self._preprocess = preprocess
        self._text_features = text_feat

    def classify_batch_probs(self, crops_bgr: list[np.ndarray]) -> tuple[np.ndarray, float]:
        """Batch-classify BGR crops into (softmax_probs [N, C], latency_ms_per_box)."""
        if not crops_bgr:
            return np.zeros((0, len(self.class_names)), dtype=np.float32), 0.0
        import torch

        self._ensure_loaded()
        t0 = time.perf_counter()
        tensors = []
        for crop in crops_bgr:
            arr = np.asarray(crop)
            if arr.ndim == 2:
                rgb = np.stack([arr, arr, arr], axis=-1)
            elif arr.shape[2] >= 3:
                rgb = arr[:, :, :3][:, :, ::-1]
            else:
                rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
            tensors.append(self._preprocess(Image.fromarray(rgb.astype(np.uint8))))
        batch = torch.stack(tensors, dim=0).to(self._device)
        with torch.no_grad():
            img_feat = self._model.encode_image(batch)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            probs = (100.0 * img_feat @ self._text_features.T).softmax(dim=-1).detach().cpu().numpy()
        if self._device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_box_ms = dt_ms / float(len(crops_bgr))
        for _ in crops_bgr:
            self.latencies_ms.append(per_box_ms)
        return probs.astype(np.float32), per_box_ms

    def classify_batch(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float, float]]:
        """Batch-classify BGR crops into (canonical_class, confidence, latency_ms_per_box)."""
        probs, per_box_ms = self.classify_batch_probs(crops_bgr)
        out: list[tuple[str, float, float]] = []
        for row in probs:
            idx = int(np.argmax(row))
            out.append((self.class_names[idx], float(row[idx]), per_box_ms))
        return out

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        probs, lat_ms = self.classify_batch_probs([crop_bgr])
        pv = probs[0].copy()
        fb_orig = self.anchor_provider.get_object_prior(crop_bgr, label_2d, radar_stats)
        if self.prior_weight > 0.0 and fb_orig.canonical_class in self.class_names:
            w = max(0.0, min(1.0, self.prior_weight))
            pv = (1.0 - w) * pv
            pv[self.class_names.index(fb_orig.canonical_class)] += w
        idx = int(np.argmax(pv))
        pred_cls = self.class_names[idx]
        conf = float(pv[idx])
        fb_same = self.anchor_provider.get_object_prior(crop_bgr, pred_cls, radar_stats)
        return ObjectPrior(
            canonical_class=pred_cls,
            dims_lwh=fb_same.dims_lwh,
            facing_hint=fb_orig.facing_hint,
            confidence=conf,
            provider_name=self.provider_name,
            raw_reason=f"clip_zero_shot;{pred_cls}:{conf:.3f};{lat_ms:.2f}ms",
        )

    def unload(self) -> None:
        self._model = None
        self._preprocess = None
        self._text_features = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


__all__ = ["DEFAULT_CLASS_PROMPTS", "CLIPZeroShotProvider"]
