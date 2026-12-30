"""Cloud VLM API providers using Python stdlib urllib.request only (zero extra SDKs)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from waitlift4d.types import ObjectPrior, canonicalize_label
from waitlift4d.vlm.base import BaseVLMProvider
from waitlift4d.vlm.fallback import DeterministicFallbackProvider

VALID_FACING_HINTS = {"rear", "front", "broadside", "unknown"}

_FACING_SYNONYMS: dict[str, str] = {
    "rear": "rear",
    "back": "rear",
    "away": "rear",
    "facing_away": "rear",
    "facing away": "rear",
    "tail": "rear",
    "front": "front",
    "head": "front",
    "toward": "front",
    "towards": "front",
    "facing_toward": "front",
    "facing toward": "front",
    "oncoming": "front",
    "broadside": "broadside",
    "side": "broadside",
    "sideways": "broadside",
    "lateral": "broadside",
    "crossing": "broadside",
    "profile": "broadside",
    "unknown": "unknown",
    "uncertain": "unknown",
    "oblique": "unknown",
}


def build_vlm_prompt(label_2d: str, radar_stats: dict | None = None) -> str:
    """Build a compact structured-JSON prompt for 3D dimension and facing priors."""
    stats = radar_stats or {}
    compact_stats = {
        k: stats[k]
        for k in ("range_m", "median_vr_abs", "num_points", "aspect_ratio")
        if k in stats
    }
    return (
        "You are an autonomous driving 3D geometry assistant. "
        f"The 2D detector labeled this cropped road object as '{label_2d}'. "
        f"Optional 4D radar summary: {json.dumps(compact_stats, sort_keys=True)}. "
        "Return ONLY a valid JSON object with keys: "
        '"canonical_class" (one of "Car", "Truck", "Pedestrian", "Cyclist", "Other"), '
        '"dims_lwh" ([length_m, width_m, height_m] positive floats in meters), '
        '"facing_hint" (one of "rear", "front", "broadside", "unknown"), '
        '"confidence" (float in [0, 1]), and "reason" (brief string).'
    )


def encode_crop_to_jpeg_base64(
    crop_bgr: np.ndarray | None,
    max_side: int = 384,
    quality: int = 85,
) -> str:
    """Resize and JPEG-encode a BGR image crop into base64 using Pillow (zero cv2 dependency)."""
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    else:
        img = crop_bgr
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            rgb = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] >= 3:
            rgb = img[:, :, :3][:, :, ::-1]
        else:
            rgb = np.zeros((32, 32, 3), dtype=np.uint8)

    pil_img = Image.fromarray(rgb, mode="RGB")
    w, h = pil_img.size
    if max(w, h) > max_side and max(w, h) > 0:
        scale = float(max_side) / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
        pil_img = pil_img.resize((new_w, new_h), resample=resample)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw or markdown-fenced VLM text."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed VLM JSON payload is not an object.")
    return parsed


def _normalize_facing_hint(raw_hint: Any) -> str:
    key = str(raw_hint or "unknown").strip().lower().replace("-", "_")
    if key in _FACING_SYNONYMS:
        return _FACING_SYNONYMS[key]
    for syn, canon in _FACING_SYNONYMS.items():
        if syn in key:
            return canon
    return "unknown"


def _fallback_with_reason(
    fallback: DeterministicFallbackProvider,
    crop_bgr: np.ndarray,
    label_2d: str,
    radar_stats: dict,
    provider_name: str,
    reason: str,
) -> ObjectPrior:
    base = fallback.get_object_prior(crop_bgr, label_2d, radar_stats)
    return ObjectPrior(
        canonical_class=base.canonical_class,
        dims_lwh=base.dims_lwh,
        facing_hint=base.facing_hint,
        confidence=base.confidence,
        provider_name=f"{provider_name}:fallback",
        raw_reason=f"fallback({reason});{base.raw_reason}",
    )


def parse_vlm_json_response(
    response_text: str,
    crop_bgr: np.ndarray,
    label_2d: str,
    radar_stats: dict,
    provider_name: str,
    fallback: DeterministicFallbackProvider,
) -> ObjectPrior:
    """Parse and physically validate a structured VLM JSON response, falling back safely."""
    try:
        data = _extract_json_block(response_text)
        raw_cls = data.get("canonical_class") or data.get("class") or label_2d
        canon = canonicalize_label(str(raw_cls))

        dims_raw = data.get("dims_lwh")
        if not isinstance(dims_raw, (list, tuple)) or len(dims_raw) != 3:
            raise ValueError(f"Invalid dims_lwh: {dims_raw!r}")
        dims_vals = [float(x) for x in dims_raw]
        if not all(np.isfinite(x) and 0.15 <= x <= 25.0 for x in dims_vals):
            raise ValueError(f"Out-of-range dims_lwh: {dims_vals!r}")

        facing = _normalize_facing_hint(data.get("facing_hint", "unknown"))
        if facing not in VALID_FACING_HINTS:
            facing = "unknown"

        conf_raw = float(data.get("confidence", 0.75))
        if not np.isfinite(conf_raw):
            conf_raw = 0.75
        conf = float(np.clip(conf_raw, 0.0, 1.0))

        reason = str(data.get("reason", data.get("raw_reason", ""))).strip()
        return ObjectPrior(
            canonical_class=canon,
            dims_lwh=(dims_vals[0], dims_vals[1], dims_vals[2]),
            facing_hint=facing,
            confidence=conf,
            provider_name=provider_name,
            raw_reason=reason,
        )
    except Exception as exc:
        return _fallback_with_reason(
            fallback=fallback,
            crop_bgr=crop_bgr,
            label_2d=label_2d,
            radar_stats=radar_stats,
            provider_name=provider_name,
            reason=f"parse_error:{type(exc).__name__}",
        )


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("HTTP JSON response is not a JSON object.")
    return data


class OpenAICompatibleProvider(BaseVLMProvider):
    """OpenAI-compatible multimodal chat-completions provider using urllib.request."""

    provider_name: str = "openai_compatible"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 15.0,
        max_tokens: int = 200,
        temperature: float = 0.0,
        max_image_side: int = 384,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.model = str(model)
        self.base_url = str(base_url).rstrip("/")
        self.api_key_env = str(api_key_env)
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.max_image_side = int(max_image_side)
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._fallback = DeterministicFallbackProvider()

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            return _fallback_with_reason(
                self._fallback,
                crop_bgr,
                label_2d,
                radar_stats,
                self.provider_name,
                f"missing_env:{self.api_key_env}",
            )

        try:
            b64_img = encode_crop_to_jpeg_base64(crop_bgr, max_side=self.max_image_side)
            prompt = build_vlm_prompt(label_2d, radar_stats)
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            headers.update(self.extra_headers)

            payload = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
            }
            resp = _post_json(url, payload, headers, timeout_s=self.timeout_s)
            choices = resp.get("choices") or []
            if not choices:
                raise ValueError("Empty choices in OpenAI-compatible response.")
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                )
            return parse_vlm_json_response(
                response_text=str(content),
                crop_bgr=crop_bgr,
                label_2d=label_2d,
                radar_stats=radar_stats,
                provider_name=self.provider_name,
                fallback=self._fallback,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
            return _fallback_with_reason(
                self._fallback,
                crop_bgr,
                label_2d,
                radar_stats,
                self.provider_name,
                f"http_error:{type(exc).__name__}",
            )


class GeminiProvider(BaseVLMProvider):
    """Google Gemini REST API multimodal provider using urllib.request."""

    provider_name: str = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_s: float = 15.0,
        temperature: float = 0.0,
        max_image_side: int = 384,
    ) -> None:
        self.model = str(model)
        self.base_url = str(base_url).rstrip("/")
        self.api_key_env = str(api_key_env)
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_image_side = int(max_image_side)
        self._fallback = DeterministicFallbackProvider()

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        api_key = os.environ.get(self.api_key_env, "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
        if not api_key:
            return _fallback_with_reason(
                self._fallback,
                crop_bgr,
                label_2d,
                radar_stats,
                self.provider_name,
                f"missing_env:{self.api_key_env}",
            )

        try:
            b64_img = encode_crop_to_jpeg_base64(crop_bgr, max_side=self.max_image_side)
            prompt = build_vlm_prompt(label_2d, radar_stats)
            url = f"{self.base_url}/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": b64_img,
                                }
                            },
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": self.temperature,
                    "responseMimeType": "application/json",
                },
            }
            resp = _post_json(url, payload, headers, timeout_s=self.timeout_s)
            candidates = resp.get("candidates") or []
            if not candidates:
                raise ValueError("Empty candidates in Gemini response.")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            return parse_vlm_json_response(
                response_text=text,
                crop_bgr=crop_bgr,
                label_2d=label_2d,
                radar_stats=radar_stats,
                provider_name=self.provider_name,
                fallback=self._fallback,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
            return _fallback_with_reason(
                self._fallback,
                crop_bgr,
                label_2d,
                radar_stats,
                self.provider_name,
                f"http_error:{type(exc).__name__}",
            )


__all__ = [
    "VALID_FACING_HINTS",
    "OpenAICompatibleProvider",
    "GeminiProvider",
    "build_vlm_prompt",
    "encode_crop_to_jpeg_base64",
    "parse_vlm_json_response",
]
