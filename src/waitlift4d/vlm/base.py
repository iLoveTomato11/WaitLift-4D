"""Abstract VLM provider interface, deterministic disk cache, and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from waitlift4d.types import ObjectPrior

VLM_CACHE_SCHEMA_VERSION = "1.0"


class BaseVLMProvider(ABC):
    """Unified pluggable semantic & geometric prior interface for WaitLift-4D."""

    provider_name: str = "base"

    @abstractmethod
    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        """Estimate canonical class, 3D dimensions (l, w, h), and facing hint."""

    def unload(self) -> None:
        """Release any GPU/model resources held by the provider (no-op by default)."""


def _canonicalize_for_hash(obj: Any) -> Any:
    """Convert nested structures into deterministic JSON-serializable primitives."""
    if isinstance(obj, dict):
        return {
            str(k): _canonicalize_for_hash(v)
            for k, v in sorted(obj.items(), key=lambda item: str(item[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_hash(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _canonicalize_for_hash(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else round(val, 4)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    return str(obj)


def _compute_cache_key(
    provider_name: str,
    crop_bgr: np.ndarray | None,
    label_2d: str,
    radar_stats: dict | None,
) -> str:
    """Compute a deterministic SHA-256 key from provider, crop bytes, label, and radar stats."""
    hasher = hashlib.sha256()
    hasher.update(str(provider_name).encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(label_2d).strip().lower().encode("utf-8"))
    hasher.update(b"\x00")

    if crop_bgr is not None:
        arr = np.ascontiguousarray(crop_bgr)
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(arr.tobytes())
    else:
        hasher.update(b"none")

    hasher.update(b"\x00")
    stats_payload = _canonicalize_for_hash(radar_stats or {})
    hasher.update(json.dumps(stats_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return hasher.hexdigest()


def _prior_to_dict(prior: ObjectPrior) -> dict[str, Any]:
    return {
        "canonical_class": str(prior.canonical_class),
        "confidence": round(float(prior.confidence), 6),
        "dims_lwh": [
            round(float(prior.dims_lwh[0]), 4),
            round(float(prior.dims_lwh[1]), 4),
            round(float(prior.dims_lwh[2]), 4),
        ],
        "facing_hint": str(prior.facing_hint),
        "provider_name": str(prior.provider_name),
        "raw_reason": str(prior.raw_reason),
    }


def _dict_to_prior(data: dict[str, Any]) -> ObjectPrior:
    dims = data["dims_lwh"]
    return ObjectPrior(
        canonical_class=str(data["canonical_class"]),
        dims_lwh=(float(dims[0]), float(dims[1]), float(dims[2])),
        facing_hint=str(data["facing_hint"]),
        confidence=float(data["confidence"]),
        provider_name=str(data["provider_name"]),
        raw_reason=str(data.get("raw_reason", "")),
    )


class CachedVLMProvider(BaseVLMProvider):
    """Deterministic disk-backed JSON cache wrapper for any BaseVLMProvider."""

    def __init__(
        self,
        provider: BaseVLMProvider,
        cache_path: str | Path | None = None,
        autosave: bool = True,
        cache_fallbacks: bool = False,
    ) -> None:
        self.provider = provider
        self.provider_name = f"cached:{provider.provider_name}"
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.autosave = bool(autosave)
        self.cache_fallbacks = bool(cache_fallbacks)

        self._entries: dict[str, dict[str, Any]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

        if self.cache_path is not None and self.cache_path.exists():
            self.load(self.cache_path)

    def __len__(self) -> int:
        return len(self._entries)

    def load(self, path: str | Path | None = None) -> int:
        """Load cached priors from a deterministic JSON file."""
        target = Path(path) if path is not None else self.cache_path
        if target is None or not target.exists():
            return 0
        with target.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict) and "entries" in payload and isinstance(payload["entries"], dict):
            self._entries = dict(payload["entries"])
        elif isinstance(payload, dict):
            self._entries = dict(payload)
        else:
            raise ValueError(f"Invalid VLM cache format in {target}")
        self.cache_path = target
        return len(self._entries)

    def save(self, path: str | Path | None = None) -> Path | None:
        """Persist cache entries to disk with deterministic sorted JSON keys."""
        target = Path(path) if path is not None else self.cache_path
        if target is None:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entries": {k: self._entries[k] for k in sorted(self._entries.keys())},
            "provider_name": self.provider.provider_name,
            "schema_version": VLM_CACHE_SCHEMA_VERSION,
        }
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.cache_path = target
        return target

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        key = _compute_cache_key(self.provider.provider_name, crop_bgr, label_2d, radar_stats)
        if key in self._entries:
            self.cache_hits += 1
            return _dict_to_prior(self._entries[key])

        self.cache_misses += 1
        prior = self.provider.get_object_prior(crop_bgr, label_2d, radar_stats)
        is_fallback = ":fallback" in str(prior.provider_name)
        if not is_fallback or self.cache_fallbacks:
            self._entries[key] = _prior_to_dict(prior)
            if self.autosave and self.cache_path is not None:
                self.save()
        return prior

    def unload(self) -> None:
        if self.cache_path is not None:
            self.save()
        self.provider.unload()


def _load_yaml_dict(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in VLM YAML config {path}, got {type(data).__name__}")
    return data


def build_vlm_provider(cfg: dict[str, Any] | str | Path | None = None) -> BaseVLMProvider:
    """Construct a VLM provider from a config dictionary or YAML path.

    Supported provider names:
    - `deterministic_fallback` / `fallback` / `deterministic` (default, 0 API keys)
    - `openai` / `openai_compatible` / `openai_compat`
    - `gemini` / `google_gemini`
    - `local_4bit` / `local_vlm` / `local`

    Optional disk caching is enabled when `cache_path` (or `cache.enabled=True`
    with `cache.path`) is provided in `cfg`.
    """
    from waitlift4d.vlm.api_providers import GeminiProvider, OpenAICompatibleProvider
    from waitlift4d.vlm.fallback import DeterministicFallbackProvider
    from waitlift4d.vlm.local_vlm import Local4BitProvider

    if cfg is None:
        config: dict[str, Any] = {}
    elif isinstance(cfg, (str, Path)):
        config = _load_yaml_dict(cfg)
    elif isinstance(cfg, dict):
        config = dict(cfg)
    else:
        raise TypeError(f"Unsupported cfg type for build_vlm_provider: {type(cfg).__name__}")

    # Support nested {"vlm": {...}} YAML structure as well as flat dict
    if "vlm" in config and isinstance(config["vlm"], dict) and "provider" not in config:
        config = dict(config["vlm"])

    raw_name = (
        config.get("provider")
        or config.get("backend")
        or config.get("type")
        or "deterministic_fallback"
    )
    name = str(raw_name).strip().lower().replace("-", "_")

    # Allow provider-specific nested section (e.g. config["providers"]["openai"] or config["openai"])
    alias_sections: dict[str, tuple[str, ...]] = {
        "deterministic_fallback": ("deterministic_fallback", "fallback", "deterministic"),
        "fallback": ("fallback", "deterministic_fallback", "deterministic"),
        "deterministic": ("deterministic", "fallback", "deterministic_fallback"),
        "openai": ("openai", "openai_compatible", "openai_compat"),
        "openai_compatible": ("openai_compatible", "openai", "openai_compat"),
        "openai_compat": ("openai_compat", "openai", "openai_compatible"),
        "gemini": ("gemini", "google_gemini"),
        "google_gemini": ("google_gemini", "gemini"),
        "local_4bit": ("local_4bit", "local_vlm", "local"),
        "local_vlm": ("local_vlm", "local_4bit", "local"),
        "local": ("local", "local_4bit", "local_vlm"),
    }
    section_candidates = alias_sections.get(name, (str(raw_name), name))

    sub_cfg: dict[str, Any] = {}
    providers_section = config.get("providers")
    if isinstance(providers_section, dict):
        for candidate in section_candidates:
            if candidate in providers_section and isinstance(providers_section[candidate], dict):
                sub_cfg.update(providers_section[candidate])
                break
    for candidate in section_candidates:
        if candidate in config and isinstance(config[candidate], dict):
            sub_cfg.update(config[candidate])
            break

    # Merge top-level params with nested provider-specific params (nested wins)
    reserved_keys = {
        "provider",
        "backend",
        "type",
        "providers",
        "cache",
        "cache_path",
        "cache_dir",
        "use_cache",
        "autosave",
        "vlm",
        "fallback",
        "deterministic_fallback",
        "openai",
        "openai_compatible",
        "gemini",
        "local_4bit",
        "local_vlm",
    }
    merged = {k: v for k, v in config.items() if k not in reserved_keys}
    merged.update(sub_cfg)

    provider: BaseVLMProvider
    if name in {"deterministic_fallback", "fallback", "deterministic", "none"}:
        custom_priors = merged.get("custom_priors")
        priors_lwh = merged.get("priors_lwh")
        if priors_lwh and isinstance(priors_lwh, dict):
            custom_priors = dict(custom_priors or {})
            for cls_name, dims in priors_lwh.items():
                if isinstance(dims, (list, tuple)) and len(dims) == 3:
                    custom_priors[str(cls_name)] = (
                        str(cls_name),
                        (float(dims[0]), float(dims[1]), float(dims[2])),
                    )
        provider = DeterministicFallbackProvider(
            custom_priors=custom_priors,
        )
    elif name in {"openai", "openai_compatible", "openai_compat"}:
        provider = OpenAICompatibleProvider(
            model=str(merged.get("model", "gpt-4o-mini")),
            base_url=str(merged.get("base_url", "https://api.openai.com/v1")),
            api_key_env=str(merged.get("api_key_env", "OPENAI_API_KEY")),
            timeout_s=float(merged.get("timeout_s", 15.0)),
            max_tokens=int(merged.get("max_tokens", 200)),
            temperature=float(merged.get("temperature", 0.0)),
            max_image_side=int(merged.get("max_image_side", 384)),
            extra_headers=merged.get("extra_headers"),
        )
    elif name in {"gemini", "google_gemini"}:
        provider = GeminiProvider(
            model=str(merged.get("model", "gemini-2.0-flash")),
            base_url=str(merged.get("base_url", "https://generativelanguage.googleapis.com/v1beta")),
            api_key_env=str(merged.get("api_key_env", "GEMINI_API_KEY")),
            timeout_s=float(merged.get("timeout_s", 15.0)),
            temperature=float(merged.get("temperature", 0.0)),
            max_image_side=int(merged.get("max_image_side", 384)),
        )
    elif name in {"local_4bit", "local_vlm", "local", "qwen2.5_vl", "qwen2_5_vl"}:
        load_in_4bit = merged.get("load_in_4bit", merged.get("quantize_4bit", True))
        provider = Local4BitProvider(
            model_id=str(merged.get("model_id", merged.get("model", "Qwen/Qwen2.5-VL-3B-Instruct"))),
            load_in_4bit=bool(load_in_4bit),
            max_vram_gb=float(merged.get("max_vram_gb", 10.0)),
            max_new_tokens=int(merged.get("max_new_tokens", 160)),
            device=merged.get("device"),
            runner=merged.get("runner"),
        )
    elif name in {"clip", "clip_zero_shot"}:
        from waitlift4d.vlm.clip_provider import CLIPZeroShotProvider

        provider = CLIPZeroShotProvider(
            model_name=str(merged.get("model_name", merged.get("model", "ViT-B/32"))),
            device=merged.get("device"),
            class_prompts=merged.get("class_prompts"),
            closed_set_4class=bool(merged.get("closed_set_4class", False)),
            prior_weight=float(merged.get("prior_weight", 0.0)),
        )
    else:
        raise ValueError(
            f"Unknown VLM provider {raw_name!r}. Expected one of: "
            "deterministic_fallback, openai_compatible, gemini, local_4bit, clip."
        )

    # Optional deterministic disk cache wrapping (supports cache_path, use_cache+cache_dir, or cache dict)
    cache_cfg = config.get("cache")
    cache_path = config.get("cache_path")
    cache_dir = config.get("cache_dir")
    use_cache_flag = config.get("use_cache")
    cache_enabled = bool(cache_path)
    autosave = bool(config.get("autosave", True))

    if use_cache_flag is not None:
        cache_enabled = bool(use_cache_flag)
        if cache_enabled and cache_path is None and cache_dir:
            cache_path = str(Path(cache_dir) / f"{provider.provider_name}_priors.json")

    if isinstance(cache_cfg, dict):
        if cache_cfg.get("enabled", False):
            cache_enabled = True
            cache_path = cache_cfg.get("path", cache_cfg.get("cache_path", cache_path))
            autosave = bool(cache_cfg.get("autosave", autosave))
        elif "enabled" in cache_cfg and not cache_cfg["enabled"]:
            cache_enabled = False

    if cache_enabled:
        provider = CachedVLMProvider(provider=provider, cache_path=cache_path, autosave=autosave)

    decouple_mode = config.get("decouple_mode")
    if decouple_mode:
        mode_norm = str(decouple_mode).strip().lower()
        if mode_norm in {"decoupled_dims", "decoupled_facing", "decoupled_class"}:
            provider = DecoupledVLMProvider(vlm_provider=provider, mode=mode_norm)
    return provider


class DecoupledVLMProvider(BaseVLMProvider):
    """Factorized wrapper decoupling VLM semantics/facing from statistical metric dims.

    Modes:
    - ``"full"``: pass through the underlying VLM prior unchanged.
    - ``"decoupled_dims"``: keep VLM ``canonical_class`` and ``facing_hint``, but
      replace metric ``dims_lwh`` with statistical canonical anchor dimensions.
    - ``"decoupled_facing"``: keep statistical ``canonical_class`` and ``dims_lwh``
      from ``anchor_provider``, adopting only VLM ``facing_hint``.
    - ``"decoupled_class"``: keep VLM ``canonical_class`` (with its corresponding
      canonical anchor ``dims_lwh``), and keep statistical ``facing_hint`` from
      ``anchor_provider``.
    """

    VALID_MODES: tuple[str, ...] = ("full", "decoupled_dims", "decoupled_facing", "decoupled_class")

    def __init__(
        self,
        vlm_provider: BaseVLMProvider,
        mode: str = "decoupled_dims",
        anchor_provider: BaseVLMProvider | None = None,
    ) -> None:
        mode_norm = str(mode).strip().lower()
        if mode_norm not in self.VALID_MODES:
            raise ValueError(
                f"Invalid DecoupledVLMProvider mode {mode!r}. Expected one of {self.VALID_MODES}."
            )
        self.vlm_provider = vlm_provider
        self.mode = mode_norm
        if anchor_provider is None:
            from waitlift4d.vlm.fallback import DeterministicFallbackProvider

            anchor_provider = DeterministicFallbackProvider()
        self.anchor_provider = anchor_provider
        self.provider_name = f"{vlm_provider.provider_name}:{mode_norm}"

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        vlm_prior = self.vlm_provider.get_object_prior(crop_bgr, label_2d, radar_stats)
        if self.mode == "full":
            return vlm_prior

        fb_prior = self.anchor_provider.get_object_prior(crop_bgr, label_2d, radar_stats)
        is_fallback = ":fallback" in str(vlm_prior.provider_name)
        suffix = ":fallback" if is_fallback else ""

        if self.mode == "decoupled_dims":
            if vlm_prior.canonical_class == fb_prior.canonical_class:
                dims = fb_prior.dims_lwh
            else:
                dims = self.anchor_provider.get_object_prior(
                    crop_bgr, vlm_prior.canonical_class, radar_stats
                ).dims_lwh
            return ObjectPrior(
                canonical_class=vlm_prior.canonical_class,
                dims_lwh=dims,
                facing_hint=vlm_prior.facing_hint,
                confidence=vlm_prior.confidence,
                provider_name=f"{self.provider_name}{suffix}",
                raw_reason=f"decoupled_dims;{vlm_prior.raw_reason}",
            )

        if self.mode == "decoupled_class":
            if vlm_prior.canonical_class == fb_prior.canonical_class:
                dims = fb_prior.dims_lwh
            else:
                dims = self.anchor_provider.get_object_prior(
                    crop_bgr, vlm_prior.canonical_class, radar_stats
                ).dims_lwh
            return ObjectPrior(
                canonical_class=vlm_prior.canonical_class,
                dims_lwh=dims,
                facing_hint=fb_prior.facing_hint,
                confidence=vlm_prior.confidence,
                provider_name=f"{self.provider_name}{suffix}",
                raw_reason=f"decoupled_class;{vlm_prior.raw_reason}",
            )

        # mode == "decoupled_facing"
        return ObjectPrior(
            canonical_class=fb_prior.canonical_class,
            dims_lwh=fb_prior.dims_lwh,
            facing_hint=vlm_prior.facing_hint,
            confidence=vlm_prior.confidence,
            provider_name=f"{self.provider_name}{suffix}",
            raw_reason=f"decoupled_facing;{vlm_prior.raw_reason}",
        )

    def unload(self) -> None:
        self.vlm_provider.unload()
        self.anchor_provider.unload()


__all__ = [
    "VLM_CACHE_SCHEMA_VERSION",
    "BaseVLMProvider",
    "CachedVLMProvider",
    "DecoupledVLMProvider",
    "build_vlm_provider",
]
