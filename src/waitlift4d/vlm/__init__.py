"""Pluggable VLM semantic & 3D geometric prior providers."""

from waitlift4d.vlm.api_providers import (
    GeminiProvider,
    OpenAICompatibleProvider,
    build_vlm_prompt,
    encode_crop_to_jpeg_base64,
    parse_vlm_json_response,
)
from waitlift4d.vlm.base import (
    VLM_CACHE_SCHEMA_VERSION,
    BaseVLMProvider,
    CachedVLMProvider,
    DecoupledVLMProvider,
    build_vlm_provider,
)
from waitlift4d.vlm.fallback import (
    CANONICAL_DEFAULT_DIMS,
    FINE_GRAINED_DIM_TABLE,
    DeterministicFallbackProvider,
)
from waitlift4d.vlm.local_vlm import (
    MAX_ALLOWED_VRAM_GB,
    SUPPORTED_LOCAL_MODELS,
    Local4BitProvider,
)
from waitlift4d.vlm.offline_cache import OfflineCacheVLMProvider

__all__ = [
    "VLM_CACHE_SCHEMA_VERSION",
    "BaseVLMProvider",
    "CachedVLMProvider",
    "DecoupledVLMProvider",
    "build_vlm_provider",
    "CANONICAL_DEFAULT_DIMS",
    "FINE_GRAINED_DIM_TABLE",
    "DeterministicFallbackProvider",
    "OpenAICompatibleProvider",
    "GeminiProvider",
    "build_vlm_prompt",
    "encode_crop_to_jpeg_base64",
    "parse_vlm_json_response",
    "MAX_ALLOWED_VRAM_GB",
    "SUPPORTED_LOCAL_MODELS",
    "Local4BitProvider",
    "OfflineCacheVLMProvider",
]
