"""Local quantized VLM provider (Qwen2.5-VL-3B / 7B) with strict VRAM guard and lazy imports."""

from __future__ import annotations

import gc
from typing import Any, Callable

import numpy as np

from waitlift4d.types import ObjectPrior
from waitlift4d.vlm.api_providers import (
    _fallback_with_reason,
    build_vlm_prompt,
    parse_vlm_json_response,
)
from waitlift4d.vlm.base import BaseVLMProvider
from waitlift4d.vlm.fallback import DeterministicFallbackProvider

MAX_ALLOWED_VRAM_GB: float = 10.0

SUPPORTED_LOCAL_MODELS: dict[str, dict[str, float]] = {
    "Qwen/Qwen2.5-VL-7B-Instruct": {"4bit_gb": 5.8, "fp16_gb": 15.5},
    "Qwen/Qwen2.5-VL-3B-Instruct": {"4bit_gb": 2.6, "fp16_gb": 6.5},
}


class Local4BitProvider(BaseVLMProvider):
    """Lazy-loaded local Qwen2.5-VL provider with <=10 GB VRAM guard and unload().

    Heavy ML dependencies (`torch`, `transformers`, `bitsandbytes`, `PIL`) are
    imported strictly lazily inside `load()` / `_infer_with_hf()` so pure-CPU
    runs and unit tests incur zero import or VRAM overhead.
    """

    provider_name: str = "local_4bit"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        load_in_4bit: bool = True,
        max_vram_gb: float = 10.0,
        max_new_tokens: int = 160,
        device: str | None = None,
        runner: Callable[[np.ndarray, str, dict], str] | None = None,
    ) -> None:
        max_vram = float(max_vram_gb)
        if not np.isfinite(max_vram) or max_vram <= 0.0 or max_vram > MAX_ALLOWED_VRAM_GB:
            raise ValueError(
                f"max_vram_gb must be in (0.0, {MAX_ALLOWED_VRAM_GB}], got {max_vram_gb!r}."
            )

        self.model_id = str(model_id)
        self.load_in_4bit = bool(load_in_4bit)
        self.max_vram_gb = max_vram
        self.max_new_tokens = int(max_new_tokens)
        self.device = device
        self._custom_runner = runner

        self._model: Any = None
        self._processor: Any = None
        self._loaded: bool = False
        self._fallback = DeterministicFallbackProvider()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def estimate_required_vram_gb(self) -> float:
        """Estimate minimum VRAM (GiB) needed for the selected model and precision."""
        profile = SUPPORTED_LOCAL_MODELS.get(self.model_id)
        if profile is not None:
            return profile["4bit_gb"] if self.load_in_4bit else profile["fp16_gb"]
        lower = self.model_id.lower()
        if "7b" in lower:
            return 5.8 if self.load_in_4bit else 15.5
        if "3b" in lower:
            return 2.6 if self.load_in_4bit else 6.5
        return 4.5 if self.load_in_4bit else 9.0

    def _check_vram_guard(self, torch_module: Any) -> tuple[bool, str]:
        """Validate model estimate against `max_vram_gb` and available CUDA memory."""
        req_gb = self.estimate_required_vram_gb()
        if req_gb > self.max_vram_gb:
            return (
                False,
                f"vram_guard_budget:required_{req_gb:.1f}gb>max_{self.max_vram_gb:.1f}gb",
            )

        if self.device == "cpu":
            return True, "cpu_requested"

        if not torch_module.cuda.is_available():
            return False, "cuda_unavailable"

        try:
            free_bytes, total_bytes = torch_module.cuda.mem_get_info()
            free_gb = free_bytes / float(1024**3)
            total_gb = total_bytes / float(1024**3)
        except Exception:
            props = torch_module.cuda.get_device_properties(0)
            total_gb = props.total_memory / float(1024**3)
            free_gb = total_gb

        effective_limit = min(self.max_vram_gb, total_gb)
        if req_gb > effective_limit or free_gb < req_gb:
            return (
                False,
                f"vram_guard_gpu:required_{req_gb:.1f}gb,free_{free_gb:.1f}gb,limit_{effective_limit:.1f}gb",
            )
        return True, f"ok:free_{free_gb:.1f}gb"

    def load(self) -> None:
        """Lazily import transformers/torch/bitsandbytes and load the VLM within VRAM guard."""
        if self._loaded:
            return
        if self._custom_runner is not None:
            self._loaded = True
            return

        import torch
        import transformers

        ok, reason = self._check_vram_guard(torch)
        if not ok:
            raise RuntimeError(reason)

        quant_cfg = None
        if self.load_in_4bit:
            import bitsandbytes  # noqa: F401 - verifies 4-bit backend is installed

            quant_cfg = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        model_cls = (
            getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
            or getattr(transformers, "AutoModelForImageTextToText", None)
            or getattr(transformers, "AutoModelForVision2Seq", None)
        )
        if model_cls is None:
            raise RuntimeError("Installed transformers does not expose Qwen2.5-VL model classes.")

        max_mem_gib = f"{max(1, int(self.max_vram_gb))}GiB"
        load_kwargs: dict[str, Any] = {
            "device_map": "auto" if self.device != "cpu" else "cpu",
            "low_cpu_mem_usage": True,
        }
        if self.device != "cpu":
            load_kwargs["max_memory"] = {0: max_mem_gib, "cpu": "16GiB"}
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg
        else:
            load_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self._processor = transformers.AutoProcessor.from_pretrained(self.model_id)
        self._model = model_cls.from_pretrained(self.model_id, **load_kwargs)
        self._model.eval()
        self._loaded = True

    def unload(self) -> None:
        """Unload model/processor from memory and release CUDA VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        self._loaded = False
        gc.collect()
        try:
            import sys

            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                if hasattr(torch_mod.cuda, "ipc_collect"):
                    torch_mod.cuda.ipc_collect()
        except Exception:
            pass

    def _infer_with_hf(self, crop_bgr: np.ndarray, prompt: str) -> str:
        """Run single-crop vision-language generation via HuggingFace processor & model."""
        from PIL import Image
        import torch

        if crop_bgr is None or crop_bgr.size == 0:
            rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        else:
            rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
        pil_img = Image.fromarray(rgb)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        if hasattr(self._processor, "apply_chat_template"):
            text_prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text_prompt = prompt

        inputs = self._processor(text=[text_prompt], images=[pil_img], return_tensors="pt")
        model_device = getattr(self._model, "device", None)
        if model_device is not None:
            inputs = {k: v.to(model_device) for k, v in inputs.items() if hasattr(v, "to")}

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        trimmed = generated_ids[:, input_len:]
        decoded = self._processor.batch_decode(trimmed, skip_special_tokens=True)
        return str(decoded[0]) if decoded else ""

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        prompt = build_vlm_prompt(label_2d, radar_stats)
        try:
            if not self._loaded:
                self.load()

            if self._custom_runner is not None:
                raw_text = self._custom_runner(crop_bgr, prompt, radar_stats)
            else:
                raw_text = self._infer_with_hf(crop_bgr, prompt)

            return parse_vlm_json_response(
                response_text=str(raw_text),
                crop_bgr=crop_bgr,
                label_2d=label_2d,
                radar_stats=radar_stats,
                provider_name=self.provider_name,
                fallback=self._fallback,
            )
        except Exception as exc:
            return _fallback_with_reason(
                fallback=self._fallback,
                crop_bgr=crop_bgr,
                label_2d=label_2d,
                radar_stats=radar_stats,
                provider_name=self.provider_name,
                reason=f"local_error:{exc}",
            )


__all__ = [
    "MAX_ALLOWED_VRAM_GB",
    "SUPPORTED_LOCAL_MODELS",
    "Local4BitProvider",
]
