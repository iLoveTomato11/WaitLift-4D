#!/usr/bin/env bash
# =============================================================================
# WaitLift-4D Cloud-GPU VLM Runner (Table 2 — Full 2,040-Frame TJ4DRadSet Test)
# =============================================================================
# Runs Qwen/Qwen2.5-VL-7B-Instruct in 4-bit NF4 quantization (no hard VRAM cap)
# on the full official TJ4DRadSet test split pack
# (2,040 frames / 3,632 tracked object crops — no 11 GB dataset upload needed!).
#
# Recommended Cloud Server Environment (e.g., AutoDL / RunPod):
#   - Framework : PyTorch 2.5.1 (or 2.4.x - 2.5.x)
#   - Python    : 3.11 (3.10 - 3.11 supported)
#   - CUDA      : 12.4 (or 12.1)
#   - GPU       : 22 GB+ VRAM GPU (e.g., RTX 4090 / 3090 / 22 GB rental)
#   - Extra pip : pip install -U "transformers>=4.49.0" "accelerate>=1.0.0" "bitsandbytes>=0.45.0" pillow qwen-vl-utils
#
# Usage:
#   bash run_cloud_vlm_table2.sh [PACK_DIR] [OUTPUT_JSON]
#
# Example:
#   bash run_cloud_vlm_table2.sh ./vlm_full_test ./vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json
#   BATCH_SIZE=8 bash scripts/run_cloud_vlm_table2.sh outputs/tj4d/vlm_full_test
# =============================================================================

set -euo pipefail

SUBSET_DIR="${1:-outputs/tj4d/vlm_full_test}"
OUTPUT_JSON="${2:-${SUBSET_DIR}/vlm_cache_qwen25vl_7b_4bit.json}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-96}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-50}"

MANIFEST_PATH="${SUBSET_DIR}/subset_manifest.json"
if [[ ! -f "${MANIFEST_PATH}" ]]; then
  echo "[ERROR] Manifest not found: ${MANIFEST_PATH}" >&2
  echo "Unzip vlm_full_test_pack.zip and pass the directory containing subset_manifest.json as arg 1." >&2
  exit 1
fi

echo "[WaitLift-4D Cloud VLM] Pack dir     : ${SUBSET_DIR}"
echo "[WaitLift-4D Cloud VLM] Output cache : ${OUTPUT_JSON}"
echo "[WaitLift-4D Cloud VLM] Model        : ${MODEL_ID} (4-bit NF4)"
echo "[WaitLift-4D Cloud VLM] Batch size   : ${BATCH_SIZE} (OOM-safe auto-fallback to 1)"
echo "[WaitLift-4D Cloud VLM] VRAM cap     : unlimited (full GPU memory available)"

python3 - "${SUBSET_DIR}" "${OUTPUT_JSON}" "${MODEL_ID}" "${MAX_NEW_TOKENS}" "${BATCH_SIZE}" "${CHECKPOINT_EVERY}" <<'PY'
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

subset_dir = Path(sys.argv[1]).resolve()
output_json = Path(sys.argv[2]).resolve()
model_id = str(sys.argv[3])
max_new_tokens = int(sys.argv[4])
batch_size = max(1, int(sys.argv[5]))
checkpoint_every = max(1, int(sys.argv[6]))

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is required for Qwen2.5-VL-7B-Instruct 4-bit NF4 inference."
    )

free_bytes, total_bytes = torch.cuda.mem_get_info()
free_gb = free_bytes / float(1024**3)
total_gb = total_bytes / float(1024**3)
print(
    f"[WaitLift-4D Cloud VLM] GPU={torch.cuda.get_device_name(0)} | "
    f"total={total_gb:.2f} GiB | free={free_gb:.2f} GiB | "
    f"torch={torch.__version__} | cuda={torch.version.cuda} | vram_cap=unlimited"
)

import transformers
import bitsandbytes  # noqa: F401 - fail fast if bitsandbytes is missing

VALID_CLASSES = {"Car", "Truck", "Pedestrian", "Cyclist", "Other"}
CLASS_ALIASES = {
    "car": "Car",
    "sedan": "Car",
    "suv": "Car",
    "van": "Car",
    "minivan": "Car",
    "taxi": "Car",
    "vehicle": "Car",
    "truck": "Truck",
    "pickup": "Truck",
    "pickup truck": "Truck",
    "bus": "Truck",
    "trailer": "Truck",
    "lorry": "Truck",
    "pedestrian": "Pedestrian",
    "person": "Pedestrian",
    "walker": "Pedestrian",
    "cyclist": "Cyclist",
    "bicycle": "Cyclist",
    "bike": "Cyclist",
    "motorcycle": "Cyclist",
    "motorbike": "Cyclist",
    "scooter": "Cyclist",
    "electric scooter": "Cyclist",
    "tricycle": "Cyclist",
    "other": "Other",
}
FACING_SYNONYMS = {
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
DEFAULT_DIMS = {
    "Car": [4.35, 1.85, 1.52],
    "Truck": [7.60, 2.50, 3.10],
    "Pedestrian": [0.75, 0.70, 1.72],
    "Cyclist": [1.80, 0.75, 1.70],
    "Other": [2.50, 1.40, 1.60],
}


def canonicalize_label(raw: str) -> str:
    key = str(raw or "").strip().lower().replace("_", " ").replace("-", " ")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    for alias, canon in CLASS_ALIASES.items():
        if alias in key:
            return canon
    return "Other"


def normalize_facing(raw: Any) -> str:
    key = str(raw or "unknown").strip().lower().replace("-", "_")
    if key in FACING_SYNONYMS:
        return FACING_SYNONYMS[key]
    for syn, canon in FACING_SYNONYMS.items():
        if syn in key:
            return canon
    return "unknown"


def build_vlm_prompt(label_2d: str, radar_stats: dict[str, Any]) -> str:
    compact_stats = {
        k: radar_stats[k]
        for k in ("range_m", "median_vr_abs", "num_points", "aspect_ratio")
        if k in radar_stats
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


def parse_response(text: str, label_2d: str) -> dict[str, Any]:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    else:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            cleaned = cleaned[s : e + 1]
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("not_a_dict")
        canon = canonicalize_label(str(data.get("canonical_class") or data.get("class") or label_2d))
        if canon not in VALID_CLASSES:
            canon = "Other"
        dims_raw = data.get("dims_lwh")
        if not isinstance(dims_raw, (list, tuple)) or len(dims_raw) != 3:
            raise ValueError(f"bad_dims:{dims_raw!r}")
        dims = [round(float(x), 4) for x in dims_raw]
        if not all(0.15 <= x <= 25.0 for x in dims):
            raise ValueError(f"oob_dims:{dims!r}")
        facing = normalize_facing(data.get("facing_hint", "unknown"))
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.75))))
        reason = str(data.get("reason", data.get("raw_reason", ""))).strip()
        return {
            "canonical_class": canon,
            "confidence": round(conf, 6),
            "dims_lwh": dims,
            "facing_hint": facing,
            "provider_name": "local_4bit",
            "raw_reason": reason,
        }
    except Exception as exc:
        canon = canonicalize_label(label_2d)
        return {
            "canonical_class": canon,
            "confidence": 0.5,
            "dims_lwh": list(DEFAULT_DIMS[canon]),
            "facing_hint": "unknown",
            "provider_name": "local_4bit:fallback",
            "raw_reason": f"parse_error:{type(exc).__name__}",
        }


manifest = json.loads((subset_dir / "subset_manifest.json").read_text(encoding="utf-8"))
items = manifest["items"]
print(
    f"[WaitLift-4D Cloud VLM] Loaded manifest: {manifest['num_frames']} frames, "
    f"{len(items)} object crops (mode={manifest.get('mode', 'subset')})"
)

entries: dict[str, dict[str, Any]] = {}
by_item_id: dict[str, dict[str, Any]] = {}
by_bbox_key: dict[str, dict[str, Any]] = {}
if output_json.exists():
    existing = json.loads(output_json.read_text(encoding="utf-8"))
    entries = dict(existing.get("entries", {}))
    by_item_id = dict(existing.get("by_item_id", {}))
    by_bbox_key = dict(existing.get("by_bbox_key", {}))
    print(f"[WaitLift-4D Cloud VLM] Resuming from {output_json}: {len(by_item_id)}/{len(items)} items cached")

quant_cfg = transformers.BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
model_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None) or getattr(
    transformers, "AutoModelForImageTextToText", None
)
if model_cls is None:
    raise RuntimeError("Installed transformers does not expose Qwen2.5-VL model classes.")

torch.cuda.reset_peak_memory_stats()
print(f"[WaitLift-4D Cloud VLM] Loading {model_id} with 4-bit NF4 (no VRAM limit)...")
t_load = time.perf_counter()
processor = transformers.AutoProcessor.from_pretrained(
    model_id,
    min_pixels=56 * 56,
    max_pixels=320 * 320,
)
if hasattr(processor, "tokenizer"):
    processor.tokenizer.padding_side = "left"
load_kwargs: dict[str, Any] = {
    "quantization_config": quant_cfg,
    "device_map": "auto",
    "low_cpu_mem_usage": True,
}
if int(transformers.__version__.split(".", 1)[0]) >= 5:
    load_kwargs["use_kernels"] = False
model = model_cls.from_pretrained(model_id, **load_kwargs)
model.eval()
load_s = time.perf_counter() - t_load
load_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
print(
    f"[WaitLift-4D Cloud VLM] Model loaded in {load_s:.1f}s | "
    f"VRAM={load_vram_mb:.1f} MiB ({load_vram_mb/1024.0:.2f} GiB)"
)


def save_cache(peak_mb: float, elapsed_s: float) -> None:
    payload = {
        "schema_version": "1.1",
        "mode": manifest.get("mode", "subset"),
        "provider_name": "local_4bit",
        "model_id": model_id,
        "quantization": "4bit_nf4",
        "max_vram_gb": None,
        "peak_vram_mb": round(peak_mb, 2),
        "elapsed_s": round(elapsed_s, 2),
        "num_items_completed": len(by_item_id),
        "num_items_total": len(items),
        "entries": {k: entries[k] for k in sorted(entries.keys())},
        "by_item_id": {k: by_item_id[k] for k in sorted(by_item_id.keys())},
        "by_bbox_key": {k: by_bbox_key[k] for k in sorted(by_bbox_key.keys())},
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_batch(batch_items: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    pil_imgs = [Image.open(subset_dir / it["crop_rel_path"]).convert("RGB") for it in batch_items]
    prompts = []
    for it, img in zip(batch_items, pil_imgs):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": build_vlm_prompt(it["label_2d"], it["radar_stats"])},
                ],
            }
        ]
        prompts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    inputs = processor(text=prompts, images=pil_imgs, padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items() if hasattr(v, "to")}

    t0 = time.perf_counter()
    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    dt_ms_per_item = ((time.perf_counter() - t0) * 1000.0) / max(1, len(batch_items))
    in_len = inputs["input_ids"].shape[1]
    trimmed = gen_ids[:, in_len:]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
    return [(parse_response(txt, it["label_2d"]), dt_ms_per_item) for txt, it in zip(decoded, batch_items)]


pending = [
    it for it in items
    if not (str(it["item_id"]) in by_item_id and str(it["cache_key_local_4bit"]) in entries)
]
print(f"[WaitLift-4D Cloud VLM] Remaining items to run: {len(pending)}/{len(items)}")

t_run = time.perf_counter()
processed_new = 0
cur_bs = batch_size
pos = 0
last_ckpt = 0
try:
    while pos < len(pending):
        chunk = pending[pos : pos + cur_bs]
        try:
            results = run_batch(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                print(f"[WaitLift-4D Cloud VLM] OOM at batch={len(chunk)}, reducing batch_size -> {cur_bs}")
                continue
            raise

        for it, (parsed, dt_ms) in zip(chunk, results):
            item_id = str(it["item_id"])
            cache_key = str(it["cache_key_local_4bit"])
            rec = {
                **parsed,
                "cache_key": cache_key,
                "frame_id": it["frame_id"],
                "latency_ms": round(dt_ms, 2),
            }
            entries[cache_key] = dict(parsed)
            by_item_id[item_id] = rec
            if "bbox_key" in it:
                by_bbox_key[f"{it['frame_id']}|{it['bbox_key']}"] = dict(parsed)
            processed_new += 1

        pos += len(chunk)
        if processed_new - last_ckpt >= checkpoint_every or pos >= len(pending):
            last_ckpt = processed_new
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            elapsed_s = time.perf_counter() - t_run
            rate = processed_new / max(elapsed_s, 1e-6)
            eta_min = (len(pending) - pos) / max(rate, 1e-6) / 60.0
            save_cache(peak_mb, elapsed_s)
            print(
                f"  [{len(by_item_id):4d}/{len(items)}] rate={rate:.2f} obj/s | "
                f"ETA={eta_min:.1f} min | peak_vram={peak_mb/1024.0:.2f} GiB"
            )
finally:
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    elapsed_s = time.perf_counter() - t_run
    save_cache(peak_mb, elapsed_s)
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()

peak_gb = peak_mb / 1024.0
print(
    f"[WaitLift-4D Cloud VLM] DONE! {len(by_item_id)}/{len(items)} items cached -> {output_json} "
    f"| peak_vram={peak_mb:.1f} MiB ({peak_gb:.2f} GiB) "
    f"| elapsed={elapsed_s/60.0:.1f} min"
)
PY

echo ""
echo "============================================================================="
echo "Download ${OUTPUT_JSON} back to your local machine into:"
echo "  outputs/tj4d/vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json"
echo ""
echo "Then run this 1-line local command to merge into final Full-Test Table 2:"
echo "  & \"D:\\anaconda\\envs\\yolo\\python.exe\" outputs/tj4d/vlm_full_test/merge_vlm_table2.py --vlm-cache outputs/tj4d/vlm_full_test/vlm_cache_qwen25vl_7b_4bit.json --dataset-root \"D:\\Dataset\\TJ4D-unzip\" --det-cache outputs/tj4d/cache/detections_test.json"
echo "============================================================================="
