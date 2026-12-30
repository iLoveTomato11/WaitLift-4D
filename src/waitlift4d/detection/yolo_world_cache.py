"""Offline FP16 YOLO-World 2D detection cache with pure-CPU JSON load/save."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from waitlift4d.types import Detection2D, FrameSample

CACHE_SCHEMA_VERSION = "1.0"

DEFAULT_OPEN_VOCAB_PROMPTS: list[str] = [
    "car",
    "sedan",
    "suv",
    "van",
    "pickup truck",
    "truck",
    "bus",
    "pedestrian",
    "person",
    "cyclist",
    "bicycle",
    "motorcycle",
    "electric scooter",
    "traffic cone",
    "barrier",
]


def detection_to_dict(det: Detection2D) -> dict[str, Any]:
    """Serialize a Detection2D into a deterministic JSON-compatible dict."""
    x1, y1, x2, y2 = det.bbox_xyxy
    return {
        "bbox_xyxy": [
            round(float(x1), 3),
            round(float(y1), 3),
            round(float(x2), 3),
            round(float(y2), 3),
        ],
        "label": str(det.label),
        "score": round(float(det.score), 6),
        "track_id": None if det.track_id is None else int(det.track_id),
    }


def dict_to_detection(data: dict[str, Any]) -> Detection2D:
    """Deserialize a Detection2D from a JSON dictionary."""
    bbox = data["bbox_xyxy"]
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 coordinates in bbox_xyxy, got {bbox!r}")
    track_id = data.get("track_id")
    return Detection2D(
        bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        score=float(data["score"]),
        label=str(data["label"]),
        track_id=None if track_id is None else int(track_id),
    )


def _sort_detections(detections: list[Detection2D]) -> list[Detection2D]:
    """Deterministic ordering: descending score, then label and box coordinates."""
    return sorted(
        detections,
        key=lambda d: (
            -round(float(d.score), 6),
            str(d.label),
            round(float(d.bbox_xyxy[0]), 3),
            round(float(d.bbox_xyxy[1]), 3),
            round(float(d.bbox_xyxy[2]), 3),
            round(float(d.bbox_xyxy[3]), 3),
        ),
    )


class _DualMethod:
    """Descriptor allowing a method to be called either on an instance or on the class."""

    def __init__(self, instance_fn: Callable[..., Any], class_fn: Callable[..., Any]) -> None:
        self._instance_fn = instance_fn
        self._class_fn = class_fn

    def __get__(self, obj: Any, objtype: type | None = None) -> Callable[..., Any]:
        if obj is None:
            return lambda *args, **kwargs: self._class_fn(objtype, *args, **kwargs)
        return lambda *args, **kwargs: self._instance_fn(obj, *args, **kwargs)


class YOLOWorldCache:
    """Lazy-loaded FP16 YOLO-World detector with pure-CPU deterministic JSON cache.

    During normal WaitLift-4D inference, only `load()` / `get()` are called,
    keeping memory usage minimal and importing neither `torch` nor `ultralytics`.
    When generating a cache from real images, `yolov8s-worldv2.pt` is lazily
    loaded in FP16 and explicitly unloaded after generation to stay well within
    a 4 GB VRAM budget.
    """

    def __init__(
        self,
        cache_path: str | Path | None = None,
        model_name: str = "yolov8s-worldv2.pt",
        prompts: list[str] | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        fp16: bool = True,
        device: str | None = None,
        imgsz: int = 640,
    ) -> None:
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.model_name = str(model_name)
        self.prompts = list(prompts) if prompts is not None else list(DEFAULT_OPEN_VOCAB_PROMPTS)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.fp16 = bool(fp16)
        self.device = device
        self.imgsz = int(imgsz)

        self._detections: dict[str, list[Detection2D]] = {}
        self._metadata: dict[str, Any] = {}
        self._model: Any = None
        self._active_device: str | None = None
        self.last_run_stats: dict[str, Any] = {}

        if self.cache_path is not None and self.cache_path.exists():
            self.load(self.cache_path)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def __len__(self) -> int:
        return len(self._detections)

    def __contains__(self, frame_id: object) -> bool:
        return str(frame_id) in self._detections

    def __getitem__(self, frame_id: str) -> list[Detection2D]:
        return list(self._detections[str(frame_id)])

    def has_frame(self, frame_id: str) -> bool:
        return str(frame_id) in self._detections

    def get(self, frame_id: str, default: list[Detection2D] | None = None) -> list[Detection2D]:
        key = str(frame_id)
        if key in self._detections:
            return list(self._detections[key])
        return [] if default is None else list(default)

    def set_frame(self, frame_id: str, detections: list[Detection2D]) -> None:
        self._detections[str(frame_id)] = _sort_detections(list(detections))

    def to_dict(self) -> dict[str, list[Detection2D]]:
        return {fid: list(dets) for fid, dets in sorted(self._detections.items())}

    def _load_instance(self, path: str | Path | None = None) -> dict[str, list[Detection2D]]:
        """Pure-CPU deterministic JSON load (never imports torch/ultralytics)."""
        target = Path(path) if path is not None else self.cache_path
        if target is None:
            raise ValueError("No cache path provided to YOLOWorldCache.load().")
        if not target.exists():
            raise FileNotFoundError(f"YOLO-World cache file not found: {target}")

        with target.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        if not isinstance(payload, dict):
            raise ValueError(f"Invalid YOLO-World cache format in {target}: expected JSON object.")

        if "frames" in payload and isinstance(payload["frames"], dict):
            raw_frames = payload["frames"]
            self._metadata = dict(payload.get("metadata", {}))
        else:
            raw_frames = payload
            self._metadata = {}

        loaded: dict[str, list[Detection2D]] = {}
        for frame_id, det_list in sorted(raw_frames.items()):
            loaded[str(frame_id)] = _sort_detections(
                [dict_to_detection(item) for item in det_list]
            )

        self._detections = loaded
        self.cache_path = target
        return self.to_dict()

    @staticmethod
    def _load_class(cls: type[YOLOWorldCache], path: str | Path) -> dict[str, list[Detection2D]]:
        instance = cls()
        return instance._load_instance(path)

    load = _DualMethod(_load_instance, _load_class)

    def _save_instance(
        self,
        detections_by_frame: dict[str, list[Detection2D]] | str | Path | None = None,
        path: str | Path | dict[str, list[Detection2D]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Pure-CPU deterministic JSON save with versioned schema.

        Accepts either `(detections_by_frame, path=...)` or `(path, detections_by_frame)`.
        """
        if isinstance(detections_by_frame, (str, Path)):
            target = Path(detections_by_frame)
            dets_arg = path if isinstance(path, dict) else None
        else:
            dets_arg = detections_by_frame
            target = Path(path) if isinstance(path, (str, Path)) else self.cache_path

        if target is None:
            raise ValueError("No cache path provided to YOLOWorldCache.save().")

        if dets_arg is not None:
            self._detections = {
                str(fid): _sort_detections(list(dets))
                for fid, dets in sorted(dets_arg.items())
            }

        merged_meta = dict(self._metadata)
        merged_meta.update(
            {
                "conf_threshold": self.conf_threshold,
                "fp16": self.fp16,
                "imgsz": self.imgsz,
                "iou_threshold": self.iou_threshold,
                "model_name": self.model_name,
                "num_frames": len(self._detections),
                "prompts": list(self.prompts),
            }
        )
        if metadata:
            merged_meta.update(metadata)
        self._metadata = merged_meta

        payload = {
            "frames": {
                fid: [detection_to_dict(d) for d in self._detections[fid]]
                for fid in sorted(self._detections.keys())
            },
            "metadata": merged_meta,
            "schema_version": CACHE_SCHEMA_VERSION,
        }

        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        target.write_text(serialized + "\n", encoding="utf-8")
        self.cache_path = target
        return target

    @staticmethod
    def _save_class(
        cls: type[YOLOWorldCache],
        first: str | Path | dict[str, list[Detection2D]],
        second: dict[str, list[Detection2D]] | str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        instance = cls()
        return instance._save_instance(first, second, metadata=metadata)

    save = _DualMethod(_save_instance, _save_class)

    def _load_model(self) -> Any:
        """Lazy-load YOLO-World model only when image inference is explicitly invoked."""
        if self._model is not None:
            return self._model

        import torch
        import ultralytics

        if self.device is not None:
            dev = self.device
        else:
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._active_device = dev

        model_cls = getattr(ultralytics, "YOLOWorld", None)
        if model_cls is None:
            model_cls = ultralytics.YOLO
        model = model_cls(self.model_name)

        if self.prompts and hasattr(model, "set_classes"):
            model.set_classes(self.prompts)

        self._model = model
        return self._model

    def unload_model(self) -> None:
        """Release detector weights and clear CUDA cache."""
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        if self._active_device and "cuda" in self._active_device:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
            except Exception:
                pass
        self._active_device = None

    def detect_image(self, image_or_path: str | Path | np.ndarray) -> list[Detection2D]:
        """Run lazy-loaded YOLO-World inference on a single image path or BGR array."""
        model = self._load_model()
        use_half = bool(self.fp16 and self._active_device and "cuda" in self._active_device)
        source: str | np.ndarray = (
            str(image_or_path) if isinstance(image_or_path, (str, Path)) else image_or_path
        )

        results = model.predict(
            source=source,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self._active_device,
            half=use_half,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        names = getattr(res, "names", None) or getattr(model, "names", {})
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy()

        detections: list[Detection2D] = []
        for coords, score, cls_idx in zip(xyxy_arr, conf_arr, cls_arr):
            cls_int = int(cls_idx)
            if isinstance(names, dict):
                label = str(names.get(cls_int, f"class_{cls_int}"))
            elif isinstance(names, (list, tuple)) and 0 <= cls_int < len(names):
                label = str(names[cls_int])
            else:
                label = f"class_{cls_int}"
            detections.append(
                Detection2D(
                    bbox_xyxy=(
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                    ),
                    score=float(score),
                    label=label,
                    track_id=None,
                )
            )
        return _sort_detections(detections)

    def generate_from_dataset(
        self,
        dataset: Any,
        output_path: str | Path | None = None,
        detector_fn: Callable[[FrameSample], list[Detection2D]] | None = None,
        max_frames: int | None = None,
        resume: bool = True,
        metadata: dict[str, Any] | None = None,
        checkpoint_every: int = 200,
        show_progress: bool = True,
    ) -> dict[str, list[Detection2D]]:
        """Populate and save 2D detections across a dataset.

        When `detector_fn` is provided (e.g., synthetic generator or unit-test mock),
        runs entirely on CPU without ever loading YOLO-World weights.
        Periodically saves checkpoints every `checkpoint_every` newly processed frames
        and displays a `tqdm` progress bar when available.
        """
        target = Path(output_path) if output_path is not None else self.cache_path
        if resume and target is not None and target.exists() and not self._detections:
            self.load(target)

        total = len(dataset)
        limit = total if max_frames is None else min(total, int(max_frames))

        extra_meta: dict[str, Any] = {
            "dataset_source": getattr(dataset, "source_name", type(dataset).__name__),
            "generator": "custom_detector_fn" if detector_fn is not None else self.model_name,
        }
        if metadata:
            extra_meta.update(metadata)

        t_start = time.perf_counter()
        peak_vram_mb: float | None = None
        processed_new = 0
        skipped_cached = 0
        checkpoints_saved = 0

        if detector_fn is None:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        indices: Any = range(limit)
        pbar: Any = None
        if show_progress and limit > 0:
            try:
                from tqdm import tqdm

                pbar = tqdm(
                    indices,
                    total=limit,
                    desc=f"YOLO-World cache ({extra_meta['dataset_source']})",
                    unit="frame",
                    dynamic_ncols=True,
                )
                indices = pbar
            except ImportError:
                pbar = None

        try:
            for idx in indices:
                sample: FrameSample = dataset[idx]
                fid = str(sample.frame_id)
                if resume and fid in self._detections:
                    skipped_cached += 1
                    continue

                if detector_fn is not None:
                    dets = detector_fn(sample)
                else:
                    if not sample.image_path or not Path(sample.image_path).exists():
                        raise FileNotFoundError(
                            f"Image file missing for frame {fid}: {sample.image_path!r}. "
                            "Use --synthetic or pass detector_fn for synthetic datasets."
                        )
                    dets = self.detect_image(sample.image_path)

                self.set_frame(fid, dets)
                processed_new += 1

                if (
                    target is not None
                    and checkpoint_every > 0
                    and processed_new % int(checkpoint_every) == 0
                ):
                    self.save(path=target, metadata=extra_meta)
                    checkpoints_saved += 1
        finally:
            if pbar is not None:
                pbar.close()
            if detector_fn is None:
                try:
                    import torch

                    if torch.cuda.is_available():
                        peak_vram_mb = round(
                            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2
                        )
                except Exception:
                    peak_vram_mb = None
                self.unload_model()

        elapsed_s = round(time.perf_counter() - t_start, 3)
        self.last_run_stats = {
            "total_frames": limit,
            "processed_new": processed_new,
            "skipped_cached": skipped_cached,
            "checkpoints_saved": checkpoints_saved,
            "elapsed_s": elapsed_s,
            "peak_vram_mb": peak_vram_mb,
        }

        if target is not None:
            self.save(path=target, metadata=extra_meta)

        return self.to_dict()

    generate_cache = generate_from_dataset


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_OPEN_VOCAB_PROMPTS",
    "YOLOWorldCache",
    "detection_to_dict",
    "dict_to_detection",
]
