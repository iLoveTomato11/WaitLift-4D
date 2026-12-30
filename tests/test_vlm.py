"""Unit tests for WaitLift-4D 2D detection cache, IoUByteTracker, VLM providers, and Table 2 script."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from waitlift4d.detection.tracker import IoUByteTracker, compute_iou_matrix
from waitlift4d.detection.yolo_world_cache import CACHE_SCHEMA_VERSION, YOLOWorldCache
from waitlift4d.types import Detection2D, FrameSample, ObjectPrior
from waitlift4d.vlm.api_providers import GeminiProvider, OpenAICompatibleProvider
from waitlift4d.vlm.base import BaseVLMProvider, CachedVLMProvider, build_vlm_provider
from waitlift4d.vlm.fallback import DeterministicFallbackProvider
from waitlift4d.vlm.local_vlm import Local4BitProvider


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _CountingVLMProvider(BaseVLMProvider):
    provider_name = "counting_mock"

    def __init__(self) -> None:
        self.calls = 0

    def get_object_prior(
        self,
        crop_bgr: np.ndarray,
        label_2d: str,
        radar_stats: dict,
    ) -> ObjectPrior:
        self.calls += 1
        return ObjectPrior(
            canonical_class="Car",
            dims_lwh=(4.55, 1.88, 1.56),
            facing_hint="broadside",
            confidence=0.91,
            provider_name=self.provider_name,
            raw_reason=f"call_{self.calls}",
        )


def _make_dummy_sample(frame_id: str, seq_id: str = "seq_00") -> FrameSample:
    P2 = np.array(
        [
            [720.0, 0.0, 640.0, 0.0],
            [0.0, 720.0, 360.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Radar (+X fwd, +Y left, +Z up) -> Cam (+x right=-Y, +y down=-Z, +z fwd=+X)
    Tr = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts = np.array(
        [
            [20.0, 0.0, 0.0, 1.2, 20.0, 15.0, 0.0, 0.0],
            [20.3, 0.2, 0.1, 1.1, 20.3, 14.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    gt_boxes = np.array([[22.0, 0.0, 0.0, 4.4, 1.85, 1.55, 0.0]], dtype=np.float64)
    return FrameSample(
        frame_id=frame_id,
        seq_id=seq_id,
        timestamp_s=0.1,
        image_path="",
        image_hw=(720, 1280),
        radar_points=pts,
        P2=P2,
        Tr_radar_to_cam=Tr,
        gt_boxes_3d=gt_boxes,
        gt_labels=["Car"],
    )


# ---------------------------------------------------------------------------
# 1. YOLOWorldCache tests (deterministic JSON round-trip & pure-CPU behavior)
# ---------------------------------------------------------------------------


def test_yolo_world_cache_deterministic_json_roundtrip(tmp_path: Path) -> None:
    cache_file_a = tmp_path / "cache_a.json"
    cache_file_b = tmp_path / "cache_b.json"

    dets_in = {
        "000002": [
            Detection2D(bbox_xyxy=(10.1234, 20.5, 110.9, 220.25), score=0.42, label="pedestrian", track_id=2),
            Detection2D(bbox_xyxy=(300.0, 200.0, 520.0, 340.0), score=0.91, label="sedan", track_id=1),
        ],
        "000001": [
            Detection2D(bbox_xyxy=(50.0, 60.0, 180.0, 160.0), score=0.88, label="suv", track_id=None),
        ],
    }

    writer_a = YOLOWorldCache(cache_path=cache_file_a)
    writer_a.save(dets_in)

    # Reverse insertion order should produce byte-identical JSON output
    dets_reversed = {
        "000001": list(reversed(dets_in["000001"])),
        "000002": list(reversed(dets_in["000002"])),
    }
    writer_b = YOLOWorldCache(cache_path=cache_file_b)
    writer_b.save(dets_reversed)

    text_a = cache_file_a.read_text(encoding="utf-8")
    text_b = cache_file_b.read_text(encoding="utf-8")
    assert text_a == text_b

    raw = json.loads(text_a)
    assert raw["schema_version"] == CACHE_SCHEMA_VERSION
    assert list(raw["frames"].keys()) == ["000001", "000002"]

    reader = YOLOWorldCache(cache_path=cache_file_a)
    assert len(reader) == 2
    assert "000002" in reader
    f2 = reader.get("000002")
    assert len(f2) == 2
    # Sorted by descending score
    assert f2[0].label == "sedan"
    assert f2[0].track_id == 1
    assert f2[1].label == "pedestrian"
    assert f2[1].bbox_xyxy == (10.123, 20.5, 110.9, 220.25)


def test_yolo_world_cache_generate_with_custom_detector_no_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_path = tmp_path / "synth_cache.json"
    cache = YOLOWorldCache(cache_path=cache_path)

    def _forbid_model_load() -> None:
        raise AssertionError("_load_model must not be called when detector_fn is provided")

    monkeypatch.setattr(cache, "_load_model", _forbid_model_load)

    samples = [_make_dummy_sample(f"{i:06d}") for i in range(3)]
    calls = 0

    def _det_fn(sample: FrameSample) -> list[Detection2D]:
        nonlocal calls
        calls += 1
        return [Detection2D(bbox_xyxy=(580.0, 320.0, 700.0, 410.0), score=0.85, label="car")]

    out = cache.generate_from_dataset(samples, output_path=cache_path, detector_fn=_det_fn)
    assert calls == 3
    assert len(out) == 3
    assert cache_path.exists()

    # Resume should skip already cached frames
    cache2 = YOLOWorldCache(cache_path=cache_path)
    monkeypatch.setattr(cache2, "_load_model", _forbid_model_load)
    cache2.generate_from_dataset(samples, output_path=cache_path, detector_fn=_det_fn, resume=True)
    assert calls == 3


# ---------------------------------------------------------------------------
# 2. IoUByteTracker tests (stability, low-conf stage, occlusion, class consistency)
# ---------------------------------------------------------------------------


def test_iou_matrix_exact_values() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    iou = compute_iou_matrix(a, b)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 50.0 / 150.0)
    assert np.isclose(iou[1, 0], 0.0)


def test_tracker_constant_velocity_low_score_and_occlusion_stability() -> None:
    tracker = IoUByteTracker(
        high_thresh=0.5,
        low_thresh=0.1,
        match_thresh=0.3,
        low_match_thresh=0.2,
        lost_match_thresh=0.2,
        max_age=5,
    )

    frames: list[list[Detection2D]] = []
    for t in range(15):
        # Object A: car moving +12 px/frame along x
        x_a = 100.0 + 12.0 * t
        # Object B: pedestrian moving -5 px/frame along x
        x_b = 600.0 - 5.0 * t
        dets: list[Detection2D] = []

        # Frame 5: car drops to low confidence (ByteTrack Stage 2 test)
        # Frame 9: car is completely occluded for 1 frame (lost re-ID + CV prediction test)
        if t != 9:
            score_a = 0.25 if t == 5 else 0.88
            dets.append(
                Detection2D(bbox_xyxy=(x_a, 200.0, x_a + 120.0, 290.0), score=score_a, label="sedan")
            )

        dets.append(
            Detection2D(bbox_xyxy=(x_b, 210.0, x_b + 40.0, 330.0), score=0.80, label="person")
        )
        frames.append(dets)

    tracked = tracker.track_sequence(frames)
    assert isinstance(tracked, list)

    car_ids = [
        d.track_id
        for frame_dets in tracked
        for d in frame_dets
        if d.label == "sedan"
    ]
    ped_ids = [
        d.track_id
        for frame_dets in tracked
        for d in frame_dets
        if d.label == "person"
    ]

    assert len(car_ids) == 14
    assert len(set(car_ids)) == 1, f"Car suffered ID switch: {car_ids}"
    assert len(ped_ids) == 15
    assert len(set(ped_ids)) == 1, f"Pedestrian suffered ID switch: {ped_ids}"
    assert car_ids[0] != ped_ids[0]


def test_tracker_class_consistent_matching() -> None:
    tracker = IoUByteTracker(class_consistent=True)
    # Frame 1: a Car at [100, 100, 200, 200]
    f1 = tracker.update([Detection2D((100.0, 100.0, 200.0, 200.0), 0.9, "car")])
    assert len(f1) == 1
    car_id = f1[0].track_id

    # Frame 2: exact same box location, but now labeled Pedestrian -> must NOT inherit Car's track_id
    f2 = tracker.update([Detection2D((100.0, 100.0, 200.0, 200.0), 0.9, "pedestrian")])
    assert len(f2) == 1
    assert f2[0].track_id != car_id


# ---------------------------------------------------------------------------
# 3. DeterministicFallbackProvider tests
# ---------------------------------------------------------------------------


def test_deterministic_fallback_dimensions_facing_and_speed() -> None:
    fb = DeterministicFallbackProvider()

    # Broadside SUV: wide crop (w/h = 2.2)
    wide_crop = np.zeros((100, 220, 3), dtype=np.uint8)
    prior_suv = fb.get_object_prior(wide_crop, "SUV", {"median_vr_abs": 0.1})
    assert prior_suv.canonical_class == "Car"
    assert prior_suv.dims_lwh[0] > 4.5
    assert prior_suv.facing_hint == "broadside"
    assert prior_suv.provider_name == "deterministic_fallback"

    # Rear-facing sedan: nearly square crop (w/h = 1.05) + positive V_r
    narrow_crop = np.zeros((100, 105, 3), dtype=np.uint8)
    prior_rear = fb.get_object_prior(narrow_crop, "sedan", {"median_vr_abs": 3.5})
    assert prior_rear.canonical_class == "Car"
    assert prior_rear.facing_hint == "rear"

    # Oncoming pickup truck: narrow crop + negative V_r
    prior_front = fb.get_object_prior(narrow_crop, "pickup truck", {"median_vr_abs": -4.0})
    assert prior_front.canonical_class == "Truck"
    assert prior_front.facing_hint == "front"

    # Open-vocab long-tail cone -> Other
    prior_cone = fb.get_object_prior(np.zeros((40, 25, 3), dtype=np.uint8), "traffic cone", {})
    assert prior_cone.canonical_class == "Other"
    assert prior_cone.dims_lwh == (0.45, 0.45, 0.75)
    assert prior_cone.facing_hint == "unknown"

    # Speed check: < 0.1 ms/box
    t0 = time.perf_counter()
    for _ in range(500):
        fb.get_object_prior(wide_crop, "suv", {"median_vr_abs": 0.1})
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 500.0
    assert avg_ms < 0.1, f"Fallback latency {avg_ms:.4f} ms/box exceeded 0.1 ms/box budget"


# ---------------------------------------------------------------------------
# 4. CachedVLMProvider tests (hit/miss + disk persistence)
# ---------------------------------------------------------------------------


def test_cached_vlm_provider_hit_miss_and_disk_reload(tmp_path: Path) -> None:
    cache_file = tmp_path / "vlm_cache.json"
    inner = _CountingVLMProvider()
    cached = CachedVLMProvider(inner, cache_path=cache_file, autosave=True)

    crop = np.full((64, 128, 3), 42, dtype=np.uint8)
    stats = {"range_m": 25.0, "median_vr_abs": 0.2}

    p1 = cached.get_object_prior(crop, "car", stats)
    assert inner.calls == 1
    assert cached.cache_misses == 1
    assert cached.cache_hits == 0
    assert cache_file.exists()

    # Second identical query hits memory cache
    p2 = cached.get_object_prior(crop, "car", stats)
    assert inner.calls == 1
    assert cached.cache_hits == 1
    assert p1 == p2

    # Fresh instance loading from disk hits disk cache with 0 inner calls
    inner_fresh = _CountingVLMProvider()
    cached_reloaded = CachedVLMProvider(inner_fresh, cache_path=cache_file)
    p3 = cached_reloaded.get_object_prior(crop, "car", stats)
    assert inner_fresh.calls == 0
    assert cached_reloaded.cache_hits == 1
    assert p3 == p1


# ---------------------------------------------------------------------------
# 5. API Providers tests (mocked urllib.request + safe fallback)
# ---------------------------------------------------------------------------


def test_openai_provider_mocked_http_and_safe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((80, 160, 3), 100, dtype=np.uint8)
    provider = OpenAICompatibleProvider(model="gpt-4o-mini", api_key_env="TEST_OPENAI_KEY")

    # 1) Missing API key -> safe fallback without calling urlopen
    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)

    def _forbid_urlopen(*args, **kwargs):
        raise AssertionError("urlopen must not be called when API key is absent")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)
    p_missing = provider.get_object_prior(crop, "sedan", {"median_vr_abs": 0.0})
    assert p_missing.provider_name == "openai_compatible:fallback"
    assert "missing_env" in p_missing.raw_reason
    assert p_missing.canonical_class == "Car"

    # 2) Valid mocked JSON response (wrapped in markdown fence)
    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test-dummy")
    captured_headers: dict[str, str] = {}

    def _mock_urlopen_ok(req: urllib.request.Request, timeout: float = 15.0):
        captured_headers.update(dict(req.header_items()))
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"canonical_class":"Truck","dims_lwh":[6.9,2.4,2.9],"facing_hint":"side","confidence":0.93,"reason":"box delivery truck"}\n```'
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen_ok)
    p_ok = provider.get_object_prior(crop, "delivery truck", {"range_m": 30.0})
    assert captured_headers.get("Authorization") == "Bearer sk-test-dummy"
    assert p_ok.provider_name == "openai_compatible"
    assert p_ok.canonical_class == "Truck"
    assert p_ok.dims_lwh == (6.9, 2.4, 2.9)
    assert p_ok.facing_hint == "broadside"
    assert np.isclose(p_ok.confidence, 0.93)

    # 3) Network error -> safe fallback
    def _mock_urlopen_err(req: urllib.request.Request, timeout: float = 15.0):
        raise urllib.error.URLError("simulated timeout")

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen_err)
    p_err = provider.get_object_prior(crop, "delivery truck", {})
    assert p_err.provider_name == "openai_compatible:fallback"
    assert "http_error" in p_err.raw_reason


def test_gemini_provider_mocked_http_and_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    crop = np.full((90, 90, 3), 80, dtype=np.uint8)
    provider = GeminiProvider(model="gemini-2.0-flash", api_key_env="TEST_GEMINI_KEY")
    monkeypatch.setenv("TEST_GEMINI_KEY", "gm-test-dummy")

    captured_headers: dict[str, str] = {}

    def _mock_gemini_ok(req: urllib.request.Request, timeout: float = 15.0):
        captured_headers.update(dict(req.header_items()))
        return _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "canonical_class": "Cyclist",
                                            "dims_lwh": [1.85, 0.78, 1.62],
                                            "facing_hint": "facing away",
                                            "confidence": 0.87,
                                            "reason": "e-bike rider",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _mock_gemini_ok)
    p_ok = provider.get_object_prior(crop, "electric scooter", {})
    assert captured_headers.get("X-goog-api-key") == "gm-test-dummy"
    assert p_ok.provider_name == "gemini"
    assert p_ok.canonical_class == "Cyclist"
    assert p_ok.facing_hint == "rear"

    # Malformed / unparseable response -> safe fallback
    def _mock_gemini_bad(req: urllib.request.Request, timeout: float = 15.0):
        return _FakeHTTPResponse({"candidates": [{"content": {"parts": [{"text": "not json at all"}]}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _mock_gemini_bad)
    p_bad = provider.get_object_prior(crop, "electric scooter", {})
    assert p_bad.provider_name == "gemini:fallback"
    assert "parse_error" in p_bad.raw_reason


# ---------------------------------------------------------------------------
# 6. Local4BitProvider tests (VRAM guard, mocked runner, unload)
# ---------------------------------------------------------------------------


def test_local_4bit_provider_vram_guard_runner_and_unload() -> None:
    # Strict max_vram_gb <= 10.0 guard
    with pytest.raises(ValueError, match="max_vram_gb"):
        Local4BitProvider(max_vram_gb=12.0)

    with pytest.raises(ValueError, match="max_vram_gb"):
        Local4BitProvider(max_vram_gb=0.0)

    # Check VRAM estimates for supported Qwen2.5-VL models
    p7b = Local4BitProvider(model_id="Qwen/Qwen2.5-VL-7B-Instruct", load_in_4bit=True, max_vram_gb=10.0)
    p3b_4bit = Local4BitProvider(model_id="Qwen/Qwen2.5-VL-3B-Instruct", load_in_4bit=True, max_vram_gb=4.0)
    p3b_fp16 = Local4BitProvider(model_id="Qwen/Qwen2.5-VL-3B-Instruct", load_in_4bit=False, max_vram_gb=8.0)
    assert p7b.estimate_required_vram_gb() < 10.0
    assert p3b_4bit.estimate_required_vram_gb() < 4.0
    assert p3b_fp16.estimate_required_vram_gb() < 8.0

    # Mocked runner avoids downloading HuggingFace weights
    invocations = 0

    def _mock_runner(crop_bgr: np.ndarray, prompt: str, radar_stats: dict) -> str:
        nonlocal invocations
        invocations += 1
        return json.dumps(
            {
                "canonical_class": "Car",
                "dims_lwh": [4.62, 1.90, 1.70],
                "facing_hint": "broadside",
                "confidence": 0.94,
                "reason": "local qwen mock",
            }
        )

    local = Local4BitProvider(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        load_in_4bit=True,
        max_vram_gb=8.0,
        runner=_mock_runner,
    )
    assert not local.is_loaded
    prior = local.get_object_prior(np.zeros((64, 128, 3), dtype=np.uint8), "suv", {"range_m": 18.0})
    assert local.is_loaded
    assert invocations == 1
    assert prior.provider_name == "local_4bit"
    assert prior.dims_lwh == (4.62, 1.90, 1.70)
    assert prior.facing_hint == "broadside"

    local.unload()
    assert not local.is_loaded


def test_local_4bit_provider_vram_budget_exceeded_falls_back_safely() -> None:
    # 7B 4-bit (~5.8 GB) with a 3.0 GB budget should refuse to OOM and fall back safely
    local = Local4BitProvider(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        load_in_4bit=True,
        max_vram_gb=3.0,
    )
    prior = local.get_object_prior(np.zeros((64, 128, 3), dtype=np.uint8), "car", {})
    assert prior.provider_name == "local_4bit:fallback"
    assert "vram_guard" in prior.raw_reason or "local_error" in prior.raw_reason


# ---------------------------------------------------------------------------
# 7. build_vlm_provider factory & Table 2 export script smoke test
# ---------------------------------------------------------------------------


def test_build_vlm_provider_variants(tmp_path: Path) -> None:
    p_def = build_vlm_provider(None)
    assert isinstance(p_def, DeterministicFallbackProvider)

    p_cached = build_vlm_provider(
        {"provider": "deterministic_fallback", "cache_path": str(tmp_path / "p.json")}
    )
    assert isinstance(p_cached, CachedVLMProvider)
    assert isinstance(p_cached.provider, DeterministicFallbackProvider)

    p_openai = build_vlm_provider({"provider": "openai_compatible", "model": "gpt-4o-mini"})
    assert isinstance(p_openai, OpenAICompatibleProvider)

    p_gemini = build_vlm_provider({"provider": "gemini"})
    assert isinstance(p_gemini, GeminiProvider)

    p_local = build_vlm_provider(
        {"provider": "local_4bit", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "max_vram_gb": 4.0}
    )
    assert isinstance(p_local, Local4BitProvider)

    yaml_path = tmp_path / "vlm_test.yaml"
    yaml_path.write_text(
        "provider: deterministic_fallback\ncache:\n  enabled: true\n  path: "
        + str(tmp_path / "from_yaml.json").replace("\\", "/")
        + "\n",
        encoding="utf-8",
    )
    p_yaml = build_vlm_provider(yaml_path)
    assert isinstance(p_yaml, CachedVLMProvider)

    with pytest.raises(ValueError, match="Unknown VLM provider"):
        build_vlm_provider({"provider": "nonexistent_provider"})


def test_run_vlm_subset_exports_table2_json_and_markdown(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_vlm_subset

    class _MiniDataset:
        source_name = "Synthetic"

        def __init__(self) -> None:
            self._samples = [_make_dummy_sample(f"0000{i:02d}") for i in range(4)]

        def __len__(self) -> int:
            return len(self._samples)

        def __getitem__(self, idx: int) -> FrameSample:
            return self._samples[idx]

    out_dir = tmp_path / "tables"
    cache_dir = tmp_path / "vlm_cache"
    report = run_vlm_subset.run_vlm_subset_benchmark(
        output_dir=out_dir,
        synthetic=False,
        providers=["deterministic_fallback"],
        cache_dir=cache_dir,
        max_frames=4,
        max_boxes=10,
        dataset=_MiniDataset(),
    )

    json_path = out_dir / "table2_vlm_subset.json"
    md_path = out_dir / "table2_vlm_subset.md"
    assert json_path.exists()
    assert md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["metadata"]["dataset_source"] == "Synthetic"
    assert len(loaded["rows"]) == 1
    assert loaded["rows"][0]["provider"] == "deterministic_fallback"
    assert loaded["rows"][0]["num_boxes"] == 4
    assert loaded["rows"][0]["class_accuracy"] == 1.0

    md_text = md_path.read_text(encoding="utf-8")
    assert "Table 2" in md_text
    assert "deterministic_fallback" in md_text
    assert "Synthetic" in md_text


def test_yolo_world_cache_classmethod_api_and_repo_vlm_yaml(tmp_path: Path) -> None:
    # Verify class-level save/load compatibility used by waitlift4d.cli
    out_file = tmp_path / "cls_api.json"
    dets_map = {
        "000010": [Detection2D(bbox_xyxy=(10.0, 20.0, 120.0, 200.0), score=0.77, label="car")]
    }
    YOLOWorldCache.save(out_file, dets_map)
    loaded = YOLOWorldCache.load(out_file)
    assert "000010" in loaded
    assert len(loaded["000010"]) == 1
    assert loaded["000010"][0].label == "car"

    # Verify repo configs/vlm.yaml loads cleanly for all provider modes
    repo_yaml = Path(__file__).resolve().parents[1] / "configs" / "vlm.yaml"
    if repo_yaml.exists():
        import yaml

        cfg = yaml.safe_load(repo_yaml.read_text(encoding="utf-8"))
        cfg["cache_dir"] = str(tmp_path / "yaml_cache")
        p_fb = build_vlm_provider(cfg)
        assert isinstance(p_fb, CachedVLMProvider)
        assert isinstance(p_fb.provider, DeterministicFallbackProvider)

        cfg_local = dict(cfg, provider="local_4bit", use_cache=False)
        p_loc = build_vlm_provider(cfg_local)
        assert isinstance(p_loc, Local4BitProvider)
        assert p_loc.max_vram_gb <= 10.0


def test_decoupled_vlm_provider_modes_and_factory() -> None:
    from waitlift4d.types import ObjectPrior
    from waitlift4d.vlm.base import BaseVLMProvider, DecoupledVLMProvider

    class _StubVLM(BaseVLMProvider):
        provider_name = "stub_vlm"

        def get_object_prior(self, crop_bgr: np.ndarray, label_2d: str, radar_stats: dict) -> ObjectPrior:
            if label_2d == "person":
                return ObjectPrior("Cyclist", (2.8, 1.1, 2.0), "rear", 0.9, "stub_vlm", "on_bike")
            return ObjectPrior("Car", (5.9, 2.2, 1.9), "broadside", 0.85, "stub_vlm", "side_view")

    crop = np.full((80, 80, 3), 120, dtype=np.uint8)
    stub = _StubVLM()
    fb = DeterministicFallbackProvider()

    # 1) full mode passes VLM output unchanged
    p_full = DecoupledVLMProvider(stub, mode="full", anchor_provider=fb).get_object_prior(crop, "person", {})
    assert p_full.canonical_class == "Cyclist"
    assert p_full.dims_lwh == (2.8, 1.1, 2.0)
    assert p_full.facing_hint == "rear"

    # 2) decoupled_dims keeps VLM class & facing, swaps dims to canonical anchor of VLM class
    p_dd_flip = DecoupledVLMProvider(stub, mode="decoupled_dims", anchor_provider=fb).get_object_prior(
        crop, "person", {}
    )
    assert p_dd_flip.canonical_class == "Cyclist"
    assert p_dd_flip.facing_hint == "rear"
    assert p_dd_flip.dims_lwh == fb.get_object_prior(crop, "Cyclist", {}).dims_lwh

    # Fine-grained label preserved when canonical class matches fallback
    p_dd_same = DecoupledVLMProvider(stub, mode="decoupled_dims", anchor_provider=fb).get_object_prior(
        crop, "suv", {}
    )
    assert p_dd_same.canonical_class == "Car"
    assert p_dd_same.facing_hint == "broadside"
    assert p_dd_same.dims_lwh == fb.get_object_prior(crop, "suv", {}).dims_lwh

    # 3) decoupled_facing keeps fallback class & dims, adopts only VLM facing_hint
    p_df = DecoupledVLMProvider(stub, mode="decoupled_facing", anchor_provider=fb).get_object_prior(
        crop, "person", {}
    )
    assert p_df.canonical_class == "Pedestrian"
    assert p_df.dims_lwh == fb.get_object_prior(crop, "person", {}).dims_lwh
    assert p_df.facing_hint == "rear"

    # 4) decoupled_class keeps VLM class (and its canonical anchor dims) + fallback facing_hint
    p_dc = DecoupledVLMProvider(stub, mode="decoupled_class", anchor_provider=fb).get_object_prior(
        crop, "person", {}
    )
    assert p_dc.canonical_class == "Cyclist"
    assert p_dc.dims_lwh == fb.get_object_prior(crop, "Cyclist", {}).dims_lwh
    assert p_dc.facing_hint == fb.get_object_prior(crop, "person", {}).facing_hint

    # 5) Invalid mode raises ValueError & build_vlm_provider supports decouple_mode
    with pytest.raises(ValueError, match="Invalid DecoupledVLMProvider mode"):
        DecoupledVLMProvider(stub, mode="invalid_mode")

    built = build_vlm_provider({"provider": "fallback", "decouple_mode": "decoupled_dims"})
    assert isinstance(built, DecoupledVLMProvider)
    assert built.mode == "decoupled_dims"

    built_cls = build_vlm_provider({"provider": "fallback", "decouple_mode": "decoupled_class"})
    assert isinstance(built_cls, DecoupledVLMProvider)
    assert built_cls.mode == "decoupled_class"

