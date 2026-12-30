"""TJ4DRadSet (KITTI-layout) 4D radar + monocular camera dataset loader."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from waitlift4d.data.base import BaseRadarCameraDataset, assert_zero_split_leakage
from waitlift4d.types import FrameSample, canonicalize_label, wrap_angle


def parse_kitti_calib(calib_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse KITTI/TJ4DRadSet calibration file into (P2, Tr_radar_to_cam).

    If R0_rect is present, it is folded into Tr_radar_to_cam so that:
        p_cam = Tr_radar_to_cam @ [X, Y, Z, 1]^T
        uv = (P2 @ p_cam)[:2] / (P2 @ p_cam)[2]
    matches rectified KITTI image_2 and label_2 coordinates directly.
    """
    calib_path = Path(calib_path)
    entries: dict[str, np.ndarray] = {}
    with calib_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            vals = [float(x) for x in val.strip().split()]
            if vals:
                entries[key.strip()] = np.asarray(vals, dtype=np.float64)

    if "P2" not in entries:
        raise ValueError(f"Missing 'P2' projection matrix in calibration file: {calib_path}")
    P2 = entries["P2"].reshape(3, 4)

    tr_key = None
    for candidate in ("Tr_radar_to_cam", "Tr_velo_to_cam", "Tr_velo2cam", "Tr_lidar_to_cam"):
        if candidate in entries:
            tr_key = candidate
            break
    if tr_key is None:
        raise ValueError(
            f"Missing radar/velodyne-to-camera transform in calibration file: {calib_path}"
        )

    tr_vals = entries[tr_key]
    if tr_vals.size == 12:
        Tr_3x4 = tr_vals.reshape(3, 4)
        Tr_4x4 = np.eye(4, dtype=np.float64)
        Tr_4x4[:3, :] = Tr_3x4
    elif tr_vals.size == 16:
        Tr_4x4 = tr_vals.reshape(4, 4)
    else:
        raise ValueError(f"Unexpected size {tr_vals.size} for {tr_key} in {calib_path}")

    R0_4x4 = np.eye(4, dtype=np.float64)
    if "R0_rect" in entries:
        r0 = entries["R0_rect"]
        if r0.size == 9:
            R0_4x4[:3, :3] = r0.reshape(3, 3)
        elif r0.size == 16:
            R0_4x4 = r0.reshape(4, 4)

    Tr_radar_to_cam = R0_4x4 @ Tr_4x4
    return P2, Tr_radar_to_cam


def kitti_cam_box_to_radar(
    h: float,
    w: float,
    l: float,
    x_c: float,
    y_c_bot: float,
    z_c: float,
    ry: float,
    Tr_radar_to_cam: np.ndarray,
) -> np.ndarray:
    """Convert a KITTI label_2 box (bottom-center cam frame) to Radar frame [x,y,z,l,w,h,yaw]."""
    y_c_center = float(y_c_bot) - float(h) / 2.0
    p_cam_hom = np.array([float(x_c), y_c_center, float(z_c), 1.0], dtype=np.float64)
    Tr_cam_to_radar = np.linalg.inv(np.asarray(Tr_radar_to_cam, dtype=np.float64))
    p_radar = Tr_cam_to_radar @ p_cam_hom
    yaw_rad = wrap_angle(-float(ry) - np.pi / 2.0)
    return np.array(
        [p_radar[0], p_radar[1], p_radar[2], float(l), float(w), float(h), yaw_rad],
        dtype=np.float64,
    )


def radar_box_to_kitti_cam(
    box_7: np.ndarray,
    Tr_radar_to_cam: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Convert a Radar-frame box [x,y,z,l,w,h,yaw] to KITTI (h, w, l, x_c, y_c_bot, z_c, ry)."""
    x, y, z, l, w, h, yaw_rad = [float(v) for v in box_7]
    p_radar_hom = np.array([x, y, z, 1.0], dtype=np.float64)
    p_cam = np.asarray(Tr_radar_to_cam, dtype=np.float64) @ p_radar_hom
    y_c_bot = float(p_cam[1]) + h / 2.0
    ry = wrap_angle(-yaw_rad - np.pi / 2.0)
    return (h, w, l, float(p_cam[0]), y_c_bot, float(p_cam[2]), ry)


def parse_kitti_labels(
    label_path: str | Path,
    Tr_radar_to_cam: np.ndarray,
) -> tuple[np.ndarray, list[str], list[int] | None]:
    """Parse KITTI label_2 file into Radar-frame gt_boxes_3d, canonical labels, and optional track_ids."""
    label_path = Path(label_path)
    boxes: list[np.ndarray] = []
    labels: list[str] = []
    track_ids: list[int] = []
    has_track_ids = False

    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            raw_cls = parts[0]
            if raw_cls.lower() == "dontcare":
                continue
            h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
            if h <= 0.0 or w <= 0.0 or l <= 0.0:
                continue
            x_c, y_c_bot, z_c = float(parts[11]), float(parts[12]), float(parts[13])
            ry = float(parts[14])

            box_radar = kitti_cam_box_to_radar(
                h=h,
                w=w,
                l=l,
                x_c=x_c,
                y_c_bot=y_c_bot,
                z_c=z_c,
                ry=ry,
                Tr_radar_to_cam=Tr_radar_to_cam,
            )
            boxes.append(box_radar)
            labels.append(canonicalize_label(raw_cls))

            if len(parts) >= 16:
                try:
                    tid = int(float(parts[15]))
                    track_ids.append(tid)
                    has_track_ids = True
                except ValueError:
                    track_ids.append(-1)

    if boxes:
        gt_boxes = np.stack(boxes, axis=0).astype(np.float64)
    else:
        gt_boxes = np.zeros((0, 7), dtype=np.float64)

    gt_track_ids = track_ids if (has_track_ids and len(track_ids) == len(boxes)) else None
    return gt_boxes, labels, gt_track_ids


def load_radar_bin(bin_path: str | Path) -> np.ndarray:
    """Load TJ4DRadSet N x 8 float32 binary radar point cloud."""
    raw = np.fromfile(str(bin_path), dtype=np.float32)
    if raw.size == 0:
        return np.zeros((0, 8), dtype=np.float32)
    if raw.size % 8 != 0:
        raise ValueError(
            f"Radar binary file {bin_path} has {raw.size} float32 values, "
            f"not divisible by 8 columns [X, Y, Z, V_r, Range, Power, Alpha, Beta]."
        )
    return raw.reshape(-1, 8)


def _euler_rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _parse_pose_file(
    pose_path: Path,
    origin_lla: list[float | None] | None = None,
) -> np.ndarray | None:
    """Parse an optional per-frame pose/oxts/gnss text file into a 4x4 SE(3) matrix."""
    if not pose_path.exists():
        return None
    text = pose_path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    vals = [float(x) for x in text.replace(",", " ").split()]
    if len(vals) == 16:
        return np.asarray(vals, dtype=np.float64).reshape(4, 4)
    if len(vals) == 12:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :] = np.asarray(vals, dtype=np.float64).reshape(3, 4)
        return mat
    if len(vals) >= 6:
        # KITTI oxts/gnss style: lat lon alt roll pitch yaw ...
        lat, lon, alt, roll, pitch, yaw = vals[:6]
        if abs(lat) <= 90.0 and abs(lon) <= 180.0 and (abs(lat) > 1.0 or abs(lon) > 1.0):
            earth_r = 6378137.0
            if origin_lla is not None and origin_lla[0] is None:
                origin_lla[0] = lat
                origin_lla[1] = lon
                origin_lla[2] = alt
            lat0 = origin_lla[0] if (origin_lla is not None and origin_lla[0] is not None) else lat
            lon0 = origin_lla[1] if (origin_lla is not None and origin_lla[1] is not None) else lon
            alt0 = origin_lla[2] if (origin_lla is not None and origin_lla[2] is not None) else alt
            scale = math.cos(math.radians(lat0))
            tx = scale * earth_r * math.radians(lon - lon0)
            ty = earth_r * math.radians(lat - lat0)
            tz = alt - alt0
        else:
            tx, ty, tz = lat, lon, alt
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = _euler_rpy_to_rot(roll, pitch, yaw)
        mat[:3, 3] = [tx, ty, tz]
        return mat
    return None


class TJ4DDataset(BaseRadarCameraDataset):
    """TJ4DRadSet dataset in KITTI layout (`image_2`, `calib`, `label_2`, `velodyne`).

    Supports deterministic sequence-level 10% `train_cal` vs `test` splitting with
    zero-leakage enforcement and automatic optional ego-pose detection (`poses/`,
    `oxts/`, `gnss/`).
    """

    source_name: str = "TJ4DRadSet"

    def __init__(
        self,
        root: str | Path,
        split: str = "all",
        cal_fraction: float = 0.10,
        split_seed: int = 42,
        fps: float = 10.0,
        default_seq_chunk: int = 150,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.cal_fraction = float(cal_fraction)
        self.split_seed = int(split_seed)
        self.fps = float(fps)
        self.default_seq_chunk = int(default_seq_chunk)

        if not self.root.exists():
            raise FileNotFoundError(
                f"TJ4DRadSet root directory does not exist: '{self.root}'.\n"
                f"Expected KITTI layout under '<root>' or '<root>/training' containing:\n"
                f"  image_2/   calib/   label_2/   velodyne/ (N x 8 float32 .bin)\n"
                f"If awaiting TJ4DRadSet NDA approval, run with --synthetic to use "
                f"SyntheticRadarCameraDataset."
            )

        self.data_dir = self._resolve_data_dir(self.root)
        self.image_dir = self.data_dir / "image_2"
        self.calib_dir = self.data_dir / "calib"
        self.label_dir = self.data_dir / "label_2"
        self.velodyne_dir = self.data_dir / "velodyne"

        missing = [
            name
            for name, d in (
                ("image_2", self.image_dir),
                ("calib", self.calib_dir),
                ("velodyne", self.velodyne_dir),
            )
            if not d.is_dir()
        ]
        if missing:
            raise FileNotFoundError(
                f"TJ4DRadSet directory '{self.data_dir}' is missing required subdirectories: "
                f"{missing}. Expected KITTI layout: image_2/, calib/, label_2/, velodyne/."
            )

        self.pose_dir: Path | None = self._detect_pose_dir(self.data_dir, self.root)
        self.has_ego_pose: bool = self.pose_dir is not None
        self.radar_track_label_dir: Path | None = self._detect_radar_track_label_dir(
            self.data_dir, self.root
        )
        self._radar_track_cache: dict[str, dict[int, list[tuple[str, int]]]] = {}

        # Discover frame IDs from velodyne .bin files
        bin_files = sorted(self.velodyne_dir.glob("*.bin"))
        if not bin_files:
            raise FileNotFoundError(f"No .bin radar point cloud files found in '{self.velodyne_dir}'.")

        all_frame_ids = [p.stem for p in bin_files]
        frame_to_seq = self._assign_sequences(all_frame_ids)

        # Build sequence -> ordered frame_ids map
        seq_to_frame_ids: dict[str, list[str]] = {}
        for fid in all_frame_ids:
            sid = frame_to_seq[fid]
            seq_to_frame_ids.setdefault(sid, []).append(fid)

        # Build deterministic zero-leakage sequence splits
        self._train_cal_seqs, self._test_seqs = self._build_sequence_splits(
            all_seqs=sorted(seq_to_frame_ids.keys()),
            frame_to_seq=frame_to_seq,
        )
        assert_zero_split_leakage(self._train_cal_seqs, self._test_seqs)
        self._all_seqs = sorted(seq_to_frame_ids.keys())

        if split == "all":
            active_seqs = self._all_seqs
        elif split == "train":
            test_set = set(self._test_seqs)
            active_seqs = [s for s in self._all_seqs if s not in test_set]
        elif split == "train_cal":
            active_seqs = self._train_cal_seqs
        elif split == "test":
            active_seqs = self._test_seqs
        else:
            raise ValueError(f"Unknown split '{split}'. Expected one of 'all', 'train', 'train_cal', 'test'.")

        self._records: list[dict[str, object]] = []
        self._seq_to_indices: dict[str, list[int]] = {}
        self._seq_origin_lla: dict[str, list[float | None]] = {}

        for sid in active_seqs:
            fids = seq_to_frame_ids[sid]
            self._seq_origin_lla[sid] = [None, None, None]
            for local_idx, fid in enumerate(fids):
                global_idx = len(self._records)
                self._records.append(
                    {
                        "frame_id": fid,
                        "seq_id": sid,
                        "timestamp_s": local_idx / self.fps,
                    }
                )
                self._seq_to_indices.setdefault(sid, []).append(global_idx)

    @staticmethod
    def _resolve_data_dir(root: Path) -> Path:
        if (root / "velodyne").is_dir() and (root / "calib").is_dir():
            return root
        if (root / "training" / "velodyne").is_dir():
            return root / "training"
        return root

    @staticmethod
    def _detect_pose_dir(data_dir: Path, root: Path) -> Path | None:
        for base in (data_dir, root):
            for name in ("poses", "oxts", "gnss"):
                candidate = base / name
                if candidate.is_dir() and any(candidate.iterdir()):
                    return candidate
        return None

    @staticmethod
    def _detect_radar_track_label_dir(data_dir: Path, root: Path) -> Path | None:
        for base in (root, data_dir):
            candidate = base / "radar_track_labels"
            if candidate.is_dir() and any(candidate.iterdir()):
                return candidate
        return None

    def _load_seq_radar_track_labels(self, seq_prefix: str) -> dict[int, list[tuple[str, int]]]:
        """Lazy-load per-frame (canonical_label, track_id) lists from 0{SS}_radarlabel.txt."""
        if seq_prefix in self._radar_track_cache:
            return self._radar_track_cache[seq_prefix]

        by_frame: dict[int, list[tuple[str, int]]] = {}
        if self.radar_track_label_dir is not None:
            path = self.radar_track_label_dir / f"0{seq_prefix}_radarlabel.txt"
            if not path.is_file():
                path = self.radar_track_label_dir / f"{seq_prefix}_radarlabel.txt"
            if path.is_file():
                with path.open("r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 13:
                            continue
                        raw_cls = parts[2]
                        if raw_cls.lower() == "dontcare":
                            continue
                        try:
                            frame_idx = int(parts[0])
                            track_id = int(float(parts[1]))
                            h, w, l = float(parts[10]), float(parts[11]), float(parts[12])
                        except ValueError:
                            continue
                        if h <= 0.0 or w <= 0.0 or l <= 0.0:
                            continue
                        by_frame.setdefault(frame_idx, []).append(
                            (canonicalize_label(raw_cls), track_id)
                        )

        self._radar_track_cache[seq_prefix] = by_frame
        return by_frame

    def _assign_sequences(self, frame_ids: list[str]) -> dict[str, str]:
        # 1. Explicit sequence mapping file if provided
        for candidate in (
            self.data_dir / "sequences.json",
            self.root / "sequences.json",
            self.root / "ImageSets" / "sequences.json",
        ):
            if candidate.is_file():
                mapping = json.loads(candidate.read_text(encoding="utf-8"))
                if all(fid in mapping for fid in frame_ids):
                    return {fid: str(mapping[fid]) for fid in frame_ids}

        # 2. Prefix convention like "<seq_id>_<frame_num>"
        if all("_" in fid for fid in frame_ids):
            return {fid: fid.rsplit("_", 1)[0] for fid in frame_ids}

        # 3. Official TJ4DRadSet 6-digit numeric SSFFFF convention (SS in 00..43)
        if frame_ids and all(len(fid) == 6 and fid.isdigit() for fid in frame_ids):
            seq_prefixes = {int(fid[:2]) for fid in frame_ids}
            if all(0 <= sp <= 43 for sp in seq_prefixes):
                return {fid: f"seq_{fid[:2]}" for fid in frame_ids}

        # 4. Numeric contiguous run grouping (gaps > 1 split sequences)
        if all(fid.isdigit() for fid in frame_ids):
            nums = [int(fid) for fid in frame_ids]
            runs: list[list[str]] = [[frame_ids[0]]]
            for prev_n, cur_n, cur_fid in zip(nums[:-1], nums[1:], frame_ids[1:]):
                if cur_n - prev_n > 1:
                    runs.append([cur_fid])
                else:
                    runs[-1].append(cur_fid)
            # If everything is a single long contiguous run, chunk deterministically
            if len(runs) == 1 and len(frame_ids) > self.default_seq_chunk:
                mapping: dict[str, str] = {}
                for i, fid in enumerate(frame_ids):
                    seq_idx = i // self.default_seq_chunk
                    mapping[fid] = f"seq_{seq_idx:03d}"
                return mapping
            mapping = {}
            for seq_idx, run in enumerate(runs):
                sid = f"seq_{seq_idx:03d}"
                for fid in run:
                    mapping[fid] = sid
            return mapping

        return {fid: "seq_000" for fid in frame_ids}

    def _read_imageset(self, filename: str) -> set[str]:
        for base in (self.root / "ImageSets", self.data_dir / "ImageSets"):
            path = base / filename
            if path.is_file():
                lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                return set(lines)
        return set()

    def _build_sequence_splits(
        self,
        all_seqs: list[str],
        frame_to_seq: dict[str, str],
    ) -> tuple[list[str], list[str]]:
        if not all_seqs:
            return [], []

        test_fids = self._read_imageset("test.txt")
        train_fids = self._read_imageset("train.txt") | self._read_imageset("val.txt")

        if test_fids:
            test_seq_set = {frame_to_seq[fid] for fid in test_fids if fid in frame_to_seq}
            non_test_seqs = sorted([s for s in all_seqs if s not in test_seq_set])
            if train_fids:
                train_pool = sorted(
                    {frame_to_seq[fid] for fid in train_fids if fid in frame_to_seq} - test_seq_set
                )
            else:
                train_pool = non_test_seqs

            if not train_pool:
                return [], sorted(test_seq_set)
            rng = np.random.default_rng(self.split_seed)
            perm = rng.permutation(len(train_pool))
            n_cal = max(1, int(round(self.cal_fraction * len(train_pool))))
            n_cal = min(n_cal, len(train_pool))
            cal_seqs = sorted(train_pool[i] for i in perm[:n_cal])
            return cal_seqs, sorted(test_seq_set)

        if len(all_seqs) == 1:
            return [], list(all_seqs)

        rng = np.random.default_rng(self.split_seed)
        perm = rng.permutation(len(all_seqs))
        n_cal = max(1, int(round(self.cal_fraction * len(all_seqs))))
        n_cal = min(n_cal, len(all_seqs) - 1)
        cal_idx = set(int(i) for i in perm[:n_cal])
        cal_seqs = sorted(all_seqs[i] for i in range(len(all_seqs)) if i in cal_idx)
        test_seqs = sorted(all_seqs[i] for i in range(len(all_seqs)) if i not in cal_idx)
        return cal_seqs, test_seqs

    def _find_image_path(self, frame_id: str) -> Path:
        for ext in (".png", ".jpg", ".jpeg"):
            p = self.image_dir / f"{frame_id}{ext}"
            if p.is_file():
                return p
        return self.image_dir / f"{frame_id}.png"

    def _read_image_hw(self, img_path: Path) -> tuple[int, int]:
        if img_path.is_file():
            with Image.open(img_path) as im:
                w, h = im.size
                return (int(h), int(w))
        return (960, 1280)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> FrameSample:
        rec = self._records[idx]
        frame_id = str(rec["frame_id"])
        seq_id = str(rec["seq_id"])
        timestamp_s = float(rec["timestamp_s"])

        img_path = self._find_image_path(frame_id)
        image_hw = self._read_image_hw(img_path)
        radar_points = load_radar_bin(self.velodyne_dir / f"{frame_id}.bin")
        P2, Tr_radar_to_cam = parse_kitti_calib(self.calib_dir / f"{frame_id}.txt")

        ego_pose: np.ndarray | None = None
        if self.pose_dir is not None:
            ego_pose = _parse_pose_file(
                self.pose_dir / f"{frame_id}.txt",
                origin_lla=self._seq_origin_lla.get(seq_id),
            )

        gt_boxes_3d: np.ndarray | None = None
        gt_labels: list[str] | None = None
        gt_track_ids: list[int] | None = None
        label_file = self.label_dir / f"{frame_id}.txt"
        if label_file.is_file():
            gt_boxes_3d, gt_labels, gt_track_ids = parse_kitti_labels(label_file, Tr_radar_to_cam)
            if (
                gt_track_ids is None
                and gt_labels is not None
                and len(gt_labels) > 0
                and self.radar_track_label_dir is not None
                and len(frame_id) == 6
                and frame_id.isdigit()
            ):
                seq_tracks = self._load_seq_radar_track_labels(frame_id[:2])
                candidates = seq_tracks.get(int(frame_id[2:]), [])
                if len(candidates) == len(gt_labels) and all(
                    c_lbl == g_lbl for (c_lbl, _), g_lbl in zip(candidates, gt_labels)
                ):
                    gt_track_ids = [tid for _, tid in candidates]

        return FrameSample(
            frame_id=frame_id,
            seq_id=seq_id,
            timestamp_s=timestamp_s,
            image_path=str(img_path) if img_path.is_file() else "",
            image_hw=image_hw,
            radar_points=radar_points,
            P2=P2,
            Tr_radar_to_cam=Tr_radar_to_cam,
            ego_pose=ego_pose,
            gt_boxes_3d=gt_boxes_3d,
            gt_labels=gt_labels,
            gt_track_ids=gt_track_ids,
            gt_velocities_xy=None,
        )

    def get_sequence_frames(self, seq_id: str) -> list[int]:
        if seq_id not in self._seq_to_indices:
            raise KeyError(f"Unknown sequence ID '{seq_id}' in split '{self.split}'.")
        return list(self._seq_to_indices[seq_id])

    def get_split_sequences(self, split: str) -> list[str]:
        if split == "train_cal":
            return list(self._train_cal_seqs)
        if split == "test":
            return list(self._test_seqs)
        if split == "train":
            test_set = set(self._test_seqs)
            return [s for s in self._all_seqs if s not in test_set]
        if split == "all":
            return list(self._all_seqs)
        raise ValueError(f"Unknown split '{split}'. Expected one of 'train_cal', 'train', 'test', 'all'.")


__all__ = [
    "TJ4DDataset",
    "parse_kitti_calib",
    "parse_kitti_labels",
    "load_radar_bin",
    "kitti_cam_box_to_radar",
    "radar_box_to_kitti_cam",
]
