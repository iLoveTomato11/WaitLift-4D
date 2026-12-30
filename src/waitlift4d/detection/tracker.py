"""Pure-CPU ByteTrack-style two-stage Hungarian IoU 2D tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from waitlift4d.types import Detection2D, canonicalize_label


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise axis-aligned 2D IoU matrix between (M, 4) and (N, 4) xyxy boxes."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0] if a.ndim == 2 else 0, b.shape[0] if b.ndim == 2 else 0), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.zeros_like(inter, dtype=np.float64)
    valid = union > 1e-9
    iou[valid] = inter[valid] / union[valid]
    return iou


def _xyxy_to_cxcywh(xyxy: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    w = max(1.0, float(x2) - float(x1))
    h = max(1.0, float(y2) - float(y1))
    cx = float(x1) + 0.5 * w
    cy = float(y1) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = state
    half_w = 0.5 * max(1.0, float(w))
    half_h = 0.5 * max(1.0, float(h))
    return np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dtype=np.float64)


@dataclass
class _TrackState:
    track_id: int
    canonical_class: str
    raw_label: str
    state_cxcywh: np.ndarray       # [cx, cy, w, h]
    velocity_cxcywh: np.ndarray    # [vx, vy, vw, vh] per frame
    score: float
    last_frame: int
    hits: int = 1
    age_since_update: int = 0
    is_lost: bool = False

    def predict(self, dt_frames: int = 1) -> np.ndarray:
        """Advance state by constant-velocity motion model and return predicted xyxy."""
        dt = float(max(1, dt_frames))
        # Dampen scale drift during multi-frame coasts while preserving translation velocity
        scale_damp = 0.5 if self.age_since_update > 0 else 1.0
        pred = self.state_cxcywh.copy()
        pred[0] += self.velocity_cxcywh[0] * dt
        pred[1] += self.velocity_cxcywh[1] * dt
        pred[2] = max(1.0, pred[2] + self.velocity_cxcywh[2] * dt * scale_damp)
        pred[3] = max(1.0, pred[3] + self.velocity_cxcywh[3] * dt * scale_damp)
        self.state_cxcywh = pred
        return _cxcywh_to_xyxy(self.state_cxcywh)

    def current_xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.state_cxcywh)

    def update(
        self,
        det: Detection2D,
        frame_idx: int,
        vel_alpha: float = 0.5,
    ) -> None:
        obs = _xyxy_to_cxcywh(det.bbox_xyxy)
        dt = max(1, frame_idx - self.last_frame)
        # Estimate instantaneous velocity from the last matched anchor (state already predicted
        # forward by age_since_update + 1 steps, so reconstruct previous anchor).
        # Using predicted state innovation directly gives stable smoothing:
        innovation = obs - self.state_cxcywh
        new_vel = self.velocity_cxcywh + (1.0 - vel_alpha) * (innovation / float(dt))
        # Clamp scale velocity to prevent bbox blow-up
        new_vel[2] = float(np.clip(new_vel[2], -0.25 * obs[2], 0.25 * obs[2]))
        new_vel[3] = float(np.clip(new_vel[3], -0.25 * obs[3], 0.25 * obs[3]))

        self.velocity_cxcywh = new_vel
        self.state_cxcywh = obs
        self.score = float(det.score)
        self.raw_label = str(det.label)
        self.canonical_class = canonicalize_label(det.label)
        self.last_frame = frame_idx
        self.hits += 1
        self.age_since_update = 0
        self.is_lost = False


class IoUByteTracker:
    """ByteTrack-style two-stage Hungarian IoU tracker with constant-velocity prediction.

    Features:
    - Pure CPU (NumPy + SciPy `linear_sum_assignment`), < 1 ms/frame.
    - Stage 1: Active tracklets matched to high-confidence detections (`score >= high_thresh`).
    - Stage 2: Remaining unmatched active tracklets matched to low-confidence detections
      (`low_thresh <= score < high_thresh`) to survive temporary detector score drops.
    - Stage 2b: Remaining unmatched high-confidence detections matched to recently lost
      tracklets to recover short occlusions without ID switches.
    - Class-consistent matching via canonical WaitLift-4D class labels.
    """

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        match_thresh: float = 0.3,
        low_match_thresh: float = 0.2,
        lost_match_thresh: float = 0.25,
        new_track_thresh: float | None = None,
        max_age: int = 8,
        vel_alpha: float = 0.5,
        class_consistent: bool = True,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_thresh = float(match_thresh)
        self.low_match_thresh = float(low_match_thresh)
        self.lost_match_thresh = float(lost_match_thresh)
        self.new_track_thresh = float(high_thresh if new_track_thresh is None else new_track_thresh)
        self.max_age = int(max_age)
        self.vel_alpha = float(vel_alpha)
        self.class_consistent = bool(class_consistent)

        self._next_track_id: int = 1
        self._frame_count: int = 0
        self._active_tracks: list[_TrackState] = []
        self._lost_tracks: list[_TrackState] = []

    def reset(self) -> None:
        """Reset tracker state for a new sequence."""
        self._next_track_id = 1
        self._frame_count = 0
        self._active_tracks.clear()
        self._lost_tracks.clear()

    def _match(
        self,
        tracks: list[_TrackState],
        detections: list[Detection2D],
        iou_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Run class-consistent Hungarian matching on (1 - IoU) cost matrix."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        track_boxes = np.stack([t.current_xyxy() for t in tracks], axis=0)
        det_boxes = np.array([d.bbox_xyxy for d in detections], dtype=np.float64)
        iou_mat = compute_iou_matrix(track_boxes, det_boxes)

        cost = 1.0 - iou_mat
        infeasible = 1e6
        if self.class_consistent:
            det_classes = [canonicalize_label(d.label) for d in detections]
            for ti, trk in enumerate(tracks):
                for di, dcls in enumerate(det_classes):
                    if trk.canonical_class != dcls:
                        cost[ti, di] = infeasible

        # Also block pairs below IoU threshold from distorting optimal assignment
        cost[iou_mat < iou_thresh] = infeasible

        row_ind, col_ind = linear_sum_assignment(cost)

        matched: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if cost[r, c] < infeasible * 0.5 and iou_mat[r, c] >= iou_thresh:
                matched.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(detections)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update(
        self,
        detections: list[Detection2D],
        frame_idx: int | None = None,
    ) -> list[Detection2D]:
        """Update tracker with current frame's 2D detections and return tracked detections."""
        self._frame_count += 1
        cur_frame = self._frame_count if frame_idx is None else int(frame_idx)

        # Predict existing active and lost tracklets forward by 1 step
        for trk in self._active_tracks:
            trk.predict(dt_frames=1)
        for trk in self._lost_tracks:
            trk.predict(dt_frames=1)

        # Split detections into ByteTrack high and low score buckets
        high_dets: list[Detection2D] = []
        low_dets: list[Detection2D] = []
        for det in detections:
            if det.score >= self.high_thresh:
                high_dets.append(det)
            elif det.score >= self.low_thresh:
                low_dets.append(det)

        outputs: list[Detection2D] = []
        next_active: list[_TrackState] = []

        # Stage 1: Active tracks <-> High-confidence detections
        matched_1, unmatched_active_idx, unmatched_high_idx = self._match(
            self._active_tracks, high_dets, self.match_thresh
        )
        for ti, di in matched_1:
            trk = self._active_tracks[ti]
            det = high_dets[di]
            trk.update(det, cur_frame, vel_alpha=self.vel_alpha)
            next_active.append(trk)
            outputs.append(
                Detection2D(
                    bbox_xyxy=det.bbox_xyxy,
                    score=float(det.score),
                    label=str(det.label),
                    track_id=trk.track_id,
                )
            )

        # Stage 2: Remaining active tracks <-> Low-confidence detections
        rem_active = [self._active_tracks[i] for i in unmatched_active_idx]
        matched_2, still_unmatched_active_idx, _ = self._match(
            rem_active, low_dets, self.low_match_thresh
        )
        for ti, di in matched_2:
            trk = rem_active[ti]
            det = low_dets[di]
            trk.update(det, cur_frame, vel_alpha=self.vel_alpha)
            next_active.append(trk)
            outputs.append(
                Detection2D(
                    bbox_xyxy=det.bbox_xyxy,
                    score=float(det.score),
                    label=str(det.label),
                    track_id=trk.track_id,
                )
            )

        # Unmatched active tracks move to lost pool
        newly_lost: list[_TrackState] = []
        for ti in still_unmatched_active_idx:
            trk = rem_active[ti]
            trk.age_since_update += 1
            trk.is_lost = True
            if trk.age_since_update <= self.max_age:
                newly_lost.append(trk)

        # Stage 2b: Remaining high-confidence detections <-> Previously lost tracks
        rem_high = [high_dets[i] for i in unmatched_high_idx]
        matched_lost, unmatched_lost_idx, still_unmatched_high_idx = self._match(
            self._lost_tracks, rem_high, self.lost_match_thresh
        )
        for ti, di in matched_lost:
            trk = self._lost_tracks[ti]
            det = rem_high[di]
            trk.update(det, cur_frame, vel_alpha=self.vel_alpha)
            next_active.append(trk)
            outputs.append(
                Detection2D(
                    bbox_xyxy=det.bbox_xyxy,
                    score=float(det.score),
                    label=str(det.label),
                    track_id=trk.track_id,
                )
            )

        # Retain non-expired previously lost tracks
        kept_lost: list[_TrackState] = []
        for ti in unmatched_lost_idx:
            trk = self._lost_tracks[ti]
            trk.age_since_update += 1
            if trk.age_since_update <= self.max_age:
                kept_lost.append(trk)

        # Spawn new tracklets for unmatched high-confidence detections
        for di in still_unmatched_high_idx:
            det = rem_high[di]
            if det.score >= self.new_track_thresh:
                tid = self._next_track_id
                self._next_track_id += 1
                new_trk = _TrackState(
                    track_id=tid,
                    canonical_class=canonicalize_label(det.label),
                    raw_label=str(det.label),
                    state_cxcywh=_xyxy_to_cxcywh(det.bbox_xyxy),
                    velocity_cxcywh=np.zeros(4, dtype=np.float64),
                    score=float(det.score),
                    last_frame=cur_frame,
                )
                next_active.append(new_trk)
                outputs.append(
                    Detection2D(
                        bbox_xyxy=det.bbox_xyxy,
                        score=float(det.score),
                        label=str(det.label),
                        track_id=tid,
                    )
                )

        self._active_tracks = next_active
        self._lost_tracks = kept_lost + newly_lost
        outputs.sort(key=lambda d: (d.track_id if d.track_id is not None else 10**9, -d.score))
        return outputs

    def track_sequence(
        self,
        detections_per_frame: list[list[Detection2D]] | dict[str, list[Detection2D]],
    ) -> list[list[Detection2D]] | dict[str, list[Detection2D]]:
        """Run tracking across an ordered sequence of frames (list or frame_id dict)."""
        self.reset()
        if isinstance(detections_per_frame, dict):
            tracked: dict[str, list[Detection2D]] = {}
            for idx, (fid, dets) in enumerate(detections_per_frame.items(), start=1):
                tracked[fid] = self.update(dets, frame_idx=idx)
            return tracked

        return [
            self.update(dets, frame_idx=idx)
            for idx, dets in enumerate(detections_per_frame, start=1)
        ]


__all__ = [
    "IoUByteTracker",
    "compute_iou_matrix",
]
