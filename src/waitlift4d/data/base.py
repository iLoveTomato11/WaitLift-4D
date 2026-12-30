"""Abstract dataset interface and split-leakage verification utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from waitlift4d.types import FrameSample


def assert_zero_split_leakage(
    train_cal_seqs: Iterable[str],
    test_seqs: Iterable[str],
) -> None:
    """Raise ValueError if calibration/tuning sequences overlap with test sequences."""
    train_set = set(train_cal_seqs)
    test_set = set(test_seqs)
    overlap = sorted(train_set & test_set)
    if overlap:
        raise ValueError(
            f"Zero-leakage split violation: overlapping sequence IDs between "
            f"train_cal and test: {overlap}"
        )


class BaseRadarCameraDataset(ABC):
    """Abstract base class for synchronized 4D radar + monocular camera datasets."""

    source_name: str = "Unknown"

    @abstractmethod
    def __len__(self) -> int:
        """Return total number of frames in the active dataset view."""

    @abstractmethod
    def __getitem__(self, idx: int) -> FrameSample:
        """Return the FrameSample at integer index `idx`."""

    @abstractmethod
    def get_sequence_frames(self, seq_id: str) -> list[int]:
        """Return ordered dataset indices belonging to sequence `seq_id`."""

    @abstractmethod
    def get_split_sequences(self, split: str) -> list[str]:
        """Return ordered sequence IDs for a split (e.g., 'train_cal', 'test', 'all')."""

    def get_sequence_samples(self, seq_id: str) -> list[FrameSample]:
        """Convenience helper returning ordered FrameSamples for a sequence."""
        return [self[i] for i in self.get_sequence_frames(seq_id)]


__all__ = [
    "BaseRadarCameraDataset",
    "assert_zero_split_leakage",
]
