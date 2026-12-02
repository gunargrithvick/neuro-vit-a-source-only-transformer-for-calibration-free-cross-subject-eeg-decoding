"""Read-only loading and validation for prepared EEG trial archives."""

from __future__ import annotations

import json
import hashlib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EEGDataset:
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    sampling_rate_hz: int
    channel_names: np.ndarray
    metadata: dict[str, Any]
    sessions: np.ndarray | None = None

    def validate(self) -> None:
        if self.X.ndim != 3 or self.y.ndim != 1 or self.subjects.ndim != 1:
            raise ValueError("Expected X=[trials, channels, time], y=[trials], subjects=[trials]")
        if not (len(self.X) == len(self.y) == len(self.subjects)) or len(self.X) == 0:
            raise ValueError("EEG, labels, and subject IDs must align and contain trials")
        if self.X.dtype != np.float32:
            raise ValueError(f"Expected float32 EEG, received {self.X.dtype}")
        if not np.isfinite(self.X).all():
            raise ValueError("EEG contains NaN or infinite values")
        if set(np.unique(self.y).tolist()) != {0, 1}:
            raise ValueError("This configured study requires binary labels encoded as 0 and 1")
        if np.unique(self.subjects).size < 3:
            raise ValueError("At least three distinct subjects are required for source validation")
        if self.sampling_rate_hz <= 0:
            raise ValueError("Sampling rate must be positive")
        if self.channel_names.shape != (self.X.shape[1],):
            raise ValueError("Channel-name count must equal the EEG channel dimension")
        if np.any(np.char.strip(self.channel_names.astype(str)) == ""):
            raise ValueError("Channel names must be non-empty")
        if np.unique(self.channel_names.astype(str)).size != self.channel_names.size:
            raise ValueError("Channel names must be unique and retain an unambiguous order")
        if self.sessions is not None and self.sessions.shape != self.y.shape:
            raise ValueError("Session IDs, when present, must align with the trial labels")
        if self.sessions is not None and np.any(np.char.strip(self.sessions.astype(str)) == ""):
            raise ValueError("Session IDs must be non-empty")


def expected_preprocessing_metadata(
    preprocessing: dict[str, Any], dataset_spec: dict[str, Any]
) -> dict[str, Any]:
    """Build the exact provenance declaration required for a configured dataset."""
    expected = deepcopy(preprocessing)
    expected["dataset_name"] = str(dataset_spec["name"])
    expected["native_sampling_rate_hz"] = int(dataset_spec["native_sampling_rate_hz"])
    expected["channel_order_policy"] = str(dataset_spec["channel_order_policy"])
    expected["expected_session_count_per_subject"] = int(dataset_spec["expected_sessions"])
    native_rate = int(dataset_spec["native_sampling_rate_hz"])
    target_rate = int(dataset_spec["expected_sampling_rate_hz"])
    divisor = int(np.gcd(native_rate, target_rate))
    expected["resampling"]["up_factor"] = target_rate // divisor
    expected["resampling"]["down_factor"] = native_rate // divisor
    expected["epoching"]["duration_seconds"] = float(dataset_spec["epoch_duration_seconds"])
    expected["epoching"]["expected_timepoints"] = int(dataset_spec["expected_timepoints"])
    context_seconds = float(expected["epoching"]["context_seconds_each_side"])
    native_context = context_seconds * native_rate
    target_context = context_seconds * target_rate
    native_context_samples = int(round(native_context))
    target_context_samples = int(round(target_context))
    if not np.isclose(native_context, native_context_samples, rtol=0.0, atol=1e-9):
        raise ValueError("Context duration must map to an integer number of native-rate samples")
    if not np.isclose(target_context, target_context_samples, rtol=0.0, atol=1e-9):
        raise ValueError("Context duration must map to an integer number of target-rate samples")
    expected["epoching"]["context_samples_native"] = native_context_samples
    expected["epoching"]["context_samples_target"] = target_context_samples
    expected["class_mapping"] = {
        str(label): int(class_id)
        for label, class_id in dataset_spec["class_mapping"].items()
    }
    expected["raw_event_mapping"] = {
        str(label): int(event_code)
        for label, event_code in dataset_spec["raw_event_mapping"].items()
    }
    for provenance_field in (
        "source_trial_data",
        "source_event_data",
        "source_event_index_policy",
        "source_units",
        "source_train_test_policy",
    ):
        if provenance_field in dataset_spec:
            expected[provenance_field] = str(dataset_spec[provenance_field])
    return expected


def load_processed_dataset(
    dataset_dir: str | Path,
    expected_sampling_rate_hz: int = 128,
    expected_preprocessing: dict[str, Any] | None = None,
) -> EEGDataset:
    """Load the prepared NPZ without modifying it or falling back to raw data."""
    dataset_dir = Path(dataset_dir)
    archive_path = dataset_dir / "trials.npz"
    metadata_path = dataset_dir / "metadata.json"
    if not archive_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Expected trials.npz and metadata.json in {dataset_dir}; raw-data fallback is disabled"
        )

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"{metadata_path} must contain a JSON object")
    declared_archive_hash = metadata.get("processed_archive_sha256")
    if declared_archive_hash is not None:
        digest = hashlib.sha256()
        with archive_path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != str(declared_archive_hash).lower():
            raise ValueError("Processed NPZ SHA-256 does not match metadata.json")

    required = {"X", "y", "subjects", "sampling_rate_hz", "channel_names"}
    with np.load(archive_path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{archive_path} is missing arrays: {sorted(missing)}")
        rate_values = np.asarray(archive["sampling_rate_hz"]).reshape(-1)
        if rate_values.size != 1:
            raise ValueError("sampling_rate_hz must be a scalar value")
        rate = float(rate_values[0])
        if not np.isfinite(rate) or rate != int(rate):
            raise ValueError("sampling_rate_hz must be an exact positive integer rate")
        raw_labels = np.asarray(archive["y"])
        if not np.issubdtype(raw_labels.dtype, np.integer):
            raise ValueError("Trial labels must be integers; implicit truncation is forbidden")
        raw_eeg = np.asarray(archive["X"])
        if raw_eeg.dtype != np.float32:
            raise ValueError(f"Expected float32 EEG in the archive, received {raw_eeg.dtype}; implicit conversion is forbidden")
        dataset = EEGDataset(
            X=raw_eeg,
            y=raw_labels.astype(np.int64, copy=False),
            subjects=np.asarray(archive["subjects"]),
            sampling_rate_hz=int(rate),
            channel_names=np.asarray(archive["channel_names"]).astype(str),
            metadata=metadata,
            sessions=np.asarray(archive["sessions"]) if "sessions" in archive.files else None,
        )

    if dataset.sampling_rate_hz != expected_sampling_rate_hz:
        raise ValueError(
            f"Expected {expected_sampling_rate_hz} Hz, got {dataset.sampling_rate_hz} Hz"
        )
    metadata_rate = metadata.get("target_sampling_rate_hz", metadata.get("sampling_rate_hz"))
    if metadata_rate is not None and float(metadata_rate) != dataset.sampling_rate_hz:
        raise ValueError("Metadata and NPZ sampling rates disagree")
    if expected_preprocessing is not None:
        declared_preprocessing = metadata.get("preprocessing")
        if declared_preprocessing != expected_preprocessing:
            raise ValueError(
                "metadata.json preprocessing declaration does not match the frozen "
                "experiment configuration"
            )
    declared_channels = metadata.get("channel_names")
    if expected_preprocessing is not None and declared_channels is None:
        raise ValueError("metadata.json must record the ordered channel_names for provenance")
    if declared_channels is not None and list(map(str, declared_channels)) != dataset.channel_names.tolist():
        raise ValueError("Metadata channel_names do not match the NPZ channel order")
    dataset.validate()
    return dataset
