"""Source-only split and normalization utilities."""

from __future__ import annotations

import hashlib

import numpy as np


def loso_indices(subjects: np.ndarray, test_subject: object) -> tuple[np.ndarray, np.ndarray]:
    """Build outer LOSO row indices from subject IDs alone; labels are not accepted."""
    subjects = np.asarray(subjects)
    if subjects.ndim != 1 or subjects.size == 0:
        raise ValueError("subjects must be a non-empty vector")
    if test_subject not in set(subjects.tolist()):
        raise ValueError(f"Unknown held-out subject {test_subject!r}")
    target_rows = np.flatnonzero(subjects == test_subject)
    source_rows = np.flatnonzero(subjects != test_subject)
    if target_rows.size == 0 or source_rows.size == 0:
        raise ValueError("LOSO requires non-empty source and target partitions")
    if np.intersect1d(subjects[source_rows], [test_subject]).size:
        raise AssertionError("Held-out subject leaked into outer source indices")
    return source_rows, target_rows


def select_evaluation_subjects(
    subject_ids: np.ndarray,
    count: int,
    seed: int,
) -> list[object]:
    """Select a reproducible held-out subset from subject IDs alone.

    A SHA-256 ranking avoids dependence on a library PRNG implementation. The
    selection is based only on the available IDs, never labels or model scores.
    Returned IDs are sorted for stable run order; record this list with outputs.
    """
    values = np.asarray(subject_ids)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("subject_ids must be a non-empty vector")
    if count < 1:
        raise ValueError("count must be positive")
    unique_ids = np.unique(values).tolist()
    if count > len(unique_ids):
        raise ValueError(
            f"Requested {count} held-out subjects, but only {len(unique_ids)} are available"
        )

    def seeded_rank(value: object) -> bytes:
        payload = f"seeded_sha256_rank|{seed}|{value}".encode("utf-8")
        return hashlib.sha256(payload).digest()

    ranked = sorted(unique_ids, key=seeded_rank)
    chosen = ranked[:count]
    return sorted(chosen)


def source_train_validation_split(
    source_subjects: np.ndarray,
    source_labels: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices for disjoint source-subject train/validation groups.

    Inputs must already be restricted to the outer source set. The function has
    no target-subject IDs or labels and therefore cannot use them for splitting.
    """
    source_subjects = np.asarray(source_subjects)
    source_labels = np.asarray(source_labels)
    if source_subjects.ndim != 1 or source_labels.ndim != 1:
        raise ValueError("source_subjects and source_labels must be vectors")
    if source_subjects.size == 0 or source_subjects.size != source_labels.size:
        raise ValueError("Source IDs and labels must be aligned and non-empty")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if set(np.unique(source_labels).tolist()) != {0, 1}:
        raise ValueError("Source labels must contain both configured classes")

    unique_subjects = np.unique(source_subjects)
    if unique_subjects.size < 3:
        raise ValueError("At least three source subjects are required")
    n_validation = min(
        unique_subjects.size - 2,
        max(1, int(round(unique_subjects.size * validation_fraction))),
    )
    rng = np.random.default_rng(int(seed))
    validation_subjects = rng.permutation(unique_subjects)[:n_validation]
    validation_mask = np.isin(source_subjects, validation_subjects)
    train_rows = np.flatnonzero(~validation_mask)
    validation_rows = np.flatnonzero(validation_mask)
    if set(np.unique(source_labels[train_rows]).tolist()) != {0, 1}:
        raise ValueError("Source training split lacks a class")
    if set(np.unique(source_labels[validation_rows]).tolist()) != {0, 1}:
        raise ValueError("Source validation split lacks a class")
    if not all(
        set(np.unique(source_labels[validation_rows][source_subjects[validation_rows] == sid]).tolist())
        == {0, 1}
        for sid in validation_subjects
    ):
        raise ValueError("A source validation participant lacks a class")
    return train_rows, validation_rows


def fit_channel_standardizer(X_source_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit channel-wise mean/std using source-training trials only."""
    X_source_train = np.asarray(X_source_train, dtype=np.float32)
    if X_source_train.ndim != 3 or X_source_train.shape[0] == 0:
        raise ValueError("Expected non-empty [trials, channels, time] source-training EEG")
    mean = X_source_train.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    scale = X_source_train.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Source-training normalization statistics must be finite")
    return mean, scale


def apply_channel_standardizer(
    X: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    expected_shape = (1, X.shape[1], 1) if X.ndim == 3 else None
    if expected_shape is None or mean.shape != expected_shape or scale.shape != expected_shape:
        raise ValueError("EEG and channel-standardizer shapes are incompatible")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Standardizer values must be finite and scales positive")
    return ((X - mean) / scale).astype(np.float32, copy=False)
