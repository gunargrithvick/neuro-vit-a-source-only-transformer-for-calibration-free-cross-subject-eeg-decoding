import json
import hashlib

import numpy as np
import pytest

from neurovit.data import expected_preprocessing_metadata, load_processed_dataset


def _write_archive(path, *, rate=128, labels=None, metadata=None, eeg_dtype=np.float32):
    path.mkdir(parents=True)
    X = np.zeros((12, 4, 32), dtype=eeg_dtype)
    y = np.tile(np.array([0, 1], dtype=np.int64), 6) if labels is None else labels
    subjects = np.repeat(np.arange(3), 4)
    np.savez_compressed(
        path / "trials.npz",
        X=X,
        y=y,
        subjects=subjects,
        sampling_rate_hz=np.array([rate]),
        channel_names=np.array([f"C{i}" for i in range(4)]),
    )
    declared = {"target_sampling_rate_hz": rate}
    if metadata is not None:
        declared.update(metadata)
    (path / "metadata.json").write_text(json.dumps(declared), encoding="utf-8")


def test_loader_reads_expected_schema_without_mutation(tmp_path):
    folder = tmp_path / "input"
    _write_archive(folder)
    before = (folder / "trials.npz").read_bytes()
    loaded = load_processed_dataset(folder)
    assert loaded.X.shape == (12, 4, 32)
    assert loaded.sampling_rate_hz == 128
    assert (folder / "trials.npz").read_bytes() == before


def test_loader_rejects_unexpected_rate(tmp_path):
    folder = tmp_path / "input"
    _write_archive(folder, rate=250)
    with pytest.raises(ValueError, match="Expected 128 Hz"):
        load_processed_dataset(folder)


def test_loader_rejects_fractional_rate_and_labels(tmp_path):
    folder = tmp_path / 'fractional_rate'
    _write_archive(folder, rate=128.4)
    with pytest.raises(ValueError, match='exact positive integer'):
        load_processed_dataset(folder)
    folder = tmp_path / 'fractional_labels'
    _write_archive(folder, labels=np.array([0.1, 1.1] * 6))
    with pytest.raises(ValueError, match='implicit truncation'):
        load_processed_dataset(folder)


def test_loader_rejects_nonbinary_labels(tmp_path):
    folder = tmp_path / "input"
    labels = np.array([0, 2] * 6, dtype=np.int64)
    _write_archive(folder, labels=labels)
    with pytest.raises(ValueError, match="binary labels"):
        load_processed_dataset(folder)


def test_loader_rejects_non_float32_archive_without_implicit_conversion(tmp_path):
    folder=tmp_path/'wrong_eeg_dtype'
    _write_archive(folder,eeg_dtype=np.float64)
    with pytest.raises(ValueError,match='float32'):
        load_processed_dataset(folder)


def test_preprocessing_provenance_binds_native_rate_epoch_and_resample_ratio(tmp_path):
    preprocessing = {
        "resampling": {"target_sampling_rate_hz": 128},
        "epoching": {
            "start_offset_seconds": 0.0,
            "context_seconds_each_side": 1.0,
        },
    }
    spec = {
        "name": "synthetic",
        "native_sampling_rate_hz": 1000,
        "expected_sampling_rate_hz": 128,
        "epoch_duration_seconds": 4.0,
        "expected_timepoints": 512,
        "channel_order_policy": "preserve official order",
        "expected_sessions": 2,
        "class_mapping": {"left_hand": 0, "right_hand": 1},
        "raw_event_mapping": {"left_hand": 2, "right_hand": 1},
        "source_trial_data": "train.x",
        "source_event_index_policy": "use indices as stored",
        "source_train_test_policy": "train-only",
    }
    expected = expected_preprocessing_metadata(preprocessing, spec)
    assert expected["resampling"]["up_factor"] == 16
    assert expected["resampling"]["down_factor"] == 125
    assert expected["epoching"]["expected_timepoints"] == 512
    assert expected["epoching"]["context_samples_native"] == 1000
    assert expected["epoching"]["context_samples_target"] == 128
    assert expected["source_event_index_policy"] == "use indices as stored"

    channel_names = [f"C{i}" for i in range(4)]
    folder = tmp_path / "input"
    _write_archive(
        folder,
        metadata={"preprocessing": expected, "channel_names": channel_names},
    )
    loaded = load_processed_dataset(
        folder,
        expected_preprocessing=expected,
    )
    assert loaded.channel_names.tolist() == channel_names


def test_loader_checks_declared_archive_sha256(tmp_path):
    folder = tmp_path / "input"
    _write_archive(folder)
    archive_path = folder / "trials.npz"
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    metadata_path = folder / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["processed_archive_sha256"] = digest
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    load_processed_dataset(folder)
    with archive_path.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        load_processed_dataset(folder)


def test_loader_rejects_channel_order_and_preprocessing_mismatch(tmp_path):
    expected = {"resampling": {"target_sampling_rate_hz": 128}}
    folder = tmp_path / "input"
    _write_archive(
        folder,
        metadata={"preprocessing": expected, "channel_names": ["C1", "C0", "C2", "C3"]},
    )
    with pytest.raises(ValueError, match="channel order"):
        load_processed_dataset(folder, expected_preprocessing=expected)

    folder = tmp_path / "mismatch"
    _write_archive(folder, metadata={"preprocessing": {"resampling": {"target_sampling_rate_hz": 64}}})
    with pytest.raises(ValueError, match="frozen experiment configuration"):
        load_processed_dataset(folder, expected_preprocessing=expected)
