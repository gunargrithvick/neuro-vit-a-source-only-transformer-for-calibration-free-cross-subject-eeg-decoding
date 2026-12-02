import numpy as np
import pytest

from neurovit.preprocessing import (
    filter_resample_event_epochs_with_context,
)


def _filter_config():
    return {
        "prototype_order": 4,
        "low_cutoff_hz": 4.0,
        "high_cutoff_hz": 38.0,
        "padtype": "odd",
        "padlen_samples": 27,
    }


def _resampling_config():
    return {"kaiser_beta": 5.0, "padtype": "constant", "cval": 0.0}


@pytest.mark.parametrize(
    ("native_rate", "epoch_samples", "expected_points", "context_samples"),
    [
        (512, 1536, 384, 512),  # Cho2017: 512 -> 128 Hz
        (1000, 4000, 512, 1000),  # Lee/OpenBMI: 1000 -> 128 Hz
    ],
)
def test_context_pipeline_preserves_trial_count_shape_and_mi_band(
    native_rate, epoch_samples, expected_points, context_samples
):
    recording_seconds = 12
    time = np.arange(recording_seconds * native_rate, dtype=np.float64) / native_rate
    signal = np.sin(2 * np.pi * 10 * time) + np.sin(2 * np.pi * 60 * time)
    starts = np.asarray([3 * native_rate, 7 * native_rate], dtype=np.int64)
    processed = filter_resample_event_epochs_with_context(
        signal[None, :].astype(np.float32),
        starts,
        epoch_samples=epoch_samples,
        context_samples=context_samples,
        native_sampling_rate_hz=native_rate,
        target_sampling_rate_hz=128,
        expected_timepoints=expected_points,
        filter_config=_filter_config(),
        resampling_config=_resampling_config(),
    )
    assert processed.shape == (len(starts), 1, expected_points)
    assert processed.dtype == np.float32
    assert np.isfinite(processed).all()
    assert 0.6 < float(processed.std()) < 0.8
    # The stationary test waveform has an integer number of cycles between
    # events, so event-aligned crops should match despite different context windows.
    np.testing.assert_allclose(processed[0], processed[1], rtol=0.0, atol=2e-3)


def test_context_pipeline_fails_instead_of_dropping_or_padding_edge_trials():
    signal = np.zeros((2, 5000), dtype=np.float32)
    with pytest.raises(ValueError, match="real-signal context"):
        filter_resample_event_epochs_with_context(
            signal,
            np.asarray([500, 3000]),
            epoch_samples=1000,
            context_samples=512,
            native_sampling_rate_hz=512,
            target_sampling_rate_hz=128,
            expected_timepoints=250,
            filter_config=_filter_config(),
            resampling_config=_resampling_config(),
        )


def test_context_pipeline_requires_exact_target_sample_crop_and_finite_data():
    signal = np.ones((1, 5000), dtype=np.float32)
    with pytest.raises(ValueError, match="integer number of target-rate samples"):
        filter_resample_event_epochs_with_context(
            signal,
            np.asarray([1500]),
            epoch_samples=1000,
            context_samples=513,
            native_sampling_rate_hz=1000,
            target_sampling_rate_hz=128,
            expected_timepoints=128,
            filter_config=_filter_config(),
            resampling_config=_resampling_config(),
        )
    signal[0, 2000] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        filter_resample_event_epochs_with_context(
            signal,
            np.asarray([1500]),
            epoch_samples=1000,
            context_samples=1000,
            native_sampling_rate_hz=1000,
            target_sampling_rate_hz=128,
            expected_timepoints=128,
            filter_config=_filter_config(),
            resampling_config=_resampling_config(),
        )
