"""Event-aligned extraction and continuous-context MI EEG preprocessing."""

from __future__ import annotations

from math import gcd
from typing import Any

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def filter_resample_event_epochs_with_context(
    channels_by_sample: np.ndarray,
    event_samples: np.ndarray,
    epoch_samples: int,
    context_samples: int,
    native_sampling_rate_hz: int,
    target_sampling_rate_hz: int,
    expected_timepoints: int,
    filter_config: dict[str, Any],
    resampling_config: dict[str, Any],
) -> np.ndarray:
    """Filter each continuous recording, then resample guarded event windows.

    The band-pass filter is applied once to the full continuous recording, so
    each trial boundary is surrounded by real EEG rather than an artificial
    per-epoch extension. Each event window is then extracted with equal real
    context on either side, polyphase-resampled, and cropped to the exact
    event-aligned interval. Context is required; trials are never silently
    dropped or padded when context is unavailable.
    """
    signal = np.asarray(channels_by_sample, dtype=np.float32)
    starts = np.asarray(event_samples, dtype=np.int64).reshape(-1)
    if signal.ndim != 2 or signal.shape[0] == 0 or signal.shape[1] == 0:
        raise ValueError("Signal must have shape [channels, samples] and be non-empty")
    if starts.size == 0:
        raise ValueError("No event markers were supplied")
    if not np.isfinite(signal).all():
        raise ValueError("Continuous EEG contains NaN or infinite values")
    if epoch_samples <= 0 or context_samples <= 0:
        raise ValueError("Epoch and real-signal context lengths must be positive")
    if np.any(starts < 0) or np.unique(starts).size != starts.size:
        raise ValueError("Event indices must be non-negative and unique")
    ordered = np.sort(starts)
    if np.any(np.diff(ordered) < epoch_samples):
        raise ValueError("Event-locked epochs overlap; refusing ambiguous trial extraction")

    context_starts = starts - int(context_samples)
    context_stops = starts + int(epoch_samples) + int(context_samples)
    if np.any(context_starts < 0) or np.any(context_stops > signal.shape[1]):
        raise ValueError(
            "A complete real-signal context window is unavailable for at least one event; "
            "no trial was dropped or padded"
        )

    native_rate = int(native_sampling_rate_hz)
    target_rate = int(target_sampling_rate_hz)
    if native_rate <= 0 or target_rate <= 0 or target_rate > native_rate:
        raise ValueError("Sampling rates must be positive and target rate cannot exceed native rate")
    low = float(filter_config["low_cutoff_hz"])
    high = float(filter_config["high_cutoff_hz"])
    if not 0 < low < high < native_rate / 2:
        raise ValueError("Band-pass cutoffs must lie strictly below the native Nyquist frequency")

    context_output_numerator = int(context_samples) * target_rate
    if context_output_numerator % native_rate:
        raise ValueError(
            "The configured context does not map to an integer number of target-rate samples; "
            "cannot crop event-aligned epochs exactly"
        )
    context_output_samples = context_output_numerator // native_rate

    sos = butter(
        int(filter_config["prototype_order"]),
        [low, high],
        btype="bandpass",
        fs=native_rate,
        output="sos",
    )
    padlen = int(filter_config["padlen_samples"])
    if signal.shape[-1] <= padlen:
        raise ValueError("Continuous recording is too short for the frozen zero-phase filter padding")
    filtered = sosfiltfilt(
        sos,
        signal,
        axis=-1,
        padtype=str(filter_config["padtype"]),
        padlen=padlen,
    )

    divisor = gcd(native_rate, target_rate)
    up = target_rate // divisor
    down = native_rate // divisor
    beta = float(resampling_config["kaiser_beta"])
    expected = int(expected_timepoints)
    output = np.empty((starts.size, signal.shape[0], expected), dtype=np.float32)
    crop_stop = context_output_samples + expected

    for index, (start, stop) in enumerate(zip(context_starts, context_stops, strict=True)):
        guarded = filtered[:, int(start):int(stop)]
        resampled = resample_poly(
            guarded,
            up=up,
            down=down,
            axis=-1,
            window=("kaiser", beta),
            padtype=str(resampling_config["padtype"]),
            cval=float(resampling_config["cval"]),
        )
        if resampled.shape[-1] != crop_stop + context_output_samples:
            raise ValueError(
                f"Guarded resampling yielded {resampled.shape[-1]} points; expected "
                f"{crop_stop + context_output_samples}"
            )
        output[index] = resampled[:, context_output_samples:crop_stop]

    if output.shape[-1] != expected:
        raise ValueError(f"Cropping yielded {output.shape[-1]} points; expected {expected}")
    if not np.isfinite(output).all():
        raise ValueError("Filtered/resampled EEG contains NaN or infinite values")
    return output
