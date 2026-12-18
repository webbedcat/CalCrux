"""

@author: Ursa Maity @Bruegmann Lab
"""

# -*- coding: utf-8 -*-
"""
Signal processing functions for calcium imaging.
"""

import numpy as np
from scipy.signal import find_peaks


def average_roi_signals(roi_signals):
    """
    Calculate the average fluorescence signal across ROIs.

    Input dimensions: frames x ROIs.
    """

    roi_signals = np.asarray(roi_signals)

    if roi_signals.ndim != 2:
        raise ValueError("Input must be a 2D array.")

    if roi_signals.shape[1] == 0:
        raise ValueError("No ROIs found.")

    return np.mean(roi_signals, axis=1)


def calculate_F_over_F0(data, baseline_frames=1):
    """
    Calculate F/F0 for a fluorescence signal.

    Parameters
    ----------
    data : ndarray
        One-dimensional fluorescence signal.
    baseline_frames : int
        Number of initial frames used to calculate F0.
        Default = 1.
    """

    data = np.asarray(data, dtype=float)

    if data.ndim != 1 or data.size == 0:
        raise ValueError("Input must be a non-empty 1D array.")

    if not isinstance(baseline_frames, (int, np.integer)):
        raise TypeError("baseline_frames must be an integer.")

    if baseline_frames < 1 or baseline_frames > len(data):
        raise ValueError("Invalid baseline_frames value.")

    F0 = np.mean(data[:baseline_frames])

    if not np.isfinite(F0) or F0 == 0:
        raise ValueError("Baseline fluorescence must be finite and non-zero.")

    return data / F0


def correct_baseline(signal, frame_rate=68, pacing_frequency=1):
    """
    Correct the photobleaching trend using detected signal minima.

    The trendline is calculated using the first and last detected
    minima, following the original analysis method.

    Returns
    -------
    corrected_signal : ndarray
    trendline : ndarray
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if signal.size <= 1:
        return signal.copy(), np.zeros_like(signal)

    if frame_rate <= 0 or pacing_frequency <= 0:
        raise ValueError("Frame rate and pacing frequency must be positive.")

    frames_per_beat = int(round(frame_rate / pacing_frequency))

    baseline = np.mean(signal[:1])

    threshold_max = (
        (np.max(signal) - baseline) * 0.3 + baseline
    )

    lower_signal = np.clip(
        signal, a_min=None, a_max=threshold_max
    )

    onsets, _ = find_peaks(
        -lower_signal,
        prominence=np.std(lower_signal) * 0.2,
        distance=max(1, int(frames_per_beat * 0.7))
    )

    # Fallback if no minima are detected
    if len(onsets) < 2:
        trendline = np.linspace(
            signal[0], signal[-1], signal.size
        )
        return signal - trendline, trendline

    first_value = signal[onsets[0]]
    last_value = signal[onsets[-1]]

    slope = (last_value - first_value) / (signal.size - 1)

    x = np.arange(signal.size)

    # Preserve the original correction convention:
    # subtract the slope component from the signal.
    corrected_signal = signal - slope * x

    trendline = slope * x + first_value

    return corrected_signal, trendline
from scipy.signal import savgol_filter


def sav(data, window_length=9, polyorder=2):
    data = np.asarray(data, dtype=float)

    if data.ndim != 1:
        raise ValueError("Input must be a one-dimensional array.")

    if window_length % 2 == 0:
        raise ValueError("window_length must be odd.")

    if window_length > len(data):
        raise ValueError("window_length cannot exceed the data length.")

    if polyorder >= window_length:
        raise ValueError("polyorder must be smaller than window_length.")

    return savgol_filter(
        data,
        window_length=window_length,
        polyorder=polyorder
    )
