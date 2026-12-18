"""

@author: Ursa Maity @Bruegmann Lab
"""


# -*- coding: utf-8 -*-
"""
Calcium transient analysis and kinetic characterization.
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.optimize import curve_fit


def average_over_beats(
    signal,
    frame_rate,
    pacing_frequency,
    max_beats=10,
    plot_detection=False
):
    """
    Detect individual beats and calculate the average transient.

    Returns
    -------
    all_beats : list
        Individual detected beats.
    average_beat : ndarray
        Average transient, ignoring NaN padding.
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Signal must be a non-empty 1D array.")

    if pacing_frequency <= 0 or frame_rate <= 0:
        raise ValueError("Frame rate and pacing frequency must be positive.")

    frames_per_beat = int(round(frame_rate / pacing_frequency))

    if frames_per_beat < 1:
        raise ValueError("Insufficient sampling rate for pacing frequency.")

    baseline = np.mean(signal[:1])

    threshold_min = (np.max(signal) - baseline) * 0.7 + baseline
    threshold_max = (np.max(signal) - baseline) * 0.5 + baseline

    upper_signal = np.clip(signal, a_min=threshold_min, a_max=None)
    lower_signal = np.clip(signal, a_min=None, a_max=threshold_max)

    peaks, _ = find_peaks(
        upper_signal,
        prominence=np.std(upper_signal) * 0.2,
        distance=max(1, int(frames_per_beat * 0.7))
    )

    onsets, _ = find_peaks(
        -lower_signal,
        prominence=np.std(lower_signal) * 0.2,
        distance=max(1, int(frames_per_beat * 0.7))
    )

    onsets = np.sort(onsets)

    if len(onsets) == 0:
        return [], None

    num_beats = min(len(onsets), max_beats)

    all_beats = []

    for i in range(num_beats):

        start_index = onsets[i]

        if i < num_beats - 1:
            end_index = onsets[i + 1]
        else:
            end_index = len(signal)

        all_beats.append(signal[start_index:end_index])

    if plot_detection:
        plt.figure(figsize=(12, 4))
        plt.plot(signal, label="Original signal")
        plt.plot(upper_signal, label="Upper threshold signal")
        plt.plot(lower_signal, label="Lower threshold signal")
        plt.plot(peaks, signal[peaks], "x", label="Peaks")
        plt.plot(onsets, signal[onsets], "o", label="Onsets")
        plt.xlabel("Frame")
        plt.ylabel("Signal")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # Pad beats with NaN for averaging
    max_len = max(len(beat) for beat in all_beats)

    padded_beats = [
        np.pad(
            beat,
            (0, max_len - len(beat)),
            constant_values=np.nan
        )
        for beat in all_beats
    ]

    average_beat = np.nanmean(
        np.asarray(padded_beats),
        axis=0
    )

    # Remove the last beat if it is substantially shorter
    if len(all_beats) > 1:

        last_length = len(all_beats[-1])

        average_length = np.mean(
            [len(beat) for beat in all_beats[:-1]]
        )

        if abs(last_length - average_length) > 15:

            all_beats = all_beats[:-1]
            padded_beats = padded_beats[:-1]

            average_beat = (
                np.nanmean(np.asarray(padded_beats), axis=0)
                if padded_beats else None
            )

    return all_beats, average_beat


def sigmoid_5_param(t, A1, A2, t0, tau1, tau2):
    """
    Five-parameter sigmoid model for calcium transients.
    """

    return (
        A1
        + (A2 - A1)
        / (1 + np.exp(-(t - t0) / tau1))
        * np.exp(-(t - t0) / tau2)
    )


def fit_calcium_sigmoid(time, signal, plot_fit=False, p0=None, save_path=None):
    """
    Fit a five-parameter sigmoid to a calcium transient.

    Returns
    -------
    popt : ndarray
        Optimized parameters.
    pcov : ndarray
        Covariance matrix.
    """

    time = np.asarray(time, dtype=float)
    signal = np.asarray(signal, dtype=float)

    if time.ndim != 1 or signal.ndim != 1:
        raise ValueError("Time and signal must be 1D arrays.")

    if time.size != signal.size:
        raise ValueError("Time and signal must have equal lengths.")

    if time.size < 6:
        raise ValueError("At least six data points are required.")

    mask = np.isfinite(time) & np.isfinite(signal)

    time = time[mask]
    signal = signal[mask]

    if time.size < 6:
        raise ValueError("Insufficient valid data points.")

    if p0 is None:

        A1 = np.min(signal)
        A2 = np.max(signal)

        t0 = time[np.argmax(signal)]

        tau1 = max((t0 - time[0]) / 3, 1e-3)
        tau2 = max((time[-1] - t0) / 3, 1e-3)

        p0 = (A1, A2, t0, tau1, tau2)

    try:

        popt, pcov = curve_fit(
            sigmoid_5_param,
            time,
            signal,
            p0=p0,
            bounds=(
                [-np.inf, -np.inf, -np.inf, 1e-9, 1e-9],
                [np.inf, np.inf, np.inf, np.inf, np.inf]
            ),
            maxfev=20000
        )

        if plot_fit:

            plt.figure(figsize=(8, 5))

            plt.plot(time, signal, "k--", label="Averaged beat")

            plt.plot(
                time,
                sigmoid_5_param(time, *popt),
                "g-",
                label="Sigmoid fit"
            )

            A1, A2, t0, tau1, tau2 = popt

            plt.xlabel("Time (ms)")
            plt.ylabel("F/F_$0$")
            plt.title("Fitted Sigmoid Parameters:\nA1={:.2f}, A2={:.2f}, t0={:.2f}, tau1={:.2f}, tau2={:.2f}".format(*popt))
            plt.legend()
            plt.tight_layout()
            if save_path is not None:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                print(f"Sigmoid fit plot saved to {save_path}")

            plt.close()

        return popt, pcov

    except (RuntimeError, ValueError, FloatingPointError) as e:

        print(f"Sigmoid fitting failed: {e}")

        return None, None


def analyze_calcium_transient(calcium_signal, time_values):
    """
    Extract baseline, peak amplitude, rise time and relaxation time.
    """

    signal = np.asarray(calcium_signal, dtype=float)
    time = np.asarray(time_values, dtype=float)

    if signal.ndim != 1 or time.ndim != 1:
        raise ValueError("Signal and time must be 1D arrays.")

    if signal.size != time.size or signal.size < 2:
        raise ValueError("Signal and time must have equal lengths.")

    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(time)):
        raise ValueError("Signal and time must contain finite values.")

    if np.any(np.diff(time) <= 0):
        raise ValueError("Time values must be strictly increasing.")

    baseline = signal[0]

    peak_idx = np.argmax(signal)
    peak_amplitude = signal[peak_idx] - baseline
    peak_time = time[peak_idx]

    if peak_amplitude <= 0:
        raise ValueError("Signal does not contain a positive transient.")

    threshold_low = baseline + 0.1 * peak_amplitude
    threshold_high = baseline + 0.9 * peak_amplitude

    def crossing_time(start, end, threshold, direction):

        for i in range(start, end):

            crossed = (
                signal[i] >= threshold
                if direction == "up"
                else signal[i] <= threshold
            )

            if crossed:

                previous = i - 1

                if previous < 0:
                    return time[i]

                y1 = signal[previous]
                y2 = signal[i]

                if y2 == y1:
                    return time[i]

                fraction = (threshold - y1) / (y2 - y1)

                return time[previous] + fraction * (
                    time[i] - time[previous]
                )

        return None

    rise_start = crossing_time(
        1, peak_idx + 1, threshold_low, "up"
    )

    rise_end = crossing_time(
        1, peak_idx + 1, threshold_high, "up"
    )

    relax_end = crossing_time(
        peak_idx + 1, len(signal), threshold_low, "down"
    )

    if rise_start is None:
        rise_start = time[0]

    if rise_end is None:
        rise_end = peak_time

    if relax_end is None:
        relax_end = time[-1]

    return {
        "Baseline": baseline,
        "Peak amplitude": peak_amplitude,
        "Peak time": peak_time,
        "Rise start value": threshold_low,
        "Rise start time": rise_start,
        "Rise time": rise_end - rise_start,
        "Relax end time": relax_end,
        "Relax time": relax_end - peak_time
    }


def calculate_peak_width(calcium_signal, time, threshold_percentages):
    """
    Calculate peak widths at percentages of transient amplitude.

    Left and right indices correspond to the first sampled
    points crossing the respective thresholds.
    """

    signal = np.asarray(calcium_signal, dtype=float)
    time = np.asarray(time, dtype=float)

    if signal.ndim != 1 or time.ndim != 1:
        raise ValueError("Signal and time must be 1D arrays.")

    if len(signal) != len(time) or len(signal) < 3:
        raise ValueError("Invalid signal or time dimensions.")

    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(time)):
        raise ValueError("Signal and time must contain finite values.")

    peak_idx = np.argmax(signal)

    baseline = signal[0]
    peak_amplitude = signal[peak_idx] - baseline

    if peak_amplitude <= 0:
        raise ValueError("No positive transient detected.")

    peak_data = {}

    for percentage in threshold_percentages:

        if not 0 < percentage < 100:
            raise ValueError("Percentages must be between 0 and 100.")

        threshold = baseline + peak_amplitude * percentage / 100

        left_candidates = np.where(
            signal[:peak_idx + 1] >= threshold
        )[0]

        right_candidates = np.where(
            signal[peak_idx + 1:] <= threshold
        )[0]

        if len(left_candidates) == 0 or len(right_candidates) == 0:
            raise ValueError(
                f"Signal does not cross the {percentage}% threshold "
                "on both sides of the peak."
            )

        left_idx = left_candidates[0]
        right_idx = peak_idx + 1 + right_candidates[0]

        peak_data[percentage] = {
            "Peak width": time[right_idx] - time[left_idx],
            "Left idx": left_idx,
            "Right idx": right_idx
        }

    return peak_data


def calculate_upstroke_velocity(A1, A2, t0, tau1, tau2):
    """
    Calculate maximum upstroke velocity and its time
    for the five-parameter sigmoid model.
    """

    if tau1 <= 0 or tau2 <= tau1 or A2 <= A1:
        raise ValueError("Parameters do not describe a positive upstroke.")

    r = tau1 / tau2

    u = (
        3 - 2*r - np.sqrt(1 + 4*r - 4*r**2)
    ) / 4

    if not 0 < u < 1:
        raise ValueError("Invalid sigmoid parameters.")

    x = tau1 * np.log(u / (1 - u))

    t_max = t0 + x

    slope_max = (
        (A2 - A1)
        * np.exp(-x / tau2)
        * u
        * ((1 - u) / tau1 - 1 / tau2)
    )

    return slope_max, t_max
