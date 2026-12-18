
# -*- coding: utf-8 -*-
"""
Batch analysis functions for CalCrux.

@author: Ursa Maity @Bruegmann Lab

Contains:
    1. get_filepaths()
    2. analyze_sensor_data()
    3. analyze_all_rois()
"""

import os
import numpy as np
import tifffile

from scipy.signal import medfilt

from read_roi import read_roi_zip

from roi_extraction import extract_roi_signals

from calcium_transient_analysis import (
    average_over_beats,
    sigmoid_5_param,
    fit_calcium_sigmoid,
    analyze_calcium_transient,
    calculate_peak_width,
    calculate_upstroke_velocity
)

from roi_extraction import (
    extract_roi_signals
)

from signal_processing import (
    average_roi_signals,
    calculate_F_over_F0,
    correct_baseline,
    sav
)

# ============================================================
# 1. GET FILEPATHS
# ============================================================

def get_filepaths(folder_name, sensors, pacing, start_i, end_i):
    """
    Generates filepaths for all N subfolders within the given
    folder_name and sensors, stopping when an Ni folder is not found.

    Args:
        folder_name (str): Base experimental folder.
        sensors (list): List of sensor names.
        pacing (str): Pacing frequency.
        start_i (int): First N folder number.
        end_i (int): Last N folder number.

    Returns:
        list: A list of filepaths.
    """

    filepaths = []

    for sensor in sensors:
        i = start_i

        while i < end_i + 1:

            subfolder_name = f"N{i}"

            folder_path = os.path.join(
                folder_name,
                sensor,
                pacing,
                subfolder_name
            )

            if not os.path.exists(folder_path):
                break

            if os.listdir(folder_path):
                filepaths.append(folder_path)

            i += 1

    return filepaths


# ============================================================
# 2. ANALYZE SENSOR DATA
# ============================================================

def analyze_sensor_data(
    filepath,
    pacing_frequency,
    frame_rate=68,
    filter_flag=True,
    FbyF0_flag=True,
    trendline_flag=True,
    baseline_frames=1,
    median_size=7,
    savgol_window=9,
    savgol_polyorder=2,
    plot_fit=False
):
    """
    Analyzes average fluorescence across all ROIs.

    Returns:
        analysis: Dictionary containing analysis results.
        fitted_sigmoid: Fitted calcium transient.
        average_beat: Average calcium transient.
    """

    try:

        # Load image data
        tiff_file_path = os.path.join(filepath, "beats.tif")

        # Extract ROI signals
        roi_file_path = os.path.join(filepath, "rois.zip")

        rois = read_roi_zip(roi_file_path)

        original_video = tifffile.imread(tiff_file_path)

        roi_signals = extract_roi_signals(
            original_video,
            rois
        )

        # Filtering settings
        med_flag = filter_flag
        savgol_flag = filter_flag

        # Average ROI signals
        average_roi_noisy = average_roi_signals(
            roi_signals
        )

        # Median filtering
        if med_flag:

            average_roi_med = medfilt(
                average_roi_noisy,
                median_size
            )

        else:

            average_roi_med = average_roi_noisy

        # Savitzky-Golay denoising
        if savgol_flag:

            average_roi = sav(
                average_roi_med,
                savgol_window,
                savgol_polyorder
            )

        else:

            average_roi = average_roi_med

        # Calculate F/F0
        if FbyF0_flag:

            average_roi_FbyF0 = calculate_F_over_F0(
                average_roi
            )

        else:

            average_roi_FbyF0 = average_roi

        # Correct photobleaching / baseline
        if trendline_flag:

            corrected_FbyF0, trendline = correct_baseline(
                average_roi_FbyF0,
                frame_rate,
                pacing_frequency
            )

        else:

            corrected_FbyF0 = average_roi_FbyF0

        # Average over beats
        all_beats, average_beat = average_over_beats(
            corrected_FbyF0,
            frame_rate,
            pacing_frequency
        )

        # Fit 5-parameter sigmoid
        time = np.linspace(
            0,
            len(average_beat) * 1000 / frame_rate,
            len(average_beat)
        )

        plot_path = os.path.join(filepath, "fitted_sigmoid.png")

        popt, pcov = fit_calcium_sigmoid(
            time,
            average_beat,
            plot_fit=plot_fit,
            save_path=plot_path
        )
        # Remove NaN values
        nan_mask = ~np.isnan(average_beat)

        average_beat = average_beat[nan_mask]

        time = time[nan_mask]

        fitted_sigmoid = sigmoid_5_param(
            time,
            *popt
        )

        # Percentages to analyze
        percentages = [10, 20, 30, 50, 90]

        fit_results = analyze_calcium_transient(
            fitted_sigmoid,
            time
        )

        A1, A2, t0, tau1, tau2 = popt

        og_results = analyze_calcium_transient(
            average_beat,
            time
        )

        # Access individual values
        baseline = og_results["Baseline"]

        peak_amplitude = og_results["Peak amplitude"]

        rise_start_time = fit_results["Rise start time"]

        peak_time = og_results["Peak time"]

        # Calculate peak widths
        peak_widths = calculate_peak_width(
            fitted_sigmoid,
            time,
            percentages
        )

        # Access time point values
        t_10 = time[peak_widths[10]["Left idx"]]

        t_20 = time[peak_widths[20]["Left idx"]]

        t_30 = time[peak_widths[30]["Left idx"]]

        t_50 = time[peak_widths[50]["Left idx"]]

        t_50_dec = time[peak_widths[50]["Right idx"]]

        t_30_dec = time[peak_widths[30]["Right idx"]]

        t_20_dec = time[peak_widths[20]["Right idx"]]

        t_10_dec = time[peak_widths[10]["Right idx"]]

        # Compile results
        analysis = {

            "Baseline": baseline,

            "Rise Start Time": rise_start_time,

            "Peak Time": peak_time,

            "t_10%_on": t_10,

            "t_20%_on": t_20,

            "t_30%_on": t_30,

            "t_50%_on": t_50,

            "t_50%_off": t_50_dec,

            "t_30%_off": t_30_dec,

            "t_20%_off": t_20_dec,

            "t_10%_off": t_10_dec,

            "Amplitude": peak_amplitude,

            "Tau on": tau1,

            "Tau off": tau2,

            "t_10%-pk": peak_time - t_10,

            "t_pk-20%": t_20_dec - peak_time,

        }

        return analysis, fitted_sigmoid, average_beat

    except Exception as e:

        print(f"Error analyzing {filepath}: {e}")

        return {}, np.array([]), np.array([])


# ============================================================
# 3. ANALYZE ALL ROIs
# ============================================================

def analyze_all_rois(
    filepath,
    pacing_frequency,
    frame_rate=34,
    filter_flag=True,
    FbyF0_flag=True,
    trendline_flag=True,
    baseline_frames=1,
    median_size=13,
    savgol_window=13,
    savgol_polyorder=2,
    rejected_rois=None,
    r_squared_threshold=0.9,
    plot_fit=False
):
    """
    Analyzes individual ROIs in a TIFF dataset.

    ROIs with R-squared below the selected threshold are rejected.

    Returns:
        roi_results: List of dictionaries containing ROI results.
    """

    if rejected_rois is None:

        rejected_rois = set()

    roi_results = []

    try:

        # Load image data
        tiff_file_path = os.path.join(
            filepath,
            "beats.tif"
        )

        # Extract ROI signals
        roi_file_path = os.path.join(
            filepath,
            "rois.zip"
        )

        rois = read_roi_zip(roi_file_path)

        original_video = tifffile.imread(
            tiff_file_path
        )

        roi_signals = extract_roi_signals(
            original_video,
            rois
        )

        # Filtering settings
        med_flag = filter_flag

        savgol_flag = filter_flag

        roi_num = len(rois)

        amplitudes = np.zeros(roi_num)

        peak_times = np.zeros(roi_num)

        tau_on = np.zeros(roi_num)

        tau_off = np.zeros(roi_num)

        v_max = np.zeros(roi_num)

        t_max = np.zeros(roi_num)

        t_10 = np.zeros(roi_num)

        t_20 = np.zeros(roi_num)

        t_30 = np.zeros(roi_num)

        t_50 = np.zeros(roi_num)

        t_10_dec = np.zeros(roi_num)

        t_20_dec = np.zeros(roi_num)

        t_30_dec = np.zeros(roi_num)

        t_50_dec = np.zeros(roi_num)

        # Loop through ROIs
        for roi_idx, roi_name in enumerate(rois.keys()):

            # Skip previously rejected ROIs
            if roi_idx in rejected_rois:

                print(
                    f"ROI {roi_idx+1}: Previously rejected. Excluding."
                )

                roi_results.append({

                    "ROI": roi_idx + 1,

                    "Peak Time": np.nan,

                    "t_10%_on": np.nan,

                    "t_20%_on": np.nan,

                    "t_30%_on": np.nan,

                    "t_50%_on": np.nan,

                    "t_50%_off": np.nan,

                    "t_30%_off": np.nan,

                    "t_20%_off": np.nan,

                    "t_10%_off": np.nan,

                    "Amplitude": np.nan,

                    "Tau on": np.nan,

                    "Tau off": np.nan,

                    "t_10%-pk": np.nan,

                    "t_pk-20%": np.nan,

                    "pw_10%_off": np.nan,

                    "v_max": np.nan,

                    "t_max": np.nan,

                    "R_squared": np.nan

                })

                continue

            try:

                print(roi_idx)

                average_roi_noisy = roi_signals[:, roi_idx]

                # Median filter
                if med_flag:

                    average_roi_med = medfilt(
                        average_roi_noisy,
                        median_size
                    )

                else:

                    average_roi_med = average_roi_noisy

                # Savitzky-Golay denoising
                if savgol_flag:

                    average_roi = sav(
                        average_roi_med,
                        savgol_window,
                        savgol_polyorder
                    )

                else:

                    average_roi = average_roi_med

                # Calculate F/F0
                if FbyF0_flag:

                    average_roi_FbyF0 = calculate_F_over_F0(
                        average_roi
                    )

                else:

                    average_roi_FbyF0 = average_roi

                # Correct photobleaching / baseline
                if trendline_flag:

                    corrected_FbyF0, trendline = correct_baseline(
                        average_roi_FbyF0,
                        frame_rate,
                        pacing_frequency
                    )

                else:

                    corrected_FbyF0 = average_roi_FbyF0

                # Average over beats
                all_beats, average_beat = average_over_beats(
                    corrected_FbyF0,
                    frame_rate,
                    pacing_frequency
                )

                # Fit 5-parameter sigmoid
                time = np.linspace(
                    0,
                    len(average_beat) * 1000 / frame_rate,
                    len(average_beat)
                )

                plot_path = os.path.join(
                    filepath,
                    f"ROI_{roi_idx + 1}_fitted_sigmoid.png"
                )

                popt, pcov = fit_calcium_sigmoid(
                    time,
                    average_beat,
                    plot_fit=plot_fit,
                    save_path=plot_path
                )

                # Remove NaN values
                nan_mask = ~np.isnan(average_beat)

                average_beat = average_beat[nan_mask]

                time = time[nan_mask]

                fitted_sigmoid = sigmoid_5_param(
                    time,
                    *popt
                )

                # Calculate R-squared
                ss_res = np.sum(
                    (average_beat - fitted_sigmoid) ** 2
                )

                ss_tot = np.sum(
                    (average_beat - np.mean(average_beat)) ** 2
                )

                r_squared = (

                    1 - (ss_res / ss_tot)

                    if ss_tot != 0

                    else np.nan

                )

                print(
                    f"ROI {roi_idx+1}: R-squared = {r_squared:.4f}"
                )

                # Reject fits below threshold
                if (
                    np.isnan(r_squared)
                    or r_squared < r_squared_threshold
                ):

                    print(
                        f"ROI {roi_idx+1}: Poor fit "
                        f"(R²={r_squared:.4f}). ROI excluded."
                    )

                    rejected_rois.add(roi_idx)

                    print(
                        "Updated rejected ROI list: "
                        f"{sorted([r+1 for r in rejected_rois])}"
                    )

                    roi_results.append({

                        "ROI": roi_idx + 1,

                        "Peak Time": np.nan,

                        "t_10%_on": np.nan,

                        "t_20%_on": np.nan,

                        "t_30%_on": np.nan,

                        "t_50%_on": np.nan,

                        "t_50%_off": np.nan,

                        "t_30%_off": np.nan,

                        "t_20%_off": np.nan,

                        "t_10%_off": np.nan,

                        "Amplitude": np.nan,

                        "Tau on": np.nan,

                        "Tau off": np.nan,

                        "t_10%-pk": np.nan,

                        "t_pk-20%": np.nan,

                        "pw_10%_off": np.nan,

                        "v_max": np.nan,

                        "t_max": np.nan,

                        "R_squared": r_squared

                    })

                    continue

                # Percentages to analyze
                percentages = [10, 20, 30, 50, 90]

                fit_results = analyze_calcium_transient(
                    fitted_sigmoid,
                    time
                )

                A1, A2, t0, tau_on[roi_idx], tau_off[roi_idx] = popt

                # Calculate upstroke velocity
                try:

                    v_max[roi_idx], t_max[roi_idx] = (
                        calculate_upstroke_velocity(
                            A1,
                            A2,
                            t0,
                            tau_on[roi_idx],
                            tau_off[roi_idx]
                        )
                    )

                except Exception as e:

                    print(
                        f"ROI {roi_idx+1}: "
                        f"Upstroke calculation failed: {e}"
                    )

                    v_max[roi_idx] = np.nan

                    t_max[roi_idx] = np.nan

                og_results = analyze_calcium_transient(
                    average_beat,
                    time
                )

                amplitudes[roi_idx] = np.float64(
                    og_results["Peak amplitude"]
                )

                peak_times[roi_idx] = np.float64(
                    og_results["Peak time"]
                )

                # Calculate peak widths
                peak_widths = calculate_peak_width(
                    average_beat,
                    time,
                    percentages
                )

                # Access time point values
                t_10[roi_idx] = np.float64(
                    time[peak_widths[10]["Left idx"]]
                )

                t_20[roi_idx] = np.float64(
                    time[peak_widths[20]["Left idx"]]
                )

                t_30[roi_idx] = np.float64(
                    time[peak_widths[30]["Left idx"]]
                )

                t_50[roi_idx] = np.float64(
                    time[peak_widths[50]["Left idx"]]
                )

                t_50_dec[roi_idx] = np.float64(
                    time[peak_widths[50]["Right idx"]]
                )

                t_30_dec[roi_idx] = np.float64(
                    time[peak_widths[30]["Right idx"]]
                )

                t_20_dec[roi_idx] = np.float64(
                    time[peak_widths[20]["Right idx"]]
                )

                t_10_dec[roi_idx] = np.float64(
                    time[peak_widths[10]["Right idx"]]
                )

                # Compile ROI results
                analysis_roi_dict = {

                    "ROI": roi_idx + 1,

                    "Peak Time": peak_times[roi_idx],

                    "t_10%_on": t_10[roi_idx],

                    "t_20%_on": t_20[roi_idx],

                    "t_30%_on": t_30[roi_idx],

                    "t_50%_on": t_50[roi_idx],

                    "t_50%_off": t_50_dec[roi_idx],

                    "t_30%_off": t_30_dec[roi_idx],

                    "t_20%_off": t_20_dec[roi_idx],

                    "t_10%_off": t_10_dec[roi_idx],

                    "Amplitude": amplitudes[roi_idx],

                    "Tau on": tau_on[roi_idx],

                    "Tau off": tau_off[roi_idx],

                    "t_10%-pk": (
                        peak_times[roi_idx] - t_10[roi_idx]
                    ),

                    "t_pk-20%": (
                        t_20_dec[roi_idx] - peak_times[roi_idx]
                    ),

                    "pw_10%_off": (
                        t_10_dec[roi_idx] - t_10[roi_idx]
                    ),

                    "v_max": v_max[roi_idx],

                    "t_max": t_max[roi_idx],

                    "R_squared": r_squared

                }

                roi_results.append(
                    analysis_roi_dict
                )

            except Exception as e:

                print(
                    f"ROI {roi_idx+1} failed: {e}"
                )

                roi_results.append({

                    "ROI": roi_idx + 1,

                    "Peak Time": np.nan,

                    "t_10%_on": np.nan,

                    "t_20%_on": np.nan,

                    "t_30%_on": np.nan,

                    "t_50%_on": np.nan,

                    "t_50%_off": np.nan,

                    "t_30%_off": np.nan,

                    "t_20%_off": np.nan,

                    "t_10%_off": np.nan,

                    "Amplitude": np.nan,

                    "Tau on": np.nan,

                    "Tau off": np.nan,

                    "t_10%-pk": np.nan,

                    "t_pk-20%": np.nan,

                    "pw_10%_off": np.nan,

                    "v_max": np.nan,

                    "t_max": np.nan,

                    "R_squared": np.nan

                })

    except Exception as e:

        print(f"Analysis failed: {e}")

    return roi_results
