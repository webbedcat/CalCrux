"""

@author: Ursa Maity @Bruegmann Lab
"""


# -*- coding: utf-8 -*-
"""
Main script for calcium transient analysis.

Edit the USER SETTINGS section before running.

Available analysis modes:
    "average"        : Average fluorescence across all ROIs.
    "individual_rois": Analyze each ROI separately.
"""

import os
import time
import numpy as np
import pandas as pd

from batch_analysis import (
    get_filepaths,
    analyze_sensor_data,
    analyze_all_rois
)


# ============================================================
# USER SETTINGS
# ============================================================

# Main experimental folder
folder_name = os.path.join("data", "raw", "hiPSC_CM_Ca_sensors")

# Sensors to analyze
sensors = ["Calbryte520"]

# Pacing conditions
pacing = "1Hz"
pacing_frequency = 1

# Frame rate
frame_rate = 68

# Select analysis mode
analysis_mode = "average"

# N-folder range
start_i = 1
end_i = 10

# Signal processing options
filter_flag = True
FbyF0_flag = True
trendline_flag = True

# Number of initial frames used for F0 calculation
baseline_frames = 1

# Filtering parameters
median_size = 7
savgol_window = 9
savgol_polyorder = 2

# Sigmoid fitting
plot_fit = False

# Individual ROI analysis settings
r_squared_threshold = 0.9


# Output file
output_file = f"{folder_name}_{pacing}_analysis.xlsx"


# ============================================================
# ANALYSIS
# ============================================================

def main():

    start_time = time.time()

    all_filepaths = get_filepaths(
        folder_name,
        sensors,
        pacing,
        start_i,
        end_i
    )

    if not all_filepaths:
        print("No experimental folders found.")
        return

    print(f"Found {len(all_filepaths)} experimental folders.")

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

        for sensor in sensors:

            sensor_paths = [
                path for path in all_filepaths
                if sensor in path
            ]

            if not sensor_paths:
                print(f"No data found for {sensor}.")
                continue

            print(f"\nAnalyzing sensor: {sensor}")

            if analysis_mode == "average":

                results = []

                average_signals = {}
                fitted_signals = {}

                for filepath in sensor_paths:

                    print(f"Analyzing {filepath}")

                    analysis, fitted, average_beat = analyze_sensor_data(
                        filepath,
                        pacing_frequency,
                        frame_rate=frame_rate,
                        filter_flag=filter_flag,
                        FbyF0_flag=FbyF0_flag,
                        trendline_flag=trendline_flag,
                        baseline_frames=baseline_frames,
                        median_size=median_size,
                        savgol_window=savgol_window,
                        savgol_polyorder=savgol_polyorder,
                        plot_fit=plot_fit
                    )

                    if analysis:

                        n_number = os.path.basename(filepath)

                        analysis["N"] = n_number
                        results.append(analysis)

                        average_signals[n_number] = average_beat
                        fitted_signals[n_number] = fitted

                if results:

                    pd.DataFrame(results).to_excel(
                        writer,
                        sheet_name=f"{sensor}_Analysis",
                        index=False
                    )

                # Save averaged and fitted signals
                for sheet_suffix, signal_dict in [
                    ("Avg_beat", average_signals),
                    ("Fits", fitted_signals)
                ]:

                    if signal_dict:

                        max_len = max(
                            len(signal)
                            for signal in signal_dict.values()
                        )

                        signal_data = {}

                        for n_name, signal in signal_dict.items():

                            padded = np.full(max_len, np.nan)

                            padded[:len(signal)] = signal

                            signal_data[n_name] = padded

                        time_array = (
                            np.arange(max_len) / frame_rate
                        )

                        signal_data = {
                            "Time (s)": time_array,
                            **signal_data
                        }

                        pd.DataFrame(signal_data).to_excel(
                            writer,
                            sheet_name=f"{sensor}_{sheet_suffix}",
                            index=False
                        )

            elif analysis_mode == "individual_rois":

                all_results = []

                # Keep track of rejected ROIs across N-folders
                rejected_rois = set()

                for filepath in sensor_paths:

                    print(f"Analyzing {filepath}")

                    roi_results = analyze_all_rois(
                        filepath,
                        pacing_frequency,
                        frame_rate=frame_rate,
                        filter_flag=filter_flag,
                        FbyF0_flag=FbyF0_flag,
                        trendline_flag=trendline_flag,
                        baseline_frames=baseline_frames,
                        median_size=13,
                        savgol_window=13,
                        savgol_polyorder=2,
                        rejected_rois=rejected_rois,
                        r_squared_threshold=r_squared_threshold,
                        plot_fit=plot_fit
                    )

                    n_number = os.path.basename(filepath)

                    for result in roi_results:
                        result["N"] = n_number

                    all_results.extend(roi_results)

                    # Add average row for each experimental sample
                    valid_results = [
                        result for result in roi_results
                        if np.isfinite(result["Amplitude"])
                    ]

                    if valid_results:

                        numeric_keys = [
                            key for key in valid_results[0]
                            if key not in ("ROI", "N")
                        ]

                        average_result = {
                            "ROI": "Average",
                            "N": n_number
                        }

                        for key in numeric_keys:

                            values = [
                                result[key]
                                for result in valid_results
                                if np.isfinite(result[key])
                            ]

                            average_result[key] = (
                                np.mean(values)
                                if values else np.nan
                            )

                        all_results.append(average_result)

                if all_results:

                    pd.DataFrame(all_results).to_excel(
                        writer,
                        sheet_name=f"{sensor}_Analysis",
                        index=False
                    )

            else:

                raise ValueError(
                    "analysis_mode must be 'average' "
                    "or 'individual_rois'."
                )

    print("\nAnalysis complete.")
    print(f"Results saved to: {output_file}")

    print(
        f"Time taken: {time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()
