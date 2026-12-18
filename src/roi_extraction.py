"""

@author: Ursa Maity @Bruegmann Lab
"""

# -*- coding: utf-8 -*-
"""
ROI extraction from fluorescence imaging videos.

Functions:
    apply_video_filter()
    extract_roi_signals()
    save_roi_signals_to_excel()
"""

import numpy as np
import tifffile
from scipy import ndimage
from openpyxl import Workbook
from read_roi import read_roi_file
from read_roi import read_roi_zip

def apply_video_filter(tiff_file, gaussian_sigma=2, median_size=3):
    """
    Apply Gaussian and median filtering to a TIFF video.

    Returns
    -------
    original_video : ndarray
    processed_video : ndarray
    """

    original_video = tifffile.imread(tiff_file)

    if original_video.ndim != 3:
        raise ValueError("Expected a TIFF video with dimensions (frames, height, width).")

    processed_video = np.empty_like(original_video)

    for i, frame in enumerate(original_video):
        gaussian_filtered = ndimage.gaussian_filter(
            frame, sigma=gaussian_sigma
        )

        median_filtered = ndimage.median_filter(
            gaussian_filtered, size=median_size
        )

        processed_video[i] = median_filtered.astype(
            original_video.dtype
        )

    return original_video, processed_video


def extract_roi_signals(video, roi_ordered_dict):
    """
    Extract mean fluorescence intensity from ImageJ ROIs.

    Parameters
    ----------
    video : ndarray
        TIFF video (frames, height, width).
    roi_ordered_dict : OrderedDict
        ROI definitions obtained using read_roi_zip().

    Returns
    -------
    roi_signals : ndarray
        Array with dimensions (frames, ROIs).
    """

    if video.ndim != 3:
        raise ValueError("Video must have three dimensions.")

    num_frames, height, width = video.shape
    num_rois = len(roi_ordered_dict)

    roi_signals = np.zeros((num_frames, num_rois), dtype=float)

    print(f"Number of ROIs: {num_rois}")

    for roi_idx, (roi_name, roi_data) in enumerate(
        roi_ordered_dict.items()
    ):

        x_coords = np.asarray(roi_data["x"], dtype=int)
        y_coords = np.asarray(roi_data["y"], dtype=int)

        valid = (
            (x_coords >= 0) & (x_coords < width) &
            (y_coords >= 0) & (y_coords < height)
        )

        x_coords = x_coords[valid]
        y_coords = y_coords[valid]

        if len(x_coords) == 0:
            continue

        roi_values = video[:, y_coords, x_coords]

        roi_signals[:, roi_idx] = np.mean(
            roi_values, axis=1
        )

    return roi_signals


def save_roi_signals_to_excel(
    roi_signals,
    rois,
    output_file="roi_signals.xlsx"
):
    """Save extracted ROI signals to an Excel file."""

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "ROI Signals"

    sheet.cell(row=1, column=1, value="Frame")

    for i, roi_name in enumerate(rois.keys()):
        sheet.cell(
            row=1,
            column=i + 2,
            value=roi_name
        )

    for frame_idx, frame_signals in enumerate(roi_signals):

        sheet.cell(
            row=frame_idx + 2,
            column=1,
            value=frame_idx + 1
        )

        for roi_idx, value in enumerate(frame_signals):

            sheet.cell(
                row=frame_idx + 2,
                column=roi_idx + 2,
                value=float(value)
            )

    workbook.save(output_file)

    print(f"ROI signals saved to {output_file}")
