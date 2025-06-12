# -*- coding: utf-8 -*-
"""
Created on Tue Mar 11 09:21:58 2025

@author: maity2
"""
# %% Importing packages
import tifffile
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from read_roi import read_roi_file
from read_roi import read_roi_zip
import cv2
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
import zipfile
import io
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import curve_fit

# %% Video Filtering and Extracting signals for Roi.zip files for Tiff frames

def apply_video_filter(tiff_file,gaussian_sigma=2, median_size=3):
    """
    Applies a noise reduction filter to a TIFF video file.

    Args:
        tiff_file (str): Path to the TIFF video file.
        filter_type (str): Type of filter to apply ('gaussian', 'median', etc.).
        filter_size (int): Size of the filter kernel.

    Returns:
        numpy.ndarray: Processed video as a NumPy array (frames x height x width).
    """
    video = tifffile.imread(tiff_file)
    processed_video = np.zeros_like(video, dtype=np.uint16)

    for i, frame in enumerate(video):
        # 1. Gaussian blur
        gaussian_filtered = ndimage.gaussian_filter(frame, sigma=gaussian_sigma)

        # 2. Median filter
        median_filtered = ndimage.median_filter(gaussian_filtered, size=median_size)

        # 3. Bilateral filter
        # , bilateral_sigmaColor=30, bilateral_sigmaSpace=30
        # bilateral_filtered = cv2.bilateralFilter(median_filtered.astype(np.uint8), 9, bilateral_sigmaColor, bilateral_sigmaSpace)

        processed_video[i] = median_filtered

    return video, processed_video.astype(video.dtype) #Return to original data type to avoid issues with downstream operations




def extract_roi_signals(video, roi_ordered_dict):
    """
    Extracts the average signal within ROIs defined in an OrderedDict for each frame.

    Args:
        video (numpy.ndarray): Video data (frames x height x width).
        roi_ordered_dict (OrderedDict): OrderedDict containing ROI definitions.

    Returns:
        numpy.ndarray: Array of average signals for each ROI and frame (frames x ROIs).
    """
    num_frames, height, width = video.shape
    num_rois = len(roi_ordered_dict)
    roi_signals = np.zeros((num_frames, num_rois))

    for roi_idx, (roi_name, roi_data) in enumerate(roi_ordered_dict.items()):
        x_coords = roi_data['x']
        y_coords = roi_data['y']
        roi_coordinates = list(zip(y_coords, x_coords)) # zip y,x to get row, col

        for frame_idx in range(num_frames):
            roi_mask = np.zeros((height, width), dtype=bool)
            for row, col in roi_coordinates:
                if 0 <= row < height and 0 <= col < width: # Check if coordinates are within bounds.
                    roi_mask[row, col] = True
            roi_values = video[frame_idx][roi_mask]
            if roi_values.size > 0:
                roi_signals[frame_idx, roi_idx] = np.mean(roi_values)
            else:
                roi_signals[frame_idx, roi_idx] = 0.0 # Handle empty ROIs

    return roi_signals

def save_roi_signals_to_excel(roi_signals, rois, output_file="roi_signals.xlsx"):
    """Saves ROI signals to an Excel sheet."""
    workbook = Workbook()
    sheet = workbook.active

    # Write headers
    sheet["A1"] = "Frame"
    for i, roi_name in enumerate(rois.keys()):
        col_letter = get_column_letter(i + 2)
        sheet[f"{col_letter}1"] = f"ROI {i + 1}"

    # Write data
    for frame_idx, frame_signals in enumerate(roi_signals):
        sheet[f"A{frame_idx + 2}"] = frame_idx + 1  # Frame number
        for roi_idx, signal_value in enumerate(frame_signals):
            col_letter = get_column_letter(roi_idx + 2)
            sheet[f"{col_letter}{frame_idx + 2}"] = signal_value

    workbook.save(output_file)
    print(f"ROI signals saved to {output_file}")
# %% Averaging the signals of ROIs
def average_roi_signals(roi_signals):
  """
  Calculates the average signal for each ROI.

  Args:
    roi_signals: A 2D NumPy array where each column represents the signal of an ROI.
                  Rows correspond to time points or samples.

  Returns:
    A 1D NumPy array containing the average signal for each ROI.
    Returns None if the input is invalid.
  """
  if not isinstance(roi_signals, np.ndarray) or roi_signals.ndim != 2:
    print("Error: Input must be a 2D NumPy array.")
    return None

  if roi_signals.shape[1] == 0:
    print("Error: Input array has no ROIs (columns).")
    return None

  average_signals = np.mean(roi_signals, axis=1)
  return average_signals

# %% Calculate F over F0 for a signal

def calculate_F_over_F0(data):
    """
    Calculates F/F0 for a numpy array representing a fluorescence signal.

    Args:
        data: numpy array containing the fluorescence values.

    Returns:
        numpy array containing the F/F0 values.
    """

    baseline_window = 5  # Adjust as needed
    F0 = np.mean(data[:baseline_window]) 
    F_over_F0 = data / F0

    return F_over_F0

# %% Photobleach correction

def correct_baseline(signal,frame_rate=68, pacing_frequency=1):
    """
    Corrects the baseline of a 1D signal by subtracting a trendline
    calculated from the first and last values of the signal.

    Args:
        signal (np.ndarray): 1D numpy array representing the signal.

    Returns:
        np.ndarray: 1D numpy array representing the baseline-corrected signal.
    """
    if not isinstance(signal, np.ndarray):
        raise TypeError("Input signal must be a numpy array.")
    if signal.ndim != 1:
        raise ValueError("Input signal must be a 1D array.")
    if signal.size <= 1:
        return signal  # Nothing to correct if the signal has 0 or 1 point
    
    # Calculate the expected number of frames per beat
    frames_per_beat_expected = int(round(frame_rate / pacing_frequency))
    
    lower_signal=np.clip(signal,  a_min=None,a_max= 1.02)
    onsets,_= find_peaks(-lower_signal, prominence=np.std(lower_signal) * 0.2,distance=frames_per_beat_expected*0.8)
    
    
    # Get the first and last values of the signal
    first_value = signal[onsets[0]]
    last_value = signal[onsets[-1]]

    # Generate the x-axis values (indices)
    x = np.arange(signal.size)

    # Calculate the slope and intercept of the trendline
    slope = (last_value - first_value) / (signal.size - 1)
    intercept = first_value

    # Create the trendline
    trendline = (slope * x) 

    # Subtract the trendline from the original signal to correct the baseline
    corrected_signal = signal - trendline
    
    trendline = (slope * x) +intercept
    return corrected_signal, trendline


# %% Fitting the signal
def sigmoid_5_param(t, A1, A2, t0, tau1, tau2):
    """
    5-parameter sigmoid function, often used to model calcium transients.

    Args:
        t (float or numpy.ndarray): Time.
        A1 (float): Initial amplitude.
        A2 (float): Peak amplitude.
        t0 (float): Time of half-maximal activation.
        tau1 (float): Rise time constant.
        tau2 (float): Decay time constant.

    Returns:
        float or numpy.ndarray: The value of the sigmoid function at time t.
    """
    return A1 + (A2 - A1) / (1 + np.exp(-(t - t0) / tau1)) * np.exp(-(t - t0) / tau2)

def fit_calcium_sigmoid(time, signal, plot_fit, p0=None):
    """
    Fits a 5-parameter sigmoid function to a calcium signal.

    Args:
        time (numpy.ndarray): 1D array of time values.
        signal (numpy.ndarray): 1D array of calcium signal values.
        p0 (list or tuple, optional): Initial guess for the parameters
            (A1, A2, t0, tau1, tau2). If None, a default guess is used.
            Default is None.

    Returns:
        tuple:
            - popt (numpy.ndarray): The optimized parameters (A1, A2, t0, tau1, tau2).
            - pcov (numpy.ndarray): The covariance matrix of the parameters.
    """
    if not isinstance(time, np.ndarray) or time.ndim != 1:
        raise TypeError("Time must be a 1D numpy array.")
    if not isinstance(signal, np.ndarray) or signal.ndim != 1:
        raise TypeError("Signal must be a 1D numpy array.")
    if time.size != signal.size:
        raise ValueError("Time and signal must have the same size.")
    if time.size == 0:
        raise ValueError("Time and signal cannot be empty.")
        
    nan_mask = ~np.isnan(signal)
    signal=signal[nan_mask]
    time=time[nan_mask]
    # Default initial guess
    if p0 is None:
        A1 = np.min(signal)
        A2 = np.max(signal)
        t0 = time[np.argmax(signal)]  # Time of peak
        tau1 = (t0 - time[0]) / 3    # Rough estimate of rise time
        tau2 = (time[-1] - t0) / 3   # Rough estimate of decay time
        p0 = (A1, A2, t0, tau1, tau2)

    try:
        popt, pcov = curve_fit(sigmoid_5_param, time, signal, p0=p0,
                               bounds=([-np.inf, -np.inf, -np.inf, 0, 0],
                                       [np.inf, np.inf, np.inf, np.inf, np.inf]))
        
        if plot_fit:
            print("plotting params")
            plt.figure(10) 
            plt.plot(time, signal, 'b-', label='Calcium Signal')
            plt.plot(time, sigmoid_5_param(time, *popt), 'r-', label='Fitted Sigmoid')
            plt.xlabel('Time')
            plt.ylabel('Signal')
            plt.title('Sigmoid Fit to Calcium Transient')
            

            # Add parameter values to the plot
            A1, A2, t0, tau1, tau2 = popt
            
            # # Annotate A1 and A2
            # plt.scatter(time[0],A1, marker='o', label='A1')
            # print(A1, time[0])
            # plt.scatter(time[np.argmax(signal)],A2, marker='o', label='A2')
            # print(A2, time[np.argmax(signal)])
            
            # # Annotate t0
            plt.scatter(t0,sigmoid_5_param(t0, *popt), marker='o', label='t50')

            # # Annotate tau1 (rise time) -  Mark a point at t0 + tau1 on the curve
            rise_time_point = t0 + tau1
            plt.scatter(rise_time_point, sigmoid_5_param(rise_time_point, *popt), marker='o', label='Tau1')


            # # Annotate tau2 (decay time) - Mark a point at t0 + tau2 on the curve
            decay_time_point = t0 + tau2
            plt.scatter(decay_time_point, sigmoid_5_param(decay_time_point, *popt), marker='o', label='Tau2')

            plt.legend()
            plt.show()
        return popt, pcov
    except Exception as e:
        print(f"Error during curve fitting: {e}")
        return None, None
    
    
# %% Analysis of kinetics of the signal

#Method to indentify key time-points in a signal

def analyze_calcium_transient(calcium_signal, time_values):
    """
    This function analyzes a calcium transient signal and returns key features.

    Args:
        calcium_signal: A 1D numpy array representing the calcium concentration over time.
        time_values: A 1D numpy array representing the time points corresponding to the calcium signal.

    Returns:
        A dictionary containing the following keys:
            peak_amplitude: Maximum value of the signal
            peak_start_time: The time point at the beginning of the rise to the peak.
            peak_time: The time point of the peak calcium concentration.
            rise_time: The time taken to reach 90% of the peak from 10%.
            relax_time: The time taken to reach 10% of the peak from 100% .
    """

    baseline = (np.mean(calcium_signal[:1], axis=0)).T  
    peak_start_idx = find_peak_start_idx(calcium_signal)
    peak_amplitude = np.max(calcium_signal) - baseline
    peak_time_idx = np.argmax(calcium_signal)
    peak_time = time_values[peak_time_idx]
    
    # Find baseline thresholds (10% and 90% of peak)
    baseline_threshold_low = baseline + 0.1 * peak_amplitude
    baseline_threshold_high = baseline + 0.9 * peak_amplitude

    # Find time points for rise_start, rise_end, and decay_end using interpolation
    rise_start_time = None
    rise_end_time = None
    relax_end_time = None
    
    # Find rise start time
    for i in range(peak_start_idx, peak_time_idx):
        if calcium_signal[i] >= baseline_threshold_low:
            # Linear interpolation to find the exact time
            if calcium_signal[i] == calcium_signal[i-1]:
                rise_start_time = time_values[i]
                rise_start_idx=i
            else:
                rise_start_time = time_values[i-1] + (time_values[i] - time_values[i-1]) * \
                    (baseline_threshold_low - calcium_signal[i-1]) / (calcium_signal[i] - calcium_signal[i-1])
                rise_start_idx=i
                
            break
    if rise_start_time is None:
        rise_start_time = time_values[peak_start_idx]

    # Find rise end time
    for i in range(peak_start_idx, peak_time_idx):
        if calcium_signal[i] >= baseline_threshold_high:
            # Linear interpolation to find the exact time
            if calcium_signal[i] == calcium_signal[i-1]:
                rise_end_time = time_values[i]
            else:
                rise_end_time = time_values[i-1] + (time_values[i] - time_values[i-1]) * \
                    (baseline_threshold_high - calcium_signal[i-1]) / (calcium_signal[i] - calcium_signal[i-1])
            break
    if rise_end_time is None:
        rise_end_time = time_values[peak_time_idx]
        
    # Find relax end time
    for i in range(peak_time_idx, len(calcium_signal)):
        if calcium_signal[i] <= baseline_threshold_low:
            # Linear interpolation to find the exact time
            if calcium_signal[i] == calcium_signal[i-1]:
                relax_end_time = time_values[i]
            else:
                relax_end_time = time_values[i-1] + (time_values[i] - time_values[i-1]) * \
                    (baseline_threshold_low - calcium_signal[i-1]) / (calcium_signal[i] - calcium_signal[i-1])
            break
    if relax_end_time is None:
        relax_end_time = time_values[-1] # Use last time point if it doesn't cross

    rise_time = rise_end_time - rise_start_time
    relax_time = relax_end_time - peak_time
    
    #Call function for decay tau seperately
    decay_time = 0
    decay_tau = 0
    
    return {
        "Baseline value": baseline,
        "Peak amplitude": peak_amplitude,
        "Peak time": peak_time,
        "Rise start index": rise_start_idx,
        "Rise start value": baseline_threshold_low,
        "Rise start time": rise_start_time,
        "Rise time": rise_time,
        "Relax end time": relax_end_time,
        "Relax time": relax_time,
        # "Decay time": decay_time,
        # "Decay tau": decay_tau
    }


def find_peak_start_idx(signal):
    """
  This function finds the index of the time point at which the signal starts rising
  from a non-positive slope to a positive slope with a tolerance.

  Args:
      signal: A 1D numpy array representing the signal values.
      tolerance_deg (optional): The tolerance in degrees for the positive slope
                                  (default 2 degrees).

  Returns:
      The index of the time point at which the signal starts rising,
      or -1 if no rising trend is found.
  """
    tolerance_deg=40
    # Check if the signal is empty
    if len(signal) == 0:
      return -1

    # Calculate first derivative (slope) using numerical differentiation
    signal_diff = np.gradient(signal)

    tolerance_deg = np.radians(tolerance_deg)  # Convert tolerance to radians directly



    # Calculate first derivative (slope) using numerical differentiation
    signal_diff = np.gradient(signal)

    # Calculate tangent of tolerance for comparison
    tolerance_tan = np.tan(tolerance_deg)

    # Find indices where slope transitions from non-positive to positive within tolerance
    rising_start_idx = np.where((signal_diff[:-1] <= np.tan(np.radians(2))) & (signal_diff[1:] > tolerance_tan))[0]

    # Check if a rising start is found
    if len(rising_start_idx) > 0:
      # Return the first index where the slope becomes positive within tolerance
      return rising_start_idx[0] + 1  # Add 1 to account for the diff calculation
    else:
      # No rising trend found
      print('No rising trend found')
      return 0
  
    
#Function to calculate peak widths at defined percentages
def calculate_peak_width(calcium_signal, time, threshold_percentages):
  """
  Calculates peak width, left and right indices at different percentages of the peak amplitude.

  Args:
      calcium_signal: A numpy array containing the calcium signal intensity values.
      threshold_percentages: A list of percentages (0 to 100) at which to calculate width.

  Returns:
      A dictionary containing peak width, left and right indices for each threshold percentage.
  """

  # Find peak amplitude
  peak_time_idx = np.argmax(calcium_signal)
  baseline = (np.mean(calcium_signal[:1], axis=0)).T  
  peak_amplitude = np.max(calcium_signal) - baseline

  # Calculate thresholds based on percentages
  thresholds = [peak_amplitude * p / 100 for p in threshold_percentages]+ baseline

  # Initialize empty dictionary to store results
  peak_data = {}
  i=0
  # Iterate through each threshold percentage
  for threshold in thresholds:
    # Find indices before and after the peak that cross the threshold
    left_idx = np.where(calcium_signal >= threshold)[0][0]
    right_idx = np.argmin(calcium_signal[peak_time_idx+1:] >= threshold) + peak_time_idx 

    # Calculate peak width based on indices
    peak_width = time[right_idx] - time[left_idx]

    # Store width, left and right indices in dictionary
    peak_data[threshold_percentages[i]] = {
        "Peak width": peak_width,
        "Left idx": left_idx,
        "Right idx": right_idx
    }
    i=i+1
  return peak_data


# %% Average over n beats
def average_over_beats(signal, frame_rate, pacing_frequency):
    """
    Averages beats and returns individual beats as well.  It checks if the last
    beat is too short (compared to the average beat length) and drops it if it is.

    Args:
        signal (numpy.ndarray): 1D numpy array representing the signal.
        frame_rate (float): The sampling rate of the signal in frames per second (Hz).
        pacing_frequency (float): The pacing frequency in beats per second (Hz).

    Returns:
        tuple:
            - all_beats (list of numpy.ndarray): A list where each element is a numpy array
                                             representing a single cardiac beat.
            - average_beat (numpy.ndarray): A numpy array representing the average
                                             calcium transient across all detected beats.
    """
    if pacing_frequency <= 0 or frame_rate <= 0:
        raise ValueError("Pacing frequency and frame rate must be positive values.")

    # Calculate the expected number of frames per beat
    frames_per_beat_expected = int(round(frame_rate / pacing_frequency))

    if frames_per_beat_expected == 0:
        raise ValueError("Frame rate is too low to resolve individual beats at the given pacing frequency.")

    # Ensure the signal is non-negative (or above a reasonable baseline)
    baseline = (np.mean(signal[:1], axis=0)).T
    threshold_min = (np.max(signal) - baseline) * 0.8 + baseline
    threshold_max = (np.max(signal) - baseline) * 0.3 + baseline
    upper_signal = np.clip(signal, a_min=threshold_min, a_max=None)
    lower_signal = np.clip(signal, a_min=None, a_max=threshold_max)

    # Find peaks in the positive signal
    peaks, _ = find_peaks(upper_signal, prominence=np.std(upper_signal) * 0.2, distance=frames_per_beat_expected * 0.8)
    onsets, _ = find_peaks(-lower_signal, prominence=np.std(lower_signal) * 0.6, distance=frames_per_beat_expected * 0.7)
    all_beats = []

    # Ensure onsets are sorted and within signal bounds.
    onsets = np.sort(onsets)
    onsets = np.clip(onsets, 0, len(signal) - 1)

    if (len(onsets) <= 10):
        num_beats = len(onsets)
    else:
        num_beats = 10

    for i in range(num_beats):
        start_index = onsets[i]
        if i < num_beats - 1:
            end_index = onsets[i + 1]  # End at the *next* onset
        else:
            end_index = len(signal)  # Last beat goes to the end
        all_beats.append(signal[start_index:end_index])

    plt.figure(1)
    plt.plot(upper_signal)
    plt.plot(signal, alpha=0.2)
    plt.plot(lower_signal)
    plt.plot(peaks, signal[peaks], 'x')
    plt.plot(onsets, signal[onsets], 'x')
    plt.show()

    # Pad or truncate beats to the same length for averaging
    if all_beats:
        max_len = max(len(beat) for beat in all_beats)
        padded_beats = [np.pad(beat, (0, max_len - len(beat)), 'constant', constant_values=np.nan) for beat in all_beats]
        padded_beats_array = np.array(padded_beats)

        # Calculate the average beat, ignoring NaN values from padding
        average_beat = np.nanmean(padded_beats_array, axis=0)

        # Check the length of the last beat and drop if it's too short
        if len(all_beats) > 1:  # Only check if there's more than one beat
            last_beat_length = len(all_beats[-1])
            average_beat_length = np.nanmean([len(beat) for beat in all_beats[:-1]]) #average length of all beats except the last
            if abs(last_beat_length - average_beat_length) > 15:
                all_beats = all_beats[:-1]  # Drop the last beat
                padded_beats = padded_beats[:-1] #remove the last padded beat as well.
                if(len(padded_beats)>0):
                    padded_beats_array = np.array(padded_beats)
                    average_beat = np.nanmean(padded_beats_array, axis=0)
                else:
                    average_beat=None
    else:
        average_beat = None

    return all_beats, average_beat

# %% Read signals from TIFF video files from saved ROIs

folder_name = "hIPSC_CM_Ca_sensors"
# sensors = ["Calbryte630", "Fluo4", "jgCaMP8f", "jgCaMP8m", "jgCaMP8s", "xRhod1"]
sensor = "jgCaMP8f"
pacing = "1Hz"
subfolder_name="N1"



tiff_file_path =os.path.join(folder_name, sensor, pacing, subfolder_name, "beats.tif")

original_video,filtered_video = apply_video_filter(tiff_file_path,gaussian_sigma=11, median_size=5)


#plot average signal from entire video, with and without filtering

if filtered_video is not None:
    # Calculate average signal over time for original video
    avg_signal_original = np.mean(original_video, axis=(1, 2))  # Average over height and width

    # Calculate average signal over time for filtered video
    avg_signal_filtered = np.mean(filtered_video, axis=(1, 2))

    # Plotting the results
    plt.figure(1)
    plt.plot(avg_signal_original, label='Original Video')
    plt.plot(avg_signal_filtered, label='Filtered Video',linestyle='--',color='k')
    plt.xlabel('Frame Number')
    plt.ylabel('Average Signal')
    # plt.title('Average Signal over Time')
    plt.legend()
    plt.grid(True)
    plt.show()
    
 # Extract ROI signals
rois = read_roi_zip(os.path.join(folder_name, sensor, pacing, subfolder_name, "rois.zip"))
# rois = read_roi_zip("Roi_10cells.zip")
roi_signals = extract_roi_signals(filtered_video, rois)
# roi_signals = extract_roi_signals(original_video, rois)
average_roi = average_roi_signals(roi_signals)

#save the extracted signals to a Excel Workbook



# %% Plot signals in all ROIs and their average

# Plotting all ROIs in the same graph
plt.figure(2)  # Adjust figure size for multiple plots
for roi_idx, roi_name in enumerate(rois.keys()):
    plt.plot(roi_signals[:, roi_idx], label='Cell '+str(roi_idx+1),alpha=0.5,color='gray')
plt.plot(average_roi,label='Average')
plt.xlabel('Frame Number')
plt.ylabel('F (a.u.)')
plt.title('All ROIs')
plt.legend()
plt.grid(True)
plt.show()


pacing_frequency=1
frame_rate=68

#Calculate F by F0 of the signal
average_roi_FbyF0= calculate_F_over_F0(average_roi)

#apply photobleaching on the signal
corrected_FbyF0,trendline=correct_baseline(average_roi_FbyF0,frame_rate,pacing_frequency)
#Plot the baseline correction
plt.figure(3)
plt.plot(average_roi_FbyF0,label='Average',color='k')
plt.plot(corrected_FbyF0,label='Corrected',color='g')
plt.plot(trendline,label='trendline',linewidth=1.0)
# plt.xlim(100,500)
plt.legend()
plt.xlabel('Frame Number')
plt.ylabel('F/F0')

# %% Plot average of all beats

all_beats, average_beat = average_over_beats(corrected_FbyF0 ,frame_rate, pacing_frequency)
# all_beats, average_beat = average_over_beats(average_roi_FbyF0 ,frame_rate, pacing_frequency)
print(np.any(np.isnan(average_beat)))
print(np.any(np.isinf(average_beat)))

if average_beat is not None:
        print(f"Length of the average beat: {len(average_beat)}")

        # Plot the individual beats and the average beat
        plt.figure(figsize=(8, 8))
        
        for i, beat in enumerate(all_beats):
            plt.plot(np.linspace(0, len(beat)/frame_rate, len(beat)), beat, alpha=0.5, label=f'Beat {i+1}' )
        plt.plot(np.linspace(0, len(average_beat)/frame_rate, len(average_beat)), average_beat, color='k',  label='Average Beat')
        plt.xlabel('Time (s)')
        plt.ylabel('F/F0')
        plt.legend(loc='upper right')
    
        plt.show()

jgCaMP8f=average_beat

# %% Fit 5-parameter sigmoid to the average beat

time= np.linspace(0, len(average_beat)/frame_rate, len(average_beat))*1000       
popt, pcov = fit_calcium_sigmoid(time, average_beat,plot_fit=True)

if popt is not None:
    fitted_sigmoid = sigmoid_5_param(time, *popt)
    plt.plot(time, fitted_sigmoid, color='green', linestyle='--', label='Sigmoid Fit')
    plt.plot(time, average_beat, color='black', alpha=0.8,label='Original')
    plt.xlabel("TIme (ms)")
    plt.ylabel("F/F0")
    plt.legend()
    A1, A2, t0, tau1, tau2 = popt
    print(f"Fitted parameters: A1={A1:.2f}, A2={A2:.2f}, t0={t0:.2f}, tau1={tau1:.2f}, tau2={tau2:.2f}")
    
# %% Analysis and plotting kinetics


# Percentages to analyze (adjust as needed)
percentages = [10, 20, 30, 50, 90]


results = analyze_calcium_transient(fitted_sigmoid, time)

# Accessing individual values
baseline= results["Baseline value"]
peak_amplitude = results["Peak amplitude"]
rise_start_time = results["Rise start time"]
rise_start_value = results["Rise start value"]
# peak_end_time (assuming it's commented out in the function)
peak_time = results["Peak time"]
rise_start_idx = results["Rise start index"]
rise_time = results["Rise time"]
decay_time = results["Relax time"]

# Calculate line end points (adjust for signal direction)
top_endpoint = np.max(fitted_sigmoid)
bottom_endpoint = baseline
plt.figure(7)
plt.plot(time, fitted_sigmoid, color='k', label='Sigmoid Fit')
plt.plot([peak_time, peak_time], [top_endpoint, bottom_endpoint], color='b', linestyle='--', linewidth=1, label='Peak Amplitude')
plt.plot([rise_start_time, rise_start_time], [rise_start_value, baseline], color='b', linestyle='--', linewidth=1, label='Rise Start')

# Call the function to calculate peak widths for Channel 1
peak_widths = calculate_peak_width(fitted_sigmoid, time, percentages)

# Access peak widths at different percentages
plt.plot(time, fitted_sigmoid, color='k', label='Sigmoid Fit')
for p in percentages:
  peak_width_at_p = peak_widths[p]["Peak width"]
  # Access left and right indices at p%
  left_idx_at_p = peak_widths[p]["Left idx"]
  right_idx_at_p = peak_widths[p]["Right idx"]
  value_at_p= fitted_sigmoid[right_idx_at_p]
  # Plot the horizontal lines
  plt.plot([time[left_idx_at_p], time[right_idx_at_p]], [value_at_p,value_at_p], color='b', linestyle='--', linewidth=1, label='Peak Width')


  
  #%% Function to analyze the sensor data


def analyze_sensor_data(filepath, filter_flag=True, FbyF0_flag=True, trendline_flag=True):
    """
    Placeholder function for analyzing data from a single .tiff file.
    Replace this with your actual analysis code.

    Args:
        filepath (str): Path to the .tiff file.

    Returns:
        dict: A dictionary containing the analysis results.  The keys of the dictionary
              will be used as column headers in the Excel sheet.
              Return an empty dict if the analysis fails.
    """
    try:
        #  Load the image data 
        tiff_file_path= os.path.join(filepath, "beats.tif")
        
        # Extract ROI signals
        roi_file_path= os.path.join(filepath, "rois.zip")
        rois = read_roi_zip(roi_file_path)
        if(filter_flag):
            original_video,filtered_video = apply_video_filter(tiff_file_path,gaussian_sigma=3, median_size=9)
            roi_signals = extract_roi_signals(filtered_video, rois)
            
        else:
            roi_signals = extract_roi_signals(original_video, rois)
        average_roi = average_roi_signals(roi_signals)
        
        pacing_frequency=1
        frame_rate=34
        #Calculate F by F0 of the signal
        if(FbyF0_flag):
            average_roi_FbyF0= calculate_F_over_F0(average_roi)
        else:
            average_roi_FbyF0= average_roi

        #apply photobleaching on the signal
        if(trendline_flag):
            corrected_FbyF0,trendline=correct_baseline(average_roi_FbyF0,frame_rate,pacing_frequency)
        else:
            corrected_FbyF0=average_roi_FbyF0
            
        # Plot average of all beats
        all_beats, average_beat = average_over_beats(corrected_FbyF0 ,frame_rate, pacing_frequency)
        
        # Fit 5-parameter sigmoid to the average beat
        time= np.linspace(0, len(average_beat)/frame_rate, len(average_beat))*1000       
        popt, pcov = fit_calcium_sigmoid(time, average_beat,plot_fit=True)
        
        # Percentages to analyze (adjust as needed)
        percentages = [10, 20, 30, 50, 90]


        fit_results = analyze_calcium_transient(fitted_sigmoid, time)
        A1, A2, t0, tau1, tau2 = popt
        og_results = analyze_calcium_transient(average_beat, time)
        # Accessing individual values
        baseline= og_results["Baseline value"]
        peak_amplitude = og_results["Peak amplitude"]
        rise_start_time = fit_results["Rise start time"]
        # rise_start_value = og_results["Rise start value"]
        peak_time = og_results["Peak time"]
        # rise_start_idx = results["Rise start index"]
        # rise_time = results["Rise time"]
        # decay_time = results["Relax time"]
        peak_time = og_results["Peak time"]
        
        # Call the function to calculate peak widths 
        peak_widths = calculate_peak_width(fitted_sigmoid, time, percentages)
        # Accessing time point values
        t_10= time[peak_widths[10]["Left idx"]]
        t_30= time[peak_widths[30]["Left idx"]]
        t_50= time[peak_widths[50]["Left idx"]]
        t_50_dec= time[peak_widths[50]["Right idx"]]
        t_30_dec= time[peak_widths[30]["Right idx"]]
        t_10_dec= time[peak_widths[10]["Right idx"]]
        return {
           "Baseline": baseline, 
           "Amplitude": peak_amplitude, 
           "Rise Start Time":rise_start_time, 
           "Peak Time":peak_time, 
           "t_10%_on":t_10, 
           "t_30%_on":t_30, 
           "t_50%_on":t_50,
           "Tau on": tau1,
           "Tau off": tau2,
           "t_50%_off":t_50_dec, 
           "t_30%_off":t_30_dec, 
           "t_10%_off":t_10_dec
        }
    except Exception as e:
        print(f"Error analyzing {filepath}: {e}")
        return {}  # Return an empty dictionary on error

# %%
def get_filepaths(folder_name, sensors, pacing):
    """
    Generates filepaths for all N subfolders within the given folder_name and sensors,
    stopping when an Ni folder is not found.

    Args:
        folder_name (str): The base folder name.
        sensors (list): List of sensor names.
        pacing (str): Pacing frequency.

    Returns:
        list: A list of filepaths.
    """
    filepaths = []
    for sensor in sensors:
        i = 1
        while True:
            subfolder_name = f"N{i}"
            folder_path = os.path.join(folder_name, sensor, pacing, subfolder_name)
            if not os.path.exists(folder_path):
                break  # Stop if the folder doesn't exist
            # Check if the folder is empty
            if os.listdir(folder_path):
                filepath = os.path.join(folder_path)
                filepaths.append(filepath)
            i += 1
    return filepaths

# Get all filepaths
all_filepaths = get_filepaths(folder_name, sensors, pacing)

# %%
  
import os
import openpyxl

folder_name = "hIPSC_CM_Ca_sensors"
# sensors = ["Calbryte630", "Fluo4", "jgCaMP8f", "jgCaMP8m", "jgCaMP8s", "xRhod1"]
sensors = ["Fura2"]
pacing = "1Hz"

# Create a new Excel workbook
workbook = openpyxl.Workbook()

for sensor in sensors:
    # Create a new sheet for each sensor
    sheet = workbook.create_sheet(title=sensor)
    
    # Initialize a list to store the analysis results for the current sensor
    results = []

    # Analyze data for each file for the current sensor
    for filepath in all_filepaths:
        if sensor in filepath: # added this line
            print(f"analysing... {filepath}")
            analysis_result = analyze_sensor_data(filepath, filter_flag=False, FbyF0_flag=True, trendline_flag=False)
            if analysis_result:  # Only append if the result is not empty
                results.append(analysis_result)

    # Write the results to the Excel sheet
    if results:
        # Write the header row (column names)
        header = list(results[0].keys())
        sheet.append(header)

        # Write the data rows
        for result in results:
            row = list(result.values())
            sheet.append(row)
    else:
        sheet.append(["No data found for this sensor."]) # add this line

# Save the workbook
workbook.save(f"{folder_name}_analysis.xlsx")
print("Analysis complete. Results saved to hIPSC_CM_Ca_sensors_analysis.xlsx")
