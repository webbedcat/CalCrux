
# -*- coding: utf-8 -*-
""" Ca2+Imaging_20240507.ipynb

"""

#import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter as sav
from scipy.signal import medfilt
from scipy.optimize import curve_fit

from scipy.stats import sem

from read_roi import read_roi_file
from read_roi import read_roi_zip
import tifffile

from scipy.interpolate import interp1d
import openpyxl
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
import pprint
import os
import shutil # Import the shutil module for removing directories


#All the methods that need to be compiled before running the main code

#this method is for extracting the signals from roi.zip file of a .tiff video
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
    print(f"Number of rois {num_rois}")
    roi_signals = np.zeros((num_frames, num_rois))

    for roi_idx, (roi_name, roi_data) in enumerate(roi_ordered_dict.items()):
        x_coords = roi_data['x']
        y_coords = roi_data['y']
        roi_coordinates = list(zip(y_coords, x_coords)) # zip y,x to get row, col
        
        for frame_idx in range(num_frames):
            roi_mask = np.zeros((height, width), dtype=bool)
            
            for row, col in roi_coordinates:
                if 0 <= row < height and 0 <= col < width: # Check if coordinates are within bounds.
                    roi_mask[int(row), int(col)] = True
                    
            roi_values = video[frame_idx][roi_mask]
            if roi_values.size > 0:
                roi_signals[frame_idx, roi_idx] = np.mean(roi_values)
            else:
                roi_signals[frame_idx, roi_idx] = 0.0 # Handle empty ROIs

    return roi_signals

#this method is for saving the extracted ROI signals tp a desired filepath
def save_roi_signals_to_csv(roi_signals, rois, output_file="roi_signals.csv"):
    """Saves ROI signals to an .csv file."""
    if not output_file.lower().endswith(".csv"):
        output_file += ".csv"

    # Prepare data for pandas DataFrame
    data_for_df = []
    
    

    for frame_idx, frame_signals in enumerate(roi_signals):
        row_data = {"Frame": frame_idx+1}
        for roi_idx, signal_value in enumerate(frame_signals):
            row_data[f"ROI {roi_idx + 1}"] = signal_value
    data_for_df.append(row_data)

    # Create a pandas DataFrame
    df = pd.DataFrame(data_for_df)
    # Save to CSV
    df.to_csv(output_file, index=False)
    # Reorder columns to ensure "Frame" is first, then ROIs, then "ROI Average"
    # This ensures a consistent order even if ROIs are not ordered alphabetically by pandas
    ordered_columns = ["Frame"] + [f"ROI {i + 1}" for i in range(len(rois))]
    df = df[ordered_columns]

    # Save to CSV without headers
    df.to_csv(output_file, index=False, header=False) # Changed header=True for saving file with headers

    print(f"ROI signals saved to {output_file}")


def read_fluorescence_data(filepath):
    """
    Read fluorescence data from a CSV file with an unknown separator.
    Supports BOM and separators like ',', ';', tabs, or whitespace.
    """
    df = pd.read_csv(filepath, sep=None, engine='python', header=None, encoding='utf-8-sig')
    df = df.apply(pd.to_numeric, errors='coerce')  # Convert to float safely
    return df

def calculate_F_over_F0(data):
    """
    Calculate F/F0 for each cell at each time point.
    """

    # data = data.iloc[:, 1:]
    # data.drop(columns=[0], inplace=True)
    # data.reset_index(drop=True, inplace=True)
    # data.columns = range(len(data.columns))
    # data = data.astype(float)

    #print(data)
    baseline_window=1;
    df = pd.DataFrame(data).iloc[:baseline_window,:]


    F0 = (np.mean(df, axis=0)).T # Average value of the first 6 time points

    #print(F0)



    F_over_F0 = data.div(F0.values, axis=1)

    return F_over_F0

# Choose a fitting function (e.g., exponential decay)
def exp_decay(x, a, b, c):
  return a * np.exp(-b * x) + c
  # Define fitting process for each channel (renamed to fit_curve)
def fit_curve1(data_noisy):
  # Perform curve fitting
  popt, _ = curve_fit(exp_decay, np.arange(len(data_noisy)), data_noisy)
  print(popt)
  # Extract the fitted curve
  denoised_data = exp_decay(np.arange(len(data_noisy)), *popt)
  return denoised_data
  # Define the sigmoidal function (replace with your chosen function)

def sigmoid(x, a, b, c, d):
  return a / (1 + np.exp(-b * (x - c))) + d

def fit_curve2(data_noisy):
  # Perform curve fitting with the sigmoidal function
  popt, _ = curve_fit(sigmoid, np.arange(len(data_noisy)), data_noisy)
  # Print the popt values (optional)
  print(popt)
  # Extract the fitted curve
  denoised_data = sigmoid(np.arange(len(data_noisy)), *popt)
  return denoised_data

def calculate_dye_bleaching(fluorescence_data, method="exponential", tau=100):
  """
  This function calculates the dye bleaching signal based on the chosen method.

  Args:
      fluorescence_data: Array of fluorescence intensity values over time.
      method (optional): The method for calculating dye bleaching ("exponential" or "rolling", default "exponential").
      tau (optional): Time constant of the exponential decay (default 1.0, used only for "exponential" method).


  Returns:
      dye_bleaching_signal: Array of dye bleaching intensity values corresponding to the fluorescence data.
  """

  if method == "exponential":
    # Define time points (assuming evenly spaced data)
    time_points = np.arange(len(fluorescence_data))

    # Exponential decay function
    def decay_function(t, a, tau):
      return a * (np.exp(-t / tau))
      # return a * np.exp(-t / tau) -a

    # Calculate dye bleaching signal using exponential decay
    F0 = (np.mean(fluorescence_data.iloc[:10], axis=0)).T # Average value of the first 6 time points
    dye_bleaching_signal = decay_function(time_points, F0, tau)



  return dye_bleaching_signal

def correct_photobleaching(calcium_signal, dye_bleaching_signal):
  """
  This function corrects photobleaching in a calcium fluorescence signal by subtracting a dye bleaching signal.

  Args:
      calcium_signal: Array of calcium fluorescence intensity values.
      dye_bleaching_signal: Array of dye bleaching intensity values (assumed to have the same length as calcium_signal).

  Returns:
      corrected_signal: Array of calcium fluorescence intensity values after photobleaching correction.
  """

  # Check if signal lengths are equal
  if len(calcium_signal) != len(dye_bleaching_signal):
    raise ValueError("Calcium and dye bleaching signals must have the same length")

  F0 = (np.mean(calcium_signal.iloc[:10], axis=0)).T # Average value of the first 10 time points
  # Perform photobleaching correction (assuming background subtraction has already been done)
  corrected_signal =   F0+ calcium_signal - dye_bleaching_signal

  return corrected_signal


def exponential(x, L, b, c):
    return L * np.exp(-b * x) + c

def moving_average(arr, window_size):
    cumsum = np.cumsum(arr)
    cumsum[window_size:] = cumsum[window_size:] - cumsum[:-window_size]
    averaged = cumsum[window_size - 1:] / window_size
    return np.pad(averaged, (0, window_size - 1), mode='edge')

def increase_sampling_rate(time_values, sampling_rate_multiplier=2):
    """
    This function takes an array of time values and returns an array with a higher sampling rate.

    Args:
        time_values: Array of original time values.
        sampling_rate_multiplier (optional): The multiplier for the sampling rate (default 2).

    Returns:
        new_time_values: Array of time values with a higher sampling rate.
    """
    if sampling_rate_multiplier <= 1:
        raise ValueError("Sampling rate multiplier must be greater than 1")


    # Calculate the total number of new points
    total_new_points = len(time_values) * sampling_rate_multiplier

    # Create new time values with a higher sampling rate
    new_time_values = np.linspace(time_values[0], time_values[-1], total_new_points)

    return new_time_values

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

    # Plotting gradient
    plt.figure()  # Create a new figure for the plot
    plt.plot(signal_diff, color='g', label='Signal Gradient',linewidth=1, marker='o', markersize=2)  # Plot the gradient

    # Set labels and ticks
    plt.xlabel('Time (ms)')
    plt.ylabel('Gradient (a.u.)')
    plt.xlim(100,250)

    # Check if a rising start is found
    if len(rising_start_idx) > 0:
      # Return the first index where the slope becomes positive within tolerance
      return rising_start_idx[0] + 1  # Add 1 to account for the diff calculation
    else:
      # No rising trend found
      print('No rising trend found')
      return 0

def fit_exponential_decay(calcium_signal, time_values, peak_time_idx):
  """
  Fits the calcium signal after the peak with an exponential decay model
  and returns the estimated decay constant tau, considering the provided time_values.

  Args:
      calcium_signal (np.ndarray): The calcium signal as a NumPy array.
      time_values (np.ndarray): The corresponding time values for the calcium signal.
      peak_time_idx (int): The index of the peak time in the calcium signal.

  Returns:
      float: The estimated decay constant tau.
  """

  # Define the exponential decay function
  def exponential_decay(t, A, tau, baseline):
    return A * np.exp(-(t - time_values[peak_time_idx]) / tau) + baseline

  # Extract data after peak
  calcium_after_peak = calcium_signal[peak_time_idx:]
  time_after_peak = time_values[peak_time_idx:]  # Consider time_values for peak onwards

  # Initial guess for fitting parameters (adjust as needed)
  popt, _ = curve_fit(exponential_decay, time_after_peak, calcium_after_peak, p0=[calcium_signal[peak_time_idx], 5, calcium_signal[0]])  # Adjust initial guess for tau and baseline

  # Extract fitted tau
  tau = popt[1]

  return tau

def analyze_calcium_transient(calcium_signal, time_values):
  """
  This function analyzes a calcium transient signal and returns key features.

  Args:
      calcium_signal: A 1D numpy array representing the calcium concentration over time.
      time_values: A 1D numpy array representing the time points corresponding to the calcium signal.

  Returns:
      A dictionary containing the following keys:
          peak_amplitude: The peak calcium concentration.
          peak_start_time: The time point at the beginning of the rise to the peak.
          peak_time: The time point of the peak calcium concentration.
          rise_time: The time taken to reach 90% of the peak from 10% (approximate).
          decay_time: The time taken to reach 10% of the peak from 100% (approximate).
          peak_width: The width of the peak at 10% of the peak amplitude (approximate).
  """

  baseline = (np.mean(calcium_signal[:50], axis=0)).T # Average value of the first 6 time points
  # peak_start_idx = find_peak_start_idx(calcium_signal)
  peak_amplitude = np.max(calcium_signal)-baseline
  peak_time_idx = np.argmax(calcium_signal)

  decay_tau= fit_exponential_decay(calcium_signal, time_values, peak_time_idx)
  # Find baseline thresholds (10% and 100% of peak)

  baseline_threshold_low =  baseline+ 0.1 * peak_amplitude
  baseline_threshold_tau = baseline+ 0.6 * peak_amplitude

  # Find indices for rise and decay thresholds
  try:
    rise_start_idx = np.where(calcium_signal >= baseline_threshold_low)[0][0]
    decay_end_idx = np.where(calcium_signal[peak_time_idx:] <= baseline_threshold_low)[0][-1]
    # decay_tau= np.argmin(calcium_signal[peak_time_idx:] > baseline_threshold_tau) + peak_time_idx

  except IndexError:
    # If condition doesn't return elements, set decay_end_idx to last index
    decay_end_idx = len(calcium_signal) - 1
  # rise_end_idx= np.where(calcium_signal <= baseline_threshold_high)[0][0]

  # Approximate rise and decay times using linear interpolation
  rise_time= 0
  decay_time=0
  rise_time = time_values[peak_time_idx] - time_values[rise_start_idx]
  decay_time = time_values[decay_end_idx] -  time_values[peak_time_idx]
  # decay_tau= time_values[decay_end_idx] -  time_values[peak_time_idx]


  # Approximate peak width using linear interpolation (similar to rise and decay time)
  # peak_width = time_values[decay_end_idx] - time_values[rise_start_idx]


  return {
      "Baseline value": baseline,
      "Peak amplitude": peak_amplitude,
      "Amplitude index": peak_time_idx,
      "Peak time": time_values[peak_time_idx],

      "Rise start index": rise_start_idx,
      "Peak start time": time_values[rise_start_idx],
      "Rise time": rise_time,

      "Decay end index": decay_end_idx,
      "Decay end time": time_values[decay_end_idx],
      "Decay time": decay_time,
      "Decay tau": decay_tau
      #"Peak width": peak_width
  }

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
  baseline = (np.mean(calcium_signal[:50], axis=0)).T  # Average value of the first 20 time points (adjust as needed)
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
    # print(threshold)
    right_idx = np.argmin(calcium_signal[peak_time_idx:] > threshold) + peak_time_idx
    if right_idx<=peak_time_idx:
     print("Warning: right index was not detected at",threshold)
     right_idx= np.argmin(calcium_signal[peak_time_idx:] > threshold*1.08) + peak_time_idx
        
    
        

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

def find_highest_upstroke(calcium_signal):
  """
  This function finds the index, value, and corresponding calcium signal value
  of the highest upstroke velocity.

  Args:
      calcium_signal: A NumPy array representing the calcium signal.

  Returns:
      A tuple containing three elements:
          - index_upstroke: The index of the highest upstroke velocity.
          - upstroke_velocity: The value of the highest upstroke velocity.
          - calcium_at_upstroke: The calcium signal value at the highest upstroke velocity.
  """

  # Calculate velocity by subtracting consecutive elements
  velocity = np.diff(calcium_signal)
  # print(velocity)

  peak_idx= np.argmax(calcium_signal)

  # Find the index of the maximum positive velocity
  index_upstroke = np.argmax(velocity[:peak_idx-10])
  # print(index_upstroke)
  # Ensure there's a positive upstroke (velocity > 0)

  if index_upstroke == 0:
    return None, None, None

  # Upstroke velocity value
  upstroke_velocity = velocity[index_upstroke]

  # Calcium signal value at the upstroke
  calcium_at_upstroke = calcium_signal[index_upstroke + 1]

  upstroke_info={
        "Upstroke index": index_upstroke,
        "Upstroke velocity": upstroke_velocity,
    }

  return upstroke_info

def detect_rapid_slope_increase(calcium_signal, time_values, slope_threshold=0.0001):
    """
    Detects the time point at which the slope of the calcium signal starts increasing rapidly.

    Parameters:
    - calcium_signal (array-like): The calcium signal data.
    - time_values (array-like): Corresponding time values.
    - slope_threshold (float): The threshold for detecting a rapid increase in slope.

    Returns:
    - rapid_slope_time (float): The detected time point where the slope starts increasing rapidly.
    """
    # Convert inputs to numpy arrays for convenience
    calcium_signal = np.array(calcium_signal)
    time_values = np.array(time_values)

    # Calculate the first derivative (slope) of the signal
    dt = np.diff(time_values)
    d_signal = np.diff(calcium_signal) / dt

    # Calculate the second derivative (rate of change of the slope)
    d2_signal = np.diff(d_signal) / dt[1:]

    # Identify the point where the second derivative exceeds the slope threshold
    rapid_slope_indices = np.where(d2_signal >= slope_threshold)[0]

    if len(rapid_slope_indices) > 0:
        # The first time point where the slope increases rapidly
        rapid_slope_time = time_values[rapid_slope_indices[0] + 1]
    else:
        # If no rapid slope increase is detected, return None or handle appropriately
        rapid_slope_time = None

    return rapid_slope_time, d_signal, d2_signal

# %%
def sigmoid_expo_fit(calcium_signal, sampling_rate_multiplier=2):
    """
    This function fits a calcium signal to a sigmoidal function before the peak and an exponential function after the peak.
    The signal is first resampled by the given multiplier.

    Args:
        calcium_signal: Array of calcium signal data to be fitted.
        sampling_rate_multiplier (optional): The multiplier for the sampling rate (default 2).
        window_size (optional): Size of the window around the junction (default 80).

    Returns:
        new_x: Array of new x-values with a higher sampling rate.
        fitted_data: Array of fitted data points with a higher sampling rate.
    """
    # Find the peak of the signal
    peak_index = np.argmax(calcium_signal)
    peak_amplitude = calcium_signal[peak_index]

    # Split the signal into two segments
    x = np.arange(len(calcium_signal))
    x_before_peak = x[:peak_index + 1]
    signal_before_peak = calcium_signal[:peak_index + 1]
    x_after_peak = x[peak_index:]
    signal_after_peak = calcium_signal[peak_index:]

    # Fit the segment before the peak to a sigmoidal function
    p0_sigmoid = [max(signal_before_peak), np.median(x_before_peak), 1, min(signal_before_peak)]
    params_sigmoid, _ = curve_fit(sigmoid, x_before_peak, signal_before_peak, p0=p0_sigmoid, maxfev=50000)
    fitted_sigmoid = sigmoid(x_before_peak, *params_sigmoid)

    # Set the amplitude of the exponential fit to be equal to the maximum value of the sigmoidal fit
    L_exp = max(fitted_sigmoid)

    # Fit the segment after the peak to an exponential function with adjusted initial parameters
    tau_initial_guess = (x_after_peak[-1] - x_after_peak[0]) / 2  # Initial guess for the decay constant
    p0_exp = [L_exp, 1 / tau_initial_guess, min(signal_after_peak)]
    bounds_exp = ([-np.inf, 0, -np.inf], [np.inf, np.inf, np.inf])  # Ensure the decay constant is positive
    params_exp, _ = curve_fit(exponential, x_after_peak, signal_after_peak, p0=p0_exp, bounds=bounds_exp, maxfev=90000)

    # Adjust the amplitude to respect the amplitude constraint
    if params_exp[0] > L_exp:
        params_exp[0] = L_exp

    fitted_exponential = exponential(x_after_peak, *params_exp)

    # Ensure the last value of the first segment matches the first value of the second segment
    fitted_sigmoid[-1] = L_exp
    fitted_exponential[0] = L_exp

    # Ensure the fitted data has the same length as the original x
    fitted_data = np.concatenate((fitted_sigmoid, fitted_exponential[1:]))

    #Resample the signal
    new_length = len(calcium_signal) * sampling_rate_multiplier
    new_x = np.linspace(0, len(calcium_signal) - 1, new_length)
    interpolator = interp1d(x, fitted_data, kind='cubic')  # Use cubic interpolation
    resampled_fitted_data = interpolator(new_x)

    # # Apply moving average smoothing within the window around the junction
    # window_size=1
    # junction_start = peak_index * sampling_rate_multiplier - window_size
    # junction_end = peak_index * sampling_rate_multiplier + window_size
    # resampled_fitted_data[junction_start:junction_end] = moving_average(resampled_fitted_data[junction_start:junction_end], window_size)

    return new_x, resampled_fitted_data
def resample_calcium_signal(calcium_signal, original_sampling_rate, new_sampling_rate):
    """
    Resamples a calcium signal to a new specified sampling rate without changing the curve trend.

    Parameters:
    - calcium_signal (array-like): The original calcium signal data.
    - original_sampling_rate (float): The original sampling rate of the signal (in Hz).
    - new_sampling_rate (float): The new desired sampling rate (in Hz).

    Returns:
    - resampled_signal (array-like): The resampled calcium signal.
    - new_time_values (array-like): The new time values corresponding to the resampled signal.
    """
    # Convert inputs to numpy arrays for convenience
    calcium_signal = np.array(calcium_signal)

    # Calculate the original time values
    total_time = len(calcium_signal) / original_sampling_rate
    original_time_values = np.linspace(0, total_time, len(calcium_signal))

    # Calculate the new time values
    num_samples = int(total_time * new_sampling_rate)
    new_time_values = np.linspace(0, total_time, num_samples)

    # Interpolate the calcium signal
    interpolator = interp1d(original_time_values, calcium_signal, kind='cubic')
    resampled_signal = interpolator(new_time_values)

    return resampled_signal, new_time_values
def resample_calcium_signal(calcium_signal, original_sampling_rate, new_sampling_rate):
    """
    Resamples a calcium signal to a new specified sampling rate without changing the curve trend.

    Parameters:
    - calcium_signal (array-like): The original calcium signal data.
    - original_sampling_rate (float): The original sampling rate of the signal (in Hz).
    - new_sampling_rate (float): The new desired sampling rate (in Hz).

    Returns:
    - resampled_signal (array-like): The resampled calcium signal.
    - new_time_values (array-like): The new time values corresponding to the resampled signal.
    """
    # Convert inputs to numpy arrays for convenience
    calcium_signal = np.array(calcium_signal)

    # Calculate the original time values
    total_time = len(calcium_signal) / original_sampling_rate
    original_time_values = np.linspace(0, total_time, len(calcium_signal))

    # Calculate the new time values
    num_samples = int(total_time * new_sampling_rate)
    new_time_values = np.linspace(0, total_time, num_samples)

    # Interpolate the calcium signal
    interpolator = interp1d(original_time_values, calcium_signal, kind='cubic')
    resampled_signal = interpolator(new_time_values)

    return resampled_signal, new_time_values

def main():

    # Use this to extract and store roi signals into .csv files from the .tiff videos of both channels
    # define filepaths for the two channels     
    filepath_gen='20250528_HEK_NLSHalo_M18_F4_CS4' #add your coverslip name here
    
    channel1_name="Fluo4"
    channel2_name="SiRMaP"

    filepath_channel1 = filepath_gen+'_'+channel1_name
    filepath_channel2 = filepath_gen+'_'+channel2_name

    # Path to the CSV folder (relative to your script's location)
    csv_folder_path = os.path.abspath(os.path.join(os.getcwd(), '..', 'csv_files'))

    #This part of the code extracts and saves .csv files in an existing folder ".csv_files"
    #comment out if you already have .csv files ready
    video_folder_path= os.path.abspath(os.path.join(os.getcwd(), '..', 'tiff_files'))
    rois = read_roi_zip(os.path.join(video_folder_path,filepath_gen, "rois.zip"))

    
    tiff_channel1 =os.path.join(video_folder_path,filepath_gen,channel1_name+'.tif')
    video_channel1= tifffile.imread(tiff_channel1)
    
    tiff_channel2 =os.path.join(video_folder_path,filepath_gen,channel2_name+'.tif')
    video_channel2= tifffile.imread(tiff_channel2)

    

    roi_signals = extract_roi_signals(video_channel1, rois)
    output_filepath1 = os.path.join(csv_folder_path, filepath_channel1 + '.csv')
    save_roi_signals_to_csv(roi_signals, rois, output_filepath1)

    roi_signals = extract_roi_signals(video_channel2, rois)
    output_filepath2 = os.path.join(csv_folder_path, filepath_channel2 + '.csv')
    save_roi_signals_to_csv(roi_signals, rois, output_filepath1)


    
    #start of analysis from .csv files
    # Full output path — e.g., where you want to save outputs related to this coverslip
    output_folder_path = os.path.join(csv_folder_path, filepath_gen)
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    
    # Read fluorescence data for both channels
    data_channel1 = read_fluorescence_data(os.path.join(csv_folder_path, filepath_channel1 + '.csv'))
    data_channel2 = read_fluorescence_data(os.path.join(csv_folder_path, filepath_channel1 + '.csv'))

    # Drop final values of the data frame if needed
    # data_channel1 = data_channel1.iloc[:2400,:].reset_index(drop=True)
    # data_channel2 = data_channel2.iloc[:2400,:].reset_index(drop=True)

    # Drop initial values of the data frame if needed
    # data_channel1 = data_channel1.iloc[350:,:].reset_index(drop=True)
    # data_channel2 = data_channel2.iloc[350:,:].reset_index(drop=True)
    
    # data_channel1=data_channel1.dropna()
    # data_channel1=data_channel1.reset_index(drop=True)
    # data_channel2=data_channel2.dropna()
    # data_channel2=data_channel2.reset_index(drop=True)

    # Extract time values
    image_frame_rate = 35
    time_scale= 1000/image_frame_rate
    time_values = np.linspace(start=0, stop=len(data_channel1), num=len(data_channel1)) * time_scale
    time_values = np.array(time_values)
    print("Length of time_values:",len(time_values))

    # Drop the first column, reset index, and convert to float in one step
    data_channel1 = data_channel1.iloc[:, 1:].reset_index(drop=True).astype(float)
    data_channel2 = data_channel2.iloc[:, 1:].reset_index(drop=True).astype(float)

    #Select a few cells
    # data_channel1 = data_channel1.iloc[:, 6:9].reset_index(drop=True)
    # data_channel2 = data_channel2.iloc[:, 6:9].reset_index(drop=True)

    #Uncomment to select one cell, choose only column
    # cell_idx=7
    cell_idx = int(input("Enter the cell index: "))
    data_channel1 = data_channel1.iloc[:, cell_idx].reset_index(drop=True)
    data_channel2 = data_channel2.iloc[:, cell_idx].reset_index(drop=True)
    data_channel1 = pd.concat([data_channel1, data_channel1], axis=1)
    data_channel2 = pd.concat([data_channel2, data_channel2], axis=1)

    # Calculate the average of F signals over time for both channels
    average_F_channel1_noisy = np.mean(data_channel1, axis=1)*100
    average_F_channel2_noisy = np.mean(data_channel2, axis=1)*100

    # # Calculate the average of F signals over time for both channels
    average_F_channel1_noisy = np.mean(data_channel1, axis=1)
    average_F_channel2_noisy = np.mean(data_channel2, axis=1)

    # time_values_temp = time_values.iloc[800:1500]

    #Bleaching correction
    # Choose the method for dye bleaching calculation (adjust parameters if needed)
    method = "exponential"
    tau = 10000000 # Time constant for exponential decay (if using "exponential" method)

    # # Plot original signal
    plt.figure(1)
    plt.plot(time_values, average_F_channel1_noisy, color='blue', label='Original',linewidth=1)

    # # Set labels and ticks
    plt.xlabel('Time (ms)')
    plt.ylabel('F (a.u.)')
    fig_path = os.path.join(output_folder_path, f"{cell_idx}_"+filepath_channel1 +'_noisy'+'.jpg')
    plt.savefig(fig_path)
    plt.close(1)

        # # Plot original signal
    plt.figure(2)
    plt.plot(time_values, average_F_channel2_noisy, color='red', label='Original',linewidth=1)


    # # Set labels and ticks
    plt.xlabel('Time (ms)')
    plt.ylabel('F (a.u.)')
    fig_path = os.path.join(output_folder_path,f"{cell_idx}_"+ filepath_channel2 +'_noisy'+'.jpg')
    plt.savefig(fig_path)
    plt.close(2)

    # Calculate the average of F/F0 signals over time for both channels
    # Bleach Correction
    bleach_correction = False  # Change to True to correct photobleaching in F/F0
    normalize_flag= False # change to false to skip normalizing the fluorescence data

    if bleach_correction:
      F_channel1_corrected = data_channel1
      F_channel2_corrected = data_channel2

      for i in range(F_channel1_corrected.shape[1]):
          db_temp1=calculate_dye_bleaching(data_channel1.iloc[:,i],method,tau)
          F_channel1_corrected.iloc[:,i] = correct_photobleaching(data_channel1.iloc[:,i],db_temp1)
          # F_over_F0_channel1= calculate_F_over_F0(data_channel1)
          db_temp2=calculate_dye_bleaching(data_channel2.iloc[:,i],method,tau)
          F_channel2_corrected.iloc[:,i] = correct_photobleaching(data_channel2.iloc[:,i],db_temp2)
      # Calculate F/F0 for both channels
      F_over_F0_channel1= calculate_F_over_F0(F_channel1_corrected)
      F_over_F0_channel2= calculate_F_over_F0(F_channel2_corrected)

    else:
      # Calculate F/F0 for both channels
        if normalize_flag:
            F_over_F0_channel1= calculate_F_over_F0(data_channel1)
            F_over_F0_channel2= calculate_F_over_F0(data_channel2)
        else:
        # to skip normalizing the fluorescence data
            F_over_F0_channel1= data_channel1
            F_over_F0_channel2= data_channel2

  # Calculate average F/F0 and standard deviation for both channels
    average_F_over_F0_channel1_noisy = np.mean(F_over_F0_channel1, axis=1)
    sd_channel1 = np.std(F_over_F0_channel1, axis=1) #For S.D.
    sd_channel1 = sem(F_over_F0_channel1, axis=1) #For S.E.M.

    average_F_over_F0_channel2_noisy = np.mean(F_over_F0_channel2, axis=1)
    sd_channel2 = np.std(F_over_F0_channel2, axis=1) #For S.D.
    sd_channel2 = sem(F_over_F0_channel2, axis=1) #For S.E.M.
    
    # Median Filter
    med_flag = True  # Change to true to denoise with a filter
    if med_flag:
          # Denoise the average signals for both channels using Savitzky-Golay filter
         
          kernel_size =93 # Choose the order of the polynomial
          average_F_over_F0_channel1 = medfilt(average_F_over_F0_channel1_noisy, kernel_size)
          # average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy
          average_F_over_F0_channel2 = medfilt(average_F_over_F0_channel2_noisy, kernel_size)
    else:
          average_F_over_F0_channel1 = average_F_over_F0_channel1_noisy
          average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy

   # Denoising
    denoise = True  # Change to true to denoise with a filter
    if denoise:
        # Denoise the average signals for both channels using Savitzky-Golay filter
        window_length =100 # Choose an appropriate window length
        polyorder = 2  # Choose the order of the polynomial
        average_F_over_F0_channel1 = sav(average_F_over_F0_channel1, window_length, polyorder)
        # average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy
        average_F_over_F0_channel2 = sav(average_F_over_F0_channel2, window_length, polyorder)
    else:
        average_F_over_F0_channel1 = average_F_over_F0_channel1_noisy
        average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy
 

    # # Plot original signal
    plt.figure(3)
    plt.plot(time_values,  average_F_over_F0_channel1_noisy, color='cyan',alpha=0.2, label='noisy',linewidth=1)
    plt.plot(time_values,  average_F_over_F0_channel1, color='blue', label='median',linewidth=1)
    plt.plot(time_values,  sav(average_F_over_F0_channel1_noisy, 50,3), color='green', label='mean',linewidth=1)
    # # Set labels and ticks
    plt.xlabel('Time (ms)')
    plt.ylabel('F/F0')
    plt.legend()
    fig_path = os.path.join(output_folder_path,f"{cell_idx}_"+ filepath_channel1 +'_filters'+'.jpg')
    plt.savefig(fig_path)
    plt.close(3)

    # # Plot original signal
    plt.figure(4)
    plt.plot(time_values,  average_F_over_F0_channel2_noisy, color='orange',alpha=0.6, label='noisy',linewidth=1,marker='.')
    plt.plot(time_values,  average_F_over_F0_channel2, color='red', label='median',linewidth=1)
    plt.plot(time_values,  sav(average_F_over_F0_channel2_noisy, 50,3), color='green', label='mean',linewidth=1)
    # plt.xlim(10000,16000)
    # # Set labels and ticks
    plt.xlabel('Time (ms)')
    plt.ylabel('F/F0')
    plt.legend()
    fig_path = os.path.join(output_folder_path, f"{cell_idx}_"+filepath_channel2 +'_filters'+'.jpg')
    plt.savefig(fig_path)
    plt.close(4)
    


    # Plotting avg F/F0 for both channels
    fig2, ax1 = plt.subplots()

    # Plot data for Channel 1
    # ax1.plot(time_values, average_F_over_F0_channel1, color='b', label='Channel 1',linewidth=1, marker='o', markersize=2)
    ax1.plot(time_values, average_F_over_F0_channel1, color='b', label='Channel 1',linewidth=0.5)
    # ax1.errorbar(time_values, average_F_over_F0_channel1, yerr=sd_channel1, fmt='-', ecolor='cyan', capsize=3, label='Standard Deviation',alpha=0.1)

    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('F/F${_0}$ Fluo4', color='b')
    # ax1.set_ylabel('original F/F0 SiRMaP avg', color='b')
    ax1.tick_params('y', colors='b')

    # Find the minimum and maximum value of Channel 1
    # min_value1 = min(average_F_over_F0_channel1)
    # max_value1 = max(average_F_over_F0_channel1)

    # # Set y-axis limits for Channel 1
    # ax1.set_ylim(min_value1, max_value1)


    # Create a second y-axis for Channel 2
    ax2 = ax1.twinx()

    # # Plot data for Channel 2
    # ax2.plot(time_values, average_F_over_F0_channel2, color='r', label='Channel 2',linewidth=1, marker='o', markersize=2)
    ax2.plot(time_values, average_F_over_F0_channel2, color='r', label='Channel 2',linewidth=0.5)
    # ax2.errorbar(time_values, average_F_over_F0_channel2, yerr=sd_channel2, fmt='-', ecolor='orange', capsize=3, label='Standard Deviation',alpha=0.1)
    ax2.set_ylabel('F/F${_0}$ SiR-MaP-Ca', color='r')
    # ax2.set_ylabel('fitted F/F0 SiRMaP avg', color='r')
    ax2.tick_params('y', colors='r')



    # plt.title('Average F/F${_0}$ Signals for Channel 1 and Channel 2')

    # Percentages to analyze (adjust as needed)
    percentages = [10, 20, 30, 50, 90]
    # percentages = [30, 50, 90]

    results = analyze_calcium_transient(average_F_over_F0_channel1, time_values)
    pprint.pprint(results)
    results1= results

    # Accessing individual values
    baseline1= results["Baseline value"]
    peak_amplitude = results["Peak amplitude"]
    peak_start_time = results["Peak start time"]
    # peak_end_time (assuming it's commented out in the function)
    peak_time = results["Peak time"]
    rise_start_idx = results["Rise start index"]
    rise_time = results["Rise time"]
    decay_time = results["Decay time"]

    # Calculate line end points (adjust for signal direction)
    top_endpoint = np.max(average_F_over_F0_channel1)
    bottom_endpoint = top_endpoint - peak_amplitude  # Adjust for decreasing intensity
    # Plot the amplitude for Channel 1
    ax1.plot([peak_time, peak_time], [top_endpoint, bottom_endpoint], color='b', linestyle='--', linewidth=1, label='Peak Amplitude')
    ax1.plot([peak_start_time, peak_start_time], [average_F_over_F0_channel1[rise_start_idx], baseline1], color='b', linestyle='--', linewidth=1, label='Rise Start')


    # Call the function to calculate peak widths for Channel 1
    peak_widths = calculate_peak_width(average_F_over_F0_channel1, time_values, percentages)
    pprint.pprint(peak_widths)
    peak_widths1 = peak_widths

    # Access peak widths at different percentages
    for p in percentages:
      peak_width_at_p = peak_widths[p]["Peak width"]
      # Access left and right indices at p%
      left_idx_at_p = peak_widths[p]["Left idx"]
      right_idx_at_p = peak_widths[p]["Right idx"]
      value_at_p= average_F_over_F0_channel1[left_idx_at_p]
      # Plot the horizontal lines
      ax1.plot([time_values[left_idx_at_p], time_values[right_idx_at_p]], [value_at_p,value_at_p], color='b', linestyle='--', linewidth=1, label='Peak Width')

    # Calculate the highest upstroke velocity
    # upstroke_info= find_highest_upstroke(average_F_over_F0_channel1)
    # upstroke_idx= upstroke_info["Upstroke index"]
    # max_upstroke_velocity= upstroke_info["Upstroke velocity"]

    # print("Upstroke time point",time_values[upstroke_idx])
    # print("Upstroke velocity", max_upstroke_velocity/time_scale)
    # Highlight the upstroke point
    # ax1.scatter(time_values[upstroke_idx], average_F_over_F0_channel1[upstroke_idx], marker='o', color='brown', s=20, label="Upstroke Point")

    #Calculate a short tangent line
    # b = average_F_over_F0_channel1[upstroke_idx] - max_upstroke_velocity/100 * time_values[upstroke_idx]
    # tangent_x = [time_values[upstroke_idx-2], time_values[upstroke_idx+2]]
    # tangent_x= (np.array(tangent_x)).astype(np.float64)
    # tangent_y = max_upstroke_velocity/100 * tangent_x + b
    # # Plot the tangent line
    # ax1.plot(tangent_x, tangent_y, linestyle='-', color='brown', label="Tangent")


    results = analyze_calcium_transient(average_F_over_F0_channel2, time_values)
    results2= results
    pprint.pprint(results)
    # Accessing individual values
    baseline2= results["Baseline value"]
    peak_amplitude = results["Peak amplitude"]
    peak_start_time = results["Peak start time"]
    # peak_end_time (assuming it's commented out in the function)
    peak_time = results["Peak time"]  # Uncomment if needed in the function
    rise_start_idx = results["Rise start index"]
    rise_time = results["Rise time"]
    decay_time = results["Decay time"]

    # Calculate line end points (adjust for signal direction)
    top_endpoint = np.max(average_F_over_F0_channel2)
    bottom_endpoint = top_endpoint - peak_amplitude  # Adjust for decreasing intensity

    # Plot the amplitude for Channel 2
    ax2.plot([peak_time, peak_time], [top_endpoint, bottom_endpoint], color='r',linestyle='--', linewidth=1, label='Peak Amplitude')
    ax2.plot([peak_start_time, peak_start_time], [average_F_over_F0_channel2[rise_start_idx], baseline2], color='r', linestyle='--', linewidth=1, label='Rise Start')




    # Call the function to calculate peak widths for Channel 2
    peak_widths = calculate_peak_width(average_F_over_F0_channel2,time_values, percentages)
    # pprint.pprint(peak_widths)
    peak_widths2 = peak_widths

    for p in percentages:
      peak_width_at_p = peak_widths[p]["Peak width"]
      # Access left and right indices at p %
      left_idx_at_p = peak_widths[p]["Left idx"]
      right_idx_at_p = peak_widths[p]["Right idx"]
      value_at_p= average_F_over_F0_channel2[right_idx_at_p]


      # Text positioning and formatting
      x_text = (time_values[left_idx_at_p] + time_values[right_idx_at_p]) / 2 + 10  # Centered x-coordinate
      y_text = value_at_p + 0.002 * value_at_p  # Offset above the line (adjust as needed)
      label_text = f"{p}%"  # Use f-string for formatted label
      # Add text annotation
      ax2.text(x_text, y_text, label_text, ha='center', va='bottom', fontsize=8, color='black')  # Adjust font size and color

      # Plot the horizontal lines
      ax2.plot([time_values[left_idx_at_p], time_values[right_idx_at_p]], [value_at_p,value_at_p], color='r', linestyle='--', linewidth=1)


    # Calculate the highest upstroke velocity
    # upstroke_info= find_highest_upstroke(average_F_over_F0_channel2)
    # upstroke_idx= upstroke_info["Upstroke index"]
    # max_upstroke_velocity= upstroke_info["Upstroke velocity"]

    # print("Upstroke time point",time_values[upstroke_idx])
    # print("Upstroke velocity", max_upstroke_velocity/(time_scale*100))
    # Highlight the upstroke point
    # ax2.scatter(time_values[upstroke_idx], average_F_over_F0_channel2[upstroke_idx], marker='o', color='black', s=20, label="Upstroke Point")

    #Calculate a short tangent line

    # b = average_F_over_F0_channel2[upstroke_idx] - max_upstroke_velocity/(time_scale*100) * time_values[upstroke_idx]
    # tangent_x = [time_values[upstroke_idx-2], time_values[upstroke_idx+2]]
    # tangent_x= (np.array(tangent_x)).astype(np.float64)
    # tangent_y = max_upstroke_velocity/(time_scale*100) * tangent_x + b
    # # Plot the tangent line
    # ax2.plot(tangent_x, tangent_y, linestyle='-', color='black', label="Tangent")

    lower_limit_scaling =average_F_over_F0_channel2[results2["Rise start index"]]/average_F_over_F0_channel1[results1["Rise start index"]]

    # Set y-axis limits for Channel 2
    adjust_lower_limits = False  # Change to False to keep lower limits at 0
    if adjust_lower_limits:
        ax2.set_ylim(average_F_over_F0_channel2[0]/lower_limit_scaling,top=None)


    # # Adjust x axis for viewing
    # ax1.set_xlim(2000, 15000)
    # # Adjust y axis for viewing
    ax2.set_ylim(0.94, top=None)    # ax2.set_ylim(bottom=0.95, top=None)

    ax1.spines['top'].set_visible(False) 
    ax1.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False) 
    ax2.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    ax2.spines['bottom'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    fig_path = os.path.join(output_folder_path,f"{cell_idx}_"+ filepath_gen+'_Overlay.jpg')
    fig2.savefig(fig_path)
    plt.close()

    #display key difference values
    print("Difference in values, <Channel 1 - Channel 2>")
    print("Peak Onset Time (in ms):",results1['Peak start time']- results2['Peak start time'])
    print("Peak Time (in ms):",results1['Peak time']- results2['Peak time'])

    print("t_20% (in ms):",(time_values[peak_widths1[20]["Left idx"]]-time_values[peak_widths2[20]["Left idx"]]))
    print("t_30% (in ms):",(time_values[peak_widths1[30]["Left idx"]]-time_values[peak_widths2[30]["Left idx"]]))
    print("t_50% (in ms):",(time_values[peak_widths1[50]["Left idx"]]-time_values[peak_widths2[50]["Left idx"]]))
    print("t_90% (in ms):",(time_values[peak_widths1[90]["Left idx"]]-time_values[peak_widths2[90]["Left idx"]]))

if __name__ == "__main__":
    main()





#Use this part of the code to save your coverslip data to excel files

filepath_gen='20250509_HEK_MTSHalo_10uMRu265_CS4' #change the filename based on which 

# Path to the CSV folder (relative to your script's location)
csv_folder_path = os.path.abspath(os.path.join(os.getcwd(), '..', 'csv_files'))
# Full output path — e.g., where you want to save outputs related to this coverslip
output_folder_path = os.path.join(csv_folder_path, filepath_gen)
if not os.path.exists(output_folder_path):
   os.makedirs(output_folder_path)

filepath_channel1 = filepath_gen+ '_Fluo4'
filepath_channel2 = filepath_gen+ '_SiRMaP'

    # Read fluorescence data for both channels
data_channel1 = read_fluorescence_data(os.path.join(csv_folder_path, filepath_channel1 + '.csv'))
data_channel2 = read_fluorescence_data(os.path.join(csv_folder_path, filepath_channel2 + '.csv'))

# Drop final values of the data frame if needed
# data_channel1 = data_channel1.iloc[:2400,:].reset_index(drop=True)
# data_channel2 = data_channel2.iloc[:2400,:].reset_index(drop=True)

# # # Drop initial values of the data frame if needed
# data_channel1 = data_channel1.iloc[200:,:].reset_index(drop=True)
# data_channel2 = data_channel2.iloc[200:,:].reset_index(drop=True)

#Drop any rows with NaN
# data_channel1=data_channel1.dropna()
# data_channel1=data_channel1.reset_index(drop=True)
# data_channel2=data_channel2.dropna()
# data_channel2=data_channel2.reset_index(drop=True)
n_cells=data_channel1.shape[1]-1

# Extract time values
image_frame_rate = 35
time_scale= 1000/image_frame_rate
time_values = data_channel1.iloc[:, 0]*time_scale
time_values = np.array(time_values)
# print("Length of time_values:",len(time_values))

# time_values=increase_sampling_rate(time_values, 10)
# print("Length of time_values:",len(time_values))

#resample data and time
sampling_rate_multiplier=2
new_time_values = increase_sampling_rate(time_values, sampling_rate_multiplier)
print("Length of new_time_values:",len(new_time_values))
# Drop the first column, reset index, and convert to float in one step
data_channel1 = data_channel1.iloc[:, 1:].reset_index(drop=True).astype(float)
data_channel2 = data_channel2.iloc[:, 1:].reset_index(drop=True).astype(float)

# Percentages to analyze (adjust as needed)
percentages = [10, 20, 30, 50, 90]

#Define arrays to store the parameter values for each cell signal, two columns for two channels- Fluo4 and SiRMaPCa
amplitudes =np.zeros((n_cells, 2))
peak_times =np.zeros((n_cells, 2))
tau_off = np.zeros((n_cells, 2))
t_relax= np.zeros((n_cells, 2))


t_10= np.zeros((n_cells, 2))
t_20= np.zeros((n_cells, 2))
t_30= np.zeros((n_cells, 2))
t_50= np.zeros((n_cells, 2))
t_90= np.zeros((n_cells, 2))

t_10dec= np.zeros((n_cells, 2))
t_20dec= np.zeros((n_cells, 2))
t_30dec= np.zeros((n_cells, 2))
t_50dec= np.zeros((n_cells, 2))
t_90dec= np.zeros((n_cells, 2))

t_onset= np.zeros((n_cells, 2))
t_max_upstroke= np.zeros((n_cells, 2))
vel_upstroke= np.zeros((n_cells, 2))

pw_10= np.zeros((n_cells, 2))
pw_20= np.zeros((n_cells, 2))
pw_30= np.zeros((n_cells, 2))
pw_50= np.zeros((n_cells, 2))
pw_90= np.zeros((n_cells, 2))


for cell_idx in range(0, n_cells):
    print(cell_idx)
    #Uncomment to select one cell, choose only column
    F_channel1 = data_channel1.iloc[:, cell_idx]
    F_channel2 = data_channel2.iloc[:, cell_idx]
    F_channel1 = pd.concat([F_channel1, F_channel1], axis=1)
    F_channel2 = pd.concat([F_channel2, F_channel2], axis=1)

    baseline1=np.mean(F_channel1)*3
    baseline2=np.mean(F_channel2)*3

    normalize_flag= True
    if normalize_flag:
        F_over_F0_channel1= calculate_F_over_F0(F_channel1)
        F_over_F0_channel2= calculate_F_over_F0(F_channel2)
    else:
        F_over_F0_channel1= F_channel1
        F_over_F0_channel2= F_channel2

    # Calculate average F/F0 and standard deviation for both channels
    average_F_over_F0_channel1_noisy = np.mean(F_over_F0_channel1, axis=1)
    average_F_over_F0_channel2_noisy = np.mean(F_over_F0_channel2, axis=1)
    
    med_flag = True  # Change to true to denoise with a filter
    if med_flag:
          # Denoise the average signals for both channels using Savitzky-Golay filter
         
          kernel_size =13 # Choose the order of the polynomial
          average_F_over_F0_channel1 = medfilt(average_F_over_F0_channel1_noisy, kernel_size)
          # average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy
          average_F_over_F0_channel2 = medfilt(average_F_over_F0_channel2_noisy, kernel_size)
    else:
          average_F_over_F0_channel1 = average_F_over_F0_channel1_noisy
          average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy

    # Denoising
    denoise = True  # Change to true to denoise with a filter
    if denoise:
        # Denoise the average signals for both channels using Savitzky-Golay filter
        window_length = 100 # Choose an appropriate window length
        polyorder = 2# Choose the order of the polynomial
        average_F_over_F0_channel1 = sav(average_F_over_F0_channel1, window_length, polyorder)
        average_F_over_F0_channel2 = sav(average_F_over_F0_channel2, window_length, polyorder)
    else:
        average_F_over_F0_channel1 = average_F_over_F0_channel1_noisy
        average_F_over_F0_channel2 = average_F_over_F0_channel2_noisy

    # new_x, average_F_over_F0_channel1= resample_calcium_signal(average_F_over_F0_channel1_noisy, original_sampling_rate=1, new_sampling_rate=10)
    # new_x, average_F_over_F0_channel2= resample_calcium_signal(average_F_over_F0_channel2_noisy, original_sampling_rate=1, new_sampling_rate=10)
    # print(len(average_F_over_F0_channel1))

    #store values for Channel 1- Fluo4
    results = analyze_calcium_transient(average_F_over_F0_channel1, time_values)

    amplitudes[cell_idx,0]= results["Peak amplitude"]
    peak_times[cell_idx,0]= results["Peak time"]
    tau_off[cell_idx,0] = results["Decay tau"]
    t_relax[cell_idx,0] = results["Decay time"]

    peak_widths = calculate_peak_width(average_F_over_F0_channel1,time_values, percentages)
    t_10[cell_idx,0]= time_values[peak_widths[10]["Left idx"]]
    t_20[cell_idx,0]= time_values[peak_widths[20]["Left idx"]]
    t_30[cell_idx,0]= time_values[peak_widths[30]["Left idx"]]
    t_50[cell_idx,0]= time_values[peak_widths[50]["Left idx"]]
    t_90[cell_idx,0]= time_values[peak_widths[90]["Left idx"]]

    t_10dec[cell_idx,0]= time_values[peak_widths[10]["Right idx"]]
    t_20dec[cell_idx,0]= time_values[peak_widths[20]["Right idx"]]
    t_30dec[cell_idx,0]= time_values[peak_widths[30]["Right idx"]]
    t_50dec[cell_idx,0]= time_values[peak_widths[50]["Right idx"]]
    t_90dec[cell_idx,0]= time_values[peak_widths[90]["Right idx"]]

    pw_10[cell_idx,0]= peak_widths[10]["Peak width"]
    pw_20[cell_idx,0]= peak_widths[20]["Peak width"]
    pw_30[cell_idx,0]= peak_widths[30]["Peak width"]
    pw_50[cell_idx,0]= peak_widths[50]["Peak width"]
    pw_90[cell_idx,0]= peak_widths[90]["Peak width"]

    #store values for Channel 2- SiRMaP
    results = analyze_calcium_transient(average_F_over_F0_channel2, time_values)
    amplitudes[cell_idx,1]= results["Peak amplitude"]
    peak_times[cell_idx,1]= results["Peak time"]
    tau_off[cell_idx,1] = results["Decay tau"]
    t_relax[cell_idx,1] = results["Decay time"]

    peak_widths = calculate_peak_width(average_F_over_F0_channel2,time_values, percentages)
    t_10[cell_idx,1]= time_values[peak_widths[10]["Left idx"]]
    t_20[cell_idx,1]= time_values[peak_widths[20]["Left idx"]]
    t_30[cell_idx,1]= time_values[peak_widths[30]["Left idx"]]
    t_50[cell_idx,1]= time_values[peak_widths[50]["Left idx"]]
    t_90[cell_idx,1]= time_values[peak_widths[90]["Left idx"]]

    t_10dec[cell_idx,1]= time_values[peak_widths[10]["Right idx"]]
    t_20dec[cell_idx,1]= time_values[peak_widths[20]["Right idx"]]
    t_30dec[cell_idx,1]= time_values[peak_widths[30]["Right idx"]]
    t_50dec[cell_idx,1]= time_values[peak_widths[50]["Right idx"]]
    t_90dec[cell_idx,1]= time_values[peak_widths[90]["Right idx"]]

    pw_10[cell_idx,1]= peak_widths[10]["Peak width"]
    pw_20[cell_idx,1]= peak_widths[20]["Peak width"]
    pw_30[cell_idx,1]= peak_widths[30]["Peak width"]
    pw_50[cell_idx,1]= peak_widths[50]["Peak width"]
    pw_90[cell_idx,1]= peak_widths[90]["Peak width"]

    # do a two piece sigmoidal plus exponential fit to calculate other parameters
    new_x,fitted_F_over_F0_channel1 = sigmoid_expo_fit(average_F_over_F0_channel1_noisy,sampling_rate_multiplier)
    new_x,fitted_F_over_F0_channel2 = sigmoid_expo_fit(average_F_over_F0_channel2_noisy,sampling_rate_multiplier)
    

    #store values for Channel 1- Fluo4
    #store values for Channel 2- SiRMaP
    try:
    # Calculate the upstroke info
        upstroke_info = find_highest_upstroke(fitted_F_over_F0_channel1)
        
        # Extract the time of the upstroke
        t_max_upstroke[cell_idx, 0] = new_time_values[upstroke_info["Upstroke index"]]
        
        # Extract the velocity of the upstroke
        vel_upstroke[cell_idx, 0] = upstroke_info["Upstroke velocity"]
        
        # Detect the onset time and other parameters
        t_onset[cell_idx, 0], d_signal, d1_signal = detect_rapid_slope_increase(
            fitted_F_over_F0_channel2, 
            new_time_values, 
            slope_threshold=0.1 / baseline2
        )
    except (KeyError, TypeError, IndexError) as e:
        # Handle errors and set default values
        print(f"Error occurred for cell {cell_idx}: {e}. Setting default values.")
        t_max_upstroke[cell_idx,0] = 0
        vel_upstroke[cell_idx, 0] = 0
        t_onset[cell_idx, 0] = 0
        d_signal, d1_signal = 0, 0  # Defaults for other variables if needed
    
    #store values for Channel 2- SiRMaP
    try:
    # Calculate the upstroke info
        upstroke_info = find_highest_upstroke(fitted_F_over_F0_channel2)
        
        # Extract the time of the upstroke
        t_max_upstroke[cell_idx, 1] = new_time_values[upstroke_info["Upstroke index"]]
        
        # Extract the velocity of the upstroke
        vel_upstroke[cell_idx, 1] = upstroke_info["Upstroke velocity"]
        
        # Detect the onset time and other parameters
        t_onset[cell_idx, 1], d_signal, d2_signal = detect_rapid_slope_increase(
            fitted_F_over_F0_channel2, 
            new_time_values, 
            slope_threshold=0.1 / baseline2
        )
    except (KeyError, TypeError, IndexError) as e:
        # Handle errors and set default values
        print(f"Error occurred for cell {cell_idx}: {e}. Setting default values.")
        t_max_upstroke[cell_idx, 1] = 0
        vel_upstroke[cell_idx, 1] = 0
        t_onset[cell_idx, 1] = 0
        d_signal, d2_signal = 0, 0  # Defaults for other variables if needed


# Create a workbook
wb = openpyxl.Workbook()

# Create a workbook and sheet
wb = openpyxl.Workbook()
sheet = wb.active
# sheet.title("Parameters")

# Write headers (adjust column names as needed)
sheet.cell(row=1, column=1).value = "Cell No."
sheet.cell(row=1, column=2).value = "Amplitude (Ch1)"
sheet.cell(row=1, column=3).value = "Amplitude (Ch2)"

sheet.cell(row=1, column=4).value = "t_peak [ms] (Ch1)"
sheet.cell(row=1, column=5).value = "t_peak [ms] (Ch2)"

sheet.cell(row=1, column=6).value = "t_10+ [ms] (Ch1)"
sheet.cell(row=1, column=7).value = "t_10+ [ms] (Ch2)"

sheet.cell(row=1, column=8).value = "t_20+ [ms] (Ch1)"
sheet.cell(row=1, column=9).value = "t_20+ [ms] (Ch2)"

sheet.cell(row=1, column=10).value = "t_30+ [ms]  (Ch1)"
sheet.cell(row=1, column=11).value = "t_30+ [ms] (Ch2)"

sheet.cell(row=1, column=12).value = "t_50+ [ms] (Ch1)"
sheet.cell(row=1, column=13).value = "t_50+ [ms] (Ch2)"

sheet.cell(row=1, column=14).value = "t_90+ [ms] (Ch1)"
sheet.cell(row=1, column=15).value = "t_90+ [ms] (Ch2)"

sheet.cell(row=1, column=16).value = "t_max_upstroke [ms] (Ch1)"
sheet.cell(row=1, column=17).value = "t_max_upstroke [ms] (Ch2)"

sheet.cell(row=1, column=18).value = "vel_upstroke [ms] (Ch1)"
sheet.cell(row=1, column=19).value = "vel_upstroke [ms] (Ch2)"

sheet.cell(row=1, column=20).value = "tau_decay [ms] (Ch1)"
sheet.cell(row=1, column=21).value = "tau_decay [ms] (Ch2)"

sheet.cell(row=1, column=22).value = "t_90- [ms] (Ch1)"
sheet.cell(row=1, column=23).value = "t_90- [ms] (Ch2)"

sheet.cell(row=1, column=24).value = "t_50- [ms] (Ch1)"
sheet.cell(row=1, column=25).value = "t_50- [ms] (Ch2)"

sheet.cell(row=1, column=26).value = "t_30- [ms] (Ch1)"
sheet.cell(row=1, column=27).value = "t_30- [ms] (Ch2)"

sheet.cell(row=1, column=28).value = "t_20- [ms]  (Ch1)"
sheet.cell(row=1, column=29).value = "t_20- [ms] (Ch2)"

sheet.cell(row=1, column=30).value = "t_10- [ms] (Ch1)"
sheet.cell(row=1, column=31).value = "t_10- [ms] (Ch2)"

sheet.cell(row=1, column=32).value = "pw_10 [ms] (Ch1)"
sheet.cell(row=1, column=33).value = "pw_10 [ms] (Ch2)"

sheet.cell(row=1, column=34).value = "pw_20 [ms] (Ch1)"
sheet.cell(row=1, column=35).value = "pw_20 [ms] (Ch2)"

sheet.cell(row=1, column=36).value = "pw_30 [ms]  (Ch1)"
sheet.cell(row=1, column=37).value = "pw_30 [ms] (Ch2)"

sheet.cell(row=1, column=38).value = "pw_50 [ms] (Ch1)"
sheet.cell(row=1, column=39).value = "pw_50 [ms] (Ch2)"

sheet.cell(row=1, column=40).value = "pw_90 [ms] (Ch1)"
sheet.cell(row=1, column=41).value = "pw_90 [ms] (Ch2)"

sheet.cell(row=1, column=42).value = "t_rise [ms] (Ch1)"
sheet.cell(row=1, column=43).value = "t_rise [ms] (Ch2)"

sheet.cell(row=1, column=44).value = "t_relax [ms] (Ch1)"
sheet.cell(row=1, column=45).value = "t_relax [ms] (Ch2)"
# ... (headers for other arrays)

# Write data starting from row 2
for i in range(n_cells):
    if(abs(t_10[i,1]-t_10[i,0])<3000000000):
        sheet.cell(row=i+2, column=1).value = i+1  # Cell Index
    
        sheet.cell(row=i+2, column=2).value = amplitudes[i, 0]
        sheet.cell(row=i+2, column=3).value = amplitudes[i, 1]
    
        sheet.cell(row=i+2, column=4).value = peak_times[i, 0]
        sheet.cell(row=i+2, column=5).value = peak_times[i, 1]
    
        sheet.cell(row=i+2, column=6).value = t_10[i, 0]
        sheet.cell(row=i+2, column=7).value = t_10[i, 1]
    
        sheet.cell(row=i+2, column=8).value = t_20[i, 0]
        sheet.cell(row=i+2, column=9).value = t_20[i, 1]
    
        sheet.cell(row=i+2, column=10).value = t_30[i, 0]
        sheet.cell(row=i+2, column=11).value = t_30[i, 1]
    
        sheet.cell(row=i+2, column=12).value = t_50[i, 0]
        sheet.cell(row=i+2, column=13).value = t_50[i, 1]
    
        sheet.cell(row=i+2, column=14).value = t_90[i, 0]
        sheet.cell(row=i+2, column=15).value = t_90[i, 1]
    
        sheet.cell(row=i+2, column=16).value = t_max_upstroke[i, 0]
        sheet.cell(row=i+2, column=17).value = t_max_upstroke[i, 1]
    
        sheet.cell(row=i+2, column=18).value = vel_upstroke[i, 0]
        sheet.cell(row=i+2, column=19).value = vel_upstroke[i, 1]
    
        sheet.cell(row=i+2, column=20).value = tau_off[i, 0]
        sheet.cell(row=i+2, column=21).value = tau_off[i, 1]
    
        sheet.cell(row=i+2, column=22).value = t_90dec[i, 0]
        sheet.cell(row=i+2, column=23).value = t_90dec[i, 1]
    
        sheet.cell(row=i+2, column=24).value = t_50dec[i, 0]
        sheet.cell(row=i+2, column=25).value = t_50dec[i, 1]
    
        sheet.cell(row=i+2, column=26).value = t_30dec[i, 0]
        sheet.cell(row=i+2, column=27).value = t_30dec[i, 1]
    
        sheet.cell(row=i+2, column=28).value = t_20dec[i, 0]
        sheet.cell(row=i+2, column=29).value = t_20dec[i, 1]
    
        sheet.cell(row=i+2, column=30).value = t_10dec[i, 0]
        sheet.cell(row=i+2, column=31).value = t_10dec[i, 1]
    
        sheet.cell(row=i+2, column=32).value = pw_10[i, 0]
        sheet.cell(row=i+2, column=33).value = pw_10[i, 1]
    
        sheet.cell(row=i+2, column=34).value = pw_20[i, 0]
        sheet.cell(row=i+2, column=35).value = pw_20[i, 1]
    
        sheet.cell(row=i+2, column=36).value = pw_30[i, 0]
        sheet.cell(row=i+2, column=37).value = pw_30[i, 1]
    
        sheet.cell(row=i+2, column=38).value = pw_50[i, 0]
        sheet.cell(row=i+2, column=39).value = pw_50[i, 1]
    
        sheet.cell(row=i+2, column=40).value = pw_90[i, 0]
        sheet.cell(row=i+2, column=41).value = pw_90[i, 1]
    
        sheet.cell(row=i+2, column=42).value = t_90[i, 0]-t_10[i, 0]
        sheet.cell(row=i+2, column=43).value = t_90[i, 1]-t_10[i, 1]
    
        sheet.cell(row=i+2, column=44).value = t_relax[i, 0]
        sheet.cell(row=i+2, column=45).value = t_relax[i, 1]
    else:
        print('delay time_10%',abs(t_10[i,1]-t_10[i,0]))
        print('Warning: signal may be too noisy in cell ',i)

    # ... (write values for other arrays)

# Create a new sheet
stats = wb.create_sheet("For Stats")
# Write headers (adjust column names as needed)
stats.cell(row=1, column=1).value = "Cell No."
stats.cell(row=1, column=2).value = "Amplitude (Ch1/Ch2)"

time_deltas = [10, 20, 30, 50, 90, 'peak', -90, -50, -30, -20, -10]
column_index = 3  # Start from the third column

for delta in time_deltas:
    stats.cell(row=1, column=column_index).value = f"del t_{delta} [ms]"
    column_index += 1
    
for i in range(n_cells):
    stats.cell(row=i+2,column=1).value=i+1
    stats.cell(row=i+2,column=2).value=amplitudes[i, 1]/amplitudes[i, 0]
    column_index = 3  # Start from the third column

    for delta, t_delta in zip(time_deltas, [t_10, t_20, t_30, t_50, t_90, peak_times, t_90dec, t_50dec, t_30dec, t_20dec, t_10dec]):
        for i in range(len(t_delta)):
            stats.cell(row=i+2, column=column_index).value = t_delta[i, 1] - t_delta[i, 0]
        column_index += 1


# Save the workbook
wb.save(os.path.join(output_folder_path,filepath_gen+'_analysis.xlsx'))  # Replace with your desired filename
print("Data saved to Excel named "+filepath_gen+'_analysis.xlsx')