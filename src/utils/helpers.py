"""
Helper functions for the option market simulator.
"""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np


def calculate_relative_strike(K, S):
    """
    Calculate relative strike (K/S).
    
    Parameters:
    -----------
    K : float or ndarray
        Strike price(s)
    S : float
        Underlying asset price
        
    Returns:
    --------
    float or ndarray
        Relative strike(s)
    """
    return K / S


def log_transform(data, epsilon=1e-10):
    """
    Apply log transformation to data with epsilon to avoid log(0).
    
    Parameters:
    -----------
    data : ndarray
        Data to transform
    epsilon : float
        Small constant to add to avoid log(0)
        
    Returns:
    --------
    ndarray
        Log-transformed data
    """
    return np.log(data + epsilon)


def exp_transform(data):
    """
    Apply exponential transformation to data.
    
    Parameters:
    -----------
    data : ndarray
        Data to transform
        
    Returns:
    --------
    ndarray
        Exponentially transformed data
    """
    return np.exp(data)


def calculate_returns(data, n_periods=1, log_returns=True):
    """
    Calculate returns from time series data.
    
    Parameters:
    -----------
    data : ndarray
        Time series data
    n_periods : int
        Number of periods for return calculation
    log_returns : bool
        If True, calculate log returns; if False, calculate percentage returns
        
    Returns:
    --------
    ndarray
        Returns series
    """
    data = np.asarray(data, dtype=float)
    if log_returns:
        return np.log(data[n_periods:]) - np.log(data[:-n_periods])
    return data[n_periods:] / data[:-n_periods] - 1


def create_time_windows(data, window_size, step_size=1):
    """
    Create sliding time windows from sequential data.
    
    Parameters:
    -----------
    data : ndarray
        Sequential data with shape (n_samples, ...)
    window_size : int
        Size of each window
    step_size : int
        Step size between consecutive windows
        
    Returns:
    --------
    ndarray
        Windowed data with shape (n_windows, window_size, ...)
    """
    data = np.asarray(data)
    if len(data) < window_size:
        return np.empty((0, window_size) + data.shape[1:], dtype=data.dtype)
    windows = np.lib.stride_tricks.sliding_window_view(data, window_size, axis=0)[::step_size]
    # sliding_window_view puts the window axis last; move it next to the batch axis
    return np.ascontiguousarray(np.moveaxis(windows, -1, 1))


def create_sequences(data, sequence_length, target_steps=1):
    """
    Create input-target sequences for time series prediction.
    
    Parameters:
    -----------
    data : ndarray
        Sequential data with shape (n_samples, ...)
    sequence_length : int
        Length of input sequences
    target_steps : int
        Number of steps to predict
        
    Returns:
    --------
    tuple
        (X, y) where X has shape (n_sequences, sequence_length, ...)
        and y has shape (n_sequences, target_steps, ...)
    """
    windows = create_time_windows(data, sequence_length + target_steps)
    return windows[:, :sequence_length], windows[:, sequence_length:]


def normalize_data(data, method='min_max', axis=0):
    """
    Normalize data using different methods.
    
    Parameters:
    -----------
    data : ndarray
        Data to normalize
    method : str
        Normalization method ('min_max', 'z_score', or 'robust')
    axis : int
        Axis along which to normalize
        
    Returns:
    --------
    tuple
        (normalized_data, params) where params contains normalization parameters
    """
    if method == 'min_max':
        data_min = np.min(data, axis=axis, keepdims=True)
        data_max = np.max(data, axis=axis, keepdims=True)
        normalized_data = (data - data_min) / (data_max - data_min + 1e-8)
        params = {'min': data_min, 'max': data_max}
    
    elif method == 'z_score':
        data_mean = np.mean(data, axis=axis, keepdims=True)
        data_std = np.std(data, axis=axis, keepdims=True)
        normalized_data = (data - data_mean) / (data_std + 1e-8)
        params = {'mean': data_mean, 'std': data_std}
    
    elif method == 'robust':
        q25 = np.percentile(data, 25, axis=axis, keepdims=True)
        q75 = np.percentile(data, 75, axis=axis, keepdims=True)
        iqr = q75 - q25
        normalized_data = (data - q25) / (iqr + 1e-8)
        params = {'q25': q25, 'iqr': iqr}
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized_data, params


def denormalize_data(data, params, method='min_max'):
    """
    Denormalize data using stored parameters.
    
    Parameters:
    -----------
    data : ndarray
        Normalized data
    params : dict
        Parameters for denormalization
    method : str
        Normalization method used ('min_max', 'z_score', or 'robust')
        
    Returns:
    --------
    ndarray
        Denormalized data
    """
    if method == 'min_max':
        return data * (params['max'] - params['min'] + 1e-8) + params['min']
    
    elif method == 'z_score':
        return data * (params['std'] + 1e-8) + params['mean']
    
    elif method == 'robust':
        return data * (params['iqr'] + 1e-8) + params['q25']
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def plot_surface(X, Y, Z, title, xlabel, ylabel, zlabel, cmap='viridis'):
    """
    Plot a 3D surface.
    
    Parameters:
    -----------
    X : ndarray
        Grid of x coordinates
    Y : ndarray
        Grid of y coordinates
    Z : ndarray
        Surface height values
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    zlabel : str
        Z-axis label
    cmap : str
        Colormap name
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    X_grid, Y_grid = np.meshgrid(X, Y)
    surf = ax.plot_surface(X_grid, Y_grid, Z.T, cmap=cmap, antialiased=True)
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_zlabel(zlabel)
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    
    return fig, ax


def ensure_dir(directory):
    """
    Create directory if it doesn't exist.
    
    Parameters:
    -----------
    directory : str
        Directory path
    """
    os.makedirs(directory, exist_ok=True)


def calculate_time_difference(start_time, end_time=None):
    """
    Calculate time difference and format it.
    
    Parameters:
    -----------
    start_time : datetime
        Start time
    end_time : datetime, optional
        End time (defaults to now)
        
    Returns:
    --------
    str
        Formatted time difference
    """
    if end_time is None:
        end_time = datetime.now()
    
    time_diff = end_time - start_time
    total_seconds = time_diff.total_seconds()
    
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" 