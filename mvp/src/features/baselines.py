"""
Baseline feature computation (e.g., Static FC).

This module computes standard functional connectivity features for baseline comparison.
"""

import numpy as np

def compute_static_fc(time_series):
    """
    Compute Static Functional Connectivity (Pearson correlation).
    
    Args:
        time_series (np.ndarray): Shape (T, N_ROIS).
        
    Returns:
        np.ndarray: Flattened upper triangle of the correlation matrix.
    """
    # 1. Compute Correlation Matrix
    # We explicitly assume input is (T, N_ROIS).
    # rowvar=False means each column is a variable (ROI), each row is an observation (time).
    # This ensures we get an (N, N) correlation matrix regardless of T.
    
    # Check for empty or too short time series
    if time_series.shape[0] < 2:
        # Return zeros if not enough data
        n_rois = time_series.shape[1]
        return np.zeros(n_rois * (n_rois - 1) // 2)
        
    corr_mat = np.corrcoef(time_series, rowvar=False)
    
    # Handle potential NaNs (e.g., constant signal)
    if np.isnan(corr_mat).any():
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        
    # 2. Extract Upper Triangle (excluding diagonal)
    # k=1 means offset by 1 (exclude main diagonal)
    upper_tri_indices = np.triu_indices_from(corr_mat, k=1)
    fc_features = corr_mat[upper_tri_indices]
    
    return fc_features
