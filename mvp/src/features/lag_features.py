"""
Feature extraction from CHARM embeddings.

This module aggregates the time-varying CHARM embeddings into a fixed-length
feature vector for classification/regression.
"""

import numpy as np
from scipy.stats import skew, kurtosis
import warnings

def extract_charm_features(Y):
    """
    Extract statistical features from the CHARM embedding.
    
    Since CHARM outputs a trajectory Y of shape (T, K), we need to summarize
    it into a feature vector for standard ML models.
    
    Features per dimension k:
    - Mean
    - Standard Deviation
    - Mean of absolute first derivative (velocity/smoothness)
    - Skewness (distribution shape)
    - Kurtosis (distribution tails)
    
    Args:
        Y (np.ndarray): Embedding matrix of shape (T, K).
        
    Returns:
        np.ndarray: Flattened feature vector of shape (K * 5,).
    """
    # Suppress runtime warnings from scipy.stats (precision loss)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        
        # 1. Basic Stats
        mu = np.mean(Y, axis=0)
        sig = np.std(Y, axis=0)
        
        # Skew/Kurtosis can be unstable for small N or constant data
        # Check if Y is constant or has very small variance
        if np.all(np.var(Y, axis=0) < 1e-10):
            sk = np.zeros(Y.shape[1])
            ku = np.zeros(Y.shape[1])
        else:
            sk = skew(Y, axis=0)
            ku = kurtosis(Y, axis=0)
        
        # 2. Dynamics (Velocity)
        # diff along time axis (axis 0)
        if Y.shape[0] > 1:
            velocity = np.diff(Y, axis=0)
            mu_vel = np.mean(np.abs(velocity), axis=0)
        else:
            mu_vel = np.zeros(Y.shape[1])
        
        # 3. Concatenate
        # Shape: (K, 5) -> (K*5,)
        features = np.column_stack([mu, sig, mu_vel, sk, ku]).flatten()
        
        # Handle potential NaNs from skew/kurtosis if T is small or const
        features = np.nan_to_num(features, nan=0.0)
    
    return features
