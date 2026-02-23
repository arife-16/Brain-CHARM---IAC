"""
ROI Extraction Module.

Extracts time series from fMRI volumes using a brain atlas (Schaefer 2018).
"""

import numpy as np
import nibabel as nib
from nilearn import datasets
from nilearn.input_data import NiftiLabelsMasker
from nilearn.image import load_img
from pathlib import Path

def get_schaefer_masker(n_rois=100, standardize=True, detrend=True, low_pass=None, high_pass=None, t_r=None):
    """
    Get a NiftiLabelsMasker for the Schaefer 2018 atlas.
    
    Args:
        n_rois (int): Number of ROIs (100, 200, 300, ...).
        standardize (bool): Whether to z-score the time series.
        detrend (bool): Whether to detrend the time series.
        low_pass (float): Low pass filter frequency (Hz).
        high_pass (float): High pass filter frequency (Hz).
        t_r (float): Repetition time (TR) in seconds. Required for filtering.
        
    Returns:
        NiftiLabelsMasker: The configured masker.
    """
    print(f"Fetching Schaefer 2018 atlas with {n_rois} ROIs...")
    dataset = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois)
    atlas_filename = dataset.maps
    
    masker = NiftiLabelsMasker(
        labels_img=atlas_filename,
        standardize=standardize,
        detrend=detrend,
        low_pass=low_pass,
        high_pass=high_pass,
        t_r=t_r,
        resampling_target="data",
        verbose=1
    )
    
    return masker

def extract_timeseries(func_path, masker):
    """
    Extract ROI time series from a functional file.
    
    Args:
        func_path (str or Path): Path to the fMRI NIfTI file.
        masker (NiftiLabelsMasker): The initialized masker.
        
    Returns:
        np.ndarray: Time series matrix of shape (n_timepoints, n_rois).
    """
    print(f"Extracting time series from {func_path}...")
    try:
        # Load image (nilearn handles .nii.gz)
        time_series = masker.fit_transform(func_path)
        
        # Check for shape consistency
        # If fewer ROIs extracted than expected (e.g. signal dropout), pad with zeros
        # We can't know expected N_ROIS easily here without passing it, 
        # but usually NiftiLabelsMasker returns N columns matching labels.
        # If labels are missing in the image FOV, it might return fewer columns or zeros.
        # NiftiLabelsMasker typically returns columns for ALL labels in the atlas image.
        # If a region is outside the FOV, it returns 0 or NaN.
        
        # Check for NaNs and replace with 0
        if np.isnan(time_series).any():
             print(f"Warning: NaNs found in {func_path}. Replacing with 0.")
             time_series = np.nan_to_num(time_series, nan=0.0)
             
        return time_series
    except Exception as e:
        print(f"Error extracting time series: {e}")
        raise e
