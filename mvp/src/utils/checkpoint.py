"""
Checkpoint utilities for saving and loading artifacts.

This module provides helper functions to save and load data in various formats
(JSON, NPZ, Parquet) and ensure directory structures exist. It also includes
provenance tracking via SHA256 hashing.
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, Dict, Any

def ensure_dir(path: Union[str, Path]) -> None:
    """
    Ensure that the directory for the given path exists.
    
    Args:
        path (str or Path): The file path or directory path.
    """
    path = Path(path)
    if path.suffix:  # It's likely a file
        path.parent.mkdir(parents=True, exist_ok=True)
    else:  # It's a directory
        path.mkdir(parents=True, exist_ok=True)

def sha256_of_file(path: Union[str, Path]) -> str:
    """
    Compute the SHA256 hash of a file.
    
    Args:
        path (str or Path): Path to the file.
        
    Returns:
        str: The SHA256 hex digest.
    """
    sha256_hash = hashlib.sha256()
    with open(path, "rb") as f:
        # Read and update hash string value in blocks of 4K
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def save_json(path: Union[str, Path], obj: Any) -> None:
    """
    Save a Python object as a JSON file.
    
    Args:
        path (str or Path): Output file path.
        obj (Any): JSON-serializable object.
    """
    ensure_dir(path)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)

def load_json(path: Union[str, Path]) -> Any:
    """
    Load a JSON file.
    
    Args:
        path (str or Path): Input file path.
        
    Returns:
        Any: The loaded Python object.
    """
    with open(path, 'r') as f:
        return json.load(f)

def save_npz(path: Union[str, Path], **arrays: np.ndarray) -> None:
    """
    Save numpy arrays to a .npz file.
    
    Args:
        path (str or Path): Output file path.
        **arrays: Keyword arguments of arrays to save.
    """
    ensure_dir(path)
    np.savez_compressed(path, **arrays)

def load_npz(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """
    Load a .npz file.
    
    Args:
        path (str or Path): Input file path.
        
    Returns:
        Dict[str, np.ndarray]: Dictionary of loaded arrays.
    """
    return dict(np.load(path))

def save_parquet(path: Union[str, Path], df: pd.DataFrame) -> None:
    """
    Save a pandas DataFrame to a Parquet file.
    
    Args:
        path (str or Path): Output file path.
        df (pd.DataFrame): DataFrame to save.
    """
    ensure_dir(path)
    df.to_parquet(path, index=False)

def load_parquet(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a Parquet file into a pandas DataFrame.
    
    Args:
        path (str or Path): Input file path.
        
    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    return pd.read_parquet(path)
