"""
Task Runner utility for notebook workflow.
"""

import os
import json
import time
import inspect
from pathlib import Path
from typing import Callable, Any, Dict, Optional, Union

def run_task(
    task_name: str,
    output_path: Union[str, Path],
    func: Callable,
    load_func: Callable,
    save_func: Callable,
    params: Optional[Dict[str, Any]] = None,
    force: bool = False,
    **kwargs
) -> Any:
    """
    Execute a task with caching.
    
    Checks if output_path exists.
    - If yes and not force: loads result using load_func.
    - If no or force: runs func(**kwargs), saves using save_func, returns result.
    
    Also saves a sidecar .meta.json file with parameters and timestamp.
    
    Args:
        task_name (str): Description of the task.
        output_path (Path): Path to the primary artifact.
        func (Callable): Function to compute results.
        load_func (Callable): Function to load results (takes path).
        save_func (Callable): Function to save results (takes path, result).
        params (dict): Parameters to log in metadata.
        force (bool): Force re-computation.
        **kwargs: Arguments passed to func.
        
    Returns:
        The result of the computation or loaded artifact.
    """
    path = Path(output_path)
    
    # Check cache
    if path.exists() and not force:
        print(f"[SKIP] Task '{task_name}' found at {path}. Loading...")
        try:
            return load_func(path)
        except Exception as e:
            print(f"[WARN] Failed to load {path}: {e}. Re-computing...")
            
    # Compute
    print(f"[RUN] Starting task '{task_name}'...")
    start_time = time.time()
    
    try:
        result = func(**kwargs)
    except Exception as e:
        print(f"[ERROR] Task '{task_name}' failed: {e}")
        raise e
        
    duration = time.time() - start_time
    
    # Save
    print(f"[SAVE] Saving task '{task_name}' to {path} ({duration:.2f}s)...")
    
    # Ensure directory exists
    path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        save_func(path, result)
    except Exception as e:
        print(f"[ERROR] Failed to save result to {path}: {e}")
        raise e
        
    # Save Metadata
    if params is None:
        params = {}
        
    # Capture kwargs if not in params (for completeness)
    # We serialize kwargs if they are simple types
    try:
        safe_kwargs = {k: v for k, v in kwargs.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
        if safe_kwargs:
            params['kwargs'] = safe_kwargs
    except:
        pass

    meta = {
        "task": task_name,
        "timestamp": time.time(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_seconds": duration,
        "params": params
    }
    
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    try:
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2, default=str)
    except Exception as e:
        print(f"[WARN] Failed to save metadata to {meta_path}: {e}")
        
    return result
