"""
Permutation testing for model validation.
"""

import numpy as np
from sklearn.base import clone
from .cv import run_cv_classification, run_cv_regression

def permutation_test(model, X, y, groups, metric_name, n_perms=200, task='classification'):
    """
    Perform permutation test to assess statistical significance of the model performance.
    
    Args:
        model: Scikit-learn estimator.
        X (np.ndarray): Feature matrix.
        y (np.ndarray): Target vector.
        groups (np.ndarray): Group labels.
        metric_name (str): Metric to evaluate (e.g. 'accuracy', 'roc_auc', 'r2', 'mae').
        n_perms (int): Number of permutations.
        task (str): 'classification' or 'regression'.
        
    Returns:
        tuple: (p_value, orig_score, perm_scores)
    """
    print(f"Running permutation test ({n_perms} perms) on {metric_name}...")
    
    # 0. Pre-filter NaNs globally
    # This is crucial: if we shuffle NaNs, they will end up in different splits
    # and might be dropped inside run_cv_regression, changing the dataset size 
    # and breaking the permutation logic (which assumes fixed N).
    valid_mask = ~np.isnan(y)
    if not np.all(valid_mask):
        n_dropped = np.sum(~valid_mask)
        print(f"  Dropping {n_dropped} NaN targets before permutation.")
        X = X[valid_mask]
        y = y[valid_mask]
        groups = groups[valid_mask]
    
    # 1. Run on original data
    if task == 'classification':
        orig_metrics, _ = run_cv_classification(clone(model), X, y, groups)
    else:
        orig_metrics, _ = run_cv_regression(clone(model), X, y, groups)
        
    orig_score = orig_metrics.get(metric_name)
    if orig_score is None:
        raise ValueError(f"Metric {metric_name} not found in results: {orig_metrics.keys()}")
    
    scores = []
    y_perm = y.copy()
    rng = np.random.default_rng(42)
    
    # 2. Permutation loop
    for i in range(n_perms):
        if (i + 1) % 50 == 0:
            print(f"  Permutation {i+1}/{n_perms}...")
            
        # Shuffle y globally (breaking relationship with X and Groups)
        # Note: In strict group-level permutation, we should shuffle group labels.
        # However, global shuffle is a standard strong null hypothesis (totally random labels).
        rng.shuffle(y_perm)
        
        if task == 'classification':
            metrics, _ = run_cv_classification(clone(model), X, y_perm, groups)
        else:
            metrics, _ = run_cv_regression(clone(model), X, y_perm, groups)
            
        scores.append(metrics[metric_name])
        
    scores = np.array(scores)
    
    # 3. Calculate p-value
    # H0: Model is no better than random.
    # p = (count(perm_score >= orig_score) + 1) / (n_perms + 1)
    # Exception: For error metrics (MAE, MSE), lower is better.
    
    if metric_name in ['mae', 'mse', 'rmse']:
        # Lower is better: count how many perms are BETTER (lower) than orig
        n_better = np.sum(scores <= orig_score)
    else:
        # Higher is better: count how many perms are BETTER (higher) than orig
        n_better = np.sum(scores >= orig_score)
        
    p_value = (n_better + 1) / (n_perms + 1)
    
    return p_value, orig_score, scores
