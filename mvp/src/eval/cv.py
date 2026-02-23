"""
Cross-validation strategies (Subject-wise GroupKFold).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score, mean_absolute_error
from sklearn.base import clone

def run_cv_classification(model, X, y, groups, n_splits=5):
    """
    Run GroupKFold cross-validation for classification.
    
    Args:
        model: Scikit-learn classifier.
        X (np.ndarray): Feature matrix (N, M).
        y (np.ndarray): Target vector (N,).
        groups (np.ndarray): Group labels (e.g. subject IDs) (N,).
        n_splits (int): Number of folds.
        
    Returns:
        dict: Metrics (accuracy, roc_auc).
        pd.DataFrame: Predictions dataframe.
    """
    # Filter NaNs in y (and corresponding X, groups)
    valid_mask = ~np.isnan(y)
    if not np.all(valid_mask):
        print(f"Dropped {np.sum(~valid_mask)} samples with NaN targets (Classification).")
        X = X[valid_mask]
        y = y[valid_mask]
        groups = groups[valid_mask]
        
    # Handle small group count
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        print(f"Warning: n_groups={n_groups} < n_splits={n_splits}. Reducing splits.")
        n_splits = n_groups
        
    gkf = GroupKFold(n_splits=n_splits)
    
    # Pre-allocate
    preds = np.zeros(len(y)) * np.nan
    probas = np.zeros(len(y)) * np.nan
    fold_indices = np.zeros(len(y)) * np.nan
    
    # Loop
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Clone model to reset fit
        fold_model = clone(model)
        fold_model.fit(X_train, y_train)
        
        preds[test_idx] = fold_model.predict(X_test)
        
        if hasattr(fold_model, "predict_proba"):
            try:
                # Binary classification: probability of positive class
                probas[test_idx] = fold_model.predict_proba(X_test)[:, 1]
            except IndexError:
                # Single class present in training? unlikely with large N
                probas[test_idx] = 0.5
        else:
            # Fallback for models without probability (e.g. SVM)
            probas[test_idx] = preds[test_idx]
            
        fold_indices[test_idx] = fold_idx
            
    # Remove NaNs (if any samples were skipped, though GroupKFold covers all)
    valid_mask = ~np.isnan(preds)
    if not np.all(valid_mask):
        print(f"Warning: {np.sum(~valid_mask)} samples were not predicted.")
        
    y_true = y[valid_mask]
    y_pred = preds[valid_mask]
    y_proba = probas[valid_mask]
    
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    try:
        # Check if binary and multi-class
        if len(np.unique(y_true)) == 2:
            auc = roc_auc_score(y_true, y_proba)
        else:
            auc = np.nan # ROC AUC only for binary here for simplicity
    except ValueError:
        auc = np.nan
        
    metrics = {
        "accuracy": acc,
        "roc_auc": auc
    }
    
    df_preds = pd.DataFrame({
        "y_true": y,
        "y_pred": preds,
        "y_proba": probas,
        "group": groups,
        "fold": fold_indices
    })
    
    return metrics, df_preds

def run_cv_regression(model, X, y, groups, n_splits=5):
    """
    Run GroupKFold cross-validation for regression.
    
    Args:
        model: Scikit-learn regressor.
        X (np.ndarray): Feature matrix (N, M).
        y (np.ndarray): Target vector (N,).
        groups (np.ndarray): Group labels (N,).
        n_splits (int): Number of folds.
        
    Returns:
        dict: Metrics (r2, mae).
        pd.DataFrame: Predictions dataframe.
    """
    # Filter NaNs in y (and corresponding X, groups)
    valid_mask = ~np.isnan(y)
    if not np.all(valid_mask):
        print(f"Dropped {np.sum(~valid_mask)} samples with NaN targets (Regression).")
        X = X[valid_mask]
        y = y[valid_mask]
        groups = groups[valid_mask]
        
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        print(f"Warning: n_groups={n_groups} < n_splits={n_splits}. Reducing splits.")
        n_splits = n_groups
        
    gkf = GroupKFold(n_splits=n_splits)
    
    preds = np.zeros(len(y)) * np.nan
    fold_indices = np.zeros(len(y)) * np.nan
    
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        fold_model = clone(model)
        fold_model.fit(X_train, y_train)
        
        preds[test_idx] = fold_model.predict(X_test)
        fold_indices[test_idx] = fold_idx
        
    valid_mask = ~np.isnan(preds)
    y_true = y[valid_mask]
    y_pred = preds[valid_mask]
    
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    metrics = {
        "r2": r2,
        "mae": mae
    }
    
    df_preds = pd.DataFrame({
        "y_true": y,
        "y_pred": preds,
        "group": groups,
        "fold": fold_indices
    })
    
    return metrics, df_preds
