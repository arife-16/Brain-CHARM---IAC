"""
Linear models for classification and regression.
"""

from sklearn.linear_model import LogisticRegression, Ridge

def get_classifier(C=1.0, random_state=42):
    """
    Get a Logistic Regression classifier (L2 penalty).
    
    Args:
        C (float): Inverse of regularization strength.
        random_state (int): Random seed.
        
    Returns:
        LogisticRegression: The configured estimator.
    """
    return LogisticRegression(
        C=C, 
        penalty='l2', 
        solver='lbfgs', 
        max_iter=1000, 
        random_state=random_state
    )

def get_regressor(alpha=1.0, random_state=42):
    """
    Get a Ridge regressor.
    
    Args:
        alpha (float): Regularization strength.
        random_state (int): Random seed.
        
    Returns:
        Ridge: The configured estimator.
    """
    return Ridge(
        alpha=alpha, 
        random_state=random_state
    )
