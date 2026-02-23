"""
CHARM (Complex Harmonics on Affine Riemannian Manifolds) Feature Extraction.

This module implements the core mathematical operations for the CHARM embedding,
which treats the time series manifold as a quantum-like system where information
propagates via a complex wave function (Schrödinger dynamics) rather than a
classical random walk (Heat diffusion).

Key Components:
1. Pairwise Squared Distances: Geometry of the timepoints.
2. CHARM Kernel: Complex exponential kernel capturing phase/interference.
3. Diffusion & Markov: Wave propagation and conversion to probability.
4. Spectral Embedding: Eigendecomposition of the transition matrix.
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import eigh
import warnings

def pairwise_sq_dists(X):
    """
    Compute pairwise squared Euclidean distances between timepoints.
    
    Args:
        X (np.ndarray): Input data of shape (T, M), where T is timepoints
                       and M is features/voxels.
                       
    Returns:
        np.ndarray: Squared distance matrix D2 of shape (T, T).
    """
    # Use scipy's pdist for efficiency
    # metric='sqeuclidean' computes squared euclidean distances
    dists = pdist(X, metric='sqeuclidean')
    D2 = squareform(dists)
    return D2

def charm_kernel(D2, sigma):
    """
    Compute the Complex Exponential Kernel (CHARM).
    
    Instead of the real-valued heat kernel exp(-D^2 / sigma), CHARM uses
    a complex kernel exp(i * D^2 / sigma) to allow for wave interference.
    
    Args:
        D2 (np.ndarray): Squared distance matrix (T, T).
        sigma (float): Bandwidth parameter.
        
    Returns:
        np.ndarray: Complex kernel matrix W_hat of shape (T, T).
    """
    # The kernel: W_hat = exp(i * D^2 / sigma)
    # Note: We use D^2 directly as is common in diffusion maps kernel definitions
    W_hat = np.exp(1j * D2 / sigma)
    return W_hat

def diffuse_and_markov(W_hat, t):
    """
    Simulate wave propagation and convert to Markov transition matrix.
    
    1. Propagate wave: W_hat_t = W_hat^t (Matrix Power)
    2. Born Rule: Q = |W_hat_t|^2 (Probability Amplitude)
    3. Normalize: P = row_normalize(Q) (Markov Matrix)
    
    Args:
        W_hat (np.ndarray): Complex kernel matrix (T, T).
        t (int): Diffusion time / Wave propagation steps.
        
    Returns:
        np.ndarray: Row-stochastic Markov transition matrix P (T, T).
    """
    # 1. Matrix Power for wave propagation
    # For integer t, we can use binary exponentiation or simple multiplication
    # For small t (1, 2, 4), simple multiplication is fine.
    # np.linalg.matrix_power is efficient.
    W_hat_t = np.linalg.matrix_power(W_hat, t)
    
    # 2. Born Rule: Probability is magnitude squared
    Q = np.abs(W_hat_t)**2
    
    # 3. Row-normalize to get Markov matrix P
    # Avoid division by zero
    row_sums = Q.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1e-10  # Small epsilon
    
    P = Q / row_sums
    
    return P

def spectral_embed(P, k):
    """
    Compute Spectral Embedding of the Markov matrix.
    
    Performs eigendecomposition of P to find the dominant modes.
    
    Args:
        P (np.ndarray): Markov transition matrix (T, T).
        k (int): Number of dimensions to embed into.
        
    Returns:
        tuple:
            Y (np.ndarray): Embedding coordinates (T, k).
            evals (np.ndarray): Top k eigenvalues.
    """
    # P is typically asymmetric. However, diffusion maps usually solve
    # the generalized eigenvalue problem or symmetrize P.
    # Standard Laplacian Eigenmaps use the symmetric normalized Laplacian.
    # Here, we strictly follow the user instruction: "spectral_embed(P, k)"
    # implying direct eigen decomposition of P.
    
    # Since P is real (from abs^2) and row-stochastic, it has a trivial eigenval 1.
    # It might not be symmetric.
    # Use np.linalg.eig for asymmetric matrices, or verify if we can symmetrize.
    # Diffusion maps theory: P is similar to a symmetric matrix S = D^0.5 P D^-0.5.
    # For stability, it's often better to symmetrize if possible.
    # But strictly, let's use eig. Note: eig can return complex eigenvalues if P is not symmetric.
    # However, P comes from a kernel Q which is symmetric (if W_hat is symmetric).
    # W_hat from distance matrix IS symmetric.
    # W_hat^t is symmetric.
    # Q = |W_hat^t|^2 is symmetric.
    # P = D^-1 Q is NOT symmetric, but is similar to S = D^-0.5 Q D^-0.5 which IS symmetric.
    
    # Implementation:
    # 1. Compute S = D^-0.5 Q D^-0.5
    # 2. Eigendecompose S
    # 3. Transform eigenvectors back to P's basis.
    
    # Reconstruct Q from P (assuming P was made from symmetric Q)
    # We don't have Q here, only P. But we know P came from row-normalizing a symmetric Q.
    # Actually, we can just use scipy.sparse.linalg.eigs or np.linalg.eig
    # P is (T, T). If T is large, use sparse. If small (< 2000), dense is fine.
    
    # Let's check symmetry of P. It's not.
    # But P has real eigenvalues.
    
    # Optimization: Use the fact that P is similar to symmetric matrix.
    # Let pi be the stationary distribution (row sums of Q, normalized).
    # Actually, let's stick to a robust method:
    # Q is symmetric. P = D^-1 Q.
    # We want P v = lambda v  =>  D^-1 Q v = lambda v  => Q v = lambda D v
    # This is a generalized eigenvalue problem: Q v = lambda D v.
    # But we don't have Q and D inside this function, only P.
    # Wait, the user signature is `spectral_embed(P, k)`.
    # So I must work with P.
    
    # Check if P is symmetric (unlikely).
    # Just use np.linalg.eig and sort real parts.
    
    vals, vecs = np.linalg.eig(P)
    
    # Sort by magnitude (largest first)
    idx = np.argsort(np.abs(vals))[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    
    # Keep top k
    # Note: First eigenvector is constant (stationary state) with lambda=1.
    # Usually diffusion maps discard the first one (constant) or keep it as dim 0.
    # We will return top k (including 0-th if it's 1.0).
    # User asked for k dimensions.
    
    Y = np.real(vecs[:, :k])
    evals = np.real(vals[:k])
    
    # Handle short time series (T < k)
    if Y.shape[1] < k:
        # Pad the second dimension (columns) with zeros to match k
        pad_width = k - Y.shape[1]
        Y = np.pad(Y, ((0, 0), (0, pad_width)), mode='constant')
        
        # Also pad eigenvalues if needed
        if len(evals) < k:
            evals = np.pad(evals, (0, k - len(evals)), mode='constant')
    
    return Y, evals
