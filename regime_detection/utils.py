"""Graph Laplacian and eigenvalue utilities for regime detection."""

import numpy as np
from typing import Tuple


def build_laplacian(W: np.ndarray) -> np.ndarray:
    """Build normalized graph Laplacian from a weight/adjacency matrix.

    L_norm = I - D^{-1/2} W D^{-1/2}

    Eigenvalues lie in [0, 2]. A value near 0 means the signal is smooth
    on the graph (well-conserved under diffusion).
    """
    d = W.sum(axis=1)
    d[d == 0] = 1e-10
    D_inv_sqrt = np.diag(1.0 / np.sqrt(d))
    L_norm = np.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt
    return L_norm


def compute_conservation_ratio(L: np.ndarray, f: np.ndarray) -> float:
    """Conservation ratio: how much signal is preserved under graph diffusion.

    High (>0.8) → smooth/conserved/stable regime
    Low  (<0.5) → anomalous / regime transition

    Computed as 1 - (f^T L f) / (2 * ||f||^2), which is 1 minus the
    normalized Rayleigh quotient.
    """
    f = f / (np.linalg.norm(f) + 1e-10)
    smoothness = f @ L @ f  # Rayleigh quotient
    conservation = 1.0 - smoothness / 2.0
    return float(np.clip(conservation, 0.0, 1.0))


def spectral_gap(L: np.ndarray) -> float:
    """Algebraic connectivity: second-smallest eigenvalue of the Laplacian.

    Higher values mean the graph is more connected.
    Drops during regime transitions as correlation structure breaks.
    """
    eigs = np.sort(np.real(np.linalg.eigvalsh(L)))
    return float(eigs[1]) if len(eigs) > 1 else 0.0


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling mean (only looks backward)."""
    out = np.empty_like(x)
    for i in range(len(x)):
        start = max(0, i - window + 1)
        out[i] = x[start:i + 1].mean()
    return out


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling standard deviation."""
    out = np.empty_like(x)
    for i in range(len(x)):
        start = max(0, i - window + 1)
        out[i] = x[start:i + 1].std() + 1e-10
    return out
