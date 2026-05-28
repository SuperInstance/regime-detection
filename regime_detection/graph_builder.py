"""Graph builders for constructing correlation and transition networks."""

import numpy as np
from typing import Optional


class CorrelationNetwork:
    """Build graphs from sliding-window correlation matrices.

    At each time step, computes pairwise Pearson correlations over a
    lookback window, thresholds to keep strong connections, and returns
    an adjacency/weight matrix.
    """

    def __init__(self, lookback: int = 50, threshold: float = 0.1,
                 absolute: bool = True):
        """
        Args:
            lookback: number of past timesteps for correlation window.
            threshold: minimum |correlation| to keep an edge.
            absolute: if True, use |correlation| as edge weight.
        """
        self.lookback = lookback
        self.threshold = threshold
        self.absolute = absolute

    def build(self, data: np.ndarray, t: int) -> np.ndarray:
        """Build correlation-based weight matrix for time step t.

        Args:
            data: (T, n) multivariate time series.
            t: current time index.

        Returns:
            (n, n) symmetric weight matrix with zero diagonal.
        """
        n = data.shape[1]
        start = max(0, t - self.lookback + 1)
        window = data[start:t + 1]
        if len(window) < 3:
            return np.eye(n) * 0.01

        # Correlation matrix
        if n == 1:
            return np.array([[0.0]])

        with np.errstate(divide='ignore', invalid='ignore'):
            corr = np.corrcoef(window.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

        if self.absolute:
            W = np.abs(corr)
        else:
            W = corr.copy()
            W[W < 0] = 0

        # Threshold
        W[W < self.threshold] = 0
        np.fill_diagonal(W, 0)

        # Symmetrize
        W = (W + W.T) / 2
        return W


class TransitionNetwork:
    """Build graphs from state-transition counts.

    Discretizes each variable into bins, counts co-occurrence transitions,
    and normalizes to get a stochastic graph. Useful for discrete/categorical
    data or when you want Markov-chain-style dynamics.
    """

    def __init__(self, lookback: int = 50, n_bins: int = 5):
        """
        Args:
            lookback: number of past timesteps for counting transitions.
            n_bins: number of discretization bins per variable.
        """
        self.lookback = lookback
        self.n_bins = n_bins

    def build(self, data: np.ndarray, t: int) -> np.ndarray:
        """Build transition-based weight matrix for time step t.

        Args:
            data: (T, n) multivariate time series.
            t: current time index.

        Returns:
            (n, n) symmetric weight matrix.
        """
        start = max(0, t - self.lookback + 1)
        window = data[start:t + 1]
        n = data.shape[1]

        if len(window) < 3:
            return np.eye(n) * 0.01

        # Discretize each variable
        discretized = np.zeros_like(window, dtype=int)
        for j in range(n):
            col = window[:, j]
            bins = np.linspace(col.min() - 1e-10, col.max() + 1e-10,
                              self.n_bins + 1)
            discretized[:, j] = np.digitize(col, bins) - 1
            discretized[:, j] = np.clip(discretized[:, j], 0, self.n_bins - 1)

        # Count co-occurrences
        W = np.zeros((n, n))
        for k in range(len(window)):
            for i in range(n):
                for j in range(i + 1, n):
                    if discretized[k, i] == discretized[k, j]:
                        W[i, j] += 1
                        W[j, i] += 1

        # Normalize
        total = W.sum()
        if total > 0:
            W /= total

        # Ensure no isolated nodes
        W += 1e-6
        np.fill_diagonal(W, 0)
        W = (W + W.T) / 2
        return W
