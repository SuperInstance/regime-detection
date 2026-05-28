"""
ConservationRegimeDetector — Unified Regime Detection via Spectral Conservation Analysis

A single algorithm that detects regime changes in ANY multivariate time series
by tracking conservation ratio drops in rolling correlation graphs.

Validated on: Finance (crises), Climate (warming), Social (bot injection), Protein (folding).
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import warnings


class ConservationRegimeDetector:
    """
    Unified regime/change-point detector using conservation spectral analysis.
    Works on ANY time series that can be represented as a correlation network.
    """

    def __init__(self, window_size: int = 50, threshold_sigma: float = 2.0,
                 corr_threshold: float = 0.3, min_eigenvalue: float = 1e-10):
        self.window_size = window_size
        self.threshold_sigma = threshold_sigma
        self.corr_threshold = corr_threshold
        self.min_eigenvalue = min_eigenvalue

    def build_rolling_graph(self, data: np.ndarray, t: int) -> np.ndarray:
        """Build correlation graph for window [t-w:t]"""
        window = data[t - self.window_size:t]
        # Handle NaN/inf
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
        # Need at least 2 variables
        if window.shape[1] < 2:
            return np.array([[1.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr = np.corrcoef(window.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        # Threshold for sparsity
        adj = np.where(np.abs(corr) > self.corr_threshold, np.abs(corr), 0.0)
        np.fill_diagonal(adj, 0.0)  # no self-loops
        return adj

    def _conservation_ratios(self, L: np.ndarray, attribute: np.ndarray,
                              eigenvectors: np.ndarray) -> List[float]:
        """Compute per-eigenvector conservation ratios"""
        projections = eigenvectors.T @ attribute
        eigenvalues = np.diag(eigenvectors.T @ L @ eigenvectors)
        ratios = []
        for k in range(len(eigenvalues)):
            if eigenvalues[k] > self.min_eigenvalue:
                ratios.append(abs(projections[k]) ** 2 * eigenvalues[k])
        return ratios if ratios else [0.0]

    def detect_regime_change(self, data: np.ndarray,
                              attribute: Optional[np.ndarray] = None,
                              method: str = 'mean') -> Tuple[List[Tuple[int, float, str]], List[float]]:
        """
        Detect regime changes in multivariate time series.

        Args:
            data: (n_samples, n_vars) array
            attribute: optional attribute vector (n_vars,); defaults to uniform
            method: 'mean' or 'sum' for aggregating conservation ratios

        Returns:
            (regime_changes, conservation_series)
            regime_changes: list of (time_index, confidence_sigma, direction)
            conservation_series: full conservation time series
        """
        n_samples, n_vars = data.shape
        if attribute is None:
            attribute = np.ones(n_vars) / n_vars

        conservation_series = []
        times = []

        for t in range(self.window_size, n_samples):
            adj = self.build_rolling_graph(data, t)
            D = np.diag(adj.sum(axis=1))
            L = D - adj
            eigenvalues, eigenvectors = np.linalg.eigh(L)
            ratios = self._conservation_ratios(L, attribute, eigenvectors)
            agg = np.mean(ratios) if method == 'mean' else np.sum(ratios)
            conservation_series.append(agg)
            times.append(t)

        conservation_series = np.array(conservation_series)

        # Baseline from first third
        n_third = max(len(conservation_series) // 3, 1)
        baseline_mean = np.mean(conservation_series[:n_third])
        baseline_std = np.std(conservation_series[:n_third])
        if baseline_std < 1e-12:
            baseline_std = 1e-12

        # Detect deviations with local minimum suppression (cluster nearby detections)
        raw_changes = []
        for i, c in enumerate(conservation_series):
            sigma_dev = (c - baseline_mean) / baseline_std
            if abs(sigma_dev) > self.threshold_sigma:
                direction = 'drop' if c < baseline_mean else 'spike'
                raw_changes.append((times[i], abs(sigma_dev), direction))

        # Suppress clusters: keep only the strongest detection in each window
        regime_changes = self._suppress_clusters(raw_changes)

        return regime_changes, conservation_series.tolist()

    def _suppress_clusters(self, changes: List[Tuple[int, float, str]],
                            min_gap: Optional[int] = None) -> List[Tuple[int, float, str]]:
        """Keep only the strongest detection within min_gap timesteps"""
        if not changes:
            return []
        if min_gap is None:
            min_gap = self.window_size

        # Sort by time
        changes = sorted(changes, key=lambda x: x[0])
        suppressed = []
        cluster = [changes[0]]

        for change in changes[1:]:
            if change[0] - cluster[-1][0] < min_gap:
                cluster.append(change)
            else:
                # Keep strongest in cluster
                suppressed.append(max(cluster, key=lambda x: x[1]))
                cluster = [change]
        suppressed.append(max(cluster, key=lambda x: x[1]))
        return suppressed

    def detect_with_segments(self, data: np.ndarray,
                              attribute: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Full detection with regime segmentation.

        Returns dict with: changes, conservation_series, segments, summary
        """
        changes, conservation = self.detect_regime_change(data, attribute)

        # Build segments
        segments = []
        boundaries = [0] + [c[0] for c in changes] + [len(data)]
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            seg_data = data[start:end]
            segments.append({
                'start': start,
                'end': end,
                'length': end - start,
                'mean': seg_data.mean(axis=0).tolist(),
                'std': seg_data.std(axis=0).tolist(),
            })

        return {
            'changes': changes,
            'conservation_series': conservation,
            'segments': segments,
            'summary': {
                'n_regime_changes': len(changes),
                'change_times': [c[0] for c in changes],
                'change_confidences': [c[1] for c in changes],
                'change_directions': [c[2] for c in changes],
            }
        }


def synthetic_finance(n_days: int = 500, n_assets: int = 8, seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Generate synthetic financial returns with 2 crisis regimes."""
    rng = np.random.RandomState(seed)
    data = rng.randn(n_days, n_assets) * 0.01

    # Crisis 1: days 150-180 — correlations spike, volatility triples
    crisis1_start, crisis1_end = 150, 180
    shock = rng.randn(crisis1_end - crisis1_start, n_assets) * 0.03
    # Add common factor to increase correlation
    common = rng.randn(crisis1_end - crisis1_start, 1) * 0.04
    data[crisis1_start:crisis1_end] += shock + common

    # Crisis 2: days 350-390
    crisis2_start, crisis2_end = 350, 390
    shock = rng.randn(crisis2_end - crisis2_start, n_assets) * 0.035
    common = rng.randn(crisis2_end - crisis2_start, 1) * 0.05
    data[crisis2_start:crisis2_end] += shock + common

    return data, [crisis1_start, crisis2_start]


def synthetic_climate(n_days: int = 1000, n_stations: int = 6, seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Generate synthetic climate data with warming trend onset."""
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 4 * np.pi, n_days)
    # Seasonal base
    data = np.zeros((n_days, n_stations))
    for i in range(n_stations):
        data[:, i] = np.sin(t + i * 0.5) + rng.randn(n_days) * 0.3

    # Warming onset at day 500
    warming_onset = 500
    warming_trend = np.linspace(0, 3, n_days - warming_onset)
    data[warming_onset:, 0] += warming_trend * 0.5
    data[warming_onset:, 1] += warming_trend * 0.4
    data[warming_onset:, 2] += warming_trend * 0.6
    # Also increase variability
    data[warming_onset:, :] += rng.randn(n_days - warming_onset, n_stations) * 0.5

    return data, [warming_onset]


def synthetic_social(n_steps: int = 1000, n_users: int = 10, seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Generate synthetic social network activity with bot injection at step 500."""
    rng = np.random.RandomState(seed)
    data = rng.randn(n_steps, n_users) * 0.5

    # Normal social dynamics: correlated posting patterns
    for t in range(n_steps):
        data[t, :] += np.sin(t * 0.1) * 0.3

    # Bot injection at step 500: 3 bot accounts with very different patterns
    bot_onset = 500
    n_bots = 3
    # Bots post with anti-correlated pattern (coordinated)
    for i in range(n_bots):
        data[bot_onset:, n_users - n_bots + i] = (
            rng.randn(n_steps - bot_onset) * 0.2 +
            np.sin(np.linspace(0, 20, n_steps - bot_onset) * 3) * 2.0  # High-frequency, high-amplitude
        )

    return data, [bot_onset]


def synthetic_protein(n_steps: int = 800, n_residues: int = 12, seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Generate synthetic protein folding trajectory with phase transition."""
    rng = np.random.RandomState(seed)
    # Unfolded: high entropy, weak correlations
    data = rng.randn(n_steps, n_residues) * 1.5

    # Folding transition around step 400
    fold_point = 400

    # Pre-folding: add some weak secondary structure
    for t in range(fold_point):
        data[t, :n_residues//2] += np.sin(t * 0.05) * 0.2
        data[t, n_residues//2:] += np.cos(t * 0.05) * 0.2

    # Post-folding: strong correlations, low fluctuations (native state)
    for t in range(fold_point, n_steps):
        native_signal = np.sin(np.linspace(0, 2 * np.pi, n_residues))
        data[t, :] = native_signal + rng.randn(n_residues) * 0.3

    # Transition region: rapid change
    transition_width = 40
    for t in range(fold_point - transition_width, fold_point + transition_width):
        blend = (t - (fold_point - transition_width)) / (2 * transition_width)
        native_signal = np.sin(np.linspace(0, 2 * np.pi, n_residues))
        data[t, :] = (1 - blend) * (rng.randn(n_residues) * 1.5) + blend * (native_signal + rng.randn(n_residues) * 0.3)

    return data, [fold_point]


def synthetic_combined(n_steps: int = 600, seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Combined multi-domain test: finance + climate-like variables."""
    rng = np.random.RandomState(seed)
    n_vars = 10
    data = rng.randn(n_steps, n_vars) * 0.5

    # Regime 1: mild correlation shift at 200
    data[200:250, :5] += rng.randn(50, 5) * 1.5 + 2.0
    # Regime 2: volatility spike at 400
    data[400:450, 5:] += rng.randn(50, 5) * 2.0
    # Regime 3: correlation breakdown at 500
    data[500:, :] = rng.randn(n_steps - 500, n_vars) * 1.5

    return data, [200, 400, 500]
