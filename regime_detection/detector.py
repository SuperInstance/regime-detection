"""ConservationRegimeDetector — unified regime change detection.

Core insight: conservation ratio drops at regime transitions because the
graph structure (correlations, transitions, contacts) that was stable
suddenly breaks. Same algorithm, different data.

Works on any multivariate time series. Finance, climate, social networks,
protein folding, sensor data — all exhibit the same conservation-ratio
signature at regime boundaries.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

from .graph_builder import CorrelationNetwork, TransitionNetwork
from .utils import (
    build_laplacian,
    compute_conservation_ratio,
    spectral_gap,
    rolling_mean,
    rolling_std,
)


@dataclass
class RegimeChange:
    """A detected regime change event."""
    time: int
    confidence: float  # how many sigma from baseline
    direction: str     # 'drop' or 'spike'
    conservation_before: float
    conservation_after: float
    spectral_gap: float = 0.0


@dataclass
class DetectionResult:
    """Full detection output."""
    regime_changes: List[RegimeChange]
    conservation_series: np.ndarray
    anomaly_scores: np.ndarray
    baseline_mean: float
    baseline_std: float


class ConservationRegimeDetector:
    """Detect regime changes in any multivariate time series.

    Algorithm:
        1. For each timestep, build a correlation graph from a sliding window.
        2. Compute the graph Laplacian and conservation ratio.
        3. Track conservation ratio over time.
        4. Flag deviations beyond threshold_sigma as regime changes.

    The conservation ratio is high during stable regimes (signals are smooth
    on the graph) and drops during transitions (graph structure breaks).

    Args:
        window: sliding window size for correlation computation and baseline.
        threshold_sigma: number of standard deviations to flag as change.
        min_separation: minimum timesteps between consecutive detections.
        graph_type: 'correlation' or 'transition'.
        correlation_lookback: lookback for correlation window (default=window).
        correlation_threshold: minimum |correlation| to keep as edge.
        method: 'conservation' or 'spectral_gap' for the metric to track.
    """

    def __init__(
        self,
        window: int = 50,
        threshold_sigma: float = 2.0,
        min_separation: int = 10,
        graph_type: str = 'correlation',
        correlation_lookback: Optional[int] = None,
        correlation_threshold: float = 0.1,
        method: str = 'conservation',
    ):
        self.window = window
        self.threshold_sigma = threshold_sigma
        self.min_separation = min_separation
        self.graph_type = graph_type
        self.correlation_lookback = correlation_lookback or window
        self.correlation_threshold = correlation_threshold
        self.method = method

        if graph_type == 'correlation':
            self._graph_builder = CorrelationNetwork(
                lookback=self.correlation_lookback,
                threshold=correlation_threshold,
            )
        elif graph_type == 'transition':
            self._graph_builder = TransitionNetwork(
                lookback=self.correlation_lookback,
            )
        else:
            raise ValueError(f"Unknown graph_type: {graph_type}")

    def detect(self, data: np.ndarray) -> DetectionResult:
        """Detect regime changes in multivariate time series.

        Args:
            data: (T, n) array — T timesteps, n variables.

        Returns:
            DetectionResult with regime changes, conservation series, and scores.
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        T, n = data.shape

        # Step 1: Compute conservation ratio (or spectral gap) at each timestep
        metric_series = np.zeros(T)
        gap_series = np.zeros(T)

        for t in range(T):
            W = self._graph_builder.build(data, t)
            L = build_laplacian(W)
            metric_series[t] = compute_conservation_ratio(L, data[t])
            gap_series[t] = spectral_gap(L)

        # Choose which metric to use for detection
        if self.method == 'spectral_gap':
            primary = gap_series
        else:
            primary = metric_series

        # Step 2: Compute baseline from first `window` timesteps
        baseline_end = min(self.window, T)
        baseline_mean = float(np.mean(primary[:baseline_end]))
        baseline_std = float(np.std(primary[:baseline_end])) + 1e-10

        # Step 3: Compute anomaly scores (sigma deviation)
        anomaly_scores = (primary - baseline_mean) / baseline_std

        # Step 4: Detect regime changes
        regime_changes = []
        last_detection = -self.min_separation

        for t in range(baseline_end, T):
            score = abs(anomaly_scores[t])
            if score >= self.threshold_sigma:
                if t - last_detection >= self.min_separation:
                    direction = 'drop' if anomaly_scores[t] < 0 else 'spike'
                    # Conservation before/after (small window average)
                    before_start = max(0, t - 5)
                    after_end = min(T, t + 5)
                    rc = RegimeChange(
                        time=t,
                        confidence=float(score),
                        direction=direction,
                        conservation_before=float(np.mean(metric_series[before_start:t])),
                        conservation_after=float(np.mean(metric_series[t:after_end])),
                        spectral_gap=float(gap_series[t]),
                    )
                    regime_changes.append(rc)
                    last_detection = t

        return DetectionResult(
            regime_changes=regime_changes,
            conservation_series=metric_series,
            anomaly_scores=anomaly_scores,
            baseline_mean=baseline_mean,
            baseline_std=baseline_std,
        )

    def detect_segments(self, data: np.ndarray) -> List[Tuple[int, int, str]]:
        """Detect stable regime segments (intervals between changes).

        Returns:
            List of (start, end, regime_label) tuples.
            regime_label is 'stable' or 'transition'.
        """
        result = self.detect(data)
        T = len(data)
        changes = [rc.time for rc in result.regime_changes]

        segments = []
        prev = 0
        for change_t in changes:
            # Stable before change
            if change_t - prev > 2:
                segments.append((prev, change_t - 1, 'stable'))
            # Transition point
            segments.append((change_t, change_t, 'transition'))
            prev = change_t + 1
        # Final segment
        if prev < T:
            segments.append((prev, T - 1, 'stable'))

        return segments
