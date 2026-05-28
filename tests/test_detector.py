"""Tests for ConservationRegimeDetector across all 4 domain types."""

import numpy as np
import pytest
from regime_detection import ConservationRegimeDetector


np.random.seed(42)


def generate_finance_crisis(T=500, n=10, crisis_start=200, crisis_len=60):
    """Finance: correlated assets, crisis breaks correlations."""
    data = np.zeros((T, n))
    base = np.random.randn(n) * 10
    drift = np.random.randn(n) * 0.01

    for t in range(T):
        if crisis_start <= t < crisis_start + crisis_len:
            # Crisis: correlations break, vol spikes
            common = np.random.randn() * 0.5
            data[t] = base + drift * t + np.random.randn(n) * 5.0
            data[t] = data[t, np.random.permutation(n)] + np.random.randn(n) * 3.0
        else:
            common = np.random.randn() * 0.5
            data[t] = base + drift * t + common + np.random.randn(n) * 0.3

    ground_truth = np.zeros(T, dtype=bool)
    ground_truth[crisis_start:crisis_start + crisis_len] = True
    return data, ground_truth


def generate_climate_warming(T=1000, n=12, warming_start=500):
    """Climate: smooth spatial field, warming onset adds trend."""
    data = np.zeros((T, n))

    for t in range(T):
        base_temp = 15 + 10 * np.sin(2 * np.pi * t / 365)
        field = base_temp + np.linspace(-1, 1, n) + np.random.randn(n) * 0.5

        if t >= warming_start:
            # Warming: temperature trend shifts, spatial pattern changes
            warming = (t - warming_start) * 0.05
            field += warming
            # Break spatial correlation: some sensors diverge
            field[::3] += np.random.randn(len(field[::3])) * 2.0

        data[t] = field

    ground_truth = np.zeros(T, dtype=bool)
    ground_truth[warming_start:warming_start + 80] = True
    return data, ground_truth


def generate_social_bots(T=500, n=15, bot_start=300, bot_len=60):
    """Social: community-structured activity, bot injection creates uniform noise."""
    communities = np.random.randint(0, 3, n)
    data = np.zeros((T, n))

    for t in range(T):
        if bot_start <= t < bot_start + bot_len:
            # Bot injection: uniform activity, random connections
            data[t] = np.random.exponential(1.0, n) + np.random.randn(n) * 2.0
        else:
            for c in range(3):
                members = np.where(communities == c)[0]
                activity = np.random.exponential(2.0)
                data[t, members] = activity + np.random.randn(len(members)) * 0.3
            data[t] = np.abs(data[t])

    ground_truth = np.zeros(T, dtype=bool)
    ground_truth[bot_start:bot_start + bot_len] = True
    return data, ground_truth


def generate_protein_folding(T=400, n=20, fold_start=200, fold_len=50):
    """Protein: stable energy landscape, folding transition disrupts contacts."""
    data = np.zeros((T, n))

    for t in range(T):
        if fold_start <= t < fold_start + fold_len:
            # Folding: specific region gets disrupted
            data[t] = np.random.exponential(1.0, n)
            data[t, n//2 - 2:n//2 + 3] = np.random.exponential(5.0, 5)
        else:
            data[t] = np.random.exponential(1.0, n) + np.random.randn(n) * 0.1

    ground_truth = np.zeros(T, dtype=bool)
    ground_truth[fold_start:fold_start + fold_len] = True
    return data, ground_truth


def _check_detection(result, ground_truth, tolerance=30):
    """Check that at least one detection falls within the anomaly window."""
    anomaly_indices = np.where(ground_truth)[0]
    if len(anomaly_indices) == 0:
        return True

    anomaly_start = anomaly_indices[0]
    anomaly_end = anomaly_indices[-1]

    for rc in result.regime_changes:
        if anomaly_start - tolerance <= rc.time <= anomaly_end + tolerance:
            return True
    return False


class TestFinance:
    def test_crisis_detection(self):
        data, gt = generate_finance_crisis()
        detector = ConservationRegimeDetector(window=50, threshold_sigma=1.5)
        result = detector.detect(data)
        assert len(result.conservation_series) == len(data)
        assert _check_detection(result, gt), \
            f"Failed to detect finance crisis. Detections: {[rc.time for rc in result.regime_changes]}"

    def test_conservation_drops(self):
        data, gt = generate_finance_crisis()
        detector = ConservationRegimeDetector(window=50, threshold_sigma=1.5)
        result = detector.detect(data)
        # Conservation should be lower during crisis
        normal_cons = result.conservation_series[:200].mean()
        crisis_cons = result.conservation_series[200:260].mean()
        assert normal_cons > crisis_cons, \
            f"Conservation should drop during crisis: {normal_cons:.3f} vs {crisis_cons:.3f}"


class TestClimate:
    def test_warming_detection(self):
        data, gt = generate_climate_warming()
        detector = ConservationRegimeDetector(window=80, threshold_sigma=1.5)
        result = detector.detect(data)
        assert _check_detection(result, gt, tolerance=50), \
            f"Failed to detect climate warming. Detections: {[rc.time for rc in result.regime_changes]}"

    def test_spectral_gap_method(self):
        data, gt = generate_climate_warming()
        detector = ConservationRegimeDetector(window=80, threshold_sigma=1.5,
                                              method='spectral_gap')
        result = detector.detect(data)
        assert len(result.conservation_series) == len(data)


class TestSocial:
    def test_bot_detection(self):
        data, gt = generate_social_bots()
        detector = ConservationRegimeDetector(window=50, threshold_sigma=1.5)
        result = detector.detect(data)
        assert _check_detection(result, gt), \
            f"Failed to detect bot injection. Detections: {[rc.time for rc in result.regime_changes]}"


class TestProtein:
    def test_folding_detection(self):
        data, gt = generate_protein_folding()
        detector = ConservationRegimeDetector(window=40, threshold_sigma=1.5)
        result = detector.detect(data)
        assert _check_detection(result, gt), \
            f"Failed to detect protein folding. Detections: {[rc.time for rc in result.regime_changes]}"


class TestAPI:
    def test_1d_input(self):
        data = np.random.randn(200)
        detector = ConservationRegimeDetector(window=30)
        result = detector.detect(data)
        assert len(result.conservation_series) == 200

    def test_segments(self):
        data, _ = generate_finance_crisis(T=300, n=5)
        detector = ConservationRegimeDetector(window=30, threshold_sigma=1.5)
        segments = detector.detect_segments(data)
        assert len(segments) > 0
        for start, end, label in segments:
            assert label in ('stable', 'transition')
            assert start <= end

    def test_result_fields(self):
        data = np.random.randn(300, 8)
        detector = ConservationRegimeDetector(window=30)
        result = detector.detect(data)
        assert hasattr(result, 'regime_changes')
        assert hasattr(result, 'conservation_series')
        assert hasattr(result, 'anomaly_scores')
        assert hasattr(result, 'baseline_mean')
        assert hasattr(result, 'baseline_std')
        assert isinstance(result.regime_changes, list)
        for rc in result.regime_changes:
            assert rc.direction in ('drop', 'spike')
            assert rc.confidence >= 0


class TestTransitionNetwork:
    def test_transition_graph(self):
        data, _ = generate_finance_crisis(T=300, n=5)
        detector = ConservationRegimeDetector(
            window=30, threshold_sigma=1.5, graph_type='transition'
        )
        result = detector.detect(data)
        assert len(result.conservation_series) == 300
