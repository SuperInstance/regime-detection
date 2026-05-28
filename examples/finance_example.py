"""Finance example: detect market regime changes (crisis onset)."""

import numpy as np
from regime_detection import ConservationRegimeDetector

np.random.seed(42)

# Generate 500 days of 10 correlated assets
T, n = 500, 10
data = np.zeros((T, n))
base = np.random.randn(n) * 10
drift = np.random.randn(n) * 0.01

for t in range(T):
    if 200 <= t < 260:
        # Crisis: correlations break, volatility spikes
        data[t] = base + drift * t + np.random.randn(n) * 5.0
        data[t] = data[t, np.random.permutation(n)] + np.random.randn(n) * 3.0
    else:
        common = np.random.randn() * 0.5
        data[t] = base + drift * t + common + np.random.randn(n) * 0.3

# Detect regime changes
detector = ConservationRegimeDetector(window=50, threshold_sigma=1.5)
result = detector.detect(data)

print("Finance Regime Detection")
print("=" * 50)
print(f"Baseline conservation: {result.baseline_mean:.4f}")
print(f"Normal regime (0-200) avg conservation: {result.conservation_series[:200].mean():.4f}")
print(f"Crisis regime (200-260) avg conservation: {result.conservation_series[200:260].mean():.4f}")
print(f"\nDetected {len(result.regime_changes)} regime changes:")
for rc in result.regime_changes:
    print(f"  Day {rc.time:4d} | confidence={rc.confidence:.2f}σ | "
          f"{rc.direction} | cons {rc.conservation_before:.3f}→{rc.conservation_after:.3f}")
