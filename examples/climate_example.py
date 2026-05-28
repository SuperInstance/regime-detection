"""Climate example: detect warming onset in temperature sensor network."""

import numpy as np
from regime_detection import ConservationRegimeDetector

np.random.seed(42)

# Generate 1000 days of 12 temperature sensors (spatial array)
T, n = 1000, 12
data = np.zeros((T, n))

for t in range(T):
    base_temp = 15 + 10 * np.sin(2 * np.pi * t / 365)
    field = base_temp + np.linspace(-1, 1, n) + np.random.randn(n) * 0.5

    if t >= 500:
        warming = (t - 500) * 0.05
        field += warming
        field[::3] += np.random.randn(len(field[::3])) * 2.0  # spatial decorrelation

    data[t] = field

# Detect regime changes
detector = ConservationRegimeDetector(window=80, threshold_sigma=1.5)
result = detector.detect(data)

print("Climate Regime Detection")
print("=" * 50)
print(f"Baseline conservation: {result.baseline_mean:.4f}")
print(f"Stable regime (0-500) avg conservation: {result.conservation_series[:500].mean():.4f}")
print(f"Warming regime (500-580) avg conservation: {result.conservation_series[500:580].mean():.4f}")
print(f"\nDetected {len(result.regime_changes)} regime changes:")
for rc in result.regime_changes:
    print(f"  Day {rc.time:4d} | confidence={rc.confidence:.2f}σ | "
          f"{rc.direction} | cons {rc.conservation_before:.3f}→{rc.conservation_after:.3f}")
