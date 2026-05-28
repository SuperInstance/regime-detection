#!/usr/bin/env python3
"""
Validation script for ConservationRegimeDetector.
Runs on all 5 synthetic datasets, prints comparison table, saves plots.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from regime_detector import (
    ConservationRegimeDetector,
    synthetic_finance, synthetic_climate, synthetic_social,
    synthetic_protein, synthetic_combined,
)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False


def run_validation():
    print("=" * 80)
    print("CONSERVATION REGIME DETECTOR — VALIDATION SUITE")
    print("=" * 80)
    print()

    datasets = {
        'Finance (2 crises)': synthetic_finance(),
        'Climate (warming)': synthetic_climate(),
        'Social (bot injection)': synthetic_social(),
        'Protein (folding)': synthetic_protein(),
        'Combined (multi-domain)': synthetic_combined(),
    }

    detector = ConservationRegimeDetector(window_size=40, threshold_sigma=2.0)
    results = {}

    for name, (data, true_changes) in datasets.items():
        print(f"\n{'─' * 60}")
        print(f"Dataset: {name}")
        print(f"  Shape: {data.shape}, True regime changes: {true_changes}")

        result = detector.detect_with_segments(data)
        detected = result['summary']['change_times']
        confidences = result['summary']['change_confidences']
        directions = result['summary']['change_directions']

        # Compute detection accuracy
        detected_set = set()
        for tc in true_changes:
            for dc in detected:
                if abs(dc - tc) < detector.window_size:
                    detected_set.add(tc)
                    break

        recall = len(detected_set) / len(true_changes) if true_changes else 0
        precision_base = len(detected_set)
        # False positives = detected not near any true change
        fp = sum(1 for d in detected if not any(abs(d - tc) < detector.window_size for tc in true_changes))

        results[name] = {
            'true': true_changes,
            'detected': detected,
            'confidences': confidences,
            'directions': directions,
            'recall': recall,
            'false_positives': fp,
            'conservation': result['conservation_series'],
            'n_segments': len(result['segments']),
        }

        print(f"  Detected changes: {detected}")
        print(f"  Confidences (σ): {[f'{c:.2f}' for c in confidences]}")
        print(f"  Directions: {directions}")
        print(f"  Recall: {recall:.0%}, False positives: {fp}")
        print(f"  Regime segments: {len(result['segments'])}")

    # Print comparison table
    print("\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Dataset':<25} {'True':<15} {'Detected':<20} {'Recall':<10} {'FP':<5} {'Segments':<10}")
    print("─" * 85)
    for name, r in results.items():
        true_str = str(r['true'])
        det_str = str(r['detected'])[:18]
        print(f"{name:<25} {true_str:<15} {det_str:<20} {r['recall']:<10.0%} {r['false_positives']:<5} {r['n_segments']:<10}")

    # Conservation ratio summary
    print("\n" + "=" * 80)
    print("CONSERVATION RATIO ANALYSIS")
    print("=" * 80)
    for name, r in results.items():
        c = np.array(r['conservation'])
        if len(c) > 10:
            baseline = np.mean(c[:len(c)//3])
            min_val = np.min(c)
            min_idx = np.argmin(c) + 40  # offset by window_size
            drop_pct = (1 - min_val / baseline) * 100 if baseline > 0 else 0
            print(f"{name:<25} baseline={baseline:.4f}  min={min_val:.4f}  drop={drop_pct:.1f}%  at t={min_idx}")

    # Save plots
    if HAS_PLT:
        fig, axes = plt.subplots(5, 1, figsize=(14, 16))
        fig.suptitle('Conservation Ratio — Regime Change Detection', fontsize=14, fontweight='bold')

        for ax, (name, r) in zip(axes, results.items()):
            c = r['conservation']
            ax.plot(c, label='Conservation ratio', color='steelblue', linewidth=1)
            for tc in r['true']:
                ax.axvline(x=tc, color='green', linestyle='--', alpha=0.7, label=f'True change @ {tc}')
            for dc in r['detected']:
                ax.axvline(x=dc, color='red', linestyle='-', alpha=0.5, label=f'Detected @ {dc}')
            ax.set_title(name)
            ax.set_ylabel('Conservation')
            ax.legend(fontsize=7, loc='upper right')

        axes[-1].set_xlabel('Time')
        plt.tight_layout()
        plot_path = os.path.join(os.path.dirname(__file__), 'validation_plots.png')
        plt.savefig(plot_path, dpi=150)
        print(f"\nPlots saved to: {plot_path}")
        plt.close()

    # Test the single-function API
    print("\n" + "=" * 80)
    print("UNIFIED API TEST")
    print("=" * 80)
    print("Single function: detector.detect_regime_change(any_data) → regime_changes")
    rng = np.random.RandomState(99)
    random_data = rng.randn(300, 5)
    changes, series = detector.detect_regime_change(random_data)
    print(f"Random data (300x5): {len(changes)} changes detected (expected: ~0-2 false positives)")
    print(f"  Changes: {changes}")

    print("\n✅ Validation complete.")
    return results


if __name__ == '__main__':
    run_validation()
