"""conservation-regime: Unified regime change detection via graph conservation."""

from .detector import ConservationRegimeDetector, RegimeChange, DetectionResult
from .graph_builder import CorrelationNetwork, TransitionNetwork
from .utils import build_laplacian, compute_conservation_ratio, spectral_gap

__version__ = "0.1.0"
__all__ = [
    "ConservationRegimeDetector",
    "RegimeChange",
    "DetectionResult",
    "CorrelationNetwork",
    "TransitionNetwork",
    "build_laplacian",
    "compute_conservation_ratio",
    "spectral_gap",
]
