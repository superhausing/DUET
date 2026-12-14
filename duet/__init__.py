"""DUET: Dual-Teacher Agreement Fusion for multi-view clustering."""
from .model import DUET, GEOMETRIES
from .data import load, standardize
from .ops import metrics

__version__ = "1.0.0"
__all__ = ["DUET", "GEOMETRIES", "load", "standardize", "metrics"]
