"""
DATA LOADER PACKAGE

Provides dataset-specific loading functions for:

    - ScaLa
    - Dalaj-GED-SuperLim
"""

from .scala_loader import scala_loader

from .superlim_loader import superlim_loader


__all__ = [
    "scala_loader",
    "superlim_loader"
]
