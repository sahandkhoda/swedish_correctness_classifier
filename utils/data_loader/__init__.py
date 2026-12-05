"""
DATA LOADER PACKAGE

Provides dataset-specific loading functions for:

    - ScaLa
    - Dalaj-GED-SuperLim
"""

from .scala_loader import load_data_scala

from .superlim_loader import load_data_superlim


__all__ = [
    "load_data_scala",
    "load_data_superlim"
]
