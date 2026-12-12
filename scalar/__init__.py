"""Statistical API for SCALAR (Selection-Calibrated Landscape of Acquired Resistance)."""

from scalar.core import (
    CalibrationOutput,
    analytical_spearman_ceiling,
    benchmark_unseen,
    calibrate,
    correct_panel_opportunity,
    fit_persistence,
    orthogonalise_axis,
    rank_normal,
    self_check,
)
from scalar_mave import __version__ as __version__

__all__ = [
    "CalibrationOutput",
    "analytical_spearman_ceiling",
    "benchmark_unseen",
    "calibrate",
    "correct_panel_opportunity",
    "fit_persistence",
    "orthogonalise_axis",
    "rank_normal",
    "self_check",
]
