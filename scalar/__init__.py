"""SCALAR: Saturation-map CALibration of Allelic Recurrence."""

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

__version__ = "0.1.0"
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
