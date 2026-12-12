"""SCALAR (Selection-Calibrated Landscape of Acquired Resistance) package."""

from .pipeline import (
    module1_qualification_gate,
    module2_architecture_calibration,
    module3_multihost_integration,
    module4_query_atlas,
    run_full_audit,
)

__version__ = "1.0.0"
__all__ = [
    "module1_qualification_gate",
    "module2_architecture_calibration",
    "module3_multihost_integration",
    "module4_query_atlas",
    "run_full_audit",
]
