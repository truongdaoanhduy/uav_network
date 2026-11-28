"""V131 C111: Distinguish current Dempster-Shafer GCS confirmations from historical ever-latch.

Only current-active confirmations correspond to successful current-DS mission delivery.
The ever-confirmed latch remains valid for cumulative discovery AUC, NOT completion.
"""
from __future__ import annotations
import numpy as np

def delivery_percentages(current_active, ever_latched, *, num_targets: int = 15):
    """Calculate vectorized percentages and enforce the active/ever contract."""
    a = np.asarray(current_active, dtype=np.float64)
    e = np.asarray(ever_latched, dtype=np.float64)
    if not type(num_targets) is int or num_targets < 1:
        raise ValueError("num_targets must be a positive integer")
    if a.shape != e.shape or not np.isfinite(a).all() or not np.isfinite(e).all():
        raise ValueError("active and ever arrays must have identical finite shapes")
    if np.any(a < 0) or np.any(e < 0) or np.any(a > e) or np.any(e > num_targets):
        raise ValueError("0 <= active <= ever <= num_targets is required")
    return 100.0 * a / num_targets, 100.0 * e / num_targets
