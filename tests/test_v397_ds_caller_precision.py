"""Audit callers must retain the existing DS kernel's FP64 log-parameter ABI."""
import math

import numpy as np

from scripts.audit.compare_zhang_max_sum_v363 import mass_via_real_warp_ds
from zhang_xue.belief.dempster_shafer import counts_to_canonical_ds_stable


def test_audit_caller_preserves_asymmetric_large_count_precision():
    positive = np.array([10000., 5000., 0.], dtype=np.float32)
    negative = np.array([13684., 4998., 0.], dtype=np.float32)
    result = mass_via_real_warp_ds(positive, negative,
                                  math.log1p(-.8), math.log1p(-.9))
    expected = np.array([counts_to_canonical_ds_stable(int(p), int(n), .8, .9)
                         for p, n in zip(positive, negative)])
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-6)
