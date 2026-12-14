"""Scalar discount inversion preserves tiny positive evidence and zero support."""
import math
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.mission_v79_ds import _xue_discounted_count_v395
from zhang_xue.belief.dempster_shafer import _xue_discounted_count_py


@wp.kernel
def tiny_discount(out: wp.array(dtype=wp.float32)):
    out[0] = _xue_discounted_count_v395(2., 20., 1., -1.6094379124341003)


def test_fp32_discount_does_not_round_tiny_evidence_to_zero():
    out = wp.zeros(1, dtype=wp.float32, device='cpu')
    wp.launch(tiny_discount, 1, [out], device='cpu')
    exact = math.log1p(-math.exp(-20.) * .96) / math.log(.2)
    assert float(out.numpy()[0]) > 0.
    np.testing.assert_allclose(out.numpy()[0], exact, rtol=2e-6, atol=0.)


def test_zero_support_prior_discounts_to_zero_without_division_error():
    assert _xue_discounted_count_py(2, 1., 1., 0.) == 0.
