"""Warp helpers for V79 Dempster–Shafer fusion and normalized Deng entropy."""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def _neg_expm1_v79(x: float) -> float:
        """Stable -(exp(x) - 1) for x <= 0 without FP32 cancellation near 0."""
        if wp.abs(x) < 1.0e-3:
            return -(x + 0.5 * x * x + (1.0 / 6.0) * x * x * x)
        return 1.0 - wp.exp(x)

    @wp.func
    def _deng_norm_v79(mt: float, mf: float, mu: float) -> float:
        # V147: Max binary-frame Deng entropy is ln(5), attained at masses (0.2,0.2,0.6); vacuous is ln(3)/ln(5).
        h = float(0.0)
        if mt > 1.0e-7:
            h -= mt * wp.log(mt)
        if mf > 1.0e-7:
            h -= mf * wp.log(mf)
        if mu > 1.0e-7:
            h -= mu * wp.log(mu / 3.0)
        return wp.max(0.0, h / 1.6094379124341003)

    @wp.func
    def _ds_v79(p: float, n: float, logmf: float, logme: float) -> wp.vec3:
        if p + n <= 0.0:
            return wp.vec3(0.0, 0.0, 1.0)
        # Exact certainty (m_F == 1 or m_E == 1) maps to -inf logs.
        # Check BEFORE multiplying: 0 * (-inf) becomes NaN in FP32.
        certain_true = p > 0.0 and logmf < -1.0e30
        certain_false = n > 0.0 and logme < -1.0e30
        if certain_true and certain_false:
            # Complete Dempster conflict follows CPU vacuous fallback.
            return wp.vec3(0.0, 0.0, 1.0)
        if certain_true:
            return wp.vec3(1.0, 0.0, 0.0)
        if certain_false:
            return wp.vec3(0.0, 1.0, 0.0)
        a = p * logmf if p > 0.0 else 0.0
        b = n * logme if n > 0.0 else 0.0
        if wp.abs(logmf - logme) <= 1.0e-7:
            d = (p - n) * logmf
            if p <= n:
                pa = 1.0
                pb = wp.exp(-d)
                pu = wp.exp(b)
            else:
                pa = wp.exp(d)
                pb = 1.0
                pu = wp.exp(a)
        else:
            shift = wp.max(a, b)
            pa = wp.exp(a - shift)
            pb = wp.exp(b - shift)
            pu = wp.exp(wp.min(a, b))
        mt = pb * _neg_expm1_v79(a) if p > 0.0 else 0.0
        me = pa * _neg_expm1_v79(b) if n > 0.0 else 0.0
        norm = wp.max(1.0e-20, mt + me + pu)
        return wp.vec3(mt / norm, me / norm, pu / norm)
