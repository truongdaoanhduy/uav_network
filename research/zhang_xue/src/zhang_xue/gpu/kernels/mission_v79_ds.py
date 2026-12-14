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
        if mt > 1.0e-30:
            h -= mt * wp.log(mt)
        if mf > 1.0e-30:
            h -= mf * wp.log(mf)
        if mu > 1.0e-30:
            h -= mu * wp.log(mu / 3.0)
        return wp.max(0.0, h / 1.6094379124341003)

    @wp.func
    def _ds_v79(p: float, n: float, logmf: wp.float64, logme: wp.float64) -> wp.vec3:
        if (not wp.isfinite(p) or not wp.isfinite(n) or not (p>=0.0) or not (n>=0.0) or
            not (logmf<=wp.float64(0.0)) or not (logme<=wp.float64(0.0)) or
            p+n<=0.0):
            return wp.vec3(0.0,0.0,1.0)
        certain_true=p>0.0 and logmf<wp.float64(-1.0e30)
        certain_false=n>0.0 and logme<wp.float64(-1.0e30)
        if certain_true and certain_false:return wp.vec3(0.0,0.0,1.0)
        if certain_true:return wp.vec3(1.0,0.0,0.0)
        if certain_false:return wp.vec3(0.0,1.0,0.0)
        # E-09: V395 canonical DS uses equal log masses (mf=me=0.80).
        # Raw U16 count magnitudes <= 65535 are exact in float32. Compute the
        # relative log likelihood as (n-p)*logm BEFORE multiplication to
        # avoid FP32 catastrophic cancellation of two large log products.
        # Keep the original FP64 path for ASYMMETRIC priors and legacy tests.
        if logmf == logme:
            logm = wp.float32(logmf)
            a = p*logm if p>0.0 else float(0.0)
            b = n*logm if n>0.0 else float(0.0)
            delta = (n - p) * logm
            if p <= n:
                pa=float(1.0)
                pb=wp.exp(delta)
                pu=wp.exp(b)  # V401: exact FP32 underflow, not fake U>=exp(-80)
            else:
                pa=wp.exp(-delta)
                pb=float(1.0)
                pu=wp.exp(a)
            mt=pb*_neg_expm1_v79(a) if p>0.0 else 0.0
            me=pa*_neg_expm1_v79(b) if n>0.0 else 0.0
            norm=wp.max(1.0e-20,mt+me+pu)
            return wp.vec3(mt/norm,me/norm,pu/norm)
        a64=wp.float64(p)*logmf if p>0.0 else wp.float64(0.0)
        b64=wp.float64(n)*logme if n>0.0 else wp.float64(0.0)
        a=wp.float32(a64)
        b=wp.float32(b64)
        if a64>=b64:
            pa=float(1.0)
            pb=wp.exp(wp.float32(b64-a64))
            pu=wp.exp(b)
        else:
            pa=wp.exp(wp.float32(a64-b64))
            pb=float(1.0)
            pu=wp.exp(a)
        mt=pb*_neg_expm1_v79(a) if p>0.0 else 0.0
        me=pa*_neg_expm1_v79(b) if n>0.0 else 0.0
        norm=wp.max(1.0e-20,mt+me+pu)
        return wp.vec3(mt/norm,me/norm,pu/norm)

if HAS_WARP:
    @wp.func
    def _xue_discounted_count_v395(count:float,rx_age_s:float,eta:float,logm:float)->float:
        """Mass discount at upload time; return equivalent count for MAX fusion."""
        if count<=0.0 or logm>=-1.0e-12 or not wp.isfinite(logm):
            return 0.0
        if eta<=0.0 or rx_age_s<=0.0:
            return count
        eta_age=eta*rx_age_s
        psi=wp.exp(-eta_age)
        logmass=count*logm
        raw_mass=_neg_expm1_v79(logmass)
        disc=wp.clamp(psi*raw_mass,0.0,1.0)
        if disc<1.0e-3:
            # log(1-x) loses x entirely below one FP32 ulp at 1.
            return -(disc+0.5*disc*disc+disc*disc*disc/3.0)/logm
        if disc<=0.5:
            return wp.log(wp.max(1.0e-37,1.0-disc))/logm
        complement=_neg_expm1_v79(-eta_age)+psi*wp.exp(logmass)
        return wp.log(wp.max(1.0e-37,complement))/logm

    @wp.func
    def _discount_ds_mass_v395(m:wp.vec3,psi:float)->wp.vec3:
        w=wp.clamp(psi,0.0,1.0)
        if w>=1.0:
            return m
        if w<=0.0:
            return wp.vec3(0.0,0.0,1.0)
        f=w*m[0]
        e=w*m[1]
        return wp.vec3(f,e,wp.max(0.0,1.0-f-e))

    @wp.func
    def _combine_ds_masses_v395(a:wp.vec3,b:wp.vec3)->wp.vec3:
        at=wp.clamp(a[0],0.0,1.0)
        af=wp.clamp(a[1],0.0,1.0)
        au=wp.clamp(a[2],0.0,1.0)
        bt=wp.clamp(b[0],0.0,1.0)
        bf=wp.clamp(b[1],0.0,1.0)
        bu=wp.clamp(b[2],0.0,1.0)
        tt=at*bt+at*bu+au*bt
        ff=af*bf+af*bu+au*bf
        uu=au*bu
        norm=tt+ff+uu
        if norm<=0.0:
            return wp.vec3(0.0,0.0,1.0)
        return wp.vec3(tt/norm,ff/norm,uu/norm)
