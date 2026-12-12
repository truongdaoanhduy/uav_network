"""V149 real CPU unit tests on bounded DS reference and separate Adam timesteps."""
import numpy as np
from decimal import Decimal, localcontext
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research/zhang_xue/src"))
from zhang_xue.gpu.v149_ds_reference import ds_counts_stable, StableDSOptions

def test_high_conflict_not_accidental_vacuous():
    for p,n in ((25,25),(24,25),(65535,65535)):
        mf,me,mu,k,y=ds_counts_stable(p,n)
        # A positive real mass can round to zero in the documented FP32 output.
        # Decimal keeps the mathematical oracle representable even at 65535.
        with localcontext() as context:
            context.prec=60
            a=Decimal('0.2')**p
            b=Decimal('0.2')**n
            den=a+b-a*b
            expected=np.array([float((1-a)*b/den), float((1-b)*a/den),
                               float(a*b/den)],dtype=np.float32)
        np.testing.assert_allclose([mf,me,mu],expected,rtol=2e-6,atol=0)
        assert mf>0 and me>0 and 0<=mu<1e-8 and not bool(y)
        assert abs(float(mf+me+mu)-1)<1e-5

def test_yager_intentionally_transfers_conflict():
    mf,me,mu,k,y=ds_counts_stable(25,25,cfg=StableDSOptions(yager_threshold=.8))
    assert y and mu>.99 and abs(float(mf+me+mu)-1)<1e-5

def test_vacuous_and_two_observations():
    mf,me,mu,*_=ds_counts_stable(0,0)
    assert (float(mf),float(me),float(mu))==(0.,0.,1.)
    mf,me,mu,*_=ds_counts_stable(2,0)
    assert abs(float(mf)-.96)<1e-5 and float(mu)>0
