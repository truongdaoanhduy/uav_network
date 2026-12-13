"""E-09: symmetric Zhang DS numerical parity guard for hotpath FP32 branch."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79

@wp.kernel
def _run_symmetric_ds(p:wp.array(dtype=wp.float32),n:wp.array(dtype=wp.float32),out:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    out[i]=_ds_v79(p[i],n[i],wp.float64(-1.6094379124341005),wp.float64(-1.6094379124341005))

@pytest.mark.parametrize('counts', [
    [(1,1),(1,2),(2,1),(2,2),(3,2),(2,3),(20,21),(21,20),(0,0),(0,1)],
    [(100,101),(101,100),(512,513),(1024,1024),(65535,65534),(65534,65535)],
])
def test_ds_fp32_symmetric_matches_authoritative_fp64_reference(counts):
    p=np.array([x for x,_ in counts],dtype=np.float32)
    n=np.array([x for _,x in counts],dtype=np.float32)
    arr=wp.zeros(len(counts),dtype=wp.vec3,device='cpu')
    wp.launch(_run_symmetric_ds,len(counts),[wp.array(p,device='cpu'),wp.array(n,device='cpu'),arr],device='cpu')
    output=arr.numpy()
    l=-1.6094379124341005
    def exact(p,n):
        if p+n<=0:return [0,0,1]
        a=p*l;b=n*l
        if a>=b:pa=1.;pb=np.exp(b-a);pu=np.exp(max(-80.,b))
        else:pa=np.exp(a-b);pb=1.;pu=np.exp(max(-80.,a))
        mt=pb*(-np.expm1(a)) if p>0 else 0.
        me=pa*(-np.expm1(b)) if n>0 else 0.
        z=max(1e-20,mt+me+pu)
        return [mt/z,me/z,pu/z]
    target=np.asarray([exact(float(a),float(b)) for a,b in counts],dtype=np.float32)
    np.testing.assert_allclose(output,target,atol=2e-6,rtol=1e-6)
    assert np.all(np.isfinite(output))


def test_ds_symmetric_f32_branch_is_explicit_and_leaves_asymmetric_reference():
    from pathlib import Path
    src=(Path(__file__).resolve().parents[1]/'research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py').read_text()
    assert 'if logmf == logme:' in src
    assert 'delta = (n - p) * logm' in src
    assert 'a64=wp.float64(p)*logmf' in src  # asymmetric fallback is not silently changed
