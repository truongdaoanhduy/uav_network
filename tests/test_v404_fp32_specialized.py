"""V404 FP32 symmetric DS (production m_f=m_e), old FP64 fallback differential."""
import math
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import HAS_WARP
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79
from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _ds_sym_fp32_v404

@wp.kernel
def _d5_fp32_compare(x:wp.array2d(dtype=wp.float32),
                     newer:wp.array2d(dtype=wp.float32),
                     legacy:wp.array2d(dtype=wp.float32),logm:float,logm64:wp.float64):
    i=wp.tid()
    p=x[i,0];n=x[i,1]
    a=_ds_sym_fp32_v404(p,n,logm)
    b=_ds_v79(p,n,logm64,logm64)
    for k in range(3):
        newer[i,k]=a[k]
        legacy[i,k]=b[k]

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d5_03_symmetric_ds_mass_matches_old_f64_kernel(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('Vast CUDA only')
    rng=np.random.default_rng(44)
    x=rng.integers(0,65536,size=(4096,2),dtype=np.int32).astype(np.float32)
    x[0]=[0.,0.];x[1]=[65535.,65535.];x[2]=[1.,0.]
    x[3]=[0.,1.];x[4]=[1.,1.];x[5]=[65535.,2.]
    out=wp.zeros((len(x),3),dtype=wp.float32,device=device)
    old=wp.zeros_like(out)
    logm=math.log(.8)
    wp.launch(_d5_fp32_compare,len(x),[wp.array(x,device=device),out,old,logm,logm],device=device)
    n=out.numpy();o=old.numpy()
    assert np.isfinite(n).all()
    assert (n>=0.).all()
    np.testing.assert_allclose(n.sum(axis=1),np.ones(len(x)),rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(n,o,rtol=1e-6,atol=1e-6)
