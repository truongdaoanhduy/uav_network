"""D3-08: malformed nonfinite belief evidence cannot poison 3-simplex DS mass."""
import math
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _ds_sym_fp32_v404
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79

@wp.kernel
def _probe_nonfinite_ds(inp:wp.array2d(dtype=wp.float32),
                        out32:wp.array2d(dtype=wp.float32),
                        outlegacy:wp.array2d(dtype=wp.float32)):
    i=wp.tid()
    p=inp[i,0];n=inp[i,1]
    a=_ds_sym_fp32_v404(p,n,-0.22314355)
    b=_ds_v79(p,n,wp.float64(-0.2231435513),wp.float64(-0.2231435513))
    for k in range(3):
        out32[i,k]=a[k]
        outlegacy[i,k]=b[k]

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_ds_nonfinite_counts_yield_vacuous_mass(device):
    if device.startswith("cuda") and not wp.is_cuda_available():pytest.skip("Vast only")
    data=np.array([[np.inf,np.inf],[np.inf,1.],[1.,np.inf],
                   [np.nan,1.],[-np.inf,1.],[1.,0.]],dtype=np.float32)
    a=wp.zeros((len(data),3),dtype=wp.float32,device=device)
    b=wp.zeros_like(a)
    wp.launch(_probe_nonfinite_ds,len(data),[wp.array(data,device=device),a,b],device=device)
    for out in (a.numpy(),b.numpy()):
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out[:5],
              np.tile(np.array([0.,0.,1.],np.float32),(5,1)))
        np.testing.assert_allclose(out[5].sum(),1.,atol=1e-6)
