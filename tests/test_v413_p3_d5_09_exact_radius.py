"""D5-09: compensated circle radius² as well as two position squares."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.random_scene_v230 import _sqsum_le_radius_fp32_v413

@wp.kernel
def radius_lookups(x:wp.array2d(dtype=wp.float32),
                   out:wp.array(dtype=wp.int32)):
    i=wp.tid()
    out[i]=_sqsum_le_radius_fp32_v413(x[i,0],x[i,1],x[i,2])

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_fractional_radii_compensated_matches_fp64(device):
    if device.startswith("cuda") and not wp.is_cuda_available():pytest.skip("Vast only")
    rs=np.array([199.33333,199.7,123.456,200.0001,200.0],np.float32)
    rng=np.random.default_rng(413)
    arr=[]
    for r in rs:
        for theta in rng.uniform(0.025,1.5,2048):
            x=np.float32(float(r)*np.cos(theta))
            y0=np.float32(np.sqrt(max(0.,float(r)**2-float(x)**2)))
            for y in [np.nextafter(y0,np.float32(-np.inf)),y0,np.nextafter(y0,np.float32(np.inf))]:
                arr.append((x,y,r))
    arr=np.array(arr,dtype=np.float32)
    out=wp.zeros(len(arr),dtype=wp.int32,device=device)
    wp.launch(radius_lookups,len(arr),[wp.array(arr,device=device),out],device=device)
    d=arr.astype(np.float64)
    ref=((d[:,0]*d[:,0]+d[:,1]*d[:,1]) <= d[:,2]*d[:,2]).astype(np.int32)
    np.testing.assert_array_equal(out.numpy(),ref)
