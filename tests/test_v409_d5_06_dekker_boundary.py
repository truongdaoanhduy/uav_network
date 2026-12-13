"""V409 D5-06 FP32 Dekker squared-length predicates vs FP64 reference near exact boundaries."""
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.random_scene_v230 import (
    _sqsum_le_fp32_v409,_sep_sq_le_fp32_v409)
@wp.kernel
def cmp_geometry_v409(v:wp.array2d(dtype=wp.float32),out:wp.array2d(dtype=wp.int32)):
    i=wp.tid()
    out[i,0]=_sqsum_le_fp32_v409(v[i,0],v[i,1],40000.0)
    out[i,1]=_sep_sq_le_fp32_v409(v[i,0],v[i,1],v[i,2],v[i,3],2500.0)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d5_06_compensated_fp32_geometry_matches_fp64_on_boundary_fuzz(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    n=16384
    rng=np.random.default_rng(4421)
    arr=np.zeros((n,4),dtype=np.float32)
    # Radius ~200m, precision stepping around 2^-17 m.
    angle=rng.uniform(.05,1.48,n)
    rad=200.0+rng.uniform(-.00025,.00025,n)
    arr[:,0]=(rad*np.cos(angle)).astype(np.float32)
    arr[:,1]=(rad*np.sin(angle)).astype(np.float32)
    # Difference 50m near threshold, coordinates inside map.
    angle2=rng.uniform(0,2*np.pi,n)
    dist=50.0+rng.uniform(-.00003,.00003,n)
    arr[:,2]=arr[:,0]-(dist*np.cos(angle2)).astype(np.float32)
    arr[:,3]=arr[:,1]-(dist*np.sin(angle2)).astype(np.float32)
    out=wp.zeros((n,2),dtype=wp.int32,device=device)
    wp.launch(cmp_geometry_v409,n,[wp.array(arr,device=device),out],device=device)
    got=out.numpy()
    a=arr.astype(np.float64)
    want0=((a[:,0]**2+a[:,1]**2)<=40000.).astype(np.int32)
    want1=(((a[:,0]-a[:,2])**2+(a[:,1]-a[:,3])**2)<=2500.).astype(np.int32)
    np.testing.assert_array_equal(got[:,0],want0)
    np.testing.assert_array_equal(got[:,1],want1)
