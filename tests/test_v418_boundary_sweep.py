"""Boundary starts cannot tunnel through a building or penalize a clean exit."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('center',[500.,900.])
@pytest.mark.parametrize('start,end,expected',[
    ((-10.,-10.),(12.,12.),1),
    ((-10.,0.),(12.,0.),1),
    ((-10.,0.),(-12.,0.),0),
    ((-10.,-10.),(12.,-10.),0),
    ((0.,0.),(12.,0.),0)])
def test_boundary_start_crossing_uses_open_interior(device,center,start,end,expected):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('requires CUDA')
    pos=np.zeros((1,6,3),np.float32);prev=np.zeros((1,6,2),np.float32)
    pos[0,0,:2]=np.array(end)+center;prev[0,0]=np.array(start)+center
    bat=np.array([[1000.,0.,0.,0.,0.,0.]],np.float32)
    reward=wp.zeros(1,dtype=wp.float32,device=device)
    counts=wp.zeros((1,3),dtype=wp.int32,device=device)
    wp.launch(_extra_swept_penalty_v306,1,[
        wp.array(pos,device=device),wp.array(prev,device=device),wp.array(bat,device=device),
        wp.array(np.array([[center,center,10.,-10.]],np.float32),device=device),1,0,50.,
        reward,wp.zeros((1,8),dtype=wp.float32,device=device),
        wp.zeros(1,dtype=wp.uint8,device=device),counts,
        wp.zeros(1,dtype=wp.uint8,device=device),30.],device=device)
    assert int(counts.numpy()[0,0])==expected
    assert float(reward.numpy()[0])==-30.*expected
