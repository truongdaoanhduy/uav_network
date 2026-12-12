"""Swept collision extension retains Zhang's binary indicator per UAV."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306

@pytest.mark.parametrize("endpoint_pair",[False,True])
def test_three_agents_crossing_same_point_count_three_not_six(endpoint_pair):
    # Ends are separated, but all three trajectories pass through the origin
    # at t=0.5. Endpoint collisions therefore contribute no existing charge.
    p=np.array([[[100.,0.,100.],[-50.,86.60254,100.],[-50.,-86.60254,100.],
                 [1000.,1000.,100.],[1200.,1000.,100.],[1400.,1000.,100.]]],np.float32)
    v=np.zeros_like(p);v[0,:3,:2]=2*p[0,:3,:2]
    if endpoint_pair:
        p[0,:3,:2]=[[0.,0.],[1.,0.],[100.,0.]]
        v[0,:3,:2]=[[0.,0.],[0.,0.],[200.,0.]]
    # V306 now accepts previous XY coordinates, not velocities.  Construct
    # the exact previous positions from the original displacement fixture.
    prev=p.copy()
    prev[:,:,:2] -= v[:,:,:2]
    b=wp.array(np.array([[1,1,1,0,0,0]],np.float32),dtype=wp.float32,device='cpu')
    reward=wp.zeros(1,dtype=wp.float32,device='cpu');comp=wp.zeros((1,5),dtype=wp.float32,device='cpu')
    counts=wp.zeros((1,3),dtype=wp.int32,device='cpu');reason=wp.zeros(1,dtype=wp.uint8,device='cpu');blocked=wp.zeros_like(reason)
    if endpoint_pair:
        initial=np.zeros((1,3),np.int32);initial[0,1]=2;counts.assign(initial)
        reward.fill_(-60.)
    # D5: The V306 swept kernel has 13 arguments, no dt_s (the old
    # fixture passed one extra float before reward). Preserve all assertions.
    wp.launch(_extra_swept_penalty_v306,1,inputs=[wp.array(p,dtype=wp.float32,device='cpu'),wp.array(prev,dtype=wp.float32,device='cpu'),b,wp.zeros((1,5),dtype=wp.float32,device='cpu'),0,0,10.,reward,comp,reason,counts,blocked,30.],device='cpu')
    assert counts.numpy()[0,1]==3,counts.numpy()
    assert reward.numpy()[0]==-90.
