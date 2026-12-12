import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284

@pytest.mark.parametrize('cluster',[2,3,4,5,6])
def test_zhang_collision_indicator_counts_each_involved_uav_once(cluster):
    pos=np.zeros((1,7,3),np.float32);pos[:,:,:2]=500.
    bat=np.zeros((1,6),np.float32);bat[0,:cluster]=1000.
    count=wp.zeros((1,3),dtype=wp.int32,device='cpu')
    reward=wp.zeros(1,dtype=wp.float32,device='cpu')
    comp=wp.zeros((1,8),dtype=wp.float32,device='cpu')
    reason=wp.zeros(1,dtype=wp.uint8,device='cpu')
    wp.launch(_zhang_penalty_v284,dim=1,inputs=[wp.array(pos,dtype=wp.float32,device='cpu'),
        wp.array(bat,dtype=wp.float32,device='cpu'),wp.zeros((0,4),dtype=wp.float32,device='cpu'),
        0,0,50.,reward,comp,reason,count,wp.zeros(1,dtype=wp.uint8,device='cpu'),30.,20.],device='cpu')
    assert int(count.numpy()[0,1])==cluster
    assert float(reward.numpy()[0])==pytest.approx(-30.*cluster)
