"""Exact adversarial FP32 reverse-ray reciprocal channel for modes 0..4."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67


@pytest.mark.parametrize('model',[0,1,2,3,4])
def test_rect_obstacle_corner_reverse_ray_reciprocity(model):
    p=np.array([[[468.735382,516.205750,72.086792],
                 [491.463837,479.375305,77.964729]]],dtype=np.float32)
    b=np.array([[500.,500.,20.,-20.,75.]],dtype=np.float32)
    alive=wp.array(np.ones((1,2),dtype=np.uint8),dtype=wp.uint8,device='cpu')
    gain=wp.zeros((1,2,2),dtype=wp.float32,device='cpu')
    empty=wp.zeros((1,3),dtype=wp.int32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(1,2),inputs=[
        wp.array(p,dtype=wp.float32,device='cpu'),alive,
        wp.array(b,dtype=wp.float32,device='cpu'),empty,gain,
        2,1,0,0,20,50.,model,12.,1,0,0],device='cpu')
    g=gain.numpy()[0]
    assert g[0,1]==g[1,0],f'mode={model} gain forward={g[0,1]} backward={g[1,0]}'
