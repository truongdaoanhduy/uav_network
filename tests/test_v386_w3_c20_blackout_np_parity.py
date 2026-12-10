"""W3-C20: off-map Manhattan blackout must not be clamped into map edge."""
import numpy as np
import warp as wp
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67,compute_channel_gain_v67_np


def test_numpy_off_map_manhattan_blackout_matches_warp():
    p=np.array([[[-12.,25.,50.],[125.,125.,50.]]],dtype=np.float32)
    alive=np.ones((1,2),dtype=np.uint8)
    b=np.zeros((0,4),dtype=np.float32)
    blackout=np.array([[0,0]],dtype=np.int32)
    np_g=compute_channel_gain_v67_np(p,b,blackout,0,20,50.,alive,obstacle_model='binary_nlos',blackout_shape='manhattan')
    g=wp.zeros((1,2,2),dtype=wp.float32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(1,2),inputs=[
        wp.array(p,dtype=wp.float32,device='cpu'),wp.array(alive,dtype=wp.uint8,device='cpu'),
        wp.array(b,dtype=wp.float32,device='cpu'),wp.array(blackout,dtype=wp.int32,device='cpu'),
        g,2,0,1,0,20,50.,0,12.,0,0,0],device='cpu')
    w=g.numpy()
    assert w[0,0,1]>0
    assert np_g[0,0,1]==w[0,0,1],(np_g.tolist(),w.tolist())
