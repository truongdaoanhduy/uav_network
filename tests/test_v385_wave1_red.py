"""V385 executable CPU probes: warmup limits, radio power normalization, PHY symmetry.

One sample kernel per simulated world, no mocked result strings.
"""
import math
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, hop_observation95_v365
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67


def test_v1_c09_joint_pilot_rejects_impossible_batch_before_world_creation():
    with pytest.raises(ValueError,match='batch_size exceeds'):
        run_joint_radio_cpu_v345(envs=2,steps=3,batch_size=7,updates_per_step=1,
                                 radio_idle_power_w=.2,radio_rx_power_w=.25)


def test_v5_c06_neighbor82_power_ceiling_maps_its_full_action_range():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    for val,expect in ((.025,-1.0),(.0625,0.0),(.1,1.0)):
        prior=torch.full((1,6),val)
        obs=hop_observation95_v365(w,prior,prior,max_power_w=.1)
        torch.testing.assert_close(obs[...,-10:-8],torch.full((1,6,2),expect),rtol=0,atol=3.e-6)
    outside=torch.full((1,6),.25)
    obs=hop_observation95_v365(w,outside,outside,max_power_w=.1)
    torch.testing.assert_close(obs[...,-10:-8],torch.ones(1,6,2),rtol=0,atol=3.e-6)
    with pytest.raises(ValueError,match='power'):
        hop_observation95_v365(w,outside,outside,max_power_w=.01)


def test_v3_c24_warp_phy_reciprocity_tangent_near_boundary_cpu():
    n_env=128;rn=3
    rng=np.random.default_rng(38524)
    p=np.zeros((n_env,rn,3),np.float32)
    bs=np.zeros((n_env,5),np.float32)
    for e in range(n_env):
        bx,by=rng.uniform(200,800,2)
        bs[e]=[bx,by,rng.uniform(2,45),-rng.uniform(2,45),110]
        z=rng.uniform(40,130)
        p[e,0]=[bx-rng.uniform(10,150),by+rng.normal(0,3),z]
        p[e,1]=[bx+rng.uniform(10,150),by+rng.normal(0,3),z+rng.normal(0,5)]
        p[e,2]=[bx+rng.normal(0,30),by+rng.normal(0,30),z+rng.normal(0,8)]
    alive=wp.array(np.ones((n_env,rn),np.uint8),dtype=wp.uint8,device='cpu')
    gain=wp.zeros((n_env,rn,rn),dtype=wp.float32,device='cpu')
    z=wp.zeros((1,3),dtype=wp.int32,device='cpu')
    wp.launch(compute_channel_gain_v67,dim=(n_env,rn),inputs=[
        wp.array(p,dtype=wp.float32,device='cpu'),alive,
        wp.array(bs,dtype=wp.float32,device='cpu'),z,gain,rn,1,0,0,20,50.,1,12.,1,0,2
    ],device='cpu')
    g=gain.numpy()
    assert np.array_equal(g,g.transpose(0,2,1)), 'Directed ray differs after swapping sender/receiver'
    assert np.isfinite(g).all()
