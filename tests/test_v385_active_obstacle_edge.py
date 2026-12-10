"""Neighbor82 obstacle 3-tuples must distinguish absent slots and closest edges."""
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332


def test_neighbor82_empty_obstacle_slots_cannot_alias_centered_real_obstacle():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    p=wp.to_torch(w.buffers['positions']);b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.;b[0,:4]=torch.tensor([200.,200.,20.,-20.])
    p[0,0,:2]=torch.tensor([200.,200.])
    obs=obstacle3_from_world_v332(w,learner_device='cpu')[0,0].reshape(10,3)
    torch.testing.assert_close(obs[0],torch.zeros(3))
    torch.testing.assert_close(obs[1:],torch.ones(9,3))


def test_neighbor82_obstacle_ranking_uses_closest_edge_not_center():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    p=wp.to_torch(w.buffers['positions']);b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.;p[0,0,:2]=torch.tensor([100.,100.])
    # Large rectangle center 80m away, near edge only 5m away.
    b[0,:4]=torch.tensor([180.,100.,75.,-30.])
    # Smaller rectangle center 40m away, nearest edge 30m.
    b[1,:4]=torch.tensor([140.,100.,10.,-10.])
    obs=obstacle3_from_world_v332(w,learner_device='cpu')[0,0].reshape(10,3)
    torch.testing.assert_close(obs[0],torch.tensor([.005,-.08,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(obs[1],torch.tensor([.03,-.04,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(obs[2:],torch.ones(8,3))


def test_old_dsdv_obstacle_padding_and_center_order_remain_frozen():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=110,neighbor82_v377=False)
    p=wp.to_torch(w.buffers['positions']);b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.;p[0,0,:2]=torch.tensor([100.,100.])
    b[0,:4]=torch.tensor([180.,100.,75.,-30.])
    b[1,:4]=torch.tensor([140.,100.,10.,-10.])
    obs=obstacle3_from_world_v332(w,learner_device='cpu')[0,0].reshape(10,3)
    torch.testing.assert_close(obs[0],torch.tensor([.03,-.04,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(obs[1],torch.tensor([.005,-.08,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(obs[2:],torch.zeros(8,3))
