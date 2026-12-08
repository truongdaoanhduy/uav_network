"""V346: Zhang 2024 Eq.(1) full-world 2D-force diagonal flight regressions.

Verifies *executed* motion through the V345 PHY/MAC/mission runtime, not just
an algebra helper. No change to the V345 dynamics, and no grid-step movement.
"""
import math

import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345


def _world():
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False,
                                    idle_power_w=0.0,rx_power_w=0.0)
    assert w.params.zhang_force_action
    assert w.params.zhang_reward_no_shield
    assert w.params.dt_s==pytest.approx(1.0)
    assert w.params.a_max_mps2==pytest.approx(8.0)
    assert w.params.v_max_mps==pytest.approx(40.0)
    # Separate peers and eliminate no-fly geometry from this *physics* check.
    wpos=wp.to_torch(w.buffers['positions'])
    wpos[0,:6,:2]=torch.tensor([[120.,120.],[320.,120.],[520.,120.],
                                [120.,420.],[320.,420.],[520.,420.]],dtype=torch.float32)
    wp.to_torch(w.buffers['velocities']).zero_()
    wp.to_torch(w.build_wp)[:,:2]=-900.0
    return w


def _step(w,fx:float,fy:float):
    # Actor action in [-1,1]^2. Only UAV0 acts, others have zero controls.
    a=torch.zeros((1,6,2),dtype=torch.float32)
    a[0,0]=torch.tensor([fx,fy])
    d=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    radio=torch.full((1,6),.1,dtype=torch.float32)
    w.step_radio_power(wp.from_torch(a),d,radio,radio)
    pos=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    vel=wp.to_torch(w.buffers['velocities'])[0,0,:2].clone()
    return pos,vel


def test_full_v345_diagonal_45deg_uses_one_vector_acceleration_budget():
    w=_world()
    initial=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    p,v=_step(w,1.,1.)
    expected=8.0/math.sqrt(2)
    torch.testing.assert_close(v,torch.tensor([expected,expected]),rtol=0,atol=2e-5)
    torch.testing.assert_close(p-initial,v,rtol=0,atol=2e-5)
    assert torch.linalg.vector_norm(v).item()==pytest.approx(8.,abs=2e-5)
    assert math.degrees(math.atan2(float(v[1]),float(v[0])))==pytest.approx(45.,abs=1e-5)
    assert not wp.to_torch(w.buffers['failed']).any()


def test_zero_force_coasts_then_opposite_diagonal_force_brakes():
    w=_world()
    p1,v1=_step(w,1.,1.)
    p2,v2=_step(w,0.,0.)
    torch.testing.assert_close(v2,v1,atol=1e-5,rtol=0)
    torch.testing.assert_close(p2-p1,v1,atol=2e-5,rtol=0)
    p3,v3=_step(w,-1.,-1.)
    torch.testing.assert_close(v3,torch.zeros(2),atol=2e-5,rtol=0)
    torch.testing.assert_close(p3,p2,atol=2e-5,rtol=0)


def test_full_v345_oblique_action_is_continuous_and_speed_clipped_by_norm():
    w=_world()
    initial=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    # A=(1,.5): F=8*(1,.5)/sqrt(1.25), angle=atan(.5)=26.565°.
    p,v=_step(w,1.,.5)
    target=torch.tensor([8/math.sqrt(1.25),4/math.sqrt(1.25)])
    torch.testing.assert_close(v,target,atol=2e-5,rtol=0)
    torch.testing.assert_close(p-initial,v,atol=2e-5,rtol=0)
    assert math.degrees(math.atan2(float(v[1]),float(v[0])))==pytest.approx(
        math.degrees(math.atan(.5)),abs=1e-4)
    # Keep heading with 39m/s in X, request northeast acceleration; the
    # resulting velocity must be projected to |v|=v_max, not each axis <=40.
    wp.to_torch(w.buffers['velocities'])[0,0,:]=torch.tensor([39.,0.])
    previous=wp.to_torch(w.buffers['positions'])[0,0,:2].clone()
    p2,v2=_step(w,1.,1.)
    expected=torch.tensor([39+8/math.sqrt(2),8/math.sqrt(2)])
    expected=expected/torch.linalg.vector_norm(expected)*40.
    torch.testing.assert_close(v2,expected,atol=4e-5,rtol=0)
    torch.testing.assert_close(p2-previous,v2,atol=4e-5,rtol=0)
    assert torch.linalg.vector_norm(v2).item()==pytest.approx(40.,abs=3e-5)


def test_zhang_diagonal_is_not_grid_eight_way_and_no_shield_intervention():
    w=_world()
    _,v=_step(w,.3,.7)
    assert v[0].item()!=pytest.approx(v[1].item())
    assert v[0]>0 and v[1]>0
    assert float(wp.to_torch(w.buffers['intervention']).sum())==pytest.approx(0.,abs=1e-6)
    assert not wp.to_torch(w.buffers['failed']).any()
