"""RED/GREEN: after-tick battery retirement must not erase path violations/sensing correctness."""
import numpy as np
from dataclasses import replace
import torch
import warp as wp
from tests.test_v284_zhang_penalty_no_shield import setup_world


def test_v4_c08_last_funded_movement_must_still_be_penalized_for_collision():
    w,pos,_=setup_world('cpu')
    pos[0,1,:2]=pos[0,0,:2]
    # Explicitly exercise the accepted no-preflight legacy option: active
    # Neighbor82 normally retires at preflight before any motion occurs.
    w.params=replace(w.params,energy_full_step_preflight=False)
    battery=wp.to_torch(w.buffers['battery'])
    battery[0,0]=100.
    battery[0,1]=1000.
    w.step(wp.zeros((3,6,2),dtype=wp.float32,device='cpu'),
           wp.zeros((3,6),dtype=wp.int32,device='cpu'))
    assert float(battery[0,0])==0.0
    # Both were active at the start of the executed motion. Retirement
    # after burning propulsion cannot retroactively erase the collision.
    assert int(w.buffers['zhang_violations'].numpy()[0,1])==2


def test_v4_c09_no_shield_outside_aoi_must_not_sense_interior_border_cell():
    w,pos,_=setup_world('cpu')
    pos[0,0,:2]=torch.tensor([1005.,60.])
    before=w.network.data['ledger_gen'].numpy()[0,0,0].copy()
    w.step(wp.zeros((3,6,2),dtype=wp.float32,device='cpu'),
           wp.zeros((3,6),dtype=wp.int32,device='cpu'))
    after=w.network.data['ledger_gen'].numpy()[0,0,0]
    np.testing.assert_array_equal(before,after)


def test_v4_c09_unfunded_legacy_move_cannot_sense_after_battery_retirement():
    w,pos,_=setup_world('cpu')
    w.params=replace(w.params,energy_full_step_preflight=False)
    battery=wp.to_torch(w.buffers['battery'])
    battery[0,0]=100.
    before=w.network.data['ledger_gen'].numpy()[0,0,0].copy()
    w.step(wp.zeros((3,6,2),dtype=wp.float32,device='cpu'),
           wp.zeros((3,6),dtype=wp.int32,device='cpu'))
    assert float(battery[0,0])==0.0
    after=w.network.data['ledger_gen'].numpy()[0,0,0]
    # V420 matches CPU ordering: motion may retire an unfunded legacy UAV;
    # post-motion sensing cannot consume evidence after its battery reaches zero.
    np.testing.assert_array_equal(after,before)
