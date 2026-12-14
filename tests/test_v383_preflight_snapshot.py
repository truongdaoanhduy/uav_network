import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

def test_uav_funded_before_mac_is_not_retired_when_radio_debit_crosses_reserve():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    b=w.buffers
    b['battery'].numpy()[0,0]=w.full_step_reserve_j+.05
    before=b['positions'].numpy()[0,0,:2].copy()
    xy=np.zeros((1,6,2),np.float32);xy[0,0,0]=1.
    w.step_radio_power(wp.array(xy,dtype=wp.float32,device='cpu'),
        wp.zeros((1,6),dtype=wp.int32,device='cpu'),torch.full((1,6),.1),torch.full((1,6),.1))
    assert b['battery'].numpy()[0,0]>0
    assert b['positions'].numpy()[0,0,0]>before[0]
    assert w.network.data['radio_alive'].numpy()[0,0]==1

def test_unfunded_reserve_is_reported_separately_from_propulsion(monkeypatch):
    import scripts.gpu.train_one_hop_power_v365 as runner
    original=runner.make_one_hop_world_v365
    def make(**kwargs):
        w=original(**kwargs)
        w.buffers['battery'].fill_(10.)
        w.buffers['battery_comp'].zero_()
        w._observe()
        return w
    monkeypatch.setattr(runner,'make_one_hop_world_v365',make)
    r=runner.run_one_hop_cpu_v365(envs=1,steps=1,seed=44,batch_size=1,
        learning_starts=0,updates_per_step=0,hello_frame_bytes=82,neighbor82_v377=True)
    assert r['energy_flight_j']==pytest.approx(0.,abs=.001)
    assert r['energy_retired_reserve_j']==pytest.approx(60.)
