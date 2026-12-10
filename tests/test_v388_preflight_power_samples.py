"""Requested settings of a preflight-retired radio are not active samples."""
import torch
from scripts.gpu import train_one_hop_power_v365 as runner

def test_retired_before_radio_window_has_no_active_seconds_or_power_sample(monkeypatch):
    torch.set_num_threads(1);factory=runner.make_one_hop_world_v365
    def unfunded(**kw):
        w=factory(**kw);w.buffers['battery'].fill_(w.full_step_reserve_j/2.)
        return w
    monkeypatch.setattr(runner,'make_one_hop_world_v365',unfunded)
    r=runner.run_one_hop_cpu_v365(envs=1,steps=1,batch_size=1,replay_capacity=8,updates_per_step=0,hello_frame_bytes=82,neighbor82_v377=True)
    assert r['energy_retired_reserve_j']>0.
    assert r['active_uav_seconds']==0.
    assert r['power_active_samples']==0
    assert r['mean_p_hello_w'] is None and r['mean_p_data_w'] is None

def test_accumulator_multiplies_post_preflight_samples_by_seconds():
    from collections import defaultdict
    from types import SimpleNamespace
    import numpy as np
    from scripts.gpu.one_hop_energy_stats_v388 import accumulate_energy_stats_v388
    w=SimpleNamespace(params=SimpleNamespace(dt_s=.25),buffers={'positions':SimpleNamespace(numpy=lambda:np.zeros((1,6,3)))})
    ledger={k:0. for k in ('hello_j','data_j','ack_j','listen_j','flight_physical_j','drain_j','retired_j','rounding_j')}
    sums=defaultdict(float)
    accumulate_energy_stats_v388(w,sums,np.zeros((1,6)),np.zeros((1,6,2)),ledger,torch.tensor([[1,1,0,0,0,0]],dtype=torch.bool))
    assert sums['active_uav_seconds']==.5
