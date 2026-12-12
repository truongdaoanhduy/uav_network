"""W1-C01/W2-C03: no free reward when preflight-retired or no listen occurs."""
import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386


def test_idle_exemption_requires_funded_listen_not_just_alive_before_step():
    w=make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network.data
    n['tx_airtime'].fill_(0)
    n['radio_listen_energy_j'].fill_(0)
    pre=torch.ones((2,6),dtype=torch.bool)
    assert funded_idle_baseline_v386(w,pre,.2).tolist()==[0.,0.]
    n['radio_listen_energy_j'].fill_(.12)
    out=funded_idle_baseline_v386(w,pre,.2)
    torch.testing.assert_close(out,torch.tensor([.72,.72]))
    w.buffers['preflight_retire_v383'].fill_(1)
    assert funded_idle_baseline_v386(w,pre,.2).tolist()==[0.,0.]
    w.buffers['preflight_retire_v383'].zero_()
    w.buffers['failed'].fill_(1)
    assert funded_idle_baseline_v386(w,pre,.2).tolist()==[0.,0.]
    w.buffers['failed'].zero_()
    # Neighbor82 uses the union of occupied TX intervals, not the sum
    # of airtime counters (which can overlap across sidecar ACKs).
    n['tx_union_airtime_us_v388'].fill_(1_000_000)
    n['tx_airtime'].fill_(1_000_000)
    assert funded_idle_baseline_v386(w,pre,.2).tolist()==[0.,0.]
