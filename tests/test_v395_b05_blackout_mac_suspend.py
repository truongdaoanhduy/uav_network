"""B-05: Xue blackout forbids new Neighbor82 RF frame TX, retaining battery alive."""
import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def _blackout_world():
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,learned_ack_power_v392=True,horizon=12)
    # Make a controlled circle_m blackout cover all initial radio nodes,
    # including GCS. The same PHY masking is used in normal scene sampling.
    w.blackout_wp.assign(np.array([[0,0,5000],[0,0,5000],[0,0,5000]],dtype=np.int32))
    w._update_phy()
    n=w.network.data
    assert np.all(n['radio_alive'].numpy()==1)
    assert np.all(n['gain'].numpy()==0)
    return w


def _one_idle_action(w):
    z=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    d=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.05,dtype=torch.float32)
    return w.step_radio_power(z,d,p,p,ack_power_w=p)


def test_b05_neighbor82_blackout_blocks_hello_generation_and_tx_airtime():
    w=_blackout_world()
    n=w.network.data
    old_hello=int(n['stats_control_generated_v312'].numpy()[0])
    for _ in range(2):
        _one_idle_action(w)
        assert int(n['tx_airtime'].numpy()[0,:6].sum())==0
        assert int(n['stats_control_generated_v312'].numpy()[0])==old_hello
        assert np.all(n['radio_alive'].numpy()[0,:6]==1)
        assert np.all(n['radio_in_blackout_v396'].numpy()[0,:6]==1)


def test_b05_blackout_exit_reenables_hello_without_losing_battery_liveness():
    w=_blackout_world()
    n=w.network.data
    _one_idle_action(w)
    before=int(n['stats_control_generated_v312'].numpy()[0])
    w.blackout_wp.assign(np.array([[19,19,1],[19,19,1],[19,19,1]],dtype=np.int32))
    w._update_phy()
    assert not n['radio_in_blackout_v396'].numpy()[0,:6].any()
    _one_idle_action(w)
    assert int(n['stats_control_generated_v312'].numpy()[0])>before
    assert np.all(n['radio_alive'].numpy()[0,:6]==1)


def test_b05_pending_and_queued_data_preserve_ttl_during_blackout():
    w=_blackout_world()
    n=w.network.data
    start_now=int(n['now'].numpy()[0])
    # Seed a realistic pending entry and a queued DATA slot, both due within
    # the blackout tick; they must not expire before communication resumes.
    pending=np.zeros_like(n['pending_valid'].numpy())
    pending[0,0,0]=1
    n['pending_valid'].assign(pending)
    pexpiry=n['pending_expiry'].numpy().copy();pexpiry[0,0,0]=start_now+500_000
    n['pending_expiry'].assign(pexpiry)
    qused=n['q_used'].numpy().copy();qused[0,0,0]=1;n['q_used'].assign(qused)
    qcount=n['q_count'].numpy().copy();qcount[0,0]=1;n['q_count'].assign(qcount)
    qexpiry=n['q_expiry'].numpy().copy();qexpiry[0,0,0]=start_now+500_000
    n['q_expiry'].assign(qexpiry)
    _one_idle_action(w)
    assert not n['overflow'].numpy().any()
    assert int(n['pending_valid'].numpy()[0,0,0])==1
    assert int(n['pending_expiry'].numpy()[0,0,0])>=start_now+1_500_000
    assert int(n['q_expiry'].numpy()[0,0,0])>=start_now+1_500_000
