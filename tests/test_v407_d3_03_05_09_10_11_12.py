"""V407 Domain3 regression: GCS cache, Xue dwell units, PHY blackout and contract."""
import inspect
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.state_v67 import ST_WAIT_ACK, NEVER_US
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.blackout_ack_wait_v399 import suspend_ack_wait_v399
@wp.kernel
def _d3_11_release_wait(s:NetworkBuffersV67,d:SimDimsV67):
    suspend_ack_wait_v399(s.active_slot,s.deadline,s.next_hop,s.q_used,s.retries,s.state,s.tx_pkt_id,s.wait_ack_deadline,s.wait_ack_nh,s.wait_ack_pid,d,0,0)

def world(device='cpu',**kwargs):
    return make_one_hop_world_v365(envs=1,seed=44,device=device,
        neighbor82_v377=True,hello_frame_bytes=82,**kwargs)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d3_05_fp32_single_gcs_cache_launch(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    w=world(device=device)
    spy=[]
    original=w._launch
    def recording(kernel,*args,**kw):
        spy.append(kernel.__name__)
        return original(kernel,*args,**kw)
    w._launch=recording
    xy=wp.zeros((1,6,2),dtype=wp.float32,device=device)
    dst=wp.zeros((1,6),dtype=wp.int32,device=device)
    power=torch.full((1,6),.075,dtype=torch.float32,device=device)
    w.step_radio_power(xy,dst,power,power,ack_power_w=power)
    assert spy.count('prepare_gcs_ds_cache_v407')==1,spy
    assert spy.count('_reward_fp32_v404')==1,spy
    assert spy.count('_compute_zhang_reward_fp32_v404')==1,spy
    assert '_reward_v79' not in spy
    assert '_gcs_info' not in str(spy)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d3_11_blackout_ack_clears_stale_packet_identity(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    w=world(device=device)
    n=w.network.data
    wp.to_torch(n['state'])[0,0]=ST_WAIT_ACK
    wp.to_torch(n['wait_ack_deadline'])[0,0]=10000
    wp.to_torch(n['tx_pkt_id'])[0,0]=777
    wp.to_torch(n['next_hop'])[0,0]=4
    wp.launch(_d3_11_release_wait,dim=1,inputs=[w.network.state,w.network.dims],device=device)
    assert n['tx_pkt_id'].numpy()[0,0]==-1
    assert n['next_hop'].numpy()[0,0]==-1
    assert n['wait_ack_deadline'].numpy()[0,0]==NEVER_US

def test_d3_12_blackout_age_step_to_seconds():
    from zhang_xue.gpu.kernels.blackout_aoi_v395 import update_blackout_aoi_timed_v413
    w=world()
    b=w.buffers
    box=w.blackout_wp.numpy()[0]
    pos=b['positions'].numpy()
    pos[0,0,0]=(float(box[0])+.5)*50.
    pos[0,0,1]=(float(box[1])+.5)*50.
    b['positions'].assign(pos)
    b['blackout_aoi_steps'].zero_()
    b['blackout_staleness_norm'].zero_()
    b['failed'].zero_()
    b['step_blocked'].zero_()
    w._launch(update_blackout_aoi_timed_v413,(1,6),[
        b['positions'],b['blackout_aoi_steps'],b['blackout_staleness_norm'],
        b['battery'],w.blackout_wp,len(w.blackouts),int(w.blackout_r),
        int(w.bo_stride),int(w.params.blackout_shape_id),b['step_blocked'],
        b['failed'],20.0,0.5])
    assert b['blackout_aoi_steps'].numpy()[0,0]==1
    assert b['blackout_staleness_norm'].numpy()[0,0]==pytest.approx(0.025,abs=1e-6)

def test_d3_09_no_asymmetric_or_xue_80_floor():
    from zhang_xue.gpu.kernels import mission_v79_ds
    s=inspect.getsource(mission_v79_ds)
    assert 'wp.max(-80.0,b)' not in s
    assert 'wp.max(-80.0,a)' not in s
    assert 'wp.max(-80.0,logmass)' not in s

def test_d3_10_neighbor82_strict_default_and_explicit_legacy():
    a=world()
    b=world(c3_gates_cognition_v401=False)
    assert a.params.c3_gates_cognition_v401 is True
    assert a.params.enable_tp_unlatch is True
    assert b.params.c3_gates_cognition_v401 is False
    assert b.params.enable_tp_unlatch is False

def test_d3_03_runners_freeze_when_non_strict_only():
    from baselines_clean import unified_e2e_train_eval_2xt4 as m
    src=inspect.getsource(m.WarpOneHopZeroSyncAdapter._step_impl)
    assert 'freeze_confirmed_targets_v401=bool(self.world.params.zhang_once_per_cell_v387)' in src
    assert "self.reward_mode == 'gcs_c3_strict_v401'" in src
    from scripts.gpu import train_one_hop_power_v365 as t
    s=inspect.getsource(t)
    assert 'freeze_confirmed_targets_v401=bool(world.params.zhang_once_per_cell_v387)' in s
