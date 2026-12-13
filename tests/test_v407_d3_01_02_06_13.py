"""V407 Domain 3 RED before patch / GREEN after patch, CPU-first."""
import math
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387

def world(device='cpu',**kwargs):
    return make_one_hop_world_v365(envs=1,device=device,seed=44,
        neighbor82_v377=True,hello_frame_bytes=82,**kwargs)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d3_02_two_tick_confirmation_pays_then_freezes(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('Vast CUDA only')
    w=world(device=device)
    b=w.buffers;n=w.network.data
    cid=int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
    def gain(p,ever,step):
        wp.to_torch(b['episode_step'])[0]=step
        wp.to_torch(b['gcs_tp'])[0,cid]=ever
        # V413 D3-07: a confirmed TP also has the corresponding active latch.
        wp.to_torch(b['gcs_tp_active'])[0,cid]=ever
        wp.to_torch(n['ledger_pos'])[0,6,0,cid]=p
        wp.to_torch(n['ledger_gen'])[0,6,0,cid]=step
        return float(gcs_information_gain_v387(w,freeze_confirmed_targets_v401=True)[0].item())
    g1=gain(1,0,1)
    g2=gain(2,1,2)
    g3=gain(3,1,3)
    assert g1==pytest.approx(.8,abs=2e-5)
    assert g2==pytest.approx(.16,abs=2e-5)
    assert g3==pytest.approx(0.,abs=1e-7)
    assert int(b['gcs_info_frozen_v407'].numpy()[0,cid])==1
    # reset all worlds: only episode-specific ledger clears, no stale freeze
    w.reset()
    assert int(b['gcs_info_frozen_v407'].numpy()[0,cid])==0

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d3_06_no_stale_reward_when_done(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast CUDA only')
    w=world(device=device)
    b=w.buffers
    wp.to_torch(b['done'])[0]=1
    wp.to_torch(b['reward'])[0]=100
    wp.to_torch(b['reward_components'])[0,:]=13.
    action=wp.zeros((1,6,2),dtype=wp.float32,device=device)
    dest=wp.zeros((1,6),dtype=wp.int32,device=device)
    power=torch.full((1,6),.075,dtype=torch.float32,device=device)
    w.step_radio_power(action,dest,power,power,ack_power_w=power)
    assert b['reward'].numpy()[0]==0.
    assert np.all(b['reward_components'].numpy()[0]==0.)

def test_d3_13_gcs_verified_information_is_not_rescaled():
    from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
    args=dict(mission=torch.tensor([28.],dtype=torch.float32),
        oracle_cognitive=torch.tensor([20.]),oracle_discovery=torch.tensor([8.]),
        gcs_information_gain=torch.zeros(1),peer_information_gain=torch.zeros(1),
        radio_energy_j=torch.zeros(1),mac_retry_timeouts=torch.zeros(1),
        failed=torch.zeros(1,dtype=torch.bool),radio_idle_baseline_j=torch.zeros(1),
        mode='weighted_gcs_v394',local_weight_v394=.2,gcs_weight_v394=0.,
        strict_idle_validation=True,discovery_is_gcs_verified=True,cognition_is_gcs_verified=True)
    got=compose_information_reward_v393(**args)
    assert got.item()==pytest.approx(28.)

def test_d3_01_fp32_reward_dispatch_already_in_v406():
    from zhang_xue.gpu.mission_v79_reward_dispatch_v405 import launch_reward_v405
    import inspect
    src=inspect.getsource(launch_reward_v405)
    assert '_reward_fp32_v404' in src
    from zhang_xue.gpu import mission_v80
    assert 'launch_reward_v405(self)' in inspect.getsource(mission_v80.WarpParallelMissionV80.step)
