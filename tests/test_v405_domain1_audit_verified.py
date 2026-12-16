"""V405 Domain 1: 15 adjudicated V404 audit findings, RED/GREEN CPU/CUDA.

Keeps facts separated from partial work:
D1-03 dynamic flags are recorded+guarded on checkpoint, no blanket ablation ban.
D1-08 per-world Warp reset observation is masked; CUDA adapter still performs
a second full-batch compact _read_obs until zero-sync selective pipeline exists.
D1-14 CPU building layout retries are fixed; GPU reset exact-distance uses FP64
intentionally to avoid changing scene boundary outcomes.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp

from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter,_fmt_eval_optional_v405,_make_env)
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_checkpoint_v383 import world_arrays
from zhang_xue.environment.random_scene_v230 import generate_scene
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params

def world(device='cpu',*,learned=True,envs=1,**kwargs):
    return make_one_hop_world_v365(device=device,envs=envs,seed=44,
        neighbor82_v377=True,hello_frame_bytes=82,
        learned_ack_power_v392=learned,**kwargs)

def actions(device='cpu',envs=1):
    xy=wp.zeros((envs,6,2),dtype=wp.float32,device=device)
    dest=wp.zeros((envs,6),dtype=wp.int32,device=device)
    p=torch.full((envs,6),.075,dtype=torch.float32,device=device)
    return xy,dest,p

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d1_01_fp32_and_asymmetric_reward_real_step(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('GPU Vast only')
    from zhang_xue.gpu.kernels.ds_fp32_reward_v404 import _reward_fp32_v404
    from zhang_xue.gpu.kernels.mission_v79_kernels import _reward_v79
    w=world(device=device,learned=True)
    xy,dest,p=actions(device)
    original=w._launch
    seen=[]
    def record(kernel,*args,**kw):
        if kernel in (_reward_fp32_v404,_reward_v79):seen.append(kernel)
        return original(kernel,*args,**kw)
    w._launch=record
    w.step_radio_power(xy,dest,p,p,ack_power_w=p,strict=device=='cpu')
    assert seen == [_reward_fp32_v404],seen
    w.logme=w.logmf+.01
    w.step_radio_power(xy,dest,p,p,ack_power_w=p,strict=device=='cpu')
    assert seen[-1] is _reward_v79

def test_d1_02_nullable_aoi_format_both_paths(capsys):
    from baselines_clean.async_best_policy_v420 import print_async_eval
    print_async_eval(dict(train_outer_step=1,eval_return_mean=0.,eval_aoi_mean=None))
    assert 'aoi=N/A' in capsys.readouterr().out
    assert _fmt_eval_optional_v405(None)=='N/A'
    assert _fmt_eval_optional_v405(float('nan'))=='N/A'
    assert _fmt_eval_optional_v405(2.348)=='2.35'

def test_d1_03_100mw_contract_and_checkpoint_mode():
    for key in ('ack_power_w','gcs_hello_power_w'):
        with pytest.raises(ValueError,match="0.1 W"):
            world(learned=False,**{key:.5})
    w=world()
    assert w.effective_contract_report_v405['runtime_verified']
    assert len(w.effective_contract_report_v405['v405_executed_overrides'])>=18
    a=WarpOneHopZeroSyncAdapter(num_envs=1,device=torch.device('cpu'),seed=44,horizon=4)
    state=a.state_dict()
    assert state['effective_runtime_overrides_v405']['ack_power_w_v373']==.1
    a.load_state_dict(state)
    state['effective_runtime_overrides_v405']['ack_power_w_v373']=.5
    with pytest.raises(ValueError,match="runtime contract"):
        a.load_state_dict(state)

def test_d1_04_python_governance_under_500():
    from zhang_xue.gpu import mission_v79,mission_v80,mission_v79_reward_dispatch_v405
    for module in (mission_v79,mission_v80,mission_v79_reward_dispatch_v405):
        assert len(Path(module.__file__).read_text().splitlines())<=500

def test_d1_05_abi_before_mutating_overflow():
    w=world(learned=False,envs=2)
    _,d,p=actions(envs=2)
    p[0,0]=float('nan')
    with pytest.raises(ValueError,match='ABI'):
        w.step_radio_power(wp.zeros((2,6,3),dtype=wp.float32,device='cpu'),d,p,p,strict=False)
    assert not w.network.data['overflow'].numpy().any()

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d1_06_invalid_actor_preserves_three_rf(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('GPU Vast only')
    w=world(device=device,envs=2)
    xy,d,p=actions(device,2)
    wp.to_torch(xy)[0,0,0]=float('nan')
    names=('hello_power_setting','data_power_setting','ack_power_setting_v392')
    old={k:w.network.data[k].numpy().copy() for k in names}
    w.step_radio_power(xy,d,p,p,ack_power_w=p,strict=False)
    assert int(w.network.data['overflow'].numpy()[0])==1
    for k in names:
        assert np.array_equal(w.network.data[k].numpy()[0],old[k][0])

def test_d1_07_strict_two_rf_tolerance_clamp():
    w=world(learned=False)
    xy,d,p=actions()
    p[0,0]=.025-1e-7
    w.step_radio_power(xy,d,p,p,strict=True)
    assert not w.network.data['overflow'].numpy().any()
    assert float(w.network.data['data_power_setting'].numpy()[0,0])>=.025-1e-8

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d1_08_masked_reset_keeps_sibling_observation(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('GPU Vast only')
    w=world(device=device,envs=2)
    t=wp.to_torch(w.buffers['obs'])
    m=wp.to_torch(w.buffers['mask'])
    t[1].fill_(-999.0)
    m[1].fill_(7)
    done=wp.zeros(2,dtype=wp.uint8,device=device)
    done.assign(np.asarray([1,0],np.uint8))
    if device.startswith('cuda'): torch.cuda.synchronize()
    w._reset_with_device_mask(done)
    assert np.all(w.buffers['obs'].numpy()[1]==-999.0)
    assert np.all(w.buffers['mask'].numpy()[1]==7)
    assert np.isfinite(w.buffers['obs'].numpy()[0]).all()

def test_d1_09_reward_checkpoint_and_92d_2rf_failclosed():
    with pytest.raises(ValueError,match='92D'):
        WarpOneHopZeroSyncAdapter(num_envs=1,device=torch.device('cpu'),
            seed=44,horizon=5,learned_ack_power_v392=False,obs_schema_v404='v404_92d_xue_zhang')
    a=WarpOneHopZeroSyncAdapter(num_envs=1,device=torch.device('cpu'),seed=44,horizon=5)
    state=a.state_dict()
    assert state['reward_mode']=='gcs_c3_strict_v401'
    state['reward_mode']='zhang_oracle_v392'
    with pytest.raises(ValueError,match='reward_mode'):a.load_state_dict(state)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d1_10_non_strict_ack_nan_failclosed(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('GPU Vast only')
    w=world(device=device,envs=2)
    p=torch.full((2,6),.075,dtype=torch.float32,device=device)
    p[0,0]=float('nan')
    old=w.network.data['ack_power_setting_v392'].numpy().copy()
    w.set_ack_power_v392(p,strict=False)
    assert int(w.network.data['overflow'].numpy()[0])==1
    assert np.array_equal(old[0],w.network.data['ack_power_setting_v392'].numpy()[0])
    assert not np.isnan(w.network.data['ack_power_setting_v392'].numpy()).any()

def test_d1_11_legacy_fixed_ack_cli_2rf_90d():
    env=_make_env(use_warp=True,num_envs=1,obs_dim=90,cont_dim=4,disc_dim=8,
        horizon=4,device=torch.device('cpu'),seed=44)
    assert (env.obs_dim,env.cont_dim,env.disc_dim)==(90,4,8)
    with pytest.raises(ValueError):_make_env(use_warp=True,num_envs=1,obs_dim=92,
        cont_dim=4,disc_dim=8,horizon=4,device=torch.device('cpu'),seed=44)

def test_d1_12_seed_strict_before_reuse():
    a=WarpOneHopZeroSyncAdapter(num_envs=1,device=torch.device('cpu'),seed=44,horizon=5)
    for bad in (True,44.0,'44',2**31,-1):
        with pytest.raises(ValueError,match='seed'):a.reset(bad)
    assert a.reset(44).shape[0]==1

def test_d1_13_reset_scratch_not_in_sibling_state():
    w=world(envs=2)
    w.buffers['post_step_blocked'].fill_(0)
    done=wp.zeros(2,dtype=wp.uint8,device='cpu')
    done.assign(np.array([1,0],np.uint8))
    w._reset_with_device_mask(done)
    assert w.buffers['post_step_blocked'].numpy().tolist()==[0,0]
    assert w._reset_refresh_blocked_scratch.numpy().tolist()==[0,1]
    assert '_reset_refresh_blocked_scratch' not in world_arrays(w)

def test_d1_14_restart_dense_scene_and_first_attempt_parity():
    for seed in range(64):
        a,b,_=generate_scene(np.random.default_rng(seed),
            num_buildings=18,num_blackouts=3,randomize_sizes=True,
            obstacle_shape='rectangle',blackout_shape='circle_m',
            blackout_radius_min_m=100,blackout_radius_max_m=140,scene_v240=True)
        assert len(a)==18 and len(b)==3
    golden={
        0:'fa00c2567bff1c8416d750cad059a185eeeeedbb9aefbb4aba177b26ab897fee',
        1:'af47b3be51dd8a3b7cafd67651b1a4913befd548b6b6749628e700fe1563521d',
        44:'644e1274e1d507691eebd70568437ca77d76a99e3cf1ae74ec5c036fd3732dd2',
    }
    for seed,expected in golden.items():
        a,b,_=generate_scene(np.random.default_rng(seed),
            num_buildings=10,num_blackouts=3,randomize_sizes=True,
            obstacle_shape='rectangle',blackout_shape='circle_m',
            blackout_radius_min_m=100,blackout_radius_max_m=140,scene_v240=True)
        assert hashlib.sha256(repr((a,b)).encode()).hexdigest()==expected

def test_d1_15_invalid_v79_neighbor82_validation_no_attributeerror():
    p=GPUWorldV79Params(routing_profile='neighbor82',
        obstacle_model='uavnetsim_a2a',cw_inclusive_upper=0,
        enable_strongest_capture=True)
    with pytest.raises(ValueError,match='neighbor82_v377'):p.validate()
