"""New RED/GREEN V395 correctness tests for CUDA scope, 3RF action and KPI metadata."""
from contextlib import contextmanager
import inspect
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def _world():
    return make_one_hop_world_v365(envs=1,seed=44,device='cpu',
        hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=True,horizon=12)


def test_e07_observation_and_alive_reader_own_warp_stream_scope():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    env=WarpOneHopZeroSyncAdapter(num_envs=1,seed=44,device='cpu',horizon=12,
                                  learned_ack_power_v392=True)
    n=[0]
    orig=env._warp_scope
    @contextmanager
    def scope():
        n[0]+=1
        with orig():yield
    env._warp_scope=scope
    env._read_obs()
    assert n[0]>=1,'_read_obs must acquire current PyTorch/Warp stream itself'
    n[0]=0
    env._read_alive_direct()
    assert n[0]>=1,'_read_alive_direct must acquire current PyTorch/Warp stream itself'


def test_c05_3rf_atomic_api_rejects_invalid_without_mutating_any_power_setting():
    w=_world()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    valid=torch.full((1,6),.05,dtype=torch.float32)
    invalid=torch.full((1,6),.5,dtype=torch.float32)
    arrays=('hello_power_setting','data_power_setting','ack_power_setting_v392')
    before={key:w.network.data[key].numpy().copy() for key in arrays}
    with pytest.raises(ValueError,match='DATA|power|Power'):
        w.step_radio_power(xy,dest,valid,invalid,ack_power_w=valid,strict=True)
    for key in arrays:np.testing.assert_array_equal(w.network.data[key].numpy(),before[key],err_msg=key)
    invalid_ack=torch.full((1,6),.101,dtype=torch.float32)
    with pytest.raises(ValueError,match='ACK'):
        w.step_radio_power(xy,dest,valid,valid,ack_power_w=invalid_ack,strict=True)
    for key in arrays:np.testing.assert_array_equal(w.network.data[key].numpy(),before[key],err_msg=key)


def test_c05_single_valid_step_commits_three_heads_with_same_eps():
    w=_world()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    near_cap=torch.full((1,6),.10000003,dtype=torch.float32)
    ack=torch.full((1,6),.0625,dtype=torch.float32)
    w.step_radio_power(xy,dest,near_cap,near_cap,ack_power_w=ack,strict=True)
    net=w.network.data
    np.testing.assert_allclose(net['ack_power_setting_v392'].numpy()[0,:6],.0625,atol=1e-7)
    assert float(net['hello_power_setting'].numpy()[0,:6].max())<=.10000001
    assert float(net['data_power_setting'].numpy()[0,:6].max())<=.10000001


def test_e14_v395_91d_learned_three_power_not_rejected_by_v376_legacy_obs():
    from scripts.gpu.local_power_obs_v376 import prune_fixed_radio_obs_v376,actor_obs_dim_v376
    obs=torch.ones((1,6,91),dtype=torch.float32)
    assert actor_obs_dim_v376(91,'learned_both')==91
    torch.testing.assert_close(prune_fixed_radio_obs_v376(obs,'learned_both',strict=False),obs)
    with pytest.raises(ValueError,match='ACK|fixed'):
        actor_obs_dim_v376(91,'fixed_both_learn_route')


def test_e15_world_checkpoint_load_never_copies_existing_gpu_array_to_host_for_dtype():
    from scripts.gpu.one_hop_world_v365 import OneHopWorldV365
    src=inspect.getsource(OneHopWorldV365.load_state_dict)
    assert 'dst.numpy().dtype' not in src
    from scripts.gpu.one_hop_state_validation_v416 import validate_one_hop_state_v416
    validation=inspect.getsource(validate_one_hop_state_v416)
    assert 'validate_one_hop_state_v416' in src
    assert 'dst.numpy().dtype' not in validation
    assert 'wp.dtype_to_numpy(dst.dtype)' in validation
    assert 'torch.uint64' in src  # unsupported Warp<->Torch view uses checkpoint HOST upload only


def test_e14_runtime_neighbor82_does_not_silently_enable_cpu_dynamic_phy(monkeypatch):
    monkeypatch.setenv('UAV_V330_DYNAMIC_PHY_CPU','1')
    with pytest.raises(ValueError,match='dynamic|PHY|Neighbor82'):
        _world()


def test_e15_eval_does_not_compute_discarded_neighbor82_snapshot():
    from baselines_clean.unified_e2e_train_eval_2xt4 import evaluate_vectorized
    s=inspect.getsource(evaluate_vectorized)
    assert '_snapshot = neighbor82_snapshot_before_reset_v388(' not in s


def test_e14_pilot_metrics_use_effective_rf_cap_not_legacy_half_watt():
    from scripts.gpu.one_hop_final_metrics_v392 import build_final_one_hop_metrics_v392
    s=inspect.getsource(build_final_one_hop_metrics_v392)
    assert "'power_max_w':max_learned_power_w" in s


def test_existing_kpi_contract_is_separate_per_step_and_after_motion():
    from baselines_clean.unified_e2e_train_eval_2xt4 import compute_v395_step_kpis
    t=lambda x:torch.tensor(x,dtype=torch.float32)
    k=compute_v395_step_kpis(pre_battery=t([[100,99]]),post_battery=t([[0,96]]),
        retirement_writeoff=t([[90,0]]),violations=torch.tensor([[0,0,1]],dtype=torch.int32),
        alive_after=torch.tensor([[0,1]],dtype=torch.bool))
    assert k['collision'].item()==0
    assert k['out_of_bounds'].item()==1
    assert k['energy_j'].item()==13
    assert k['retirement_writeoff_j'].item()==90
    assert k['alive_count'].item()==1


def test_e07_stream_transition_establishes_gpu_dependency_without_host_wait():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    from baselines_clean.warp_torch_stream_scope_v414 import adapter_stream_scope_v414
    source=inspect.getsource(adapter_stream_scope_v414)
    assert 'current.wait_stream(previous)' in source
    assert 'sync_exit=False' in source


def test_e15_direct_world_radio_default_strict_auto_by_device():
    from scripts.gpu.one_hop_world_v365 import OneHopWorldV365,hop_observation95_v365
    from scripts.gpu.data_power_world_v343 import DataPowerWorldV343
    assert inspect.signature(OneHopWorldV365.step_radio_power).parameters['strict'].default is None
    assert inspect.signature(OneHopWorldV365.set_ack_power_v392).parameters['strict'].default is None
    assert inspect.signature(DataPowerWorldV343.step_radio_power).parameters['strict'].default is None
    assert inspect.signature(hop_observation95_v365).parameters['strict_host_checks'].default is None
    # CUDA should use strict=False by default to avoid bool(...all()) host reads;
    # on CPU, default remains strict=True to catch unsafe commands.
    w=_world()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    h=torch.full((1,6),float('nan'),dtype=torch.float32)
    p=torch.full((1,6),.05,dtype=torch.float32)
    with pytest.raises(ValueError,match='finite'):
        w.step_radio_power(xy,dest,h,p,ack_power_w=p)
