"""Track1 2+1 adjudication: reproduce in actual V394 CPU path before fixing."""
import inspect
import numpy as np
import pytest
import torch
import warp as wp


def test_t1_d5_17_ack_flag_ready_before_parent_preflight(monkeypatch):
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
    original=WarpParallelMissionV80._configure_before_initial_reset
    observed=[]
    def check(self):
        observed.append(int(self.network.dims.ack_power_control_v392))
        return original(self)
    monkeypatch.setattr(WarpParallelMissionV80,'_configure_before_initial_reset',check)
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=True)
    assert observed and observed[0]==1, f'learned ACK activated after preflight: {observed}'
    assert int(w.network.dims.ack_power_control_v392)==1


def test_t1_d5_07_legacy_uq88_respects_zhang_max():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from tests.test_v394_domain2_fixes import _probe_d2_fuse
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cpu',aoi_ewma=False)
    gen=wp.to_torch(net.state.ledger_gen); pos=wp.to_torch(net.state.ledger_pos)
    gen[0,6,0,7]=40;gen[0,6,1,7]=40
    pos[0,6,0,7]=256;pos[0,6,1,7]=256
    out=wp.zeros(3,dtype=wp.float32,device='cpu')
    wp.launch(_probe_d2_fuse,1,[net.state,out,6,7,40,0.02,0,1],device='cpu')
    maximum=out.numpy().copy()
    wp.launch(_probe_d2_fuse,1,[net.state,out,6,7,40,0.02,0,0],device='cpu')
    summed=out.numpy().copy()
    assert maximum[0]<summed[0],(maximum,summed)
    assert maximum[0]==pytest.approx(.80,abs=.003)
    assert summed[0]==pytest.approx(.96,abs=.003)


def test_t1_d5_01_normalized_gpu_device_and_replay_device_contract():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    assert 'world_device' in inspect.signature(run_one_hop_cpu_v365).parameters
    from uav_network.algorithms.core.one_hop_replay_v383 import JointTensorReplayV383
    assert 'device' in inspect.signature(JointTensorReplayV383).parameters


def test_t1_d5_02_terminal_worlds_batched_snapshot_not_per_world():
    from scripts.gpu.one_hop_episode_metrics_v383 import capture_completed_episodes,new_episode_state
    class Buf:
        def __init__(self,ary):self.ary=np.asarray(ary);self.calls=0
        def numpy(self):self.calls+=1;return self.ary
    class World:pass
    w=World(); n=4
    w.buffers={
        'done':Buf(np.ones(n,dtype=np.uint8)),
        'truth':Buf(np.ones((n,2),dtype=np.uint8)),
        'gcs_tp':Buf(np.ones((n,2),dtype=np.uint8)),
        'gcs_fp_ever':Buf(np.zeros((n,2),dtype=np.uint8)),
        'episode_id':Buf(np.ones(n,dtype=np.int32)),
        'episode_step':Buf(np.ones(n,dtype=np.int32)),
        'termination_reason':Buf(np.zeros(n,dtype=np.int32)),
        'terminated':Buf(np.ones(n,dtype=np.uint8)),
        'truncated':Buf(np.zeros(n,dtype=np.uint8)),
    }
    st=new_episode_state(n);capture_completed_episodes(w,torch.ones(n),st)
    assert st['episodes']==n
    assert max(v.calls for v in w.buffers.values())<=1,{k:v.calls for k,v in w.buffers.items()}


def test_t1_d5_11_env_flags_frozen_at_init_and_manifest_consistent(monkeypatch):
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.effective_runtime_manifest_v378 import make_effective_manifest_v378
    for key in ('UAV_V215_DISK_MODE','UAV_V215_DISK_PENALTY_WEIGHT',
                'UAV_V215_DISK_PENALTY_SQUARED','UAV_V218_ACCEL_MODE'):
        monkeypatch.delenv(key,raising=False)
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    assert w._motion_ablation_v80['disk_mode']==0
    monkeypatch.setenv('UAV_V215_DISK_MODE','garbage')
    monkeypatch.setenv('UAV_V218_ACCEL_MODE','invalid')
    assert w._motion_ablation_v80['env_snapshot']['UAV_V215_DISK_MODE']=='0'
    man=make_effective_manifest_v378(w,run_settings={'hello_frame_bytes':82},actor_obs_dim=95)
    assert man['resolved_semantics']['motion_ablation_env']['UAV_V215_DISK_MODE']=='0'
    with pytest.raises(ValueError,match='UAV_V215_DISK_MODE'):
        make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)


def test_t1_d1_03_v330_explicit_cuda_optin_is_required_no_gpu_execution():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    p=GPUWorldV80Params(device='cuda:0',source_dynamic_phy_v330=True,
        zhang_force_action=True,zhang_reward_no_shield=True,
        routing_profile='dsdv',obstacle_model='uavnetsim_a2a',
        cw_inclusive_upper=0,enable_strongest_capture=True,source_multichannel=True)
    with pytest.raises(ValueError,match='allow_unverified_cuda_v330'):
        p.validate()
    from dataclasses import replace
    opt=replace(p,allow_unverified_cuda_v330=True)
    opt.validate()  # Only config acceptance; no CUDA driver = never instantiate.
    assert opt.device=='cuda:0'


def test_t1_d5_17_overlapping_ack_upper_bound_rejects_before_any_debit():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
    from zhang_xue.gpu.kernels.radio_energy_v383 import validate_radio_energy_v383,commit_actual_radio_v383
    from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=True)
    n=w.network
    n.data['overflow'].zero_();w.buffers['step_blocked'].zero_()
    for key in ('tx_airtime','hello_tx_airtime_us','data_tx_airtime_us','tx_union_airtime_us_v388',
                'hello_extra_energy_j','data_extra_energy_j','ack_extra_energy_j_v392'):
        n.data[key].zero_()
    wp.to_torch(w.buffers['battery']).fill_(100.)
    wp.to_torch(w.buffers['battery_comp']).zero_()
    wp.to_torch(n.data['radio_alive'])[:,:6].fill_(1)
    overflow_us=(SOURCE_PHY_ACK_CAP+1)*1_000_000
    wp.to_torch(n.data['tx_airtime'])[0,0]=overflow_us
    battery_before=w.buffers['battery'].numpy().copy()
    w._launch(validate_radio_energy_v383,(w.envs,6),[
        n.state,n.dims,w.buffers['battery'],w.buffers['step_blocked'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j'],
        1.0,float(w.pa_dc_w),float(w.params.radio_idle_power_w_v345),
        float(w.params.radio_rx_power_w_v345)])
    w._launch(reject_mac_overflow_v248,w.envs,[n.data['overflow'],w.buffers['step_blocked'],
                                               w.buffers['failed'],w.buffers['safety_reason']])
    w._launch(commit_actual_radio_v383,(w.envs,6),[
        n.state,n.dims,w.buffers['battery'],w.buffers['battery_comp'],
        w.buffers['step_blocked'],w.buffers['step_radio_energy_j'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j']])
    assert int(n.data['overflow'].numpy()[0])==1
    np.testing.assert_array_equal(battery_before,w.buffers['battery'].numpy())


def test_t1_d5_01_gpu_without_driver_rejected_before_world_creation():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    from scripts.gpu.one_hop_action_units_v383 import resolve_torch_device_v395
    assert str(resolve_torch_device_v395('cpu'))=='cpu'
    with pytest.raises(ValueError,match='device'):
        resolve_torch_device_v395('cuda:-1','world_device')
    if torch.cuda.is_available():
        pytest.skip('This negative test requires a CPU-only host')
    with pytest.raises(RuntimeError,match='CUDA'):
        run_one_hop_cpu_v365(envs=1,steps=1,batch_size=1,
            updates_per_step=0,world_device='cuda:1',
            hello_frame_bytes=82,neighbor82_v377=True)


def test_t1_d5_02_no_completed_episodes_does_not_read_all_world_buffers():
    from scripts.gpu.one_hop_episode_metrics_v383 import capture_completed_episodes,new_episode_state
    class Buf:
        def __init__(self,arr):self.arr=np.asarray(arr);self.calls=0
        def numpy(self):self.calls+=1;return self.arr
    class W:pass
    w=W(); w.buffers={'done':Buf(np.zeros(3,dtype=np.uint8)),
                     'truth':Buf(np.ones((3,15),dtype=np.uint8))}
    state=new_episode_state(3)
    capture_completed_episodes(w,torch.ones(3),state)
    assert state['episodes']==0
    assert w.buffers['truth'].calls==0
    assert state['returns']==pytest.approx([1.,1.,1.])


def test_t1_d2_21_peer_then_mule_device_parameter_real_cpu_smoke():
    from scripts.gpu.peer_ds_evidence_v340 import run_peer_then_mule_v340
    r=run_peer_then_mule_v340(envs=1,seed=44,peer_steps=6,gcs_steps=8,device='cpu')
    assert r['device']=='cpu'
    assert r['mac_overflow_count']==0
    assert r['peer_data_deliveries']>=1
    assert r['other_uavs_holding_origin0_cells']>=1


def test_t1_d5_07_legacy_invalid_combination_still_rejected_by_public_schema():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    with pytest.raises(ValueError,match='static_raw_count'):
        GPUWorldV80Params(static_raw_count=False,zhang_max_fusion_v364=True,ds_aoi_eta=.02).validate()


def test_t1_d5_10_no_warp_import_5_named_modules():
    import subprocess,sys
    names=('scripts.gpu.one_hop_world_v365','scripts.gpu.gcs_information_gain_v387',
           'zhang_xue.gpu.kernels.events','zhang_xue.gpu.kernels.injection',
           'zhang_xue.gpu.kernels.reset')
    for mod in names:
        src=("import importlib,sys;sys.modules['warp']=None;"
             f"m=importlib.import_module('{mod}');"
             "assert m is not None")
        process=subprocess.run([sys.executable,'-c',src],capture_output=True,text=True,timeout=20)
        assert process.returncode==0,(mod,process.stdout,process.stderr)
