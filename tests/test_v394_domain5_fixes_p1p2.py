"""Domain5 independent world/FP32/reason control regressions."""
import numpy as np
import pytest
import warp as wp


def test_d5_04_ledger_rx_age_strict_fp32():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu')
    a=net.data['ledger_rx_age_s']
    assert a.dtype==wp.float32
    v=a.numpy()
    v[0,0,0,0]=700.125
    wp.copy(a,wp.array(v,dtype=wp.float32,device='cpu'))
    assert a.numpy()[0,0,0,0]==700.125


def test_d5_16_reset_power_settings_respect_world_config():
    from dataclasses import replace
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,OneHopWorldV365
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    base=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True).params
    p=replace(base,routing_profile='neighbor82',neighbor82_v377=True,obs_schema_v2=True,
             enable_peer=True,enable_data_mule=True,decentralized_peer_select=True,
             zhang_max_fusion_v364=True, data_power_control_v343=True,
             ack_power_w_v373=.08,gcs_hello_power_w_v373=.075)
    # V412 P2: physical Neighbor82 RF max=100mW; keep non-default
    # within-cap settings to test that reset preserves real choices.
    # This fixture tests a non-default FIXED ACK level, not an ACK actor.
    w=OneHopWorldV365(p,learned_ack_power_v392=False)
    n=w.network.data
    nu=int(w.network.dims.n_uav)
    assert float(n['ack_power_setting_v392'].numpy()[0,0])==pytest.approx(.08)
    assert float(n['direct_ack_power_v392'].numpy()[0,0])==pytest.approx(.08)
    assert float(n['hello_power_setting'].numpy()[0,nu])==pytest.approx(.075)
    assert float(n['hello_power_setting'].numpy()[0,0])==pytest.approx(.1)
    w.reset()
    assert float(n['ack_power_setting_v392'].numpy()[0,0])==pytest.approx(.08)
    assert float(n['hello_power_setting'].numpy()[0,nu])==pytest.approx(.075)


def test_d5_25_neighbor82_requires_matched_route_profile():
    from dataclasses import replace
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    p=replace(make_world_params(envs=1,steps=2,seed=44),
              routing_profile='dsdv',neighbor82_v377=True,obs_schema_v2=True)
    with pytest.raises(ValueError,match='neighbor82'):
        p.validate()


def test_d5_23_neighbor82_control_fifo_loss_is_invalid():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
                                   routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    n.dims.enable_pdr_audit=1
    n.data['pdr_cohort_v308_enabled'].fill_(1)
    n.data['dsdv_control_lost'].fill_(1)
    # D5-23 audit claim rejected: Neighbor82 has no DSDV source-parity ABI.
    # Packet loss MUST appear in metrics without raising DSDV parity failure.
    result=read_neighbor82_production_metrics_v381(n)
    assert result['all_at_stop_control_fifo_lost']>0


def test_d5_21_safety_reason_or_merges_existing_flags():
    from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
    overflow=wp.array(np.array([1],np.uint8),device='cpu')
    blocked=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    failed=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    reason=wp.array(np.array([32],np.uint8),device='cpu')
    wp.launch(reject_mac_overflow_v248,1,[overflow,blocked,failed,reason],device='cpu')
    assert int(reason.numpy()[0])==160


def test_d5_08_selective_reset_keeps_other_world_and_clears_payload():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    q=w.network.data
    for key in ('q_expiry','q_word0','q_word1','pending_word0','pending_word1'):
        q[key].fill_(77)
    w.buffers['candidates'].fill_(17.)
    w.buffers['v_safe'].fill_(19.)
    w.buffers['battery_pre_motion_v384'].fill_(22.)
    w.reset(np.array([True,False]))
    for key in ('q_expiry','q_word0','q_word1','pending_word0','pending_word1'):
        cur=q[key].numpy()
        assert (cur[1]==77).all(),(key,'other env changed')
        if key=='q_expiry':
            assert (cur[0,:,:int(w.network.dims.q_cap)]==0).all()
        else:
            assert (cur[0]==0).all(),(key,'stale payload')
    assert (w.buffers['candidates'].numpy()[1]==17).all()
    assert (w.buffers['candidates'].numpy()[0]==0).all()
    assert (w.buffers['v_safe'].numpy()[1]==19).all()
    assert (w.buffers['battery_pre_motion_v384'].numpy()[1]==22).all()


def test_d5_08_v80_gcs_hello_setting_is_not_one_hop_only():
    from dataclasses import replace
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
    base=make_world_params(envs=1,steps=2,seed=44)
    w=WarpParallelMissionV80(replace(base,gcs_hello_power_w_v373=.35))
    assert float(w.network.data['hello_power_setting'].numpy()[0,6])==pytest.approx(.35)
    w.network.data['hello_power_setting'].fill_(.1)
    w._capture_hello_offers()
    assert float(w.network.data['hello_power_setting'].numpy()[0,6])==pytest.approx(.35)


def test_d5_24_no_sample_setting_extrema_absent():
    from scripts.gpu.one_hop_metrics_v387 import mean_active_power_v387
    assert mean_active_power_v387(0.,0) is None
    from pathlib import Path
    src=Path('scripts/gpu/train_one_hop_power_v365.py').read_text()
    assert 'max_ack_setting=None' in src and 'min_ack_setting=None' in src
    assert 'max_hello_setting=max_data_setting=None' in src


def test_d5_05_fov_collision_is_not_an_invisible_peer():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.zhang_peer_fov_v333 import peer_fov_from_world_v333
    from zhang_xue.gpu.zhang_peer_fov_v336 import peer_fov_from_world_v336
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    positions=w.buffers['positions'].numpy()
    positions[0,0,:2]=[400.,400.]
    positions[0,1,:2]=[400.,400.]
    positions[0,2,:2]=[999.,999.]
    wp.copy(w.buffers['positions'],wp.array(positions,dtype=wp.float32,device='cpu'))
    bat=w.buffers['battery'].numpy()
    bat[0,:]=1000.
    bat[0,3]=0.0
    wp.copy(w.buffers['battery'],wp.array(bat,dtype=wp.float32,device='cpu'))
    for f in (peer_fov_from_world_v333,peer_fov_from_world_v336):
        obs=f(w,learner_device='cpu')
        assert torch.equal(obs[0,0,:3],torch.zeros(3)), '0m collision is observable'
        assert torch.equal(obs[0,0,3:6],torch.ones(3)), 'distant peer is unknown'
        assert torch.equal(obs[0,0,6:9],torch.ones(3)), 'dead peer is unknown'
        assert torch.equal(obs[0,3,:],torch.ones(15)), 'dead observer cannot see peers'


def test_d5_05_all_fov_sensors_mask_dead_observer():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.zhang_building_fov_v285 import building_fov_from_world_v285
    from zhang_xue.gpu.zhang_eq26_nfz_v286 import eq26_obstacles_from_world_v286
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    bat=w.buffers['battery'].numpy();bat[0,0]=0.0
    wp.copy(w.buffers['battery'],wp.array(bat,dtype=wp.float32,device='cpu'))
    assert torch.equal(building_fov_from_world_v285(w,learner_device='cpu')[0,0,:5],torch.tensor([1.,1.,0.,0.,0.]))
    assert (eq26_obstacles_from_world_v286(w,learner_device='cpu')[0,0]==1.).all()


def test_d5_22_reject_negative_ack_airtime_and_wrong_caller_power():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=False)
    b=w.buffers
    before=b['battery'].numpy().copy()
    with pytest.raises(ValueError,match='disagrees'):
        decompose_step_energy_v386(w,before,.5)
    n=w.network.data
    n['tx_airtime'].zero_()
    n['hello_tx_airtime_us'].fill_(1)
    with pytest.raises(RuntimeError,match='negative ACK'):
        decompose_step_energy_v386(w,before,.1)


def test_d5_09_blocked_world_distance_is_not_counted():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.one_hop_energy_stats_v388 import accumulate_energy_stats_v388
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    pre=w.buffers['positions'].numpy().copy()[:,:,:2]
    p=w.buffers['positions'].numpy()
    p[0,0,0]+=10.
    wp.copy(w.buffers['positions'],wp.array(p,dtype=wp.float32,device='cpu'))
    w.buffers['step_blocked'].fill_(1)
    keys=('energy_hello_tx_j','energy_data_tx_j','energy_ack_tx_j','energy_rx_idle_j',
          'energy_radio_unattributed_j','energy_flight_j','energy_total_battery_drain_j',
          'energy_retired_reserve_j','energy_total_consumed_j','energy_battery_rounding_j',
          'total_uav_distance_m','active_uav_seconds')
    sums={key:0. for key in keys}
    ledger=dict(hello_j=0.,data_j=0.,ack_j=0.,listen_j=0.,flight_physical_j=0.,
                drain_j=0.,retired_j=0.,rounding_j=0.)
    accumulate_energy_stats_v388(w,sums,None,pre,ledger,torch.ones((1,6),dtype=torch.bool))
    assert sums['total_uav_distance_m']==0.
    assert sums['active_uav_seconds']==0.


def test_d5_20_actual_radio_ledger_preferred_over_legacy_reconstruction():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    w.buffers['step_radio_energy_j'].fill_(.375)
    expected=_frame_radio_energy_j_per_world(w)
    assert torch.allclose(expected,torch.tensor([2.25]))


def test_d5_06_prior_ack_optin_changes_observation_not_route_mask():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_observation95_v365
    from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370
    from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=True)
    h=torch.full((1,6),.1)
    o95=hop_observation95_v365(w,h,h,max_power_w=.1)
    o96=hop_observation95_v365(w,h,h,max_power_w=.1,prior_ack=torch.full_like(h,.05))
    assert o95.shape==(1,6,95) and o96.shape==(1,6,96)
    assert torch.equal(o95[...,-8:],o96[...,-8:])
    assert not torch.equal(o96[...,-9],o96[...,-10])
    assert compact_peer_distance_v370(o96).shape==(1,6,91)
    assert HybridMATD3V344(obs_dim=96,learn_ack_power=True,max_learned_power_w=.1).obs_dim==96
    with pytest.raises(ValueError,match='ACK prior'):
        HybridMATD3V344(obs_dim=96,learn_ack_power=False,max_learned_power_w=.1)


def test_d5_11_manifest_exposes_effective_radio_and_motion_flags():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.effective_runtime_manifest_v378 import make_effective_manifest_v378
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True,
                               learned_ack_power_v392=True)
    m=make_effective_manifest_v378(w,run_settings={'hello_frame_bytes':82},actor_obs_dim=91)
    rf=m['radio_dimensions_effective']
    for k in ('hello_power_control','data_power_control','radio_listen_energy',
              'ack_tx_power_w','ack_power_control_v392','dsdv_app_ack_priority_v388',
              'coalesce_queued_app_ack_v388'):
        assert k in rf
    assert rf['ack_power_control_v392'] is True
    assert m['resolved_semantics']['motion_ablation_env']['UAV_V218_ACCEL_MODE']=='0'


def test_d5_11_schema_reports_only_true_extras_with_optional_payload():
    from scripts.gpu.v380_neighbor82_schema import SCHEMA,REQUIRED,OPTIONAL,parse_v380_neighbor82_pilot_config
    assert 'ack_power_mode' in OPTIONAL and 'world_device' in OPTIONAL
    config={k:None for k in REQUIRED}
    config['schema']=SCHEMA
    config['replay_capacity']=100
    config.pop('envs')
    with pytest.raises(ValueError,match=r'extra=\[\].*missing=\[.envs.\]'):
        parse_v380_neighbor82_pilot_config(config,power_min=.025,power_max=.5,reference_power=.1)


def test_d5_19_retirement_writeoff_includes_kahan_compensation():
    from zhang_xue.gpu.kernels.energy_preflight_v383 import commit_retirement_v383
    battery=wp.array(np.array([[1.]],dtype=np.float32),device='cpu')
    comp=wp.array(np.array([[-.0001]],dtype=np.float32),device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    retire=wp.array(np.array([[1]],dtype=np.uint8),device='cpu')
    written=wp.zeros((1,1),dtype=wp.float32,device='cpu')
    wp.launch(commit_retirement_v383,(1,1),[battery,comp,blocked,retire,written],device='cpu')
    assert float(written.numpy()[0,0])==pytest.approx(1.0001,abs=2.e-7)
    assert float(battery.numpy()[0,0])==0.0 and float(comp.numpy()[0,0])==0.0


def test_d5_27_custom_power_amplifier_slope_changes_fixed_ack_debit():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.kernels.radio_energy_v383 import validate_radio_energy_v383,commit_actual_radio_v383
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=False)
    n=w.network
    n.dims.pa_slope=4.0
    n.dims.ack_tx_power_w=.2
    n.dims.radio_listen_energy=0
    n.data['overflow'].zero_()
    w.buffers['step_blocked'].zero_()
    for k in ('tx_airtime','hello_tx_airtime_us','data_tx_airtime_us'):
        n.data[k].zero_()
    w.buffers['battery'].fill_(100.)
    w.buffers['battery_comp'].zero_()
    n.data['tx_airtime'].fill_(0)
    src=n.data['tx_airtime'].numpy()
    src[0,0]=1000
    wp.copy(n.data['tx_airtime'],wp.array(src,dtype=wp.int32,device='cpu'))
    # Source TX union must cover the programmed airtime (D2-06 invariant).
    wp.copy(n.data['tx_union_airtime_us_v388'],wp.array(src,dtype=wp.int32,device='cpu'))
    w._launch(validate_radio_energy_v383,(1,6),[n.state,n.dims,w.buffers['battery'],w.buffers['step_blocked'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j'],float(w.params.dt_s),float(w.pa_dc_w),0.,0.])
    assert int(n.data['overflow'].numpy()[0])==0
    w._launch(commit_actual_radio_v383,(1,6),[n.state,n.dims,w.buffers['battery'],w.buffers['battery_comp'],
        w.buffers['step_blocked'],w.buffers['step_radio_energy_j'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j']])
    expected=float(w.pa_dc_w)*.001+(.2-.1)*4*.001
    assert float(w.buffers['step_radio_energy_j'].numpy()[0,0])==pytest.approx(expected,abs=1.e-7)
