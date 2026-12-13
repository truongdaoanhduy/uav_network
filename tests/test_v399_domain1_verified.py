"""V399 Domain 1 verified RED/GREEN regressions; CPU first."""
from __future__ import annotations
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def make_nb(*, learned=True, envs=1, seed=44):
    return make_one_hop_world_v365(envs=envs, seed=seed, device='cpu',
        neighbor82_v377=True, hello_frame_bytes=82, learned_ack_power_v392=learned)


def powers(w, value=.05):
    return torch.full((w.envs, 6), value, dtype=torch.float32)


def actions(w):
    return (wp.zeros((w.envs, 6, 2), dtype=wp.float32, device='cpu'),
            wp.zeros((w.envs, 6), dtype=wp.int32, device='cpu'))


def test_d1_01_neighbor82_power_ceiling_and_reserve():
    w2 = make_nb(learned=False)
    w3 = make_nb(learned=True)
    assert w2.maximum_rf_w == pytest.approx(.1)
    assert w3.maximum_rf_w == pytest.approx(.1)
    assert w2.full_step_reserve_j == pytest.approx(w3.full_step_reserve_j, abs=1e-6)
    from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_runtime
    assert validate_v395_neighbor82_runtime(w2)['runtime_verified']
    w2.maximum_rf_w = .5
    with pytest.raises(ValueError, match='ceiling'):
        validate_v395_neighbor82_runtime(w2)
    for w in (w2, w3):
        xy, dst = actions(w)
        p = powers(w, .2)
        with pytest.raises(ValueError):
            w.step_radio_power(xy, dst, p, p, **({'ack_power_w': powers(w)} if w is w3 else {}), strict=True)


def test_d1_02_invalid_rf_fails_closed_before_preflight():
    w=make_nb(envs=2,learned=True)
    xy,dst=actions(w)
    before={k:v.numpy()[1].copy() for k,v in w.network.data.items()
            if isinstance(v,wp.array) and len(v.shape)>=1 and v.shape[0]==2}
    before_radio={k:w.buffers[k].numpy()[1].copy() for k in
        ('preflight_retire_v383','step_retired_writeoff_j')}
    data=powers(w);hello=powers(w);ack=powers(w)
    ack[1,0]=float('nan')
    w.step_radio_power(xy,dst,hello,data,ack_power_w=ack,strict=False)
    assert int(w.buffers['done'].numpy()[1])==1
    assert int(w.buffers['termination_reason'].numpy()[1])==16
    ignored={'overflow'}
    altered=[k for k,v in before.items() if k not in ignored and
             not np.array_equal(v,w.network.data[k].numpy()[1],equal_nan=True)]
    for k,v in before_radio.items():
        if not np.array_equal(v,w.buffers[k].numpy()[1],equal_nan=True):altered.append(k)
    assert not altered, f'Invalid env changed state before rejection: {altered[:30]}'


def test_d1_03_initial_reset_is_single_authoritative_episode():
    first=make_nb(learned=True, envs=2, seed=44)
    second=make_nb(learned=True, envs=2, seed=44)
    second.reset(seed=44)
    assert np.array_equal(first.network.data['episode'].numpy(), np.ones(2,dtype=np.int32))
    assert np.array_equal(first.buffers['episode_id'].numpy(), np.ones(2,dtype=np.int32))
    for k in ('episode','now','mission_epoch_us'):
        assert np.array_equal(first.network.data[k].numpy(),second.network.data[k].numpy())
    for k in ('positions','velocities','episode_id','true_targets'):
        if k in first.buffers:
            assert np.array_equal(first.buffers[k].numpy(), second.buffers[k].numpy())


def test_d1_04_neighbor82_never_arms_dsdv_poll():
    w=make_nb(envs=1)
    from zhang_xue.gpu.state_v67 import NEVER_US, DSDV_WAITING_POLL_US
    row=w.network.data['dsdv_purge_due'].numpy()[0]
    n=int(w.network.dims.n_radio)
    assert np.all(row[n:2*n]==NEVER_US), f'Neighbor82 phantom DSDV timers {row[n:2*n]}'


def test_d1_05_exact_east_north_edges_are_valid_cells():
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    w=make_nb()
    pos=wp.to_torch(w.buffers['positions'])
    lp=wp.to_torch(w.network.state.ledger_pos)
    gen=wp.to_torch(w.network.state.ledger_gen)
    pos[0,0,0]=1000.;pos[0,0,1]=500.
    cid=10*20+19
    lp[0,0,0,cid]=4;gen[0,0,0,cid]=0
    current=local_ds_from_world_v280(w,learner_device='cpu')
    assert float(current[0,0,0])>0.01 and float(current[0,0,1])<.99
    pos[0,0,0]=1000.001
    outside=local_ds_from_world_v280(w,learner_device='cpu')
    assert outside[0,0].tolist()==pytest.approx([0.,1.],abs=1e-6)


def test_d1_06_adapter_first_reset_reuses_seed44_episode_one():
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    env=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=5,
                                 learned_ack_power_v392=True)
    assert int(env.world.network.data['episode'].numpy()[0])==1
    obs=env.reset()
    assert int(env.world.network.data['episode'].numpy()[0])==1
    assert obs.shape[0]==1
    env.reset()
    assert int(env.world.network.data['episode'].numpy()[0])==2


def test_d1_07_neighbor82_2rf_invalid_cuda_path_stays_atomic():
    w=make_nb(envs=2,learned=False)
    xy,dst=actions(w)
    hello=powers(w);data=powers(w)
    hello[1,2]=float('nan')
    before={k:w.network.data[k].numpy()[1].copy()
        for k in ('hello_power_setting','data_power_setting','ack_power_setting_v392')}
    w.step_radio_power(xy,dst,hello,data,strict=False)
    assert int(w.network.data['overflow'].numpy()[1])==1
    assert int(w.buffers['done'].numpy()[1])==1
    for k,v in before.items():
        assert np.array_equal(w.network.data[k].numpy()[1],v,equal_nan=True),k


def test_d1_08_partial_reset_clears_step_radio_scratch_only_selected():
    w=make_nb(envs=2)
    for k in ('step_radio_req_j','step_listen_req_j'):
        wp.to_torch(w.buffers[k])[0].fill_(1.25)
        wp.to_torch(w.buffers[k])[1].fill_(2.5)
    w.reset(done=np.array([1,0], dtype=np.uint8))
    for k in ('step_radio_req_j','step_listen_req_j'):
        assert np.all(w.buffers[k].numpy()[0]==0),k
        assert np.all(w.buffers[k].numpy()[1]==2.5),k


@pytest.mark.parametrize('bad_seed', [True, -1, 2**31, 3.14, '44'])
def test_d1_09_reset_seed_rejects_out_of_range_and_non_int(bad_seed):
    w=make_nb()
    prev=w.params.seed
    with pytest.raises(ValueError):
        w.reset(seed=bad_seed)
    assert w.params.seed==prev


def test_d1_09_reset_seed_does_not_mutate_caller_params():
    w=make_nb()
    caller_params=w.params
    w.reset(seed=45)
    assert caller_params.seed==44
    assert w.params.seed==45


@pytest.mark.parametrize('wrong', [('obs_dim',88),('disc_dim',7),('cont_dim',4)])
def test_d1_10_make_env_mismatch_is_rejected(wrong):
    from baselines_clean.unified_e2e_train_eval_2xt4 import _make_env
    kw=dict(use_warp=True,num_envs=1,obs_dim=91,cont_dim=5,disc_dim=8,
            horizon=4,device=torch.device('cpu'),seed=44)
    kw[wrong[0]]=wrong[1]
    with pytest.raises(ValueError,match='dimension|ABI|mismatch'):
        _make_env(**kw)


def test_d1_11_building_restart_rescues_high_density_seed44():
    from zhang_xue.gpu.kernels.random_scene_v230 import reset_random_scene_v230
    envs=256; count=25
    done=wp.full((envs,),1,dtype=wp.uint8,device='cpu')
    ep=wp.full((envs,),1,dtype=wp.int32,device='cpu')
    buildings=wp.zeros((envs*count,4),dtype=wp.float32,device='cpu')
    bo=wp.zeros((envs,3),dtype=wp.int32,device='cpu')
    launch=wp.zeros((envs,6,2),dtype=wp.float32,device='cpu')
    errors=wp.zeros((envs,),dtype=wp.uint8,device='cpu')
    wp.launch(reset_random_scene_v230,dim=envs,inputs=[done,ep,buildings,bo,
          launch,errors,count,0,44,1,2,1,150.,1,100,140,1],device='cpu')
    assert np.count_nonzero(errors.numpy())==0


def test_d1_12_cpu_circle_building_clear_of_gcs_region():
    from zhang_xue.environment.random_scene_v230 import generate_scene
    spawn=np.repeat(np.array([[850.,850.]],dtype=np.float64),6,axis=0)
    # Demonstrates the missing near-GCS exclusion in CPU reference circles.
    for seed in range(120):
        buildings,_,_=generate_scene(np.random.default_rng(seed),num_buildings=1,
            num_blackouts=0,randomize_sizes=True,blackout_shape='circle_m',
            obstacle_shape='circle',spawn_xy=spawn,scene_v240=True)
        x,y,r,_=buildings[0]
        assert x*x+y*y >= (160.0+r)**2,f'seed={seed},circle={(x,y,r)}'


def test_d1_12_cpu_launch_restarts_after_first_greedy_failure():
    from zhang_xue.environment.random_scene_v230 import sample_launch_sector
    class PathologicalRNG:
        draws=0
        candidates=[(30.,30.),(90.,30.),(150.,30.),(30.,100.),(90.,105.),(45.,155.)]
        def uniform(self, a,b):
            i=self.draws;self.draws+=1
            if i<8192: return 0.0  # first launch attempt (4096 pairs) fails.
            j=(i-8192)//2
            return self.candidates[min(j,5)][(i-8192)%2]
    xy=sample_launch_sector(PathologicalRNG(),radius_m=200.)
    assert xy.shape==(6,2)
    assert (xy[0]==np.array([30,30])).all()


def test_d1_12_cpu_blackout_restarts_after_failed_layout():
    from zhang_xue.environment.random_scene_v230 import generate_scene
    class StalledRNG:
        draw=0
        def integers(self, low, high=None, size=None):
            if size is None: return 60
            self.draw+=1
            if self.draw<=512: return np.array([3,3])
            return np.array([8,8]) if self.draw==513 else np.array([13,13])
    _,blackouts,_=generate_scene(StalledRNG(),num_buildings=0,num_blackouts=2,
        scene_v240=True,randomize_sizes=True,blackout_shape='circle_m')
    assert len(blackouts)==2


def test_d1_13_dynamic_phy_cache_reset_clears_all_v330_arrays():
    from pathlib import Path
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    root=Path(__file__).resolve().parents[1]
    p=GPUWorldV80Params.from_yaml(root/'research/zhang_xue/configs/production_uavnetsim_a2a_dsdv.yaml',
        envs=1,device='cpu',seed=44,routing_profile='dsdv',source_multichannel=True,
        cw_inclusive_upper=0,enable_strongest_capture=True,zhang_reward_no_shield=True,
        zhang_force_action=True,source_dynamic_phy_v330=True)
    w=WarpParallelMissionV80(p)
    for k in ('_v330_last_sample_us','_v330_last_episode'):
        wp.to_torch(getattr(w,k)).fill_(999)
    for k in ('_v330_last_tx','_v330_last_rx'):
        wp.to_torch(getattr(w,k)).fill_(9.)
    w.reset(seed=45)
    for k in ('_v330_last_sample_us','_v330_last_episode'):
        assert np.all(getattr(w,k).numpy()==-1), k
    for k in ('_v330_last_tx','_v330_last_rx'):
        assert np.all(getattr(w,k).numpy()==0), k


def test_d1_14_target_cell_center_valid_despite_partial_footprint_overlap():
    # Not a production bug: LoS/sensing sample is taken at the cell center.
    cx,cy=575.,525.; bx,by,hx,hy=520.,520.,45.,60.
    assert not (abs(cx-bx)<hx and abs(cy-by)<hy)
    overlap_x=max(0,min(cx+25,bx+hx)-max(cx-25,bx-hx))
    overlap_y=max(0,min(cy+25,by+hy)-max(cy-25,by-hy))
    assert overlap_x*overlap_y>0


def test_d1_15_steps_param_controls_horizon():
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    assert make_world_params(envs=1,steps=7,seed=44).horizon == 7


def test_d1_15_partial_reset_clears_step_blocked():
    w=make_nb(envs=2)
    wp.to_torch(w.buffers['step_blocked'])[:] = torch.tensor([1,1],dtype=torch.uint8)
    w.reset(done=np.array([1,0],dtype=np.uint8))
    assert int(w.buffers['step_blocked'].numpy()[0])==0
    assert int(w.buffers['step_blocked'].numpy()[1])==1


def test_d1_17_optin_blackout_penalty_skips_failed_env():
    from dataclasses import replace
    w=make_nb()
    assert w.params.w_blackout_aoi_v395==0
    w.params=replace(w.params,w_blackout_aoi_v395=.1)
    wp.to_torch(w.buffers['blackout_staleness_norm'])[:] = 1.
    wp.to_torch(w.buffers['failed'])[:] = 1
    wp.to_torch(w.buffers['reward'])[:] = 0.
    blocked=wp.zeros((1,),dtype=wp.uint8,device='cpu')
    w._apply_blackout_penalty_v395(blocked)
    assert np.all(w.buffers['reward'].numpy()==0.)
