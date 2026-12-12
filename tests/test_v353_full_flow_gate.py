"""Mandatory fresh from-reset V345 full-flow CPU integration after EVERY gate lock.

Checks actual mission and DSDV/Warp network with policy, independent HELLO/DATA
power, packet injection/decode, local DS update, reward, battery, replay TD3,
subsequent observation and selective per-environment reset. Not a full 20K run.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.train_joint_radio_v345 import _obs95, run_joint_radio_cpu_v345
from scripts.gpu.recipient_world_v341 import recipient_mask_v341
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def test_full_flow_stage_trace_and_selective_reset_from_fresh_world():
    torch.manual_seed(44)
    world=make_radio_energy_world_v345(envs=2,seed=44,enabled=True,
                                        idle_power_w=.20,rx_power_w=.25)
    model=HybridMATD3V344(obs_dim=95,device='cpu',seed=44)
    hello=torch.full((2,6),.1,dtype=torch.float32)
    data=hello.clone()
    net=world.network.data
    assert world.network.dims.hello_power_control == 1
    assert world.network.dims.data_power_control == 1
    assert world.network.dims.radio_listen_energy == 1
    assert world.params.zhang_force_action and world.params.zhang_reward_no_shield
    assert world.params.zhang_max_fusion_v364 and world.params.static_raw_count
    assert 'v288_prev_ignorance' in world.buffers
    assert world.params.exploration_reward_mode=='ds_ignorance' and world.params.w_loc_team==0.0
    assert np.all(net['now'].numpy()==600_000)
    assert not np.any(net['overflow'].numpy())

    cognitive_after_delivery=torch.zeros(2)
    for t in range(3):
        obs=_obs95(world,hello,data)
        assert tuple(obs.shape)==(2,6,95)
        assert bool(torch.isfinite(obs).all())
        assert bool((obs[:,:,-8]==1).all())  # SILENT always allowed
        before_t=net['now'].numpy().copy()
        before_batt=world.buffers['battery'].numpy().copy()
        before_pose=world.buffers['positions'].numpy().copy()
        before_rx=net['pdr_gcs_received'].numpy().copy()
        before_hello=int(net['stats_control_generated_v312'].numpy().sum())
        action=model.act(obs,epsilon=.3)
        cont=action['continuous'].detach().clone()
        assert bool(torch.isfinite(cont).all())
        assert bool((torch.linalg.vector_norm(cont[...,:2],dim=-1)<=1.00001).all())
        dest=action['destination'].to(torch.int32).clone()
        dest.zero_()
        if t>0:
            valid=recipient_mask_v341(world)
            assert bool(valid[:,0,7].all()), 'GCS route must exist before forced send'
            dest[:,0]=7  # deterministic probe: rest of UAVs SILENT
        next_hello=(.025+(.5-.025)*(cont[...,2]+1.)/2.).contiguous()
        next_data=(.025+(.5-.025)*(cont[...,3]+1.)/2.).contiguous()
        world.step_radio_power(wp.from_torch(cont[...,:2].contiguous()),
                               wp.from_torch(dest.contiguous()),next_hello,next_data)
        assert np.array_equal(net['now'].numpy(),before_t+1_000_000)
        assert not np.any(net['overflow'].numpy()), f'MAC overflow after step {t}'
        assert not np.any(world.buffers['failed'].numpy())
        assert int(net['stats_control_generated_v312'].numpy().sum())>before_hello
        assert np.all(world.buffers['battery'].numpy() < before_batt), 'Battery must decrease'
        assert np.isfinite(world.buffers['reward'].numpy()).all()
        # Mandatory after every gate: Zhang Eq27/28 is on the REAL V345
        # actor->world->reward->replay path, not only tested in V288.
        cognitive=wp.to_torch(world.buffers['v288_cognitive_bonus']).float()
        discovery=wp.to_torch(world.buffers['v288_discovery_bonus']).float()
        assert bool(torch.isfinite(cognitive).all()) and bool(torch.isfinite(discovery).all())
        if t==0:
            # D2-03/D2-07: local-only sensing while all UAVs are SILENT
            # cannot earn a GCS-scoped cognitive reward.
            assert bool((net['pdr_gcs_received'].numpy()==0).all())
            assert bool((cognitive==0).all())
        else:
            cognitive_after_delivery+=cognitive
        torch.testing.assert_close(
            wp.to_torch(world.buffers['reward_components']).float().sum(-1),
            wp.to_torch(world.buffers['reward']).float(),rtol=2e-5,atol=2e-3)
        assert bool((net['radio_listen_energy_j'].numpy()[:,:6]>=0).all())
        assert bool(np.isfinite(net['radio_listen_energy_j'].numpy()).all())
        assert not np.array_equal(world.buffers['positions'].numpy(),before_pose)
        assert bool((net['ledger_gen'].numpy()[:,:6]>=-1).all())
        assert bool(torch.isfinite(_obs95(world,next_hello,next_data)).all())
        if t>0:
            assert bool((net['pdr_gcs_received'].numpy()>=before_rx).all())
        hello=next_hello
        data=next_data

    assert bool((net['pdr_gcs_offered'].numpy()>0).all())
    assert bool((net['pdr_gcs_received'].numpy()>0).all())
    assert bool((cognitive_after_delivery>0).all())
    assert bool((net['pdr_gcs_received'].numpy()<=net['pdr_gcs_offered'].numpy()).all())
    assert int((net['ledger_gen'].numpy()[0,0,0,:]>=0).sum())>0
    before_reset_t=net['now'].numpy().copy()
    before_other_battery=world.buffers['battery'].numpy()[1].copy()
    before_other_gcs=net['pdr_gcs_received'].numpy()[1]
    before_other_max=net['gcs_max_gain_v364'].numpy()[1]
    before_other_peer_max=net['peer_max_gain_v364'].numpy()[1]
    world.reset(np.array([1,0],dtype=np.uint8))
    assert int(net['now'].numpy()[0])==600_000
    assert int(net['now'].numpy()[1])==int(before_reset_t[1])
    assert int(world.buffers['episode_step'].numpy()[0])==0
    assert int(world.buffers['episode_step'].numpy()[1])==3
    assert int(net['pdr_gcs_received'].numpy()[0])==0
    assert int(net['pdr_gcs_received'].numpy()[1])==int(before_other_gcs)
    assert int(net['gcs_max_gain_v364'].numpy()[0])==0
    assert int(net['peer_max_gain_v364'].numpy()[0])==0
    assert int(net['gcs_max_gain_v364'].numpy()[1])==int(before_other_max)
    assert int(net['peer_max_gain_v364'].numpy()[1])==int(before_other_peer_max)
    np.testing.assert_array_equal(world.buffers['battery'].numpy()[1],before_other_battery)
    assert bool((wp.to_torch(world.buffers['v288_prev_ignorance'])[0]==1.0).all())
    assert float(wp.to_torch(world.buffers['v288_cognitive_bonus'])[0])==0.0
    assert bool(torch.isfinite(_obs95(world,torch.full_like(hello,.1),
                                      torch.full_like(data,.1))).all())


@pytest.mark.parametrize('seed',(43,44))
def test_full_flow_actor_replay_critic_update_with_real_network(seed):
    # Starts with a new world and a fresh policy/optimizer on every invocation.
    rec=run_joint_radio_cpu_v345(envs=4,steps=10,seed=seed,batch_size=8,
        learning_starts=2,updates_per_step=1,epsilon=.3,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    assert rec['envs']==4 and rec['steps']==10 and rec['seed']==seed
    assert rec['action_schema']=='xy2+p_hello1+p_data1+dest8'
    assert rec['zhang_eq27_28_integrated']
    assert rec['profile'].startswith('V364_') and rec['ds_fusion_mode']=='zhang_max'
    assert rec['gcs_packet_reward_disabled_v362'] and rec['peer_packet_reward_disabled_v364']
    assert rec['gcs_max_count_increase']<=rec['gcs_accepted_entries']*65535*2
    assert rec['peer_max_count_increase']<=rec['peer_accepted_entries']*65535*2
    assert rec['gcs_information_reward_total']==2.*rec['gcs_max_count_increase']
    assert rec['peer_information_reward_total']==.2*rec['peer_max_count_increase']
    assert rec['zhang_cognitive_reward_total']>0
    assert np.isfinite(rec['zhang_discovery_reward_total'])
    assert rec['scenario_altitude_m']==100.0 and rec['scenario_fov_radius_m']==100.0
    assert rec['scenario_vmax_mps']==40.0 and rec['scenario_amax_mps2']==8.0
    assert rec['actor_obs_dim']==95
    assert rec['critic_state_dim']==570 and rec['critic_joint_action_dim']==72
    assert rec['training_updates']>=2
    assert rec['losses_finite']
    assert rec['last_loss']['critic_loss'] is not None
    assert np.isfinite(float(rec['last_loss']['critic_loss']))
    assert rec['actual_hello_packets']>0
    assert rec['gcs_delivered']+rec['peer_delivered']>0
    assert rec['app_action_counts']['non_silent']>0
    assert rec['total_uav_rx_idle_energy_j']>0
    assert rec['total_uav_radio_energy_j']>=rec['total_uav_rx_idle_energy_j']
    assert rec['mac_overflow_worlds']==0
    assert not rec['cuda_parity_tested']
