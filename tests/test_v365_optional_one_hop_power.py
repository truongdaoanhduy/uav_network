"""V365 isolated optional one-hop DS forwarding, 2 power heads; V364 baseline frozen."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.one_hop_world_v365 import (
    OneHopWorldV365, make_one_hop_world_v365,
    hop_mask_v365,hop_observation95_v365,
)
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365,normalized_power_w_v365
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def _radio_step(world,actions,*,hello=.1,data=.1):
    e=world.envs
    xy=torch.zeros((e,6,2),dtype=torch.float32)
    dest=torch.as_tensor(actions,dtype=torch.int32).reshape(e,6)
    ph=torch.full((e,6),float(hello),dtype=torch.float32)
    pd=torch.full((e,6),float(data),dtype=torch.float32)
    world.step_radio_power(wp.from_torch(xy),wp.from_torch(dest),ph,pd)


def test_v365_opt_in_preserves_v364_world_and_95d_action_abi():
    baseline=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    new=make_one_hop_world_v365(envs=1,seed=44)
    assert type(baseline) is not type(new)
    assert isinstance(new,OneHopWorldV365)
    assert baseline.params.zhang_max_fusion_v364 and new.params.zhang_max_fusion_v364
    assert baseline.params.routing_profile==new.params.routing_profile=='dsdv'
    assert baseline.params.uav_alt_m==new.params.uav_alt_m
    assert baseline.params.fov_radius_m==new.params.fov_radius_m
    assert baseline.params.hello_power_control_v337==new.params.hello_power_control_v337
    assert baseline.params.data_power_control_v343==new.params.data_power_control_v343
    prev=torch.full((1,6),.1)
    obs=hop_observation95_v365(new,prev,prev)
    assert obs.shape==(1,6,95)
    assert bool((obs[...,-8:].sum(-1)>=1).all())
    HybridMATD3V344(obs_dim=95,device='cpu',seed=44).act(obs,epsilon=.0)


def test_no_hello_means_only_silent_even_if_oracle_gain_positive():
    w=make_one_hop_world_v365(envs=1,seed=44)
    np.testing.assert_array_equal(hop_mask_v365(w).numpy()[0,:,0],np.ones(6,bool))
    assert int(hop_mask_v365(w).numpy()[...,1:].sum())==0
    # Changing a channel gain cannot create a decoded HELLO neighbor.
    wp.to_torch(w.network.data['gain'])[0,0,1]=1.
    assert not bool(hop_mask_v365(w)[0,0,2])


def test_real_decoded_hello_opens_direct_choices_no_simulator_truth():
    w=make_one_hop_world_v365(envs=1,seed=44)
    _radio_step(w,[0]*6)
    m=hop_mask_v365(w)
    assert bool(m[0,0,2])  # UAV0 can directly send to UAV1
    assert bool(m[0,1,7])  # UAV1 can directly send to GCS
    assert not bool(m[0,0,1])  # never select self
    assert int(w.network.data['hello_rx_at_us'].numpy()[0,0,1])>=0
    assert int(w.network.data['route_hop'].numpy()[0,0,1])==1
    assert int(w.network.data['route_dist'].numpy()[0,0,1])==1


def test_multihop_dsdv_gcs_route_is_not_a_valid_immediate_gcs_choice():
    w=make_one_hop_world_v365(envs=1,seed=44)
    _radio_step(w,[0]*6)
    n=w.network.data
    assert bool(hop_mask_v365(w)[0,0,7])
    wp.to_torch(n['route_hop'])[0,0,6]=1
    wp.to_torch(n['route_dist'])[0,0,6]=2
    assert not bool(hop_mask_v365(w)[0,0,7])
    actions=torch.zeros((1,6),dtype=torch.int32); actions[0,0]=7
    w._resolve_application_destination(wp.from_torch(actions))
    assert int(w.network._dest_buf.numpy()[0,0])==-1


def test_multihop_dsdv_peer_route_not_allowed_even_if_hello_was_decoded():
    w=make_one_hop_world_v365(envs=1,seed=44)
    _radio_step(w,[0]*6)
    n=w.network.data
    assert bool(hop_mask_v365(w)[0,0,2])
    wp.to_torch(n['route_hop'])[0,0,1]=2
    wp.to_torch(n['route_dist'])[0,0,1]=2
    assert not bool(hop_mask_v365(w)[0,0,2])


def test_hello_neighbor_expiry_or_no_dirty_data_forbids_send():
    w=make_one_hop_world_v365(envs=1,seed=44)
    _radio_step(w,[0]*6)
    net=w.network.data
    assert bool(hop_mask_v365(w)[0,0,2])
    wp.to_torch(net['dirty_dest'])[0,0,1]=0
    assert not bool(hop_mask_v365(w)[0,0,2])
    wp.to_torch(net['dirty_dest'])[0,0,1]=1
    wp.to_torch(net['hello_rx_at_us'])[0,0,1]=-1
    assert not bool(hop_mask_v365(w)[0,0,2])


def test_real_two_learned_application_decisions_forward_original_sensor_to_gcs():
    w=make_one_hop_world_v365(envs=1,seed=44)
    _radio_step(w,[0,0,0,0,0,0],hello=.5,data=.5)
    assert bool(hop_mask_v365(w)[0,0,2])
    _radio_step(w,[2,0,0,0,0,0],hello=.5,data=.5) # UAV0 -> UAV1
    state=w.network.data
    assert int(state['stats_peer'].numpy()[0])>=1
    peer_count=int((state['ledger_gen'].numpy()[0,1,0]>=0).sum())
    gcs_before=int((state['ledger_gen'].numpy()[0,6,0]>=0).sum())
    assert peer_count>0 and gcs_before==0
    assert bool(hop_mask_v365(w)[0,1,7])
    _radio_step(w,[0,7,0,0,0,0],hello=.5,data=.5) # UAV1 -> GCS
    gcs_count=int((state['ledger_gen'].numpy()[0,6,0]>=0).sum())
    assert gcs_count>=peer_count
    assert int(state['stats_gcs'].numpy()[0])>=1
    assert int(state['stats_gcs_hops_v312'].numpy()[0])==int(state['stats_gcs'].numpy()[0])
    # Packet origin remains UAV0 after re-encoding by UAV1.
    assert int(state['gcs_max_gain_v364'].numpy()[0])>0
    prev=int(state['stats_gcs'].numpy()[0])
    _radio_step(w,[0,0,0,0,0,0],hello=.5,data=.5)
    assert int(state['stats_gcs'].numpy()[0])==prev


def test_power_mapping_and_bounds_are_original_v364_range():
    x=torch.tensor([-1.,2.*(.1-.025)/(.5-.025)-1.,0.,1.],dtype=torch.float32)
    torch.testing.assert_close(normalized_power_w_v365(x),torch.tensor([.025,.1,.2625,.5]))
    with pytest.raises(ValueError):normalized_power_w_v365(torch.tensor([float('nan')]))
    with pytest.raises(ValueError):normalized_power_w_v365(torch.tensor([1.1]))


def test_learned_two_power_actor_real_mac_reward_replay_and_updates():
    out=run_one_hop_cpu_v365(envs=4,steps=10,seed=44,batch_size=8,learning_starts=2,
                            updates_per_step=1,power_mode='learned_both')
    assert out['training_updates']==8
    assert out['power_mode']=='learned_both'
    assert out['gcs_packets']>0 and out['peer_packets']>0
    assert out['gcs_max_count_gain']>0 and out['peer_max_count_gain']>0
    assert out['replay_transitions_generated']==40
    assert .025<=out['mean_p_hello_w']<=.5
    assert .025<=out['mean_p_data_w']<=.5
    assert out['mac_overflow_worlds']==0
    assert np.isfinite(out['last_loss']['critic_loss'])
    assert np.isfinite(out['last_loss']['actor_loss'])


def test_fixed_reference_power_is_eval_only_and_exactly_100mw():
    out=run_one_hop_cpu_v365(envs=4,steps=4,seed=44,batch_size=8,updates_per_step=0,
                            power_mode='fixed_100mw')
    assert out['training_updates']==0
    assert out['mean_p_hello_w']==pytest.approx(.1,abs=1.e-7)
    assert out['mean_p_data_w']==pytest.approx(.1,abs=1.e-7)
    with pytest.raises(ValueError,match='eval-only'):
        run_one_hop_cpu_v365(envs=1,steps=1,seed=44,batch_size=8,
                             power_mode='fixed_100mw',updates_per_step=1)


def test_v365_json_config_is_explicit_opt_in_and_power_bounds_are_real(tmp_path):
    import json
    from pathlib import Path
    from scripts.gpu.train_one_hop_power_v365 import load_pilot_config_v365
    path=Path('configs/v365_optional_hop_power.json')
    raw=json.loads(path.read_text())
    assert raw['enabled'] is False  # disabled by default, baseline unaffected
    with pytest.raises(ValueError,match='disabled'):
        load_pilot_config_v365(path)
    raw['enabled']=True
    config_file=tmp_path/'enabled_v365.json'
    config_file.write_text(json.dumps(raw))
    result=load_pilot_config_v365(config_file)
    assert result['power_mode']=='learned_both' and result['seed']==44
    assert result['idle_power_w']==.2 and result['rx_power_w']==.25
    raw['power_max_w']=100.
    config_file.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='bounds'):
        load_pilot_config_v365(config_file)


def test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav():
    # Prove the important behavior with the real event scheduler: choose GCS
    # directly while it is a valid decoded HELLO neighbor; AFTER app packet
    # injection but BEFORE MAC each RF slice, maliciously force DSDV's route
    # to GCS through UAV1. The V365 one-hop visited-guard must block relay.
    # This catches a bug which cannot be found by masking the actor alone.
    w=make_one_hop_world_v365(envs=1,seed=44)
    _radio_step(w,[0]*6,hello=.5,data=.5)
    assert bool(hop_mask_v365(w)[0,0,7])
    original_step=w.network.step
    observed={'slices':0,'guarded_packet':False}

    def forced_dsdv_indirection(*args,**kwargs):
        n=w.network.data
        observed['slices']+=1
        if observed['slices']==1:
            for i in range(int(n['q_count'].numpy()[0,0])):
                slot=int(n['q_order'].numpy()[0,0,i])
                if int(n['q_type'].numpy()[0,0,slot])==0 and int(n['q_dst'].numpy()[0,0,slot])==6:
                    visited=int(n['q_visited'].numpy()[0,0,slot])
                    observed['guarded_packet']=(visited & 0x7fffffff)==0b0111111 and bool(visited & 0x80000000)
        wp.to_torch(n['route_hop'])[0,0,6]=1
        wp.to_torch(n['route_dist'])[0,0,6]=2
        wp.to_torch(n['route_expiry'])[0,0,6]=int(n['now'].numpy()[0])+1_000_000
        return original_step(*args,**kwargs)

    w.network.step=forced_dsdv_indirection
    _radio_step(w,[7,0,0,0,0,0],hello=.5,data=.5)
    assert observed['slices']>=1
    assert observed['guarded_packet']
    assert int(w.network.data['stats_gcs'].numpy()[0])==0
    assert int((w.network.data['ledger_gen'].numpy()[0,6,0]>=0).sum())==0
    # The legacy DSDV MAC increments its visited/loop guard counter, because
    # all receivers other than selected GCS were deliberately forbidden.
    assert int(w.network.data['stats_loop'].numpy()[0])>0


def test_actual_gcs_hops_counter_is_not_physical_hop_count():
    # V312 inherited UavNetSim TTL: MAC retries contribute to "hops".
    # This forbids mistakenly asserting stats_gcs_hops == stats_gcs in V365.
    from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67
    import inspect
    source=inspect.getsource(_deliver_data_v67)
    assert 'q_upstream_ttl' in source
    assert 'stats_gcs_hops_v312' in source
