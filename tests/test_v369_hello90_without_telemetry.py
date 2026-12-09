"""V369 real DSDV HELLO90 vs HELLO110 no-oracle/route regression."""
from __future__ import annotations

import json
import math
import numpy as np
import pytest
import torch

from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_mask_v365,hop_observation95_v365
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365


def test_90b_hello_still_discovers_neighbor_without_telemetry():
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=90)
    assert w.network.dims.route_mode==2
    assert w.network.dims.enable_peer_telemetry==0
    assert w.network.data['stats_control_generated_v312'].numpy().min()>0
    rx_at=w.network.data['hello_rx_at_us'].numpy()
    route=w.network.data['route_hop'].numpy()
    expiry=w.network.data['route_expiry'].numpy()
    now=w.network.data['now'].numpy()
    # Legacy DSDV HELLO90 does not serialize/send a peer timestamp. A decoded
    # DSDV route is the only permissible source for neighbor discovery here.
    assert bool((rx_at[:,:6,:6]==-1).all())
    direct=np.zeros((2,6),dtype=bool)
    for e in range(2):
        for u in range(6):
            direct[e,u]=any(
                p!=u and int(route[e,u,p])==p and expiry[e,u,p]>now[e]
                for p in range(6)
            )
    assert direct.any(), 'decoded HELLO90 must create valid direct DSDV routes'
    h=hop_mask_v365(w)
    assert bool(h[...,0].all()),'SILENT always allowed'
    assert not bool(h[...,1:7].diagonal(dim1=1,dim2=2).any()),'self should never be selected'


def test_90b_actor_obs_has_no_fabricated_peer_positions():
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=90)
    prior=torch.full((2,6),.1)
    obs=hop_observation95_v365(w,prior,prior)
    assert obs.shape==(2,6,95)
    slots=obs[...,47:82].reshape(2,6,5,7)
    assert bool((slots[...,:5]==0).all())
    assert bool((slots[...,5:]==1).all())
    assert w.network.dims.enable_peer_telemetry==0
    assert np.count_nonzero(w.network.data['hello_rx_pose'].numpy())==0


def test_110b_retains_decoded_peers_and_normal_mask():
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=110)
    assert w.network.dims.enable_peer_telemetry==1
    prior=torch.full((2,6),.1)
    obs=hop_observation95_v365(w,prior,prior)
    slots=obs[...,47:82].reshape(2,6,5,7)
    assert bool((slots[...,4]>0).any()),'HELLO110 should yield decoded peer telemetry'


def test_real_90b_fixed_hello_actor_learns_data_and_recipient():
    r=run_one_hop_cpu_v365(envs=4,steps=8,seed=44,batch_size=8,learning_starts=2,
        updates_per_step=1,power_mode='fixed_hello_learn_data',hello_frame_bytes=90)
    assert r['hello_frame_bytes']==90
    assert r['training_updates']==6
    assert r['gcs_packets']+r['peer_packets']>0
    assert r['hello_packets']>0 and r['mac_overflow_worlds']==0
    assert r['mean_p_hello_w']==pytest.approx(.1,abs=3e-7)


def test_90b_110b_byte_count_changes_exactly_80microseconds_per_frame():
    # Using 2Mbps PHY, a complete HELLO frame is 90B->360us or 110B->440us.
    # Measured TX can differ in number across environments; each logged
    # aggregate airtime must remain an exact integer multiple of frame size.
    for n,duration in ((90,360),(110,440)):
        w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=n)
        import warp as wp
        xy=torch.zeros((1,6,2),dtype=torch.float32)
        recipients=torch.zeros((1,6),dtype=torch.int32)
        powers=torch.full((1,6),.1,dtype=torch.float32)
        w.step_radio_power(wp.from_torch(xy),wp.from_torch(recipients),powers,powers)
        a=w.network.data['hello_tx_airtime_us'].numpy()
        assert int(a.sum())>0
        assert bool((a%duration==0).all())


def test_hello_modes_cannot_silently_change_v368_defaults():
    original=make_one_hop_world_v365(envs=1,seed=44)
    assert original.network.dims.enable_peer_telemetry==1
    # Existing API remains 110B unless caller EXPLICITLY opts into 90B.
    v=run_one_hop_cpu_v365(envs=1,steps=3,seed=44,batch_size=2,
        learning_starts=1,updates_per_step=1,power_mode='fixed_hello_learn_data')
    assert v['hello_frame_bytes']==110
    with pytest.raises(ValueError,match='hello_frame_bytes'):
        make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=80)


def test_v369_opt_in_config_and_original_configs_remain_frozen(tmp_path):
    from pathlib import Path
    from scripts.gpu.train_one_hop_power_v365 import load_pilot_config_v365
    baseline=json.loads(Path('configs/v368_compare_hello_powers.json').read_text())
    pilot=json.loads(Path('configs/v369_hello_frame_ablation.json').read_text())
    assert baseline['enabled'] is False
    assert pilot['enabled'] is False and pilot['hello_frame_bytes']==90
    p=tmp_path/'config.json'
    p.write_text(json.dumps(pilot))
    with pytest.raises(ValueError,match='disabled'):
        load_pilot_config_v365(p)
    pilot['enabled']=True
    p.write_text(json.dumps(pilot))
    c=load_pilot_config_v365(p)
    assert c['hello_frame_bytes']==90
    pilot['hello_frame_bytes']=111
    p.write_text(json.dumps(pilot))
    with pytest.raises(ValueError,match='hello_frame_bytes'):
        load_pilot_config_v365(p)
    baseline['enabled']=True
    baseline['hello_frame_bytes']=90
    p.write_text(json.dumps(baseline))
    with pytest.raises(ValueError,match='Old pilot config'):
        load_pilot_config_v365(p)


def test_v369_comparison_one_seed_two_modes_no_world_cuda_parity_claim():
    from scripts.gpu.compare_hello_frames_v369 import compare_hello_frame_v369
    c=compare_hello_frame_v369(seeds=(44,),envs=2,steps=4,
        batch_size=4,learning_starts=2,learner_device='cpu')
    assert c['modes']==[{'hello_frame_bytes':90,'actor_peer_observation_mode':'unknown'},{'hello_frame_bytes':110,'actor_peer_observation_mode':'unknown'},{'hello_frame_bytes':110,'actor_peer_observation_mode':'decoded'}]
    assert c['hello_power_fixed_w']==.1
    assert c['cuda_network_world_parity_tested'] is False
    for mode in ('90_unknown','110_unknown','110_decoded'):
        assert c['aggregates'][mode]['hello_packets']>0
        assert c['aggregates'][mode]['training_updates']>0
        assert math.isfinite(c['aggregates'][mode]['reward_total'])
    with pytest.raises(ValueError,match='distinct'):
        compare_hello_frame_v369(seeds=(44,44),envs=1,steps=2)


def test_hello90_one_hop_neighbor_must_still_have_unexpired_dsdv_route():
    import warp as wp
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=90)
    # No ground-truth position, PHY gain or fabricated timestamp may make
    # an expired DSDV route eligible; behavior holds despite a fresh peer in
    # the physical environment.
    h=hop_mask_v365(w).clone()
    assert w.network.dims.enable_peer_telemetry==0
    s=w.network.data
    wp.to_torch(s['route_expiry'])[:,:6,:]=0
    got=hop_mask_v365(w)
    assert not bool(got[...,1:].any())
    assert bool(got[...,0].all())
    # There are no transient writes into user-provided raw PHY poses.
    np.testing.assert_array_equal(s['hello_rx_pose'].numpy(),0.)


def test_v369_110b_telemetry_hidden_from_actor_without_changing_mask_or_power():
    from scripts.gpu.train_one_hop_power_v365 import mask_actor_peer_telemetry_v369
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=110)
    prior=torch.full((2,6),.1)
    full=hop_observation95_v365(w,prior,prior)
    assert bool((full[...,47:82].reshape(2,6,5,7)[...,4]>0).any())
    old=full.clone()
    hidden=mask_actor_peer_telemetry_v369(full)
    torch.testing.assert_close(full,old,atol=0,rtol=0)
    slots=hidden[...,47:82].reshape(2,6,5,7)
    assert bool((slots[...,:5]==0).all())
    assert bool((slots[...,5:]==1).all())
    torch.testing.assert_close(hidden[...,82:],full[...,82:],atol=0,rtol=0)
    torch.testing.assert_close(hidden[...,:47],full[...,:47],atol=0,rtol=0)
    assert int(w.network.dims.enable_peer_telemetry)==1


def test_v369_110b_unknown_actor_trains_and_keeps_rf_110():
    r=run_one_hop_cpu_v365(envs=2,steps=4,seed=44,batch_size=4,
        learning_starts=2,updates_per_step=1,
        power_mode='fixed_hello_learn_data',hello_frame_bytes=110,
        peer_observation_mode='unknown')
    assert r['hello_frame_bytes']==110
    assert r['hello_peer_telemetry_available'] is True
    assert r['actor_peer_observation_mode']=='unknown'
    assert r['training_updates']==2 and r['hello_packets']>0
    assert r['mac_overflow_worlds']==0


def test_v369_no_fabricated_decoded_pose_in_90b_runner():
    with pytest.raises(ValueError,match='Cannot decode'):
        run_one_hop_cpu_v365(envs=1,steps=2,hello_frame_bytes=90,
            peer_observation_mode='decoded')
    with pytest.raises(ValueError,match='peer_observation_mode'):
        run_one_hop_cpu_v365(envs=1,steps=2,peer_observation_mode='wrong')


def test_v369_90b_vs110b_same_first_episode_and_scene_geometry():
    w90=make_one_hop_world_v365(envs=3,seed=44,hello_frame_bytes=90)
    w110=make_one_hop_world_v365(envs=3,seed=44,hello_frame_bytes=110)
    assert w90.params.hello90_only_v369 is True
    assert w110.params.hello90_only_v369 is False
    assert int(w90.network.dims.enable_peer_telemetry)==0
    assert int(w110.network.dims.enable_peer_telemetry)==1
    for key in ('episode_id','positions','velocities','truth','launch_xy'):
        np.testing.assert_array_equal(
            w90.buffers[key].numpy(),w110.buffers[key].numpy(),
            err_msg=f'Unfair initial world difference: {key}')
    assert int(w90.buffers['episode_id'].numpy().min())==1
    assert int(w110.buffers['episode_id'].numpy().min())==1
    np.testing.assert_array_equal(
        w90.network.data['now'].numpy(),
        w110.network.data['now'].numpy())
    assert int(w90.network.data['now'].numpy()[0])==600_000


def test_v369_invalid_constructor_flags_rejected_without_effect_on_original():
    from dataclasses import replace
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    p=make_world_params(envs=1,steps=2,seed=44)
    assert p.hello90_only_v369 is False
    with pytest.raises(ValueError,match='V369 HELLO90'):
        replace(p,hello90_only_v369=True,obs_schema_v2=False).validate()
    with pytest.raises(ValueError,match='V369 HELLO90'):
        replace(p,hello90_only_v369=True,routing_profile='legacy').validate()
    with pytest.raises(ValueError,match='V369 HELLO90 switch'):
        replace(p,hello90_only_v369=1).validate()
