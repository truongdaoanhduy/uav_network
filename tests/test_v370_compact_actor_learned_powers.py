"""V370 lean actor 90D + two real learned RF power policies."""
from pathlib import Path
import json

import pytest
import torch

from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_observation95_v365
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365, load_pilot_config_v365
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def test_compact_95to90_fields_exact_and_no_hidden_leakage():
    # Each peer slot = [dx, dy, dvx, dvy, present, age, redundant distance]
    o=torch.arange(3*6*95,dtype=torch.float32).reshape(3,6,95)
    c=compact_peer_distance_v370(o)
    assert c.shape==(3,6,90)
    torch.testing.assert_close(c[...,:47],o[...,:47])
    torch.testing.assert_close(c[...,47:77],o[...,47:82].reshape(3,6,5,7)[...,:6].reshape(3,6,30))
    torch.testing.assert_close(c[...,77:],o[...,82:])
    before=o.clone()
    o[...,47:82].reshape(3,6,5,7)[...,6]=999999
    torch.testing.assert_close(compact_peer_distance_v370(o),c,atol=0,rtol=0)
    torch.testing.assert_close(before[...,:47],o[...,:47],atol=0,rtol=0)


def test_compact_90d_preserves_8way_mask_and_local_alive():
    w=make_one_hop_world_v365(envs=2,seed=44)
    power=torch.full((2,6),.1)
    obs=hop_observation95_v365(w,power,power)
    compact=compact_peer_distance_v370(obs)
    torch.testing.assert_close(compact[...,-8:],obs[...,-8:])
    torch.testing.assert_close(compact[...,9],obs[...,9])
    for mode in ('learned_both','fixed_hello_learn_data'):
        m=HybridMATD3V344(obs_dim=90,seed=44,
                          fixed_hello_power_w=.1 if mode=='fixed_hello_learn_data' else None)
        a=m.act(compact,epsilon=1)
        assert a['continuous'].shape==(2,6,4)
        assert a['destination'].shape==(2,6)
        assert bool(compact[...,-8:].gather(-1,a['destination'].unsqueeze(-1)).all())
        assert m.actors[0][-1].out_features==(12 if mode=='learned_both' else 11)


@pytest.mark.parametrize('mode,heads', [('fixed_hello_learn_data',3),('learned_both',4)])
def test_compact_90d_full_network_and_matd3_update(mode,heads):
    r=run_one_hop_cpu_v365(envs=3,steps=7,seed=44,batch_size=6,learning_starts=2,
        updates_per_step=1,power_mode=mode,hello_frame_bytes=110,
        actor_obs_mode='compact90')
    assert r['actor_obs_dim']==90
    assert r['actor_continuous_learned_dim']==heads
    assert r['training_updates']==5
    assert r['hello_packets']>0
    assert r['peer_packets']+r['gcs_packets']>0
    assert r['mac_overflow_worlds']==0
    if mode=='fixed_hello_learn_data':
        assert r['mean_p_hello_w']==pytest.approx(.1,abs=1e-7)
    else:
        assert .025<=r['mean_p_hello_w']<=.5


def test_v370_power_mode_comparison_two_scenarios():
    from scripts.gpu.compare_actor_power_v370 import compare_actor_power_modes_v370
    r=compare_actor_power_modes_v370(seeds=(44,),envs=2,steps=5,batch_size=4,
                                      learning_starts=2,learner_device='cpu',
                                      hello_frame_bytes=110)
    assert len(r['runs'])==2
    assert set(r['aggregate'])=={'fixed_hello_learn_data','learned_both'}
    assert r['actor_obs_dim']==90
    for k in r['aggregate']:
        assert r['aggregate'][k]['training_updates']>0
        assert r['aggregate'][k]['hello_packets']>0


def test_compact_does_not_change_v369_default():
    r=run_one_hop_cpu_v365(envs=1,steps=3,batch_size=2,
        learning_starts=1,power_mode='fixed_hello_learn_data')
    assert r['actor_obs_dim']==95
    assert r['hello_frame_bytes']==110
    with pytest.raises(ValueError,match='actor_obs_mode'):
        run_one_hop_cpu_v365(envs=1,steps=2,actor_obs_mode='trim_everything')


def test_v370_config_optin_strict_and_legacy_unchanged(tmp_path):
    p=Path('configs/v370_compact_actor_power.json')
    cfg=json.loads(p.read_text())
    assert cfg['enabled'] is False
    out=tmp_path/'v370.json'
    cfg['enabled']=True
    out.write_text(json.dumps(cfg))
    got=load_pilot_config_v365(out)
    assert got['actor_obs_mode']=='compact90'
    assert got['power_mode']=='fixed_hello_learn_data'
    cfg['actor_obs_mode']='invalid'
    out.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='actor_obs_mode'):
        load_pilot_config_v365(out)
    cfg['actor_obs_mode']='compact90'
    cfg['hello_frame_bytes']=120
    out.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='hello_frame_bytes'):
        load_pilot_config_v365(out)


def test_v370_dsdv90_nopeer60_removes_all_35d_without_fabricating_pose():
    from scripts.gpu.compact_actor_obs_v370 import compact_no_peer_v370
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=90)
    p=torch.full((2,6),.1)
    raw=hop_observation95_v365(w,p,p)
    lean=compact_no_peer_v370(raw)
    assert lean.shape==(2,6,60)
    torch.testing.assert_close(lean[...,:47],raw[...,:47],atol=0,rtol=0)
    torch.testing.assert_close(lean[...,47:],raw[...,82:],atol=0,rtol=0)
    assert w.network.dims.enable_peer_telemetry==0
    for mode in ('fixed_hello_learn_data','learned_both'):
        m=HybridMATD3V344(
            obs_dim=60,seed=44,
            fixed_hello_power_w=.1 if mode=='fixed_hello_learn_data' else None)
        a=m.act(lean,epsilon=1)
        assert a['continuous'].shape==(2,6,4)
        assert bool(lean[...,-8:].gather(-1,a['destination'].unsqueeze(-1)).all())
    with pytest.raises(ValueError,match='nopeer60 requires'):
        run_one_hop_cpu_v365(envs=1,steps=2,hello_frame_bytes=110,actor_obs_mode='nopeer60')


@pytest.mark.parametrize('mode,dim', [('fixed_hello_learn_data',3),('learned_both',4)])
def test_v370_dsdv90_nopeer60_real_network_training(mode,dim):
    r=run_one_hop_cpu_v365(envs=3,steps=7,seed=44,batch_size=6,
                           learning_starts=2,actor_obs_mode='nopeer60',
                           hello_frame_bytes=90,power_mode=mode)
    assert r['actor_obs_dim']==60 and r['actor_continuous_learned_dim']==dim
    assert r['training_updates']==5 and r['hello_packets']>0
    assert r['gcs_packets']+r['peer_packets']>0
    assert r['mac_overflow_worlds']==0


def test_v370_nopeer60_config_must_be_dsdv90(tmp_path):
    import copy
    p=Path('configs/v370_compact_hello90_actor60.json')
    c=json.loads(p.read_text())
    assert c['enabled'] is False and c['actor_obs_mode']=='nopeer60'
    c['enabled']=True
    path=tmp_path/'nopeer.json'
    path.write_text(json.dumps(c))
    loaded=load_pilot_config_v365(path)
    assert loaded['actor_obs_mode']=='nopeer60' and loaded['hello_frame_bytes']==90
    c['hello_frame_bytes']=110
    path.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='nopeer60 requires'):
        load_pilot_config_v365(path)
