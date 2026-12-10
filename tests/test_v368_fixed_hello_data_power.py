"""V368: fixed periodic HELLO power, learned XY/DATA power/direct recipient."""
import math
import numpy as np
import pytest
import torch

from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365,load_pilot_config_v365


def obs_for_test(batch=8):
    o=torch.zeros((batch,6,95),dtype=torch.float32)
    o[...,9]=1.
    o[..., -8]=1.
    o[..., -1]=1.
    return o


def test_hello_head_is_removed_and_action_is_exactly_fixed():
    model=HybridMATD3V344(obs_dim=95,seed=44,fixed_hello_power_w=.1)
    assert model.actors[0][-1].out_features==11 # XY2+P_DATA1+recipient8
    ref=2.*(.1-.025)/(.5-.025)-1.
    o=obs_for_test()
    for epsilon in (0.,1.):
        for _ in range(3):
            a=model.act(o,epsilon=epsilon,noise_std=.7)
            assert a['continuous'].shape==(8,6,4)
            torch.testing.assert_close(a['continuous'][...,2],torch.full((8,6),ref),atol=1e-7,rtol=0)
    # Exhausted UAV never broadcasts even though configured P_HELLO is fixed.
    o[:,0,9]=0.
    a=model.act(o,epsilon=1.)
    assert bool((a['continuous'][:,0,:2]==0.).all())
    assert bool((a['continuous'][:,0,2:]==-1.).all())
    assert bool((a['destination'][:,0]==0).all())


def test_fixed_hello_no_target_smoothing_and_learn_data_head_gradient():
    model=HybridMATD3V344(obs_dim=95,seed=44,fixed_hello_power_w=.1)
    o=obs_for_test(10)
    reference=2.*(.1-.025)/(.5-.025)-1.
    for _ in range(3):
        a=model._target_actions(o)
        torch.testing.assert_close(a[...,2],torch.full((10,6),reference),atol=1e-7,rtol=0)
    act=model.act(o,epsilon=.3)
    batch=dict(observation=o,next_observation=o.clone(),
        continuous=act['continuous'],one_hot=act['one_hot'],
        reward=torch.ones(10),terminated=torch.zeros(10))
    model.update(batch)
    result=model.update(batch)
    assert result['updates']==2 and math.isfinite(result['actor_loss'])
    assert result['hello_power_tanh_saturation_fraction'] is None
    for u in range(6):
        grad=model.actors[u][-1].weight.grad
        assert grad.shape[0]==11
        assert float(grad[2].abs().sum())>0. # actually learns P_DATA
        assert float(grad[3:].abs().sum())>0. # actually learns recipient


def test_fixed_hello_replay_fails_closed_on_power_mismatch():
    model=HybridMATD3V344(obs_dim=95,seed=44,fixed_hello_power_w=.1)
    o=obs_for_test(4)
    action=model.act(o,epsilon=.0)
    bad=action['continuous'].clone()
    bad[...,2]=0.
    batch=dict(observation=o,next_observation=o,
        continuous=bad,one_hot=action['one_hot'],
        reward=torch.ones(4),terminated=torch.zeros(4))
    with pytest.raises(ValueError,match="fixed HELLO"):
        model.update(batch)


def test_real_cpu_one_hop_fixed_hello_learns_data_and_delivers():
    r=run_one_hop_cpu_v365(envs=4,steps=8,seed=44,batch_size=8,learning_starts=2,
                            updates_per_step=1,power_mode='fixed_hello_learn_data')
    assert r['training_updates']==6
    assert r['hello_power_learned'] is False
    assert r['data_power_learned'] is True
    assert r['actor_continuous_learned_dim']==3
    assert r['hello_packets']>0
    assert r['gcs_packets']+r['peer_packets']>0
    assert r['mean_p_hello_w']==pytest.approx(.1,abs=2e-7)
    assert .025<=r['mean_p_data_w']<=.5
    assert r['mac_overflow_worlds']==0


def test_original_learned_both_still_unmodified():
    m=HybridMATD3V344(obs_dim=95,seed=44)
    assert m.actors[0][-1].out_features==12
    a=m.act(obs_for_test(1),epsilon=0.)
    assert a['continuous'].shape==(1,6,4)
    r=run_one_hop_cpu_v365(envs=2,steps=4,seed=44,batch_size=4,learning_starts=0,
                           updates_per_step=1,power_mode='learned_both')
    assert r['training_updates']==3
    assert r['hello_power_learned'] is True
    assert r['data_power_learned'] is True


def test_new_opt_in_config_never_changes_v365_baseline(tmp_path):
    import json
    from pathlib import Path
    base=json.loads(Path('configs/v365_optional_hop_power.json').read_text())
    fresh=json.loads(Path('configs/v368_compare_hello_powers.json').read_text())
    assert base['enabled'] is False and fresh['enabled'] is False
    fresh['enabled']=True
    fp=tmp_path/'v368.json'
    fp.write_text(json.dumps(fresh))
    validated=load_pilot_config_v365(fp)
    assert validated['power_mode']=='fixed_hello_learn_data'
    fresh['actor_action']='xy2 + fake'
    fp.write_text(json.dumps(fresh))
    with pytest.raises(ValueError,match='actor_action'):
        load_pilot_config_v365(fp)
    fresh=dict(base,enabled=True,power_mode='fixed_hello_learn_data')
    fp.write_text(json.dumps(fresh))
    with pytest.raises(ValueError,match='power'):
        load_pilot_config_v365(fp)


def test_v368_paired_seed_cli_summary_and_no_overwrite(tmp_path):
    from scripts.gpu.compare_hello_modes_v368 import run_comparison
    r=run_comparison(seeds=(44,),envs=2,steps=4,batch_size=4,
        learning_starts=1,updates_per_step=1,learner_device='cpu')
    assert set(r['aggregate'])=={'learned_both','fixed_hello_learn_data'}
    assert r['hello_frame_bytes']==110 and r['hello_period_s']==.5
    for m in r['aggregate']:
        assert r['aggregate'][m]['training_updates']>0
        assert r['aggregate'][m]['hello_packets']>0
        assert math.isfinite(r['aggregate'][m]['reward_total'])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires NVIDIA GPU')
def test_v368_actual_cuda_learner_cpu_network_fixed_power():
    r=run_one_hop_cpu_v365(
        envs=2,steps=4,seed=44,batch_size=4,learning_starts=2,
        updates_per_step=1,power_mode='fixed_hello_learn_data',
        learner_device='cuda:0')
    assert r['learner_device']=='cuda:0'
    assert r['world_device']=='cpu'
    assert r['training_updates']==2
    assert r['mean_p_hello_w']==pytest.approx(.1,abs=2e-7)
    assert r['mac_overflow_worlds']==0
