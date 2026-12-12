"""V371 max-100mW fair RF policy and exact radio-battery counterfactual tests."""
from __future__ import annotations
import math
import pytest
import torch

from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

P_MIN=.025
P_MAX=.5
MAX_FAIR=.1
NORM_MAX=2*(MAX_FAIR-P_MIN)/(P_MAX-P_MIN)-1


@pytest.mark.parametrize('fixed', [None,.1])
def test_fair_policy_both_power_heads_physically_bounded(fixed):
    model=HybridMATD3V344(obs_dim=60,device='cpu',seed=44,
        fixed_hello_power_w=fixed,max_learned_power_w=MAX_FAIR)
    # Test all-tanh endpoint mapping, not just sampled actions.
    n=model.actor_policy_cont_dim
    for endpoint,watts in ((-1.,P_MIN),(1.,MAX_FAIR)):
        raw=torch.full((2,6,n),endpoint)
        executed=model._policy_to_executed_cont(raw)
        actual=P_MIN+(P_MAX-P_MIN)*(executed[...,2:]+1)/2
        if fixed is not None:
            assert torch.allclose(actual[...,0],torch.full((2,6),.1),atol=1e-7)
            assert torch.allclose(actual[...,1],torch.full((2,6),watts),atol=1e-7)
        else:
            assert torch.allclose(actual,torch.full_like(actual,watts),atol=1e-7)
    assert model.learned_power_max_w==.1


@pytest.mark.parametrize('mode', ['fixed_hello_learn_data','learned_both'])
def test_fair_policy_actual_world_control_never_exceeds_100mw(mode):
    r=run_one_hop_cpu_v365(envs=3,steps=8,seed=44,batch_size=6,
        learning_starts=2,power_mode=mode,hello_frame_bytes=90,
        actor_obs_mode='nopeer60',max_learned_power_w=.1)
    assert r['max_learned_power_w']==.1
    assert r['max_p_hello_setting_w']<=.1000001
    assert r['max_p_data_setting_w']<=.1000001
    assert r['mean_p_hello_w']<=.1000001
    assert r['mean_p_data_w']<=.1000001
    assert r['training_updates']==6
    if mode=='fixed_hello_learn_data':
        assert r['mean_p_hello_w']==pytest.approx(.1,abs=1e-7)
    else:
        assert r['mean_p_hello_w']<.1


def test_v375_default_is_fair100mw_and_historical_500mw_requires_explicit_optin():
    m=HybridMATD3V344(obs_dim=60,seed=44)
    assert m.learned_power_max_w==.1
    old_500=HybridMATD3V344(obs_dim=60,seed=44,max_learned_power_w=.5)
    assert old_500.learned_power_max_w==.5
    for v in (.01,.6,float('nan'),float('inf')):
        with pytest.raises(ValueError,match='max_learned_power_w'):
            HybridMATD3V344(obs_dim=60,max_learned_power_w=v)
    with pytest.raises(ValueError,match='max_learned_power_w'):
        run_one_hop_cpu_v365(envs=1,steps=2,max_learned_power_w=.8)
    with pytest.raises(ValueError,match='must be'):
        run_one_hop_cpu_v365(envs=1,steps=2,max_learned_power_w=.01)


def test_temporary_fair_both_modes_proper_seed_and_budget():
    from scripts.gpu.compare_power_fair_v371 import compare_power_fair_v371
    report=compare_power_fair_v371(seeds=(44,),envs=2,steps=5,
            batch_size=4,learner_device='cpu',hello_frame_bytes=90,
            actor_obs_mode='nopeer60')
    assert report['max_learned_hello_w']==.1
    assert report['max_learned_data_w']==.1
    assert len(report['runs'])==2
    assert report['power_ceiling_enforced_on_learner_and_warmup']
    assert all(row['max_p_hello_setting_w']<=.1000001 for row in report['runs'])
    assert all(row['max_p_data_setting_w']<=.1000001 for row in report['runs'])


def test_pa_model_delta_only_when_radio_transmits():
    from scripts.gpu.endurance_power_v371 import radio_pa_power_dc_w, lifetime_analytic_v371
    assert radio_pa_power_dc_w(.1)==pytest.approx(1.)
    assert radio_pa_power_dc_w(.5)==pytest.approx(3.)
    e=lifetime_analytic_v371(
        battery_j=220000.,hover_w=183.49,idle_w=.2,
        hello_tx_airtime_fraction=2*110*8/(2e6),
        data_tx_airtime_fraction=0.,
        hello_power_w=.5,data_power_w=.1,
    )
    baseline=lifetime_analytic_v371(
        battery_j=220000.,hover_w=183.49,idle_w=.2,
        hello_tx_airtime_fraction=2*110*8/(2e6),
        data_tx_airtime_fraction=0.,
        hello_power_w=.1,data_power_w=.1,
    )
    assert 0<baseline['hours']-e['hours']<0.0001
    assert e['pct_battery_hello_extra_vs_0p1']<.002
    assert e['seconds']<baseline['seconds']


def test_fair_target_policy_smoothing_cannot_escape_100mw():
    m=HybridMATD3V344(obs_dim=60,seed=44,max_learned_power_w=.1)
    o=torch.zeros((4,6,60))
    o[...,9]=1.
    o[...,-8]=1.
    actions=m._target_actions(o)
    cap_norm=2*(.1-.025)/(.5-.025)-1.
    assert bool((actions[...,2:4]<=cap_norm+1e-6).all())
    assert bool((actions[...,2:4]>=-1.-1e-6).all())


def test_real_110byte_hover_100vs500mw_last_nonzero_and_no_reserve():
    from scripts.gpu.endurance_power_v371 import hover_to_depletion_v371
    safe=hover_to_depletion_v371(hello_w=.5,seed=44,frame_bytes=110,
        extended_horizon=1600,hard_stop_steps=1205,
        enforce_full_step_reserve=True)
    exhausted=hover_to_depletion_v371(hello_w=.5,seed=44,frame_bytes=110,
        extended_horizon=1600,hard_stop_steps=1205,
        enforce_full_step_reserve=False)
    assert safe['status']=='retired_at_full_step_reserve'
    # D5-17 adds 8 concurrent ACK streams at 3 W to the historical bound;
    # the reserve is not subtracted as actual consumption.
    assert safe['safety_reserve_j']==pytest.approx((804.638 + 8 * 3) * 1.00001,abs=.01)
    assert safe['safety_reserve_retirement_step']==1195
    assert 0<safe['remaining_j_at_start_of_retirement_step'][0]<safe['safety_reserve_j']
    assert exhausted['status']=='all_six_battery_physically_depleted'
    assert exhausted['first_full_depletion_step']==1198
    assert exhausted['total_rf_pa_hello_extra_j_vs_0p1_for_measured_airtime'][0]==pytest.approx(2.10144,abs=.005)


def test_v371_configs_require_explicit_optin_and_exact_100mw(tmp_path):
    import json
    from pathlib import Path
    from scripts.gpu.train_one_hop_power_v365 import load_pilot_config_v365
    for name,mode in [('v371_fair100mw_hello90_actor60.json','nopeer60'),
                      ('v371_fair100mw_hello110_actor90.json','compact90')]:
        c=json.loads((Path('configs')/name).read_text())
        assert c['enabled'] is False
        assert c['max_learned_power_w']==.1
        target=tmp_path/name
        target.write_text(json.dumps(c))
        with pytest.raises(ValueError,match='disabled'):
            load_pilot_config_v365(target)
        c['enabled']=True
        target.write_text(json.dumps(c))
        assert load_pilot_config_v365(target)['max_learned_power_w']==.1
        assert load_pilot_config_v365(target)['actor_obs_mode']==mode
        c['max_learned_power_w']=.5
        target.write_text(json.dumps(c))
        with pytest.raises(ValueError,match='max_learned_power_w'):
            load_pilot_config_v365(target)
