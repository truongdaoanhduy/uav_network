"""Parameterize scientific reward ablations without altering frozen Zhang baseline."""
import pytest
import torch
from scripts.gpu.one_hop_reward_v393 import coefficients_v393,compose_information_reward_v393
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from tests.test_v393_reward_rootcause import _inputs

@pytest.mark.parametrize('local,gcs,expected',[ (1.,2.,15.),(.5,8.,15.),(.25,12.,15.) ])
def test_exact_weighted_information_composition(local,gcs,expected):
    x=_inputs();x['mission']=torch.tensor([12.5]);x['oracle_cognitive']=torch.tensor([10.]);x['oracle_discovery']=torch.tensor([2.5]);x['gcs_information_gain']=torch.tensor([1.25]);
    out=compose_information_reward_v393(**x,mode='weighted_gcs_v394',
                local_weight_v394=local,gcs_weight_v394=gcs)
    assert out.item()==pytest.approx(local*12.5+gcs*1.25)

@pytest.mark.parametrize('bad',[(float('nan'),2),(1.,float('inf')),(-1.,2.),(1.,-0.1),(1.1,2.),(1.,100.)])
def test_invalid_weight_pair_rejected(bad):
    with pytest.raises(ValueError):coefficients_v393('weighted_gcs_v394',*bad)


def test_weight_settings_rejected_for_original_reward_mode():
    with pytest.raises(ValueError):coefficients_v393('zhang_oracle_v392',.5,8.)


def test_weighted_reward_real_fp32_training_both_ack_modes():
    base=dict(envs=2,steps=8,seed=44,batch_size=4,
      learning_starts_transitions=4,updates_per_step=1,replay_capacity=64,
      neighbor82_v377=True,hello_frame_bytes=82,actor_obs_mode='compact90',
      max_learned_power_w=.1,power_mode='learned_both',learner_device='cpu',
      reward_information_mode_v393='weighted_gcs_v394',
      reward_local_weight_v394=.5,reward_gcs_weight_v394=8.)
    for ack in ('fixed','learned'):
        r=run_one_hop_cpu_v365(**base,ack_power_mode=ack)
        assert r['training_updates']==7 and r['reward_local_weight_v394']==.5
        assert r['reward_gcs_weight_v394']==8.
        assert r['gcs_information_bonus']==pytest.approx(8.*r['gcs_info_gain_v387'])
        assert r['max_p_hello_setting_w']<=.100001 and r['max_p_data_setting_w']<=.100001
        assert r['max_p_ack_setting_w']<=.100001 and r['mac_overflow_worlds']==0


def test_weighted_reward_checkpoint_resume_requires_same_weights(tmp_path):
    a=dict(envs=2,steps=8,seed=44,batch_size=4,learning_starts_transitions=4,
      updates_per_step=1,replay_capacity=64,neighbor82_v377=True,
      hello_frame_bytes=82,actor_obs_mode='compact90',power_mode='learned_both',
      ack_power_mode='fixed',learner_device='cpu',reward_information_mode_v393='weighted_gcs_v394',
      reward_local_weight_v394=.5,reward_gcs_weight_v394=8.)
    reference=run_one_hop_cpu_v365(**a)
    ck=tmp_path/'weighted.pt'
    run_one_hop_cpu_v365(**a,checkpoint_path=ck,stop_after_steps=4)
    restored=run_one_hop_cpu_v365(**a,resume_path=ck)
    for k in ('reward_total','gcs_information_bonus','gcs_packets','mac_retries'):
        assert restored[k]==pytest.approx(reference[k],abs=1e-4),k
    with pytest.raises(ValueError,match='contract mismatch'):
        run_one_hop_cpu_v365(**dict(a,reward_gcs_weight_v394=12.),resume_path=ck)
