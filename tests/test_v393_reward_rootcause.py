"""Independent controls for Zhang global-oracle and network delivery reward."""
import pytest
import torch


def _inputs():
    return dict(mission=torch.tensor([12.5], dtype=torch.float32),
                oracle_cognitive=torch.tensor([10.0], dtype=torch.float32),
                oracle_discovery=torch.tensor([2.5], dtype=torch.float32),
                gcs_information_gain=torch.zeros(1),
                peer_information_gain=torch.zeros(1),
                radio_energy_j=torch.zeros(1),
                mac_retry_timeouts=torch.zeros(1),
                failed=torch.zeros(1,dtype=torch.uint8),
                radio_idle_baseline_j=torch.zeros(1))


def test_gcs_delivery_only_cannot_reward_self_evidence_not_received_by_gcs():
    from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
    args=_inputs()
    assert compose_information_reward_v393(**args,mode='zhang_oracle_v392').item()==pytest.approx(12.5)
    assert compose_information_reward_v393(**args,mode='gcs_delivered_v393').item()==pytest.approx(0.)
    assert compose_information_reward_v393(**args,mode='gcs_balanced_v393').item()==pytest.approx(2.5)


def test_gcs_credit_requires_real_gcs_information_gain():
    from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
    x=_inputs(); x['gcs_information_gain']=torch.tensor([1.25])
    assert compose_information_reward_v393(**x,mode='gcs_delivered_v393').item()==pytest.approx(2.5)
    assert compose_information_reward_v393(**x,mode='gcs_balanced_v393').item()==pytest.approx(2.5+30.)


def test_reward_modes_keep_penalties_and_never_modify_baseline_tensors():
    from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
    x=_inputs();x['radio_energy_j']=torch.tensor([.5]);x['mac_retry_timeouts']=torch.tensor([2.])
    a=x['mission'].clone()
    for mode in ('zhang_oracle_v392','gcs_delivered_v393','gcs_balanced_v393'):
        r=compose_information_reward_v393(**x,mode=mode)
        assert bool(torch.isfinite(r).all()) and r.item()<12.5
    torch.testing.assert_close(x['mission'],a)
    assert compose_information_reward_v393(**x,mode='zhang_oracle_v392').item()==pytest.approx(12.5-5.-.04)


def test_invalid_reward_mode_fails_without_silent_fallback():
    from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
    with pytest.raises(ValueError):compose_information_reward_v393(**_inputs(),mode='no_such_mode')


def test_real_trainer_ack_both_modes_and_gcs_objective_cpu():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    base=dict(envs=2,steps=6,seed=44,batch_size=4,learning_starts_transitions=4,
              replay_capacity=64,updates_per_step=1,neighbor82_v377=True,
              hello_frame_bytes=82,actor_obs_mode='compact90',power_mode='learned_both',
              max_learned_power_w=.1,learner_device='cpu')
    for ack in ('fixed','learned'):
        r=run_one_hop_cpu_v365(**base,ack_power_mode=ack,reward_information_mode_v393='gcs_delivered_v393')
        assert r['training_updates']==5 and r['reward_information_mode_v393']=='gcs_delivered_v393'
        assert r['max_p_ack_setting_w']<=.100001 and r['mac_overflow_worlds']==0


def test_legacy_dsdv_cannot_accidentally_enable_gcs_only_without_network_gain():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    with pytest.raises(ValueError,match='Neighbor82'):
        run_one_hop_cpu_v365(envs=1,steps=2,reward_information_mode_v393='gcs_delivered_v393')
