"""V392 learned ACK checkpoint must restore 5D replay and per-UAV PHY state."""
from pathlib import Path
import pytest
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365


def test_learned_ack_split_and_resume_matches_uninterrupted_cpu(tmp_path:Path):
    kwargs=dict(envs=2,steps=10,seed=44,batch_size=4,
        learning_starts_transitions=4,updates_per_step=1,
        replay_capacity=32,epsilon=.3,neighbor82_v377=True,
        hello_frame_bytes=82,actor_obs_mode='compact90',
        max_learned_power_w=.1,power_mode='learned_both',
        ack_power_mode='learned',learner_device='cpu')
    full=run_one_hop_cpu_v365(**kwargs)
    ck=tmp_path/'learned_ack.pt'
    half=run_one_hop_cpu_v365(**kwargs,checkpoint_path=ck,stop_after_steps=4)
    assert ck.exists() and half['steps_this_invocation']==4
    resumed=run_one_hop_cpu_v365(**kwargs,resume_path=ck)
    assert full['training_updates']==resumed['training_updates']>0
    assert resumed['resume_start_step']==4
    for key in ('reward_total','energy_ack_tx_j','energy_total_battery_drain_j',
                'ack_phy_ok','ack_phy_fail','mac_retries','gcs_packets',
                'gcs_offered_cutoff','max_p_ack_setting_w','mean_p_ack_setting_w'):
        assert resumed[key]==pytest.approx(full[key],rel=1e-5,abs=2e-4),key


def test_learned_ack_rejects_incompatible_fixed_checkpoint(tmp_path:Path):
    kwargs=dict(envs=1,steps=4,seed=44,batch_size=2,
        learning_starts_transitions=2,updates_per_step=1,
        replay_capacity=16,neighbor82_v377=True,hello_frame_bytes=82,
        actor_obs_mode='compact90',max_learned_power_w=.1,
        power_mode='learned_both',learner_device='cpu')
    ck=tmp_path/'fixed.pt'
    run_one_hop_cpu_v365(**kwargs,ack_power_mode='fixed',checkpoint_path=ck,stop_after_steps=2)
    with pytest.raises(ValueError,match='contract mismatch'):
        run_one_hop_cpu_v365(**kwargs,ack_power_mode='learned',resume_path=ck)
