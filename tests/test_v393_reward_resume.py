"""V393 opt-in scientific reward must survive 5D ACK checkpoints and not pollute V392."""
from pathlib import Path
import pytest
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365


def _params():
    return dict(envs=2,steps=10,seed=44,batch_size=4,learning_starts_transitions=4,
                updates_per_step=1,replay_capacity=64,epsilon=.3,
                neighbor82_v377=True,hello_frame_bytes=82,
                actor_obs_mode='compact90',power_mode='learned_both',
                max_learned_power_w=.1,ack_power_mode='learned',learner_device='cpu')


def test_gcs_reward_ack_learned_split_resume_matches_uninterrupted(tmp_path:Path):
    args=dict(_params(),reward_information_mode_v393='gcs_delivered_v393')
    complete=run_one_hop_cpu_v365(**args)
    ck=tmp_path/'v393_gcs.pt'
    partial=run_one_hop_cpu_v365(**args,checkpoint_path=ck,stop_after_steps=4)
    resumed=run_one_hop_cpu_v365(**args,resume_path=ck)
    assert partial['steps_this_invocation']==4
    assert resumed['resume_start_step']==4
    for k in ('reward_total','v393_oracle_information_reward_total','v393_adjusted_mission_total',
              'gcs_packets','gcs_offered_cutoff','ack_phy_ok','ack_phy_fail',
              'mac_retries','mac_actual_retransmit_starts_v393',
              'energy_total_battery_drain_j','training_updates'):
        assert resumed[k]==pytest.approx(complete[k],rel=1e-5,abs=1e-4),k


def test_scientific_reward_checkpoint_cannot_resume_different_objective(tmp_path:Path):
    args=dict(_params(),reward_information_mode_v393='gcs_delivered_v393')
    ck=tmp_path/'v393_gcs.pt'
    run_one_hop_cpu_v365(**args,checkpoint_path=ck,stop_after_steps=4)
    with pytest.raises(ValueError,match='contract mismatch'):
        run_one_hop_cpu_v365(**dict(args,reward_information_mode_v393='gcs_balanced_v393'),resume_path=ck)


def test_v401_auto_c3_is_explicit_new_objective_and_old_v392_can_be_requested():
    args=_params();a=run_one_hop_cpu_v365(**args)
    b=run_one_hop_cpu_v365(**dict(args,reward_information_mode_v393='zhang_oracle_v392'))
    assert a['reward_information_mode_v393']=='gcs_c3_strict_v401'
    assert b['reward_information_mode_v393']=='zhang_oracle_v392'
    # Replacing a global-oracle reward with delivered-only reward changes
    # the scientific learning objective; do not pretend bit-exact legacy parity.
    assert a['reward_total']!=pytest.approx(b['reward_total'])
