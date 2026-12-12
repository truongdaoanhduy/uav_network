"""Real complete-episode packet cohorts; no MATD3 training or synthetic PDR."""
import pytest
from scripts.gpu.evaluate_terminal_pdr_v394 import evaluate_terminal_pdr_v394

@pytest.mark.parametrize('seed',[44,45,46])
def test_neighbor82_real_world_complete_mature_pdr_with_offer_silence(seed):
    r=evaluate_terminal_pdr_v394(seed=seed,envs=2,horizon=26,offer_steps=3)
    assert r['episode_completed'] is True
    assert r['episode_horizon']==26
    assert r['terminal_episodes']==2
    assert r['gcs_offered']>0
    assert r['cohort_invalid_count']==0
    assert r['matured_valid_pdr_percent'] is not None
    assert 0<=r['matured_valid_pdr_percent']<=100.
    assert r['completed_gcs_received']<=r['completed_gcs_offered']
    assert r['completed_gcs_offered']==r['gcs_offered']
    assert r['radio_power_max_w']<=.100001


def test_no_offers_maturity_is_undefined_not_fake_100_percent():
    r=evaluate_terminal_pdr_v394(seed=44,envs=1,horizon=26,offer_steps=0)
    assert r['episode_completed'] and r['gcs_offered']==0
    assert r['matured_valid_pdr_percent'] is None


def test_invalid_grace_duration_rejected():
    with pytest.raises(ValueError,match='offer_steps'):
        evaluate_terminal_pdr_v394(seed=44,envs=1,horizon=7,offer_steps=7)


def test_observed_pdr_before_tail_is_distinct_from_episode_final_pdr():
    r=evaluate_terminal_pdr_v394(seed=44,envs=2,horizon=26,offer_steps=3)
    early=r['offer_window_cutoff']
    assert early['offered']>0
    assert early['received']<=early['offered']
    assert early['cutoff_pdr_percent'] is not None
    assert early['offered']==r['gcs_offered']
    assert 0<=early['cutoff_pdr_percent']<=100
    assert r['matured_valid_pdr_percent'] is not None
