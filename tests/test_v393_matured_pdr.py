"""PDR maturity is a cohort eligibility condition, NOT a cutoff ratio label."""
import pytest
from scripts.gpu import one_hop_metrics_v387 as metrics


def _row(*,offered,received,matured,invalid=False):
    return dict(generated_to_gcs=offered,delivered_to_gcs=received,
       pdr_matured_at_cutoff=matured,cohort_invalid=invalid,
       gcs_delivered_wire_bits=received*100,hello_generated=1,
       mean_e2e_delay_ms=100.0 if received else None)


def test_matured_pdr_excludes_unfinished_and_invalid_episodes(monkeypatch):
    rows=[_row(offered=10,received=7,matured=True),
          _row(offered=10,received=9,matured=False),
          _row(offered=10,received=10,matured=True,invalid=True)]
    monkeypatch.setattr(metrics,'completed_neighbor82_before_reset_v387',lambda *_:rows)
    d=metrics.accumulate_neighbor82_completed_v387(None,None)
    assert d['completed_episodes']==3
    assert d['valid_completed_episodes']==2
    assert d['matured_valid_completed_episodes_v393']==1
    assert d['matured_valid_offered_v393']==10
    assert d['matured_valid_received_v393']==7
    assert d['matured_valid_pdr_percent_v393']==pytest.approx(70.0)
    assert d['unmatured_episodes']==1


def test_no_matured_cohorts_means_pdr_undefined_not_fake_100_percent(monkeypatch):
    monkeypatch.setattr(metrics,'completed_neighbor82_before_reset_v387',lambda *_:[
        _row(offered=2,received=2,matured=False)])
    d=metrics.accumulate_neighbor82_completed_v387(None,None)
    assert d['matured_valid_pdr_percent_v393'] is None
    assert d['matured_valid_completed_episodes_v393']==0


def test_maturity_accumulates_only_new_episode_cohorts(monkeypatch):
    rows=[_row(offered=4,received=3,matured=True)]
    monkeypatch.setattr(metrics,'completed_neighbor82_before_reset_v387',lambda *_:rows)
    r=metrics.accumulate_neighbor82_completed_v387(None,None)
    r2=metrics.accumulate_neighbor82_completed_v387(None,None,r)
    assert r2['matured_valid_completed_episodes_v393']==2
    assert r2['matured_valid_pdr_percent_v393']==pytest.approx(75.)
