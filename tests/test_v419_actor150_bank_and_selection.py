"""V419 Actor150 cadence, source authenticity and holdout-free selection."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pytest
import torch

from baselines_clean.v419_actor_bank import V419ActorBank,expected_steps,read_bank,sha256_file
from scripts.v419_deferred_val100_test1000 import rank_validation,combine_chunks


@dataclass
class _Cfg:
    tau:float=.01


class _Mock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg=_Cfg()
        self.obs_dim=91
        self.cont_dim=5
        self.disc_dim=8
        self.actor=torch.nn.Linear(2,1)


def _bank(root,resume=None,stride=150):
    return V419ActorBank(root,algo='matd3',seed=44,train_envs=1024,
        stride=stride,horizon=1000,obs_dim=91,cont_dim=5,disc_dim=8,
        tau=.01,xy_geometry='radial_disk',share_param=True,
        source_digest='deadbeef',resume_step=resume)


def test_old_and_new_snapshot_count_by_steps_vs_transitions():
    assert expected_steps(0,150)==[0]
    assert expected_steps(300,150)==[0,150,300]
    assert expected_steps(350,150)==[0,150,300,350]
    assert len(expected_steps(10000,150))==68
    assert 150*1024==153600
    assert 100*4096==409600  # FASTGRID remains stride100
    assert len(expected_steps(20000,150))==135
    assert len(expected_steps(5000,100))==51
    with pytest.raises(ValueError):expected_steps(-1,100)
    with pytest.raises(ValueError):expected_steps(1,0)


def test_actor_only_strict_digest_final_and_immutable_files(tmp_path):
    agent=_Mock()
    bank=_bank(tmp_path/'bank')
    assert bank.capture(agent,step=0,updates=0,completed_episodes=0)
    assert not bank.capture(agent,step=10,updates=15,completed_episodes=1)
    with torch.no_grad():agent.actor.weight.add_(1)
    assert bank.capture(agent,step=150,updates=600,completed_episodes=110)
    assert bank.capture(agent,step=205,updates=820,completed_episodes=130,final=True)
    b=read_bank(bank.root)
    assert [e['vector_step'] for e in b['snapshots']]==[0,150,205]
    assert [e['transitions'] for e in b['snapshots']]==[0,153600,209920]
    saved=bank.root/b['snapshots'][1]['file']
    payload=torch.load(saved,map_location='cpu',weights_only=True)
    assert payload['schema']=='V419_ACTOR_ONLY_1'
    assert 'critic' not in payload and 'replay' not in payload
    assert payload['actor_state']
    with pytest.raises(ValueError,match='finalized'):
        bank.capture(agent,step=300,updates=1000,completed_episodes=200)
    data=saved.read_bytes()
    saved.write_bytes(data[:100])
    with pytest.raises(ValueError,match='SHA256'):
        read_bank(bank.root)


def test_resume_quarantine_after_earlier_checkpoint(tmp_path):
    agent=_Mock()
    bank=_bank(tmp_path/'bank',stride=2)
    for s in (0,2,4,6):
        bank.capture(agent,step=s,updates=s*4,completed_episodes=s*2)
    original=read_bank(bank.root,require_complete=False)
    assert [x['vector_step'] for x in original['snapshots']]==[0,2,4,6]
    old_sha=original['snapshots'][-1]['sha256']
    recovered=_bank(bank.root,resume=4,stride=2)
    assert [x['vector_step'] for x in recovered.manifest['snapshots']]==[0,2,4]
    assert not (bank.root/'actor_step00000006.pt').exists()
    orphans=list(bank.root.glob('orphaned_after_resume_at_00000004_*'))
    assert len(orphans)==1
    assert sha256_file(orphans[0]/'actor_step00000006.pt')==old_sha
    assert recovered.capture(agent,step=6,updates=24,completed_episodes=12,final=True)
    assert read_bank(bank.root)['final_step']==6


def test_resume_refuses_missing_step_incomplete_and_contract_mismatch(tmp_path):
    agent=_Mock()
    b=_bank(tmp_path/'bank',stride=2)
    b.capture(agent,step=0,updates=0,completed_episodes=0)
    with pytest.raises(ValueError,match='missing snapshots'):_bank(b.root,resume=4,stride=2)
    with pytest.raises(ValueError,match='training contract'):_bank(b.root,resume=0,stride=4)
    with pytest.raises(ValueError,match='incomplete'):read_bank(b.root)
    with pytest.raises(FileExistsError,match='Refusing'):_bank(b.root,stride=2)


def test_rank_is_gcs_mission_first_and_never_test_score():
    def record(step,tp,fp=0,safety=0,unc=200,pdr=None,rew=-10,test=999999):
        return dict(vector_step=step,heldout_score=test,
                    metrics=dict(mean_gcs_true_targets=tp,
                        mean_gcs_false_positive_cells=fp,
                        mean_safety_uav_step_events=safety,
                        mean_gcs_uncertainty_sum=unc,
                        gcs_matured_pdr_pct=pdr,mean_episode_return=rew))
    low=record(100,2,pdr=100,rew=99999)
    high=record(200,4,pdr=None,rew=-1000)
    assert max([low,high],key=rank_validation)['vector_step']==200
    assert max([record(100,4,test=-999),record(200,4,test=999)],key=rank_validation)['vector_step']==100
    assert max([record(100,4,fp=1),record(200,4,fp=0)],key=rank_validation)['vector_step']==200


def test_deferred_pooled_pdr_not_mean_of_ratios():
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    def r(of,re,arr,delay,valid=True,pending=0):
        return dict(world_id=0,episode_return=0,episode_length=3,
                    gcs_true_targets=0,gcs_false_positive_cells=0,
                    gcs_uncertainty_sum=400,safety_uav_step_events=0,
                    gcs_data_offered=of,gcs_data_received=re,gcs_data_unique_arrivals=arr,
                    gcs_data_delay_sum_us=delay,gcs_pending_cohorts=pending,
                    gcs_cohort_valid=valid,gcs_cohort_matured=valid and pending==0 and of>0)
    out=summarize_episode_rows([r(10,5,5,500000),r(100,90,92,27600000),r(8,3,3,1800000,pending=2)])
    assert out['gcs_matured_pdr_pct']==pytest.approx(100*95/110)
    assert out['gcs_e2e_delay_ms']==pytest.approx(29900000/(1000*(5+92+3)))
    assert out['pending_packets_at_cutoff']==2


def test_corrupted_validation_metric_is_rejected_from_raw_records(tmp_path):
    from scripts.v419_deferred_val100_test1000 import _verify_aggregates
    from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
    row=dict(eval_case_id=0,world_id=0,episode_return=3.,episode_length=5,
        gcs_true_targets=1.,gcs_false_positive_cells=0.,gcs_uncertainty_sum=320.,
        safety_uav_step_events=0.,gcs_data_offered=5,gcs_data_received=4,
        gcs_data_unique_arrivals=4,gcs_data_delay_sum_us=42000,
        gcs_pending_cohorts=0,gcs_cohort_valid=True,gcs_cohort_matured=True)
    m=summarize_episode_rows([row])
    _verify_aggregates({'metrics':m},expected_count=1)
    wrong={**m,'mean_gcs_true_targets':10.}
    with pytest.raises(ValueError,match='mismatch'):
        _verify_aggregates({'metrics':wrong},expected_count=1)
    duplicate={**m,'episode_records':[row,row]}
    with pytest.raises(ValueError,match='duplicated'):
        _verify_aggregates({'metrics':duplicate},expected_count=2)


def test_deferred_production_requires_actor150_not_old_actor100():
    from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
    from scripts.v419_deferred_val100_test1000 import _source_check
    correct=dict(seed=44,stride=150,horizon=1000,obs_dim=91,
                 cont_dim=5,disc_dim=8,source_digest=_baseline_source_digest())
    _source_check(correct)
    with pytest.raises(ValueError,match='stride150'):
        _source_check({**correct,'stride':100})
