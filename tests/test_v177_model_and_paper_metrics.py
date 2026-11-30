"""V177 model parameter accounting and paper-aligned completed-episode plots."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3,CanonicalContinuousMASAC,
)
from scripts.gpu.v177_model_metrics import model_parameter_counts, completed_episode_fields
from scripts.gpu.v174_tracking import metrics as wandb_metrics
from scripts.gpu.v176_tracking import ParameterMirror

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'


@pytest.mark.parametrize('algorithm,cls,expected',[
    ('matd3',CanonicalContinuousMATD3,{
       'actor_parameters_total':1248780,'actor_parameters_per_uav':208130,
       'online_critic_parameters_total':11025420,
       'entropy_parameters_total':0,
       'target_parameters_total':12274200,
       'trainable_parameters_total':12274200,
       'total_parameters_including_targets':24548400,
    }),
    ('masac',CanonicalContinuousMASAC,{
       'actor_parameters_total':1251864,'actor_parameters_per_uav':208644,
       'online_critic_parameters_total':11025420,
       'entropy_parameters_total':6,
       'target_parameters_total':11025420,
       'trainable_parameters_total':12277290,
       'total_parameters_including_targets':23302710,
    }),
])
def test_actual_cpu_model_parameter_counts(algorithm,cls,expected):
    cfg=load_learner_config(CFG)
    model=cls(cfg,553,3318,'cpu')
    counts=model_parameter_counts(model)
    assert counts['schema']=='V177_MODEL_PARAMETER_COUNTS'
    assert counts['algorithm']==algorithm
    assert counts['num_uavs']==6 and counts['action_dim']==2
    for key,v in expected.items():
        assert counts[key]==v,(algorithm,key)
    assert counts['total_parameters_including_targets']==(
        counts['trainable_parameters_total']+counts['target_parameters_total'])
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==counts['trainable_parameters_total']


def test_train_completed_episode_metrics_not_fake_zeros():
    keys={
        'team_coverage_legal_pct':[10,20,30],
        'gcs_delivered_coverage_pct':[2,6,4],
        'gcs_delivered_coverage_legal_pct':[1,3,5],
        'false_confirmed_cells':[0,1,0],
        'full15_success':[0,0,1],
        'safety_failed':[0,0,0],
    }
    tracker=SimpleNamespace(records=keys)
    assert completed_episode_fields(tracker,completed=3,new_count=0)=={}
    fields=completed_episode_fields(tracker,completed=3,new_count=2)
    assert fields['train_episode_full15_success_mean']==0.5
    assert fields['train_episode_false_confirmed_cells_mean']==0.5
    assert fields['train_episode_safety_failed_mean']==0.0
    assert fields['train_episode_gcs_delivered_coverage_legal_pct_mean']==4
    assert fields['train_episode_team_coverage_legal_pct_mean']==25
    with pytest.raises(ValueError,match='incomplete'):
        completed_episode_fields(SimpleNamespace(records={'full15_success':[0]}),completed=3,new_count=2)


def test_wandb_training_fields_only_present_when_episode_completed():
    row={
        'vector_step':100,'true_transition_count':102400,
        'training_episodes_completed':1024,
        'train_episode_full15_success_mean':0.25,
        'train_episode_false_confirmed_cells_mean':1.5,
        'train_episode_safety_failed_mean':0.0,
        'train_episode_gcs_delivered_coverage_legal_pct_mean':40,
        'train_episode_team_coverage_legal_pct_mean':45,
    }
    m=wandb_metrics('progress',row,1024)
    assert m['train/full15_success_rate']==0.25
    assert m['train/false_confirmed_cells_mean']==1.5
    assert m['train/safety_failed_rate']==0
    assert m['train/gcs_delivered_coverage_legal_pct_mean']==40
    assert m['train/team_coverage_legal_pct_mean']==45
    for key in list(row):
        if key.startswith('train_episode_'):row.pop(key)
    m=wandb_metrics('progress',row,1024)
    assert not any(k in m for k in ('train/full15_success_rate','train/false_confirmed_cells_mean'))


def test_parameter_summary_published_as_wandb_run_summary(tmp_path):
    cfg=load_learner_config(CFG)
    model=CanonicalContinuousMATD3(cfg,553,3318,'cpu')
    counts=model_parameter_counts(model)
    result=tmp_path/'result.json'
    result.write_text(json.dumps({'status':'V84_ROLLOUT_COMPLETED',
                                  'model_parameter_summary':counts}))
    class FakeWandb:
        def __init__(self): self.summary={}
    mirror=ParameterMirror.__new__(ParameterMirror)
    mirror.result=result
    mirror.wandb=FakeWandb()
    mirror.publish_model_summary()
    assert mirror.wandb.summary['model/trainable_parameters_total']==12274200
    assert mirror.wandb.summary['model/actor_parameters_per_uav']==208130
    assert mirror.wandb.summary['model/total_parameters_including_targets']==24548400
    result.write_text(json.dumps({'status':'V84_ROLLOUT_COMPLETED'}))
    with pytest.raises(ValueError,match='missing'):
        mirror.publish_model_summary()

def test_model_parameter_sidecar_available_before_training_completion(tmp_path):
    from scripts.gpu.v176_actor_bank import begin_run,read_manifest
    model=CanonicalContinuousMATD3(load_learner_config(CFG),553,3318,'cpu')
    args=SimpleNamespace(deferred_actor_every_vector_steps=100,
        deferred_actor_dir=tmp_path/'actors',algorithm='matd3',
        output=tmp_path/'result.json')
    result={}
    bank=begin_run(args,model,result)
    assert bank is not None
    sidecar=tmp_path/'result.model_params.json'
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text())==result['model_parameter_summary']
    dummy=ParameterMirror.__new__(ParameterMirror)
    dummy.result=args.output
    dummy.wandb=SimpleNamespace(summary={})
    dummy.publish_model_summary()
    assert dummy.wandb.summary['model/trainable_parameters_total']==12274200
    assert dummy.wandb.summary['model/actor_parameters_total']==1248780
    assert not args.output.exists(), "Metadata must be visible before final training result"
    with pytest.raises(FileExistsError):
        begin_run(args,model,{})
