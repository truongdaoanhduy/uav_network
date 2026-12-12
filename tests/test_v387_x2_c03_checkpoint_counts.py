"""Regression: V385 checkpoint state lacks per-field coverage counts."""
from types import SimpleNamespace
import numpy as np
import torch
from scripts.gpu.one_hop_episode_metrics_v383 import capture_completed_episodes,episode_summary

class Arr:
    def __init__(self,a):self.a=np.asarray(a)
    def numpy(self):return self.a


def fakeworld(targets):
    k=len(targets)
    d={'done':Arr([1]*k),'truth':Arr([[1]*t+[0]*(4-t) for t in targets]),
       'gcs_tp':Arr([[0]*4 for _ in targets]),'gcs_fp_ever':Arr([[0]*4 for _ in targets]),
       'episode_id':Arr([3]*k),'episode_step':Arr([1]*k),
       'termination_reason':Arr([1]*k),'terminated':Arr([1]*k),'truncated':Arr([0]*k)}
    return SimpleNamespace(buffers=d)


def test_resume_legacy_checkpoint_missing_counts_no_key_error():
    legacy=dict(returns=[0.0],episodes=2,totals={'length_steps':10.0,'return':0.0,
        'gcs_true_positives':2.0,'gcs_false_positives':0.0,'target_coverage':1.0},
        termination_reasons={},recent=[{'target_coverage':0.5},{'target_coverage':0.5}])
    capture_completed_episodes(fakeworld([1]),torch.tensor([0.0]),legacy)
    out=episode_summary(legacy)
    assert out['episodes']==3
    assert out['mean_length_steps']==11/3
    assert out['mean_target_coverage']==1/3


def test_zero_targets_still_provides_nullable_coverage_key():
    state=dict(returns=[0.0],episodes=0,totals={},counts={},termination_reasons={},recent=[])
    capture_completed_episodes(fakeworld([0]),torch.tensor([0.0]),state)
    out=episode_summary(state)
    assert out['episodes']==1 and 'mean_target_coverage' in out
    assert out['mean_target_coverage'] is None
