"""Checkpoint-derived mean/max must be correct for old and new report schemas."""
import hashlib
import json
import pytest
import torch
from audit.v399_revision.check_stress_checkpoints import inspect


@pytest.mark.parametrize('reported',[
    {'max_head_weight_plus_bias': 5.0},  # old run49 mislabeled mean
    {'max_head_weight_plus_bias': 6.0, 'mean_head_weight_plus_bias': 5.0},
])
def test_checkpoint_recheck_derives_both_statistics_without_relabeling(reported,tmp_path):
    # Hand-derived bounds: ||(3,0)||+1=4, ||(0,4)||+2=6.
    state={'config': {'cont_dim': 2}, 'model_state_dict': {
        'actor.head.weight': torch.tensor([[3.,0.],[0.,4.]]),
        'actor.head.bias': torch.tensor([1.,2.]),
    }}
    torch.save(state,tmp_path/'fast_example_native.pt')
    raw=tmp_path/'SUMMARY.json'
    raw.write_text(json.dumps({'results':[{'case':'fast_example','final':reported}]}))
    before=hashlib.sha256(raw.read_bytes()).hexdigest()
    inspect(tmp_path)
    final=json.loads((tmp_path/'SUMMARY_CORRECTED.json').read_text())['results'][0]['final']
    assert final['max_head_weight_plus_bias']==6.0
    assert final['mean_head_weight_plus_bias']==5.0
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==before
