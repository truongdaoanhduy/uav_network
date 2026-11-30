"""No-credential tests for immutable Hugging Face snapshots and W&B pool rows."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.gpu.v174_tracking import ResourceMirror
from scripts.gpu.v174_pool_export import flatten_group


def test_dataset_model_snapshot_upload_and_dedup(tmp_path):
    saved=tmp_path/'model.eval_snapshots/step00001000.pt'
    saved.parent.mkdir()
    saved.write_bytes(b'checkpoint model bytes')
    sha=hashlib.sha256(saved.read_bytes()).hexdigest()
    result=tmp_path/'result.json'
    rec={'vector_step':1000,'model_snapshot_path':str(saved),
         'model_snapshot_sha256':sha}
    result.with_suffix('.validation.jsonl').write_text(json.dumps(rec)+'\n')
    class RecordingHF:
        def __init__(self):self.calls=[]
        def upload_file(self,**args):self.calls.append(args)
    obj=ResourceMirror.__new__(ResourceMirror)
    obj.hf_api=RecordingHF()
    obj.a=SimpleNamespace(upload_models=True,run_id='v174testid',
        algorithm='masac',seed=44,hf_repo='duy95/uav-search-diagnostics')
    obj.result=result
    obj.label='V157'
    obj.state={'model_uploads':[]}
    obj.state_path=tmp_path/'mirror_state.json'
    obj._sync_checkpoint_snapshots()
    obj._sync_checkpoint_snapshots()
    assert len(obj.hf_api.calls)==1
    assert obj.state['model_uploads'][0]['sha256']==sha
    assert obj.state['model_uploads'][0]['label']=='step00001000'
    assert obj.hf_api.calls[0]['path_or_fileobj']==str(saved)


def test_snapshot_sha_drift_rejected(tmp_path):
    saved=tmp_path/'snapshot.pt'
    saved.write_bytes(b'MUTATED')
    result=tmp_path/'result.json'
    result.with_suffix('.validation.jsonl').write_text(json.dumps({
        'vector_step':1,'model_snapshot_path':str(saved),
        'model_snapshot_sha256':'0'*64
    })+'\n')
    obj=ResourceMirror.__new__(ResourceMirror)
    obj.hf_api=object()
    obj.a=SimpleNamespace(upload_models=True)
    obj.result=result
    obj.label='V157'
    obj.state={'model_uploads':[]}
    with pytest.raises(RuntimeError,match='mutated'):
        obj._sync_checkpoint_snapshots()


def test_checkpoint_pool_export_has_all_core_metrics():
    metric_names=['return','gcs_delivery_pct','team_coverage_pct',
       'team_coverage_legal_pct','gcs_delivered_coverage_pct',
       'full15_success','false_confirmed_cells','safety_failed',
       'battery_pct','length']
    stats={key:{'mean':i,'iqm':i+1,'std':.1,'median':i}
           for i,key in enumerate(metric_names)}
    row=flatten_group({'checkpoint_index':5,
       'completed_episodes':100,'expected_episodes':100,
       'metric_summary':stats},'validation')
    assert row['checkpoint/index']==5
    assert row['checkpoint/num_episodes']==100
    assert row['checkpoint/return/mean']==0
    assert row['checkpoint/delivery_pct/mean']==1
    assert row['checkpoint/full15_success_rate/mean']==5
    assert row['checkpoint/safety_failure_rate/mean']==7
    assert row['checkpoint/return/iqm']==1
    with pytest.raises(ValueError):
        flatten_group({'checkpoint_index':5,'completed_episodes':0,
                       'expected_episodes':100,'metric_summary':stats},'test')
