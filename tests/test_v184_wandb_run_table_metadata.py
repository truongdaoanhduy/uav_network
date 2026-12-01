"""W&B run table: canonical Kaggle provenance and producer-owned live metadata."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.gpu import v184_wandb_metadata as metadata
from scripts.gpu import v176_tracking as tracker
from scripts.gpu import v176_deferred_launch as launcher
from scripts.maintenance.export_v184_kaggle_notebook import export

ACCOUNT='ewklfjala'
URL='https://www.kaggle.com/code/ewklfjala/notebook098fe7f68b'


def test_kaggle_url_provenance_validation():
    assert metadata.kaggle_identity(ACCOUNT,URL)=={'kaggle_account':ACCOUNT,'kaggle_url':URL}
    assert metadata.kaggle_identity(None,None)=={}
    for username,url in [(None,URL),(ACCOUNT,None),('different',URL),
                          (ACCOUNT,URL+'?scriptVersionId=123'),
                          (ACCOUNT,'https://evil.example/code/ewklfjala/notebook098fe7f68b')]:
        with pytest.raises(ValueError):metadata.kaggle_identity(username,url)


def test_real_progress_and_runtime_table_snapshots(monkeypatch):
    wb=SimpleNamespace(summary={},config={})
    mirror=tracker.ParameterMirror.__new__(tracker.ParameterMirror)
    mirror.wandb=wb
    mirror.a=SimpleNamespace(train_episodes=20000)
    mirror._table_started_at=0.0
    mirror._table_last_bucket=None
    mirror._table_last_episodes=None
    monkeypatch.setattr(tracker.time,'monotonic',lambda: 0.0)
    mirror.publish_table_metadata(force=True)
    assert wb.summary['Episodes']=='0 / 20000' and wb.summary['Runtime']=='0s'
    wb.summary['train/training_episodes_completed']=4096
    monkeypatch.setattr(tracker.time,'monotonic',lambda: 62.5)
    mirror.publish_table_metadata()
    assert wb.summary['Episodes']=='4096 / 20000'
    assert wb.summary['episodes_completed']==4096
    assert wb.summary['Runtime']=='1m 2s'
    wb.summary['train/training_episodes_completed']=20000
    monkeypatch.setattr(tracker.time,'monotonic',lambda: 3661.0)
    mirror.publish_table_metadata(force=True)
    assert wb.summary['Episodes']=='20000 / 20000' and wb.summary['Runtime']=='1h 1m 1s'


def test_episodes_rejects_invalid_and_never_fabricates():
    assert metadata.completed_episodes({},20000)==0
    assert metadata.completed_episodes({'train/training_episodes_completed':4096},20000)==4096
    for bad in (-1,1.5,20001,float('nan')):
        with pytest.raises(ValueError):metadata.completed_episodes({'train/training_episodes_completed':bad},20000)


def test_launcher_propagates_identity_only_when_specified(tmp_path):
    normal=launcher.parse_args(['--algorithm','matd3','--offline-ok'])
    plan=launcher.plan(normal,'matd3',tmp_path/'run_without','abc123def444')
    assert '--kaggle-account' not in plan['tracking_command']
    args=launcher.parse_args(['--algorithm','matd3','--offline-ok',
                              '--kaggle-account',ACCOUNT,'--kaggle-url',URL])
    p=launcher.plan(args,'matd3',tmp_path/'run_with','abc123def555')
    assert p['tracking_command'][p['tracking_command'].index('--kaggle-account')+1]==ACCOUNT
    assert p['tracking_command'][p['tracking_command'].index('--kaggle-url')+1]==URL


def test_export_notebook_and_frozen_scenario(tmp_path):
    nb=json.loads(export(tmp_path/'V184.ipynb').read_text())
    a=''.join(nb['cells'][1]['source'])
    b=''.join(nb['cells'][5]['source'])
    assert 'RUN_FULL_FLOW = False' in a
    assert 'REPLAY_MODE = "auto"' in a
    assert 'experiment/v184-wandb-run-table-metadata-20261201' in a
    assert 'KAGGLE_ACCOUNT = "ewklfjala"' in a and URL in a
    assert '--kaggle-account' in b and '--kaggle-url' in b
    assert '--replay-backend' in b
    assert 'KAGGLE_API_TOKEN' not in json.dumps(nb)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),str(i),'exec')


def test_tracker_connect_writes_correct_config_and_summary(monkeypatch):
    class MockWandB:
        def __init__(self):
            self.summary={}
            self.config={}
    mock=MockWandB()
    monkeypatch.setattr(tracker.resources.ResourceMirror,'connect',
                        lambda self: setattr(self,'wandb',mock))
    mirror=tracker.ParameterMirror.__new__(tracker.ParameterMirror)
    mirror.a=SimpleNamespace(algorithm='matd3',envs=4096,train_episodes=20000,
                             kaggle_account=ACCOUNT,kaggle_url=URL)
    mirror.connect()
    assert mock.config['runtime']=={'algorithm':'matd3','num_envs':4096,
                                    'target_train_episodes':20000}
    assert mock.config['kaggle_url']==URL
    assert mock.config['kaggle_account']==ACCOUNT
    assert mock.summary['kaggle_url']==URL
    assert mock.summary['Episodes']=='0 / 20000'
    assert isinstance(mock.summary['Runtime'],str)


@pytest.mark.parametrize('value', (20000,20001,20030,20418,24095))
def test_v195_train20k_4096_world_overshoot_valid(value):
    """The exact failure seen on Kaggle v376600008 was 20,030 > 20,000."""
    assert metadata.completed_episodes({'train/training_episodes_completed':value},
                                       20000,envs=4096)==value


@pytest.mark.parametrize('value', (24096,-1,1.5,float('nan'),float('inf'),True,'20030'))
def test_v195_invalid_episode_counts_still_rejected(value):
    with pytest.raises(ValueError,match='Invalid training episode count'):
        metadata.completed_episodes({'train/training_episodes_completed':value},
                                    20000,envs=4096)


def test_v195_wandb_table_metadata_real_20030_does_not_crash(monkeypatch):
    """Regression: V176 tracking must never die after normal 4096-env overshoot."""
    from scripts.gpu.v176_tracking import ParameterMirror
    from types import SimpleNamespace
    import time
    m=object.__new__(ParameterMirror)
    m.wandb=SimpleNamespace(summary={'train/training_episodes_completed':20030})
    m.a=SimpleNamespace(train_episodes=20000,envs=4096)
    m._table_started_at=time.monotonic()-5
    m._table_last_bucket=None
    m._table_last_episodes=None
    m.publish_table_metadata(force=True)
    assert m.wandb.summary['episodes_completed']==20030
    assert m.wandb.summary['Episodes']=='20030 / 20000'
    assert m.wandb.summary['Runtime']


def test_v195_non_vector_legacy_default_fails_over_target():
    with pytest.raises(ValueError,match='Invalid training episode count'):
        metadata.completed_episodes({'train/training_episodes_completed':20030},20000)


def test_v195_reject_unreasonable_world_count_and_target():
    for kwargs in ({'envs':0},{'envs':-1},{'envs':1.5}):
        with pytest.raises(ValueError,match='Invalid training target/environment count'):
            metadata.completed_episodes({},20000,**kwargs)
