"""V181 explicit 1M CPU replay budget, safety preflight and Kaggle notebook."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.gpu import v173_canonical_baseline_launch as canonical
from scripts.gpu import v176_deferred_launch as fullflow
from scripts.gpu import v176_tracking as tracking
from scripts.gpu.v140_training_recipe import replay_bytes


def test_1m_default_fullflow_pipeline_while_standalone_legacy_stays_500k(tmp_path):
    old=canonical.parse_args(['--offline-ok'])
    assert old.replay_capacity==500_000
    assert canonical.preflight(old) is None
    args=fullflow.parse_args(['--algorithm','masac','--offline-ok','--runs-dir',str(tmp_path),
                              '--world-device','cuda:0','--learner-device','cuda:1'])
    assert (args.envs,args.batch_size,args.replay_capacity)==(4096,8192,1_000_000)
    p=fullflow.plan(args,'masac',tmp_path/'uncreated','v181dry')
    assert p['replay_capacity']==1_000_000
    assert p['replay_device']=='cpu'
    cmd=p['training_command']
    assert cmd[cmd.index('--replay-capacity')+1]=='1000000'
    tr=tracking.parse_args(p['tracking_command'][2:])
    assert tr.replay_capacity==1_000_000


def test_fullflow_rejects_old_replay_pair():
    with pytest.raises(SystemExit):
        fullflow.parse_args(['--offline-ok','--replay-capacity','500000'])
    with pytest.raises(SystemExit):
        fullflow.parse_args(['--offline-ok','--replay-capacity','2000000'])


def test_replay_1m_exact_fp32_budget():
    assert replay_bytes(1_000_000,553,compact=True)==26_648_000_000
    assert replay_bytes(1_000_000,553,compact=True)/1024**3>24.8
    from scripts.gpu.v140_training_recipe import replay_preflight
    from unittest.mock import patch
    with patch('scripts.gpu.v140_training_recipe.available_host',return_value=27*1024**3):
        with pytest.raises(MemoryError):
            replay_preflight(capacity=1_000_000,obs_dim=553,device='cpu',compact=True)
    with patch('scripts.gpu.v140_training_recipe.available_host',return_value=30*1024**3):
        assert replay_preflight(capacity=1_000_000,obs_dim=553,device='cpu',compact=True)['pass_memory']


def test_fullflow_fails_before_launch_on_insufficient_cpu_memory(monkeypatch,tmp_path):
    args=fullflow.parse_args(['--offline-ok','--execute','--algorithm','matd3',
                              '--runs-dir',str(tmp_path/'never_created')])
    from scripts.gpu import v140_training_recipe as recipe
    monkeypatch.setattr(recipe,'available_host',lambda:27*1024**3)
    monkeypatch.setattr(fullflow.shutil,'disk_usage',lambda path:SimpleNamespace(free=100*1024**3))
    with pytest.raises(MemoryError,match='replay|RAM|memory'):
        fullflow.disk_preflight(args)
    assert not args.runs_dir.exists()


def test_kaggle_v181_notebook_tracks_r1m_and_2gpu(tmp_path):
    from scripts.maintenance.export_v181_kaggle_notebook import export
    notebook=json.loads(export(tmp_path/'v181.ipynb').read_text())
    code='\n'.join(''.join(cell['source']) for cell in notebook['cells'])
    assert 'experiment/v181-e4096-b8192-r1m-kaggle-account1-20261201' in code
    assert 'capacity=1000000' in code
    assert 'GPU_LAYOUT = "split"' in code
    assert 'RUN_FULL_FLOW = False' in code
    assert 'KAGGLE_API_TOKEN' not in code
    for cell in notebook['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),str(tmp_path), 'exec')


def test_real_runner_parser_accepts_r1m_and_rejects_unbounded_capacity(tmp_path,monkeypatch):
    import sys
    from scripts.gpu.v155_cli.v151 import parse_and_validate_args
    root=Path(__file__).resolve().parents[1]
    flags=[
        'rollout', '--algorithm','matd3',
        '--scenario',str(root/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'),
        '--learner-config',str(root/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'),
        '--episodes','20000','--envs','4096','--batch-size','8192',
        '--episode-steps','1000','--replay-capacity','1000000',
        '--baseline-mode','canonical_continuous',
        '--validation-every-episodes','0','--eval-episodes','0',
        '--no-save-validation-snapshots',
        '--output',str(tmp_path/'result.json')]
    monkeypatch.setattr(sys,'argv',flags)
    args=parse_and_validate_args(root,'V181 CPU replay parser contract')
    assert (args.replay_capacity,args.envs,args.batch_size)==(1_000_000,4096,8192)
    assert args.steps==5_000
    bad=flags.copy()
    bad[bad.index('1000000')]='2000000'
    monkeypatch.setattr(sys,'argv',bad)
    with pytest.raises(SystemExit):
        parse_and_validate_args(root,'reject unsupported capacity')
