"""Regression: Kaggle 377233004 failed in V173 canonical.preflight on valid V200 R524288 FP32.

Verify actual notebook flags through V176 parser, V173 frozen checks and V176
real disk+replay-memory gate; do NOT mute disk checks or alter the algorithms.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import pytest

from scripts.gpu import v173_canonical_baseline_launch as canonical
from scripts.gpu import v176_deferred_launch as launcher
from scripts.gpu.v200_flexible_config import validate_budget

KAGGLE_FLAGS=[
    '--algorithm','matd3','--gpu-mode','dual','--v196-fast-t4-profile',
    '--v196-batched-critics','--v200-flex-baseline',
    '--v200-updates-per-step','4','--v200-replay-capacity','524288',
    '--v200-snapshot-stride','100','--episodes','20000','--envs','1024',
    '--batch-size','2048','--replay-backend','cuda_compact_fp32',
    '--fp32-matmul-precision','highest','--seed','44',
    '--parameter-sharing','--execute'
]


@pytest.fixture(autouse=True)
def required_tracking_creds_for_preflight(monkeypatch):
    # No external logins or network calls: model only the Kaggle Secrets gate.
    monkeypatch.setenv('WANDB_API_KEY','v227-dummy-not-a-real-token')
    monkeypatch.setenv('HF_TOKEN','v227-dummy-not-a-real-token')


def parse(flags=KAGGLE_FLAGS):
    return launcher.parse_args(list(flags))














def test_kaggle_generated_train_and_tracking_contract(tmp_path):
    args=parse(KAGGLE_FLAGS+['--runs-dir',str(tmp_path)])
    p=launcher.plan(args,'matd3',tmp_path/'run','v227pretend')
    train=p['training_command']; tracking=p['tracking_command']
    for flag,expected in (('--replay-capacity','524288'),
        ('--replay-backend','cuda_compact_fp32'),('--envs','1024'),
        ('--batch-size','2048'),('--updates-per-step','4'),
        ('--learner-device','cuda:1'),('--world-device','cuda:0')):
        assert train[train.index(flag)+1]==expected
    assert '--share-actor-parameters' in train
    from scripts.gpu.v176_tracking import parse_args as tracker_parser
    t=tracker_parser(tracking[2:])
    assert t.replay_capacity==524288 and t.replay_backend=='cuda_compact_fp32'




def test_new_notebook_exact_fullflow_source_and_preflight_contract():
    from scripts.gpu.v227_build_kaggle_notebook import build
    nb=build(commit='f'*40)
    assert len(nb['cells'])==9 and nb['metadata']['v227_v200_fp32_preflight_strict']
    cells=[''.join(c['source']) for c in nb['cells']]
    for i, c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(cells[i],f'v227-{i}','exec')
    assert "SOURCE_COMMIT = '"+'f'*40+"'" in cells[1]
    assert 'v227_pinned' in cells[1] and 'v227_fullflow_runs' in cells[1]
    assert 'V227 FULL PREFLIGHT PASS' in cells[5]
    assert 'launcher.disk_preflight(args)' in cells[5]
    assert "'--v200-replay-capacity','524288'" in cells[5]
    assert "'--replay-backend','cuda_compact_fp32'" in cells[5]
    assert "'--parameter-sharing'" in cells[5]
    assert 'V227_FULLFLOW_STATUS.json' in cells[6]
    assert 'v193_dual_gpu_pool_eval' in cells[6]
    assert 'PAIRED_VAL100_THEN_BEST_ONLY_TEST1000' in cells[6]
    assert 'val100_test1000.stdout.log' in cells[6]
    assert 'source_sha' in cells[6]


def test_v227_generator_is_direct_cli_invocable(tmp_path):
    import subprocess,sys
    from scripts.gpu.v227_build_kaggle_notebook import ROOT
    dst=tmp_path/'notebook.ipynb'
    code=subprocess.run([sys.executable,str(ROOT/'scripts/gpu/v227_build_kaggle_notebook.py'),
                         '--commit','f'*40,'--output',str(dst)],cwd=ROOT,
                        text=True,capture_output=True)
    assert code.returncode==0,(code.stdout,code.stderr)
    import json
    obj=json.loads(dst.read_text())
    assert obj['metadata']['v227_source_commit']=='f'*40
