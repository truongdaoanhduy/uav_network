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


def test_exact_kaggle_377233004_notebook_preflight_does_not_reject_524288_fp32():
    args=parse()
    assert (args.envs,args.batch_size,args.episodes,args.replay_capacity)==(1024,2048,20000,524288)
    assert args.learning_starts==131072
    assert args.v200_flex_baseline and args.v196_fast_t4_profile
    assert args.replay_backend=='cuda_compact_fp32'
    assert (args.world_device,args.learner_device)==('cuda:0','cuda:1')
    canonical.preflight(args)  # USED TO RAISE V196 fast T4x2 experimental replay budget mismatch


def test_regression_v196_fixed_budget_does_not_become_relaxed():
    args=launcher.parse_args(['--algorithm','matd3','--gpu-mode','dual',
        '--v196-fast-t4-profile','--episodes','11000',
        '--replay-backend','cuda_compact_fp16'])
    assert args.replay_capacity==1024000
    canonical.preflight(args)
    args.replay_capacity=524288
    with pytest.raises(ValueError,match='V196 fast T4x2 experimental replay budget mismatch'):
        canonical.preflight(args)


def test_v200_enabled_still_rejects_invalid_replay_bounds():
    args=parse()
    for invalid in (12345,1024001,0,500000):
        args.replay_capacity=invalid
        with pytest.raises(ValueError):canonical.preflight(args)


def test_v200_enabled_still_rejects_invalid_learner_updates():
    args=parse()
    args.updates_per_step=9
    with pytest.raises(ValueError):canonical.preflight(args)


def test_v200_enabled_still_rejects_invalid_learning_starts():
    args=parse()
    args.learning_starts=524289
    with pytest.raises(ValueError):canonical.preflight(args)


def test_real_v176_disk_preflight_two_t4_mocked_device_only(monkeypatch,tmp_path):
    """Exercise EXACT observed stack: launcher.disk_preflight -> canonical.preflight.

    Only 2nd GPU hardware topology + free VRAM is mocked on the single-GPU
    Vast test machine; do not mock the canonical parser, pinned hash checks,
    replay compact bytes, or disk budget decision.
    """
    import torch
    flags=KAGGLE_FLAGS+['--runs-dir',str(tmp_path/'v227_runs')]
    args=parse(flags)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(14*1024**3,16*1024**3))
    launcher.disk_preflight(args)  # MUST PASS, without weakening disk/VRAM checks
    from scripts.gpu.v196_cuda_compact_replay import compact_bytes
    replay=compact_bytes(524288,1024,553,obs_storage_dtype='fp32')
    assert replay+4*1024**3 < 14*1024**3
    # Force insufficient VRAM: V176 should STILL fail closed.
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(replay+4*1024**3-1,16*1024**3))
    with pytest.raises(MemoryError,match='replay cannot fit'):
        launcher.disk_preflight(args)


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


def test_v200_preflight_entire_vetted_env_matrix_remains_consistent():
    # These E/B budgets were accepted by V200 CLI but V173 preflight used to
    # reject E512/E2048 after planning; ensure the same opt-in validator rules.
    for envs,batch,replay in ((512,2048,524288),(1024,2048,524288),
                              (2048,1024,524288)):
        tokens=[]
        skip={'--envs','--batch-size','--v200-replay-capacity'}
        i=0
        while i<len(KAGGLE_FLAGS):
            if KAGGLE_FLAGS[i] in skip:
                i+=2
                continue
            tokens.append(KAGGLE_FLAGS[i]);i+=1
        args=parse(tokens+['--envs',str(envs),'--batch-size',str(batch),
                           '--v200-replay-capacity',str(replay)])
        canonical.preflight(args)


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
