"""V225 regression: Kaggle 376600008 tracker crash and V224 FP32 start-up."""
from __future__ import annotations
import math
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.gpu import v176_tracking, v184_wandb_metadata
from scripts.gpu.v176_deferred_launch import parse_args as parse_launcher, plan as build_plan


def tracker_args(*, envs=1024, batch=2048, replay=524288,
                 backend="cuda_compact_fp32", episodes=20000):
    return ["--result","/tmp/v225_placeholder_result.json",
            "--run-id","v225_tracker_test", "--complete-marker","/tmp/v225_complete.marker",
            "--scenario-path",str(Path(__file__).resolve().parents[1]/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"),
            "--scenario-sha256","8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530",
            "--algorithm","matd3", "--train-episodes",str(episodes),
            "--envs",str(envs), "--batch-size",str(batch),
            "--replay-capacity",str(replay), "--replay-backend",backend]


def test_kaggle_fp32_tracker_now_accepts_exact_workload():
    a=v176_tracking.parse_args(tracker_args())
    assert (a.envs,a.batch_size,a.replay_capacity,a.replay_backend,a.train_episodes)==(
        1024,2048,524288,'cuda_compact_fp32',20000)


def test_legacy_4096x8192_tracker_remains_compatible():
    a=v176_tracking.parse_args(tracker_args(envs=4096,batch=8192,replay=500000,backend='cpu_ram'))
    assert (a.envs,a.replay_capacity)==(4096,500000)


@pytest.mark.parametrize('kwargs',[
    {'envs':4096, 'batch':8192, 'replay':524288},
    {'replay':1024000}, {'replay':500000}, {'replay':524288, 'backend':'cpu_ram'},
    {'replay':524288, 'backend':'cuda_compact_fp16'},
    {'episodes':11000},
])
def test_reject_unsupported_fp32_replay_modes(kwargs):
    with pytest.raises(SystemExit):v176_tracking.parse_args(tracker_args(**kwargs))


@pytest.mark.parametrize('worlds, actual',[(4096,20030),(4096,20418),(1024,20030)])
def test_real_overshoot_does_not_throw(worlds,actual):
    wb=SimpleNamespace(summary={'train/training_episodes_completed':actual})
    m=v176_tracking.ParameterMirror.__new__(v176_tracking.ParameterMirror)
    m.wandb=wb
    m.a=SimpleNamespace(train_episodes=20000,envs=worlds)
    m._table_started_at=0
    m._table_last_bucket=None
    m._table_last_episodes=None
    m.publish_table_metadata(force=True)
    assert wb.summary['episodes_completed']==actual
    assert wb.summary['Episodes']==f'{actual} / 20000'


@pytest.mark.parametrize('worlds,actual',[(4096,24096),(1024,21024)])
def test_reject_overshoot_greater_than_one_vector_step(worlds,actual):
    with pytest.raises(ValueError,match='Invalid training episode count'):
        v184_wandb_metadata.completed_episodes(
            {'train/training_episodes_completed':actual},20000,envs=worlds)


def test_full_launch_propagates_fp32_to_same_tracker_parser(tmp_path):
    flags=['--algorithm','matd3','--gpu-mode','dual','--v196-fast-t4-profile',
           '--v196-batched-critics','--v200-flex-baseline',
           '--v200-updates-per-step','4','--v200-replay-capacity','524288',
           '--v200-snapshot-stride','100','--episodes','20000','--envs','1024',
           '--batch-size','2048','--replay-backend','cuda_compact_fp32',
           '--fp32-matmul-precision','highest','--seed','44',
           '--parameter-sharing','--runs-dir',str(tmp_path/'runs'),'--execute']
    args=parse_launcher(flags)
    plan=build_plan(args,'matd3',tmp_path/'matd3_shared','v225test')
    tr=plan['tracking_command']
    assert tr[tr.index('--replay-capacity')+1]=='524288'
    assert tr[tr.index('--replay-backend')+1]=='cuda_compact_fp32'
    assert '--share-actor-parameters' in plan['training_command']
    assert '--amp-fp16' not in plan['training_command']
    tracker=v176_tracking.parse_args(tr[2:])
    assert tracker.replay_backend=='cuda_compact_fp32'
    assert tracker.replay_capacity==524288
