"""Tests for physics-exact V425 staggered training phase reset."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import types

import pytest
import torch

from baselines_clean.stagger_reset_v425 import (
    apply_stagger_reset_v425,
    resolve_stagger_phases,
    stagger_reset_mask,
)
from baselines_clean.training_v424 import run as run_training_v424
from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
from scripts.presets.selected_v424 import SelectedBaselineV424

ROOT = Path(__file__).resolve().parents[1]


def test_selected_v424_yaml_locks_stagger_phases_4():
    cfg = SelectedBaselineV424.load(ROOT / 'configs/baselines/selected_v424.yaml')
    assert cfg.horizon == 100
    assert cfg.actor_snapshot_stride == 50
    assert cfg.training_stagger_phases == 4


def test_resolve_stagger_phases_validation_and_smoke_clamp():
    cfg = SelectedBaselineV424()
    assert resolve_stagger_phases(cfg, num_envs=1024, horizon=100, profile='production') == 4
    assert resolve_stagger_phases(cfg, num_envs=8, horizon=8, profile='smoke') == 4
    # Default smoke (num_envs=2, horizon=8) clamps cleanly to 1
    assert resolve_stagger_phases(cfg, num_envs=2, horizon=8, profile='smoke') == 1
    with pytest.raises(ValueError, match='training_stagger_phases'):
        resolve_stagger_phases(cfg, num_envs=2, horizon=100, profile='production')
    with pytest.raises(ValueError, match='training_stagger_phases'):
        resolve_stagger_phases(cfg, num_envs=1024, horizon=101, profile='production')
    with pytest.raises(ValueError, match='integer >= 1'):
        resolve_stagger_phases(replace(cfg, training_stagger_phases=0),
                               num_envs=1024, horizon=100, profile='production')
    with pytest.raises(ValueError, match='integer >= 1'):
        resolve_stagger_phases(replace(cfg, training_stagger_phases=True),  # type: ignore[arg-type]
                               num_envs=1024, horizon=100, profile='production')


def test_stagger_reset_mask_schedule_and_done_exclusion():
    done = torch.zeros(8, dtype=torch.uint8)
    for s in (1, 24, 26, 49, 51, 74, 76, 100, 125, 200):
        assert stagger_reset_mask(s, num_envs=8, horizon=100, phases=4, done=done) is None

    m25 = stagger_reset_mask(25, num_envs=8, horizon=100, phases=4, done=done)
    m50 = stagger_reset_mask(50, num_envs=8, horizon=100, phases=4, done=done)
    m75 = stagger_reset_mask(75, num_envs=8, horizon=100, phases=4, done=done)
    assert m25 is not None and m25.tolist() == [False, True, False, False, False, True, False, False]
    assert m50 is not None and m50.tolist() == [False, False, True, False, False, False, True, False]
    assert m75 is not None and m75.tolist() == [False, False, False, True, False, False, False, True]

    # Naturally done env on a stagger tick must NOT be double-reset
    done_one = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.uint8)
    m25_excl = stagger_reset_mask(25, num_envs=8, horizon=100, phases=4, done=done_one)
    assert m25_excl is not None and m25_excl.tolist() == [False, False, False, False, False, True, False, False]


def test_fig10_reset_accumulators_drops_warmup_without_logging(tmp_path):
    dev = torch.device('cpu')
    fig = TrainingFig10Metrics(envs=4, device=dev, log_interval=4, output_dir=tmp_path, seed=44)
    zeros = torch.zeros(4, device=dev)
    ones = torch.ones(4, device=dev)
    info = {'collision_uav_events': ones, 'oob_uav_events': zeros}
    for step in (1, 2):
        fig.observe(step, ones * 2.0, torch.zeros(4, dtype=torch.uint8), info, zeros, zeros)
    assert fig.ep_length.tolist() == [2, 2, 2, 2]
    assert fig.ep_return.tolist() == [4.0, 4.0, 4.0, 4.0]

    # Selectively reset env 1 only
    fig.reset_accumulators(torch.tensor([False, True, False, False]))
    assert fig.ep_length.tolist() == [2, 0, 2, 2]
    assert fig.ep_return.tolist() == [4.0, 0.0, 4.0, 4.0]
    assert fig.ep_coll.tolist() == [2.0, 0.0, 2.0, 2.0]
    assert fig.total_episodes == 0


def test_end_to_end_staggered_training_uniform_episodes_and_resume(tmp_path, monkeypatch):
    """Real Warp world test: 8 envs, horizon=8, phases=4, log_interval=2, outer_steps=16."""
    import baselines_clean.training_v424 as mod

    orig_effective = mod.effective_args

    def _custom_effective(cli, cfg):
        a = orig_effective(cli, cfg)
        a.num_envs = 8
        a.batch_size = 16
        a.replay_capacity = 256
        a.horizon = 8
        a.eval_horizon = 8
        a.actor_snapshot_every = 2
        a.log_interval = 2
        a.top20_min_episodes = 1
        a.replay_steps_per_env = max(2, (a.replay_capacity + a.num_envs - 1) // a.num_envs)
        return a

    monkeypatch.setattr(mod, 'effective_args', _custom_effective)
    cfg = SelectedBaselineV424.load(ROOT / 'configs/baselines/selected_v424.yaml')

    def _make_cli(ckpt_dir: Path, *, outer_steps: int, resume_from: Path | None = None):
        return types.SimpleNamespace(
            phase='train',
            algo='matd3',
            config=ROOT / 'configs/baselines/selected_v424.yaml',
            profile='smoke',
            device='cpu',
            gpu_devices='auto',
            async_eval_device='none',
            outer_steps=outer_steps,
            target_episodes=None,
            xy_mapping=None,
            checkpoint_dir=ckpt_dir,
            bank_dir=None,
            output_dir=None,
            resume_from=resume_from,
            resume_from_hf=None,
            save_full_checkpoint=True,
            session_checkpoint_every=0,
            compress_logs=False,
            hf_log_repo=None,
            hf_log_visibility='private',
            hf_run_prefix=None,
            hf_sync_artifacts=False,
            cleanup_after_hf_sync=False,
            wandb_online=False,
            wandb_project='uav-v424',
            wandb_entity=None,
            dry_run=False,
        )

    # 1. Full staggered run (16 steps)
    dir_st4 = tmp_path / 'run_st4'
    rep = run_training_v424(_make_cli(dir_st4, outer_steps=16), cfg)
    assert rep['training_stagger_phases'] == 4
    assert rep['vector_step'] == 16
    # 5 full-episode cohorts finish at steps 8, 10, 12, 14, 16 (2 envs each = 10 episodes)
    episodes = [
        json.loads(line)
        for line in (dir_st4 / 'fig10_training_episodes.jsonl').read_text(encoding='utf8').splitlines()
        if line.strip()
    ]
    assert len(episodes) == rep['completed_episodes']
    assert len(episodes) >= 10
    # Zero warmup episodes logged at steps 2, 4, 6
    assert all(ep['train_outer_step'] >= 8 for ep in episodes)
    steps_with_eps = sorted({ep['train_outer_step'] for ep in episodes})
    for expected_step in (8, 10, 12, 14, 16):
        assert expected_step in steps_with_eps
    # Every logged episode is a full horizon episode (not a 2/4/6-step warmup stub)
    assert all(ep['episode_length'] == 8.0 for ep in episodes)

    # 2. Verify t=0 observation_sha256 is bitwise identical to phases=1
    dir_st1 = tmp_path / 'run_st1'
    run_training_v424(_make_cli(dir_st1, outer_steps=2), replace(cfg, training_stagger_phases=1))
    arch4 = json.loads((dir_st4 / 'actor_bank/architecture_v424.json').read_text(encoding='utf8'))
    arch1 = json.loads((dir_st1 / 'actor_bank/architecture_v424.json').read_text(encoding='utf8'))
    assert arch4['initial_state']['observation_sha256'] == arch1['initial_state']['observation_sha256']

    # 3. Mid-warmup resume (stop at step=3 after first stagger reset at step=2, resume to 16)
    dir_res = tmp_path / 'run_resume'
    rep_part = run_training_v424(_make_cli(dir_res, outer_steps=3), cfg)
    assert rep_part['completed_episodes'] == 0
    dir_res_cont = tmp_path / 'run_resume_cont'
    rep_full = run_training_v424(
        _make_cli(dir_res_cont, outer_steps=16, resume_from=dir_res / 'session.pt'),
        cfg,
    )
    assert rep_full['completed_episodes'] == rep['completed_episodes']
    res_episodes = [
        json.loads(line)
        for line in (dir_res_cont / 'fig10_training_episodes.jsonl').read_text(encoding='utf8').splitlines()
        if line.strip()
    ]
    assert sorted({ep['train_outer_step'] for ep in res_episodes}) == steps_with_eps
    assert all(ep['episode_length'] == 8.0 for ep in res_episodes)
