from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb
from scripts.sync_hf_to_wandb_v425 import extract_scalar_series, push_scalars_to_wandb


class _FakeRun:
    def __init__(self, run_id: str = 'fake1234'):
        self.id = run_id
        self.url = f'https://wandb.ai/test/proj/runs/{run_id}'
        self.logged: list[dict] = []
        self.summary: dict = {}
        self.defined: list[tuple] = []
        self.finished = False

    def define_metric(self, name, **kwargs):
        self.defined.append((name, kwargs))

    def log(self, payload):
        self.logged.append(dict(payload))

    def finish(self):
        self.finished = True


class _FakeWandb:
    def __init__(self, fail_init: bool = False):
        self.fail_init = fail_init
        self.runs: list[_FakeRun] = []

    def Settings(self, **kwargs):
        return SimpleNamespace(**kwargs)

    def init(self, **kwargs):
        if self.fail_init:
            raise RuntimeError('403 Forbidden from GCP LB')
        r = _FakeRun(kwargs.get('id') or 'fake1234')
        self.runs.append(r)
        return r


def test_spool_scalars_preserves_test_scalars_when_histograms_present(tmp_path: Path):
    fake_wb = _FakeWandb(fail_init=True)
    rep = ThreeSectionWandb(
        tmp_path,
        project='uav_search_target',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        seed=44,
        mode='online',
        wandb_module=fake_wb,
    )
    rep.emit_test({
        'Test/best_actor_step': 60,
        'Test/episode_return': 450.5,
        'Test/episode_return_distribution': object(),
    })
    spool = tmp_path / 'wandb_pending_scalars.jsonl'
    assert spool.is_file()
    rows = [json.loads(line) for line in spool.read_text(encoding='utf8').splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]['Test/best_actor_step'] == 60
    assert rows[0]['Test/episode_return'] == 450.5
    assert 'Test/episode_return_distribution' not in rows[0]


def test_extract_and_push_scalar_only_bridge(tmp_path: Path):
    train_dir = tmp_path / 'train'
    eval_dir = tmp_path / 'eval'
    train_dir.mkdir()
    eval_dir.mkdir()

    (train_dir / 'v424_runtime_contract.json').write_text(
        json.dumps({'algo': 'matd3', 'num_envs': 64}), encoding='utf8'
    )
    (train_dir / 'training_diagnostics.jsonl').write_text(
        json.dumps({'point': {'Training/vector_step': 10, 'Training/episode_return': 123.4, 'Training/note': 'ignore_str'}}) + '\n',
        encoding='utf8',
    )
    (eval_dir / 'validation_snapshots.jsonl').write_text(
        json.dumps({'vector_step': 10, 'metrics': {'mean_episode_return': 200.0, 'full15_success_rate': 0.25}}) + '\n',
        encoding='utf8',
    )
    (eval_dir / 'best_validation.json').write_text(
        json.dumps({'best_actor_step': 10, 'best_actor_sha256': 'abc'}), encoding='utf8'
    )
    (eval_dir / 'heldout_test.json').write_text(
        json.dumps({'requested_episodes': 8, 'metrics': {'mean_episode_return': 250.0, 'episode_records': []}}),
        encoding='utf8',
    )

    series = extract_scalar_series(train_dir, eval_dir)
    assert len(series['training']) == 1
    assert 'Training/note' not in series['training'][0]
    assert len(series['evaluation']) == 1
    assert series['test'] is not None
    assert series['test']['Test/episode_return'] == 250.0

    fake_wb = _FakeWandb(fail_init=False)
    state_file = tmp_path / 'bridge_state.json'
    res = push_scalars_to_wandb(
        series,
        project='uav_search_target',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        run_name='test-bridge',
        state_file=state_file,
        wandb_module=fake_wb,
    )
    assert res['status'] == 'SYNC_DONE'
    assert res['scalar_only'] is True
    assert len(fake_wb.runs) == 1
    run = fake_wb.runs[0]
    assert run.finished is True
    assert len(run.logged) == 3
    for payload in run.logged:
        assert all(isinstance(v, float) for v in payload.values())

    # Second call with identical series must be a zero-API-call no-op (prevents duplicate zigzag points).
    res2 = push_scalars_to_wandb(
        series,
        project='uav_search_target',
        entity='truongdaoanhduy-uit',
        algo='matd3',
        run_name='test-bridge',
        state_file=state_file,
        wandb_module=fake_wb,
    )
    assert res2['status'] == 'NO_NEW_POINTS'
    assert len(fake_wb.runs) == 1
