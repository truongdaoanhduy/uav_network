"""Tests for V425 HF Public artifact sync, lossless episode diagnostics, and marl-eval adapter."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
from baselines_clean.hf_artifact_sync_v425 import (
    upload_run_artifacts_v425,
    cleanup_synced_local_artifacts_v425,
    STATE_FILE,
)
from scripts.export_marl_eval import export_marl_eval, aggregate_training_windows
from scripts.presets.selected_v424 import main as selected_v424_main


def test_fig10_lossless_episode_diagnostics_and_resume(tmp_path):
    dev = torch.device('cpu')
    fig = TrainingFig10Metrics(envs=2, device=dev, log_interval=4, output_dir=tmp_path, seed=44)
    for step in (1, 2):
        done = torch.tensor([step == 2, False])
        info = {
            'collision_uav_events': torch.tensor([1.0, 0.0]),
            'oob_uav_events': torch.tensor([2.0, 0.0]),
        }
        step_diag = {
            'reward_local_ds_cognition': torch.tensor([10.0, 5.0]),
            'reward_failure_and_safety': torch.tensor([-20.0, 0.0]),
            'obstacle_collision_events': torch.tensor([1.0, 0.0]),
            'uav_uav_collision_events': torch.tensor([0.0, 0.0]),
            'oob_events': torch.tensor([2.0, 0.0]),
            'env_energy_j': torch.tensor([100.0, 80.0]),
            'terminal_horizon': torch.tensor([1.0, 0.0]),
            'terminal_success': torch.tensor([0.0, 0.0]),
        }
        fig.observe(
            step, torch.tensor([-10.0, 5.0]), done, info,
            torch.tensor([7.0, 2.0]), torch.tensor([120.0, 200.0]),
            step_diag=step_diag,
        )
    # Verify checkpoint round-trip mid-window preserves partial diagnostics
    saved = fig.state_dict()
    assert 'episode_diag_v425' in saved
    fig2 = TrainingFig10Metrics(
        envs=2, device=dev, log_interval=4, output_dir=tmp_path, seed=44,
        start_step=2, restored_state=saved,
    )
    fig2.flush(2)
    rows = [json.loads(line) for line in (tmp_path / 'fig10_training_episodes.jsonl').read_text().splitlines()]
    assert len(rows) == 1
    diag = rows[0]['diagnostics']
    assert diag['sum_reward_local_ds_cognition'] == pytest.approx(20.0)
    assert diag['sum_reward_failure_and_safety'] == pytest.approx(-40.0)
    assert diag['sum_oob_events'] == pytest.approx(4.0)
    assert diag['sum_env_energy_j'] == pytest.approx(200.0)
    assert diag['terminal_horizon'] == pytest.approx(1.0)


def test_hub_public_artifact_sync_and_verified_cleanup(tmp_path):
    (tmp_path / 'actor_bank').mkdir()
    (tmp_path / 'actor_bank/actor_step00000000.pt').write_bytes(b'actor0')
    (tmp_path / 'actor_bank/manifest.json').write_text('{"complete": true}', encoding='utf8')
    (tmp_path / 'session.pt').write_bytes(b'session-blob')
    (tmp_path / 'learner.pt').write_bytes(b'learner-blob')
    (tmp_path / 'complete_v424.json').write_text('{"ok": true}', encoding='utf8')

    commits = []

    class FakeHfApi:
        def __init__(self):
            self.private = None

        def create_repo(self, *, repo_id, repo_type, private, exist_ok):
            self.private = private

        def repo_info(self, *, repo_id, repo_type):
            return SimpleNamespace(private=self.private)

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            commits.append([op.path_in_repo for op in operations])
            return SimpleNamespace(oid='abc123')

    api = FakeHfApi()
    res = upload_run_artifacts_v425(
        tmp_path, repo_id='user/uav-public', visibility='public',
        include_session=True, step=100, api=api,
    )
    assert res['uploaded'] == 5
    assert api.private is False
    assert (tmp_path / STATE_FILE).is_file()
    assert any(p.endswith('LATEST_SESSION.json') for p in commits[0])
    assert any(p.endswith('session.pt') for p in commits[0])

    # Second call with unchanged files uploads nothing.
    res2 = upload_run_artifacts_v425(
        tmp_path, repo_id='user/uav-public', visibility='public',
        include_session=True, step=100, api=api,
    )
    assert res2['uploaded'] == 0

    removed = cleanup_synced_local_artifacts_v425(tmp_path, keep_session=False)
    assert set(removed) == {'session.pt', 'learner.pt'}
    assert not (tmp_path / 'session.pt').exists()
    assert (tmp_path / 'actor_bank/actor_step00000000.pt').exists()


def test_export_marl_eval_and_flexible_window_aggregation(tmp_path):
    eval_dir = tmp_path / 'eval'
    eval_dir.mkdir()
    ep_rec = [
        dict(episode_return=-100.0 + i, gcs_true_targets=10.0 + (i % 6),
             gcs_uncertainty_sum=50.0, safety_uav_step_events=10.0,
             gcs_matured_pdr_pct=95.0, gcs_e2e_delay_ms=5.0)
        for i in range(12)
    ]
    (eval_dir / 'validation_step00000100.json').write_text(
        json.dumps(dict(vector_step=100, metrics=dict(episode_records=ep_rec))), encoding='utf8'
    )
    (eval_dir / 'heldout_test.json').write_text(
        json.dumps(dict(vector_step=100, metrics=dict(episode_records=ep_rec))), encoding='utf8'
    )
    out_marl = tmp_path / 'out_marl'
    summary = export_marl_eval(
        eval_dir, env_name='uav_v424', task_name='h400', algo='matd3',
        seed='seed_44', output_dir=out_marl, bootstrap_reps=200, train_envs=1024,
    )
    assert 'step_100' in summary['steps']
    assert summary['steps']['step_100']['step_count'] == 102400
    assert 'absolute_metrics' in summary
    payload = json.loads((out_marl / 'marl_eval_metrics.json').read_text(encoding='utf8'))
    assert 'seed_44' in payload['uav_v424']['h400']['matd3']
    assert 'seed_seed_44' not in payload['uav_v424']['h400']['matd3']
    assert payload['uav_v424']['h400']['matd3']['seed_44']['step_100']['step_count'] == 102400
    assert len(payload['uav_v424']['h400']['matd3']['seed_44']['step_100']['episode_return']) == 12

    train_dir = tmp_path / 'train'
    train_dir.mkdir()
    lines = []
    for i in range(16):
        lines.append(json.dumps(dict(
            train_outer_step=i + 1, world_id=0, seed=44,
            episode_return=-50.0 + i, episode_length=400.0,
            gcs_true_targets=12.0, gcs_uncertainty_sum=80.0,
            collision_uav_step_events=5.0, oob_uav_step_events=3.0,
            safety_uav_step_events=8.0,
            gcs_cohort_valid=True, gcs_cohort_matured=True,
            gcs_data_offered=100, gcs_data_received=90,
            gcs_data_unique_arrivals=90, gcs_data_delay_sum_us=450000,
            diagnostics=dict(sum_oob_events=3.0, sum_env_energy_j=500.0),
        )))
    (train_dir / 'fig10_training_episodes.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf8')
    w4 = aggregate_training_windows(train_dir / 'fig10_training_episodes.jsonl', window_size=4, output_dir=tmp_path / 'w4')
    w16 = aggregate_training_windows(train_dir / 'fig10_training_episodes.jsonl', window_size=16, output_dir=tmp_path / 'w16')
    assert len(w4) == 4 and len(w16) == 1
    assert w16[0]['gcs_matured_pdr_pct'] == pytest.approx(90.0)
    assert w16[0]['gcs_e2e_delay_ms'] == pytest.approx(5.0)
    assert w16[0]['mean_sum_oob_events'] == pytest.approx(3.0)


def test_selected_v424_cli_hub_public_default_and_guards(tmp_path):
    assert selected_v424_main([
        'train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
        '--outer-steps', '4', '--checkpoint-dir', str(tmp_path / 'c'),
        '--hf-log-repo', 'user/pub-repo', '--session-checkpoint-every', '2',
        '--hf-sync-artifacts', '--dry-run',
    ]) == 0
    with pytest.raises(SystemExit):
        selected_v424_main([
            'train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
            '--outer-steps', '4', '--checkpoint-dir', str(tmp_path / 'c2'),
            '--hf-log-visibility', 'public', '--dry-run',
        ])


def test_logical_run_name_and_jsonl_dedup(tmp_path):
    from baselines_clean.hf_artifact_sync_v425 import logical_run_name_v425
    from scripts.export_marl_eval import _read_jsonl_any
    import zstandard as zstd

    assert logical_run_name_v425(tmp_path / 'v424_matd3_seed44' / 'ckpt') == 'v424_matd3_seed44'
    assert logical_run_name_v425(tmp_path / 'v424_matd3_seed44' / 'ckpt.resume_step00001000_abcd') == 'v424_matd3_seed44'
    assert logical_run_name_v425(tmp_path / 'custom_run.resume_step00002000_ef01') == 'custom_run'

    # Both archive and plain jsonl contain the same episode -> must deduplicate
    ep_path = tmp_path / 'fig10_training_episodes.jsonl'
    row = {'train_outer_step': 8, 'world_id': 0, 'episode_return': -10.0}
    line = (json.dumps(row) + '\n').encode('utf-8')
    ep_path.write_bytes(line)
    arch = tmp_path / 'fig10_training_episodes.jsonl.archive'
    arch.mkdir()
    (arch / 'shard_000.jsonl.zst').write_bytes(zstd.ZstdCompressor().compress(line))
    (arch / 'index.json').write_text(json.dumps({'shards': [{'file': 'shard_000.jsonl.zst', 'compression': 'zstd'}]}))
    rows = _read_jsonl_any(ep_path)
    assert len(rows) == 1


def test_restore_jsonl_from_shards_archive(tmp_path):
    import zstandard as zstd
    from baselines_clean.hf_artifact_sync_v425 import _restore_jsonl_from_zst_archives

    shards = tmp_path / 'fig10_training_episodes.jsonl.shards'
    shards.mkdir()
    raw = b'{"train_outer_step": 1, "world_id": 0, "episode_return": 12.5}\n'
    (shards / 'shard_000001.jsonl.zst').write_bytes(zstd.ZstdCompressor().compress(raw))
    (shards / 'index.json').write_text(json.dumps({
        'shards': [{'file': 'shard_000001.jsonl.zst', 'compression': 'zstd'}]
    }), encoding='utf8')
    _restore_jsonl_from_zst_archives(tmp_path)
    restored = tmp_path / 'fig10_training_episodes.jsonl'
    assert restored.is_file()
    assert restored.read_bytes() == raw


def test_kaggle_notebook_cell_syntax_and_bash_magic_line1():
    import ast
    import subprocess
    nb_path = Path(__file__).resolve().parents[1] / 'scripts' / 'kaggle' / 'uav_v424_matd3_2xt4.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf8'))
    for i, cell in enumerate(nb['cells']):
        if cell.get('cell_type') != 'code':
            continue
        src = ''.join(cell.get('source', []))
        lines = src.splitlines()
        assert lines, f'Empty code cell {i}'
        if any(line.strip().startswith('%%') for line in lines):
            assert lines[0].strip().startswith('%%'), f'Cell {i} has cell magic not on line 1'
        if lines[0].strip() == '%%bash':
            r = subprocess.run(['bash', '-n'], input='\n'.join(lines[1:]), text=True, capture_output=True)
            assert r.returncode == 0, f'Cell {i} bash syntax error: {r.stderr}'
        else:
            ast.parse(src)


def test_resume_bundle_downloads_wandb_pending_scalars(tmp_path, monkeypatch):
    import huggingface_hub
    from baselines_clean.hf_artifact_sync_v425 import (
        MANIFEST_FILE, _sha256_stream, download_resume_bundle_v425,
    )

    remote_root = tmp_path / 'remote'
    remote_root.mkdir()
    (remote_root / 'session.pt').write_bytes(b'fake-session')
    (remote_root / 'wandb_three_sections_run.json').write_text('{"run_id": "r1"}', encoding='utf8')
    (remote_root / 'wandb_pending_scalars.jsonl').write_text('{"Training/vector_step": 4}\n', encoding='utf8')
    files_meta = {
        name: {'sha256': _sha256_stream(remote_root / name), 'bytes': (remote_root / name).stat().st_size}
        for name in ('session.pt', 'wandb_three_sections_run.json', 'wandb_pending_scalars.jsonl')
    }
    (remote_root / MANIFEST_FILE).write_text(json.dumps({'files': files_meta}), encoding='utf8')

    def fake_download(*, repo_id, repo_type, filename, **_kwargs):
        rel = filename.split('runs/test_run/ckpt/', 1)[1]
        p = remote_root / rel
        if not p.is_file():
            from huggingface_hub.errors import EntryNotFoundError
            raise EntryNotFoundError('missing')
        return str(p)

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', fake_download)
    dest = tmp_path / 'local_stage'
    session_path = download_resume_bundle_v425(
        'duy95/uav_network', local_dir=dest, prefix='runs/test_run/ckpt', api=object(),
    )
    assert session_path == dest / 'session.pt'
    assert (dest / 'wandb_three_sections_run.json').is_file()
    assert (dest / 'wandb_pending_scalars.jsonl').is_file()


def test_hub_preflight_v425_fast_fail_and_skip_create():
    from baselines_clean.hf_artifact_sync_v425 import preflight_hf_sync_v425

    with pytest.raises(RuntimeError, match='HF_TOKEN is missing'):
        preflight_hf_sync_v425('duy95/uav_v425_baselines', token='')

    class ExistingRepoApi:
        def __init__(self):
            self.created = False

        def whoami(self):
            return {'name': 'duy95'}

        def repo_info(self, *, repo_id, repo_type):
            return SimpleNamespace(private=False)

        def create_repo(self, **kwargs):
            self.created = True

    api = ExistingRepoApi()
    res = preflight_hf_sync_v425('duy95/uav_v425_baselines', visibility='public', api=api)
    assert res == {'user': 'duy95', 'repo_id': 'duy95/uav_v425_baselines', 'visibility': 'public'}
    assert api.created is False


def test_hub_sync_resets_state_on_prefix_change_and_retries_412_429(tmp_path, monkeypatch):
    import baselines_clean.hf_artifact_sync_v425 as sync_mod

    (tmp_path / 'learner.pt').write_bytes(b'learner-v1')
    (tmp_path / 'session.pt').write_bytes(b'session-v1')
    monkeypatch.setattr(sync_mod.time, 'sleep', lambda _sec: None)

    class FlakyConflictApi:
        def __init__(self):
            self.calls = 0
            self.commits = []

        def repo_info(self, *, repo_id, repo_type):
            return SimpleNamespace(private=False)

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            self.calls += 1
            if self.calls == 1:
                err = RuntimeError('precondition failed')
                err.response = SimpleNamespace(status_code=412, headers={})
                raise err
            if self.calls == 2:
                err = RuntimeError('rate limited')
                err.response = SimpleNamespace(status_code=429, headers={'Retry-After': '0.1'})
                raise err
            self.commits.append([op.path_in_repo for op in operations])
            return SimpleNamespace(oid=f'oid-{self.calls}')

    api = FlakyConflictApi()
    res1 = upload_run_artifacts_v425(
        tmp_path, repo_id='duy95/uav_v425_baselines', prefix='runs/a/ckpt',
        visibility='public', include_session=True, step=50, run_name='a', api=api,
    )
    assert res1['uploaded'] == 2
    assert api.calls == 3

    # Changing prefix on the same directory must reset state and upload both files to new prefix.
    res2 = upload_run_artifacts_v425(
        tmp_path, repo_id='duy95/uav_v425_baselines', prefix='runs/b/ckpt',
        visibility='public', include_session=True, step=50, run_name='b', api=api,
    )
    assert res2['uploaded'] == 2
    assert any(p == 'runs/b/ckpt/session.pt' for p in api.commits[-1])
    assert any(p == 'runs/b/LATEST_SESSION.json' for p in api.commits[-1])


def test_hub_sync_multibatch_latest_pointer_only_in_session_batch(tmp_path):
    bank = tmp_path / 'actor_bank'
    bank.mkdir()
    for i in range(34):
        (bank / f'actor_step{i:08d}.pt').write_bytes(f'a{i}'.encode())
    (tmp_path / 'session.pt').write_bytes(b'session-blob')

    commits = []

    class RecordingApi:
        def repo_info(self, *, repo_id, repo_type):
            return SimpleNamespace(private=False)

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            commits.append([op.path_in_repo for op in operations])
            return SimpleNamespace(oid=f'oid-{len(commits)}')

    res = upload_run_artifacts_v425(
        tmp_path, repo_id='duy95/uav_v425_baselines', prefix='runs/mb/ckpt',
        visibility='public', include_session=True, step=200, run_name='mb', api=RecordingApi(),
    )
    assert res['uploaded'] == 35
    assert len(commits) == 2
    # Batch 1 has 32 actor_bank files (no session.pt) -> must NOT write LATEST_SESSION.json
    assert not any(p.endswith('LATEST_SESSION.json') for p in commits[0])
    # Batch 2 has session.pt -> MUST write LATEST_SESSION.json
    assert any(p.endswith('session.pt') for p in commits[1])
    assert any(p.endswith('LATEST_SESSION.json') for p in commits[1])

