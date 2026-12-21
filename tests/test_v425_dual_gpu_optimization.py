"""Unit tests for V425 Dual-GPU 2xT4 optimization (async Val100 + concurrent waves)."""
import json
from unittest import mock

import pytest


def test_resolve_async_eval_device_auto_and_explicit():
    from baselines_clean.async_eval_v425 import resolve_async_eval_device

    # 2xT4 production: cuda:0 trains -> auto picks cuda:1
    assert resolve_async_eval_device(
        'auto', train_device='cuda:0', profile='production', cuda_count=2
    ) == 'cuda:1'
    # If training on cuda:1 -> auto picks cuda:0
    assert resolve_async_eval_device(
        'auto', train_device='cuda:1', profile='production', cuda_count=2
    ) == 'cuda:0'
    # 1 GPU machine (e.g. Vast RTX 3060 or Kaggle P100) -> graceful None
    assert resolve_async_eval_device(
        'auto', train_device='cuda:0', profile='production', cuda_count=1
    ) is None
    # Smoke profile -> auto disabled
    assert resolve_async_eval_device(
        'auto', train_device='cuda:0', profile='smoke', cuda_count=2
    ) is None
    # Explicit off
    assert resolve_async_eval_device(
        'off', train_device='cuda:0', profile='production', cuda_count=2
    ) is None
    # Explicit same GPU as training -> error
    with pytest.raises(ValueError, match='differ from training device'):
        resolve_async_eval_device(
            'cuda:0', train_device='cuda:0', profile='production', cuda_count=2
        )
    # Explicit out-of-range GPU -> error
    with pytest.raises(ValueError, match='not visible'):
        resolve_async_eval_device(
            'cuda:2', train_device='cuda:0', profile='production', cuda_count=2
        )


def test_async_eval_during_smoke_training_and_pipeline_reuse(tmp_path):
    """End-to-end smoke test: async eval runs in background during train & pipeline reuses verified rows."""
    from scripts.presets.selected_v424 import main

    train_dir = tmp_path / 'train'
    eval_dir = tmp_path / 'eval'
    # Smoke training with explicit --async-eval-device cpu dispatches background worker
    # once 2 periodic snapshots (steps 0, 4) are ready, before training finishes at step 8.
    main([
        'train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
        '--async-eval-device', 'cpu', '--outer-steps', '8',
        '--checkpoint-dir', str(train_dir),
    ])
    precomputed = sorted((train_dir / 'precomputed_val_v425').glob('validation_step*.json'))
    assert len(precomputed) >= 2

    # Pipeline evaluation reuses those verified precomputed rows without recomputing them.
    main([
        'evaluate', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
        '--bank-dir', str(train_dir / 'actor_bank'), '--output-dir', str(eval_dir),
    ])
    receipt = json.loads((eval_dir / 'complete_v424.json').read_text(encoding='utf8'))
    assert receipt['validation_snapshots'] == 3
    assert receipt['precomputed_validation_hits'] == len(precomputed)
    assert receipt['batchnorm_buffers_unchanged'] is True


def test_evaluate_waves_concurrent_rejects_duplicate_device():
    from scripts.eval_pool4000.wave_process_v425 import evaluate_waves_concurrent

    spec = dict(
        bank_dir='/tmp/fake', bank={}, architecture={}, snapshots=[],
        device='cuda:0', episodes=100, seed=1, smoke=False, e_max_j=220000.0,
    )
    with pytest.raises(ValueError, match='distinct devices'):
        evaluate_waves_concurrent([spec, dict(spec)])


def test_pipeline_concurrent_dispatch_across_two_mocked_gpus(tmp_path):
    """Verify _run_snapshot_waves dispatches 2 waves concurrently across cuda:0 and cuda:1."""
    from scripts.eval_pool4000 import pipeline_v424

    snaps = [dict(vector_step=i * 100, sha256=f'sha_{i}') for i in range(6)]
    captured_batches = []

    def fake_concurrent(specs, *, cache_root=None):
        captured_batches.append([(s['device'], [x['vector_step'] for x in s['snapshots']]) for s in specs])
        return [[dict(vector_step=x['vector_step'], sha=x['sha256']) for x in s['snapshots']] for s in specs]

    def fake_single(bank_dir, bank, arch, chunk, **kwargs):
        captured_batches.append([(kwargs['device'], [x['vector_step'] for x in chunk])])
        return [dict(vector_step=x['vector_step'], sha=x['sha256']) for x in chunk]

    with mock.patch.object(pipeline_v424, 'evaluate_waves_concurrent', side_effect=fake_concurrent), \
         mock.patch.object(pipeline_v424, 'evaluate_wave', side_effect=fake_single):
        rows = pipeline_v424._run_snapshot_waves(
            phase='validation', wave_bank_dir=tmp_path, bank={}, architecture={},
            snapshots=snaps, eval_devices=['cuda:0', 'cuda:1'], max_jobs=2,
            episodes=100, seed=1_000_000_044, smoke=False, e_max_j=220000.0,
        )

    # 6 snapshots with max_jobs=2 -> 3 chunks:
    # Round 1: chunk 0 on cuda:0 + chunk 1 on cuda:1 (concurrent!)
    # Round 2: chunk 2 on cuda:0 (single)
    assert captured_batches == [
        [('cuda:0', [0, 100]), ('cuda:1', [200, 300])],
        [('cuda:0', [400, 500])],
    ]
    assert [r['vector_step'] for r in rows] == [0, 100, 200, 300, 400, 500]


def test_world_contract_v424_ignores_device():
    from types import SimpleNamespace
    from dataclasses import dataclass
    from baselines_clean.provenance_v424 import world_contract_v424

    @dataclass
    class DummyParams:
        envs: int
        seed: int
        device: str
        dt_s: float = 1.0
        e_max_j: float = 220000.0

    w0 = SimpleNamespace(params=DummyParams(envs=1024, seed=44, device='cuda:0'))
    w1 = SimpleNamespace(params=DummyParams(envs=4000, seed=1000, device='cuda:1'))
    assert world_contract_v424(w0) == world_contract_v424(w1)
    assert 'device' not in world_contract_v424(w0)['params']


def test_precomputed_val_syncs_and_restores_via_hf_bundle(tmp_path, monkeypatch):
    from pathlib import Path
    import huggingface_hub
    from types import SimpleNamespace
    from baselines_clean.hf_artifact_sync_v425 import (
        MANIFEST_FILE, upload_run_artifacts_v425, download_resume_bundle_v425,
    )

    run_dir = tmp_path / 'run'
    (run_dir / 'precomputed_val_v425').mkdir(parents=True)
    (run_dir / 'session.pt').write_bytes(b'session-data')
    val_payload = json.dumps({'vector_step': 100, 'metrics': {'mean_episode_return': 12.0}})
    (run_dir / 'precomputed_val_v425' / 'validation_step00000100.json').write_text(val_payload, encoding='utf8')

    stored = {}

    class MemHfApi:
        def repo_info(self, *, repo_id, repo_type):
            return SimpleNamespace(private=False)

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            for op in operations:
                src = op.path_or_fileobj
                stored[op.path_in_repo] = src if isinstance(src, bytes) else Path(src).read_bytes()
            return SimpleNamespace(oid='oid1')

    res = upload_run_artifacts_v425(
        run_dir, repo_id='duy95/uav_v425_baselines', prefix='runs/r1/ckpt',
        visibility='public', include_session=True, step=100, api=MemHfApi(),
    )
    assert 'precomputed_val_v425/validation_step00000100.json' in res['files']

    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()

    def fake_download(*, repo_id, repo_type, filename, **_kwargs):
        if filename not in stored:
            from huggingface_hub.errors import EntryNotFoundError
            raise EntryNotFoundError(filename)
        out = cache_dir / filename.replace('/', '__')
        out.write_bytes(stored[filename])
        return str(out)

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', fake_download)
    dest = tmp_path / 'restored'
    download_resume_bundle_v425('duy95/uav_v425_baselines', local_dir=dest, prefix='runs/r1/ckpt', api=object())
    restored_val = dest / 'precomputed_val_v425' / 'validation_step00000100.json'
    assert restored_val.is_file()
    assert json.loads(restored_val.read_text(encoding='utf8'))['vector_step'] == 100


def test_target_episodes_stops_without_outer_steps_and_resumes(tmp_path):
    """Training with --target-episodes (no --outer-steps) stops cleanly and supports resume."""
    from scripts.presets.selected_v424 import main

    train_dir = tmp_path / 'ep_train'
    eval_dir = tmp_path / 'ep_eval'
    main([
        'train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
        '--target-episodes', '2', '--save-full-checkpoint',
        '--checkpoint-dir', str(train_dir),
    ])
    receipt = json.loads((train_dir / 'complete_v424.json').read_text(encoding='utf8'))
    assert receipt['completed_episodes'] >= 2
    assert receipt['interrupted'] is False
    manifest = json.loads((train_dir / 'actor_bank' / 'manifest.json').read_text(encoding='utf8'))
    assert manifest['complete'] is True

    # Resuming to a higher episode target succeeds; resuming to an already-met target fails closed.
    with pytest.raises(ValueError, match='higher --target-episodes'):
        main([
            'train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
            '--target-episodes', str(receipt['completed_episodes']),
            '--resume-from', str(train_dir / 'session.pt'),
            '--checkpoint-dir', str(tmp_path / 'ep_fail'),
        ])

    resumed_dir = tmp_path / 'ep_resumed'
    main([
        'train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
        '--target-episodes', str(receipt['completed_episodes'] + 2),
        '--resume-from', str(train_dir / 'session.pt'),
        '--checkpoint-dir', str(resumed_dir),
    ])
    resumed_receipt = json.loads((resumed_dir / 'complete_v424.json').read_text(encoding='utf8'))
    assert resumed_receipt['completed_episodes'] >= receipt['completed_episodes'] + 2

    main([
        'evaluate', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
        '--bank-dir', str(train_dir / 'actor_bank'), '--output-dir', str(eval_dir),
    ])
    assert (eval_dir / 'complete_v424.json').is_file()

