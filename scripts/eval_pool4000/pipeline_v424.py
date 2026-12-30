"""Deferred Actor150 -> paired Val100 -> deterministic Top20 -> held-out Test1000."""
import hashlib
import json
from pathlib import Path
from baselines_clean.v419_actor_bank import read_bank, _atomic_json, sha256_file
from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
from baselines_clean.async_eval_v425 import load_verified_precomputed_val
from scripts.v419_deferred_val100_test1000 import rank_validation, VAL_SEED, TEST_SEED
from scripts.eval_pool4000.worker_v424 import evaluate_wave
from scripts.eval_pool4000.wave_process_v425 import evaluate_waves_concurrent
from baselines_clean.v419_top20_training import read_top20


def _resolve_eval_devices(args, *, smoke: bool) -> list[str]:
    if smoke or not str(args.device).startswith('cuda'):
        return [str(args.device)]
    import torch
    from scripts.eval_pool4000.schedule import choose_devices
    count = int(torch.cuda.device_count())
    if count <= 1:
        return [str(args.device)]
    spec = getattr(args, 'gpu_devices', 'auto') or 'auto'
    indices = choose_devices(str(spec), count)
    return [f'cuda:{idx}' for idx in indices]


def _run_snapshot_waves(*, phase: str, wave_bank_dir: Path, bank: dict, architecture: dict,
                        snapshots: list[dict], eval_devices: list[str], max_jobs: int,
                        episodes: int, seed: int, smoke: bool, e_max_j: float | None,
                        battery_drain_enabled: bool = False,
                        continuous_aoi_penalty_w: float = 0.0,
                        lambda_b: float = 0.0, w_aoi: float = 0.0,
                        allow_source_drift: bool = False) -> list[dict]:
    if not snapshots:
        return []
    chunks = [snapshots[offset:offset + max_jobs] for offset in range(0, len(snapshots), max_jobs)]
    rows: list[dict] = []
    stride = max(1, len(eval_devices))
    for i in range(0, len(chunks), stride):
        batch = chunks[i:i + stride]
        if len(batch) > 1 and not smoke:
            specs = []
            for chunk, dev in zip(batch, eval_devices):
                print(json.dumps(dict(phase=phase, device=dev, episodes_per_actor=episodes,
                    actor_steps=[s['vector_step'] for s in chunk])), flush=True)
                specs.append(dict(
                    bank_dir=wave_bank_dir, bank=bank, architecture=architecture,
                    snapshots=chunk, device=dev, episodes=episodes, seed=seed,
                    smoke=smoke, e_max_j=e_max_j,
                    battery_drain_enabled=battery_drain_enabled,
                    continuous_aoi_penalty_w=continuous_aoi_penalty_w,
                    lambda_b=lambda_b, w_aoi=w_aoi, allow_source_drift=allow_source_drift,
                ))
            for wave in evaluate_waves_concurrent(specs):
                rows.extend(wave)
        else:
            chunk = batch[0]
            dev = eval_devices[0]
            print(json.dumps(dict(phase=phase, device=dev, episodes_per_actor=episodes,
                actor_steps=[s['vector_step'] for s in chunk])), flush=True)
            wave = evaluate_wave(wave_bank_dir, bank, architecture, chunk, device=dev,
                episodes=episodes, seed=seed, smoke=smoke, e_max_j=e_max_j,
                battery_drain_enabled=battery_drain_enabled,
                continuous_aoi_penalty_w=continuous_aoi_penalty_w,
                lambda_b=lambda_b, w_aoi=w_aoi, allow_source_drift=allow_source_drift)
            rows.extend(wave)
    return rows


def run(args, config):
    bank_dir = Path(args.bank_dir).resolve()
    root = Path(args.output_dir).resolve()
    bank = read_bank(bank_dir)
    if not bank.get('snapshots'):
        raise ValueError('V424 actor bank contains no snapshots')
    top_dir = bank_dir.parent/'top20_bank'
    top_bank = read_top20(top_dir) if top_dir.exists() else None
    if top_bank is not None:
        meta = {k: v for k, v in bank.items()
                if k not in ('snapshots', 'complete', 'final_step')}
        if top_bank['actor_meta'] != meta or top_bank['final_step'] != bank['final_step']:
            raise ValueError('V424 Top20 architecture/source/final-step mismatch')
    periodic_steps = {s['vector_step'] for s in bank['snapshots']}
    extra_candidates = sorted((s for s in (top_bank['candidates'] if top_bank else [])
                               if s['vector_step'] not in periodic_steps),
                              key=lambda s: s['vector_step'])
    architecture = json.loads((bank_dir/'architecture_v424.json').read_text())
    smoke = args.profile == 'smoke'
    allow_source_drift = bool(getattr(args, 'allow_telemetry_source_drift', False))
    if (architecture.get('schema') != 'V424_ARCHITECTURE_1'
            or architecture.get('algo') != args.algo or bank['algo'] != args.algo
            or architecture.get('reduced_smoke') != smoke
            or (not allow_source_drift and architecture.get('source_digest') != _baseline_source_digest())
            or bank.get('source_digest') != architecture['source_digest']):
        raise ValueError('V424 bank architecture/profile/source mismatch')
    if not smoke and (bank['stride'] != config.actor_snapshot_stride or bank['horizon'] != config.horizon):
        raise ValueError(f'Production requires Actor{config.actor_snapshot_stride} and horizon{config.horizon}')
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.gpu.one_hop_checkpoint_v383 import source_digest
    evaluator = evaluation_source_digest()
    if architecture.get('world_contract', {}).get('source_digest') != source_digest():
        raise ValueError('V424 physics source differs from training')
    episodes = 4 if smoke else config.validation_episodes
    tests = 8 if smoke else config.test_episodes
    fingerprint = hashlib.sha256(json.dumps([bank, top_bank, architecture, args.profile, evaluator,
        episodes, tests, float(config.e_max_j), bool(config.battery_drain_enabled),
        float(config.continuous_aoi_penalty_w), float(config.lambda_b), float(config.w_aoi)], sort_keys=True).encode()).hexdigest()
    receipt = root/'complete_v424.json'
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result.get('request_digest') != fingerprint:
            raise ValueError('Existing V424 evaluation belongs to a different actor bank')
        for name, digest in result['files'].items():
            target = root/name
            if sha256_file(target) != digest:
                shards_idx = root / f'{name}.shards' / 'index.json'
                archived_ok = False
                if name.endswith('.jsonl') and target.exists() and target.stat().st_size == 0 and shards_idx.is_file():
                    idx = json.loads(shards_idx.read_text(encoding='utf8'))
                    shards = idx.get('shards', [])
                    if len(shards) == 1 and shards[0].get('raw_sha256') == digest:
                        archived_ok = True
                    elif shards:
                        import zstandard as zstd
                        h = hashlib.sha256(); dctx = zstd.ZstdDecompressor()
                        for sh in shards:
                            sf = shards_idx.parent / sh['file']
                            with sf.open('rb') as fh:
                                reader = dctx.stream_reader(fh) if sh.get('compression') == 'zstd' else fh
                                while True:
                                    chunk = reader.read(1024 * 1024)
                                    if not chunk:
                                        break
                                    h.update(chunk)
                        archived_ok = (h.hexdigest() == digest)
                if not archived_ok:
                    raise ValueError('Completed V424 evaluation file changed: '+name)
        if args.wandb_online:
            from baselines_clean.journal_v420 import read_jsonl_lines
            from baselines_clean.telemetry_v424 import reporter
            from baselines_clean.v419_wandb_three_sections import evaluation_points, build_test_payload
            from baselines_clean.network_metrics_v425 import (
                resolve_initial_uncertainty, resolve_packet_ttl_ms, resolve_total_targets,
            )
            val_rows = [json.loads(line) for line in read_jsonl_lines(root/'validation_snapshots.jsonl')]
            best_row = json.loads((root/'best_validation.json').read_text(encoding='utf8'))
            held_row = json.loads((root/'heldout_test.json').read_text(encoding='utf8')) if (root/'heldout_test.json').is_file() else None
            arch_row = json.loads((root/'v424_runtime_contract.json').read_text(encoding='utf8')) if (root/'v424_runtime_contract.json').is_file() else architecture
            _tt = resolve_total_targets(contract=arch_row)
            _ttl = resolve_packet_ttl_ms(contract=arch_row)
            _iu = resolve_initial_uncertainty(contract=arch_row)
            _h = bank.get('horizon')
            delivery = reporter(args, bank_dir.parent, algo=args.algo, seed=bank['seed'], train_envs=bank['train_envs'], horizon=_h)
            try:
                delivery.emit_evaluation(evaluation_points(
                    val_rows, total_targets=_tt, packet_ttl_ms=_ttl, initial_uncertainty=_iu, horizon=_h))
                if not smoke and held_row is not None:
                    delivery.emit_test(build_test_payload(
                        held_row, best_row, wandb_module=delivery.wandb, total_targets=_tt,
                        packet_ttl_ms=_ttl, initial_uncertainty=_iu, horizon=_h))
            finally:
                delivery.close()
        return result
    if args.wandb_online:
        wp_state = bank_dir.parent / 'wandb_three_sections_run.json'
        if wp_state.exists():
            ws = json.loads(wp_state.read_text(encoding='utf8'))
            for k, v in (('project', args.wandb_project), ('entity', args.wandb_entity),
                         ('algo', args.algo), ('seed', bank['seed']), ('train_envs', bank['train_envs'])):
                if ws.get(k) != v: raise ValueError(f'W&B evaluation contract mismatch before GPU run: {k}')
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Incomplete evaluation output: preserve it and select a new directory')
    root.mkdir(parents=True, exist_ok=True)
    eval_devices = _resolve_eval_devices(args, smoke=smoke)
    max_jobs = len(bank['snapshots']) if smoke else 4000//episodes
    if max_jobs <= 0:
        raise ValueError(f'Invalid V424 wave batch size: max_jobs={max_jobs}')
    precomputed_by_step: dict[int, dict] = {}
    missing_periodic: list[dict] = []
    for snap in bank['snapshots']:
        cached = load_verified_precomputed_val(
            bank_dir.parent, snapshot=snap, evaluator=evaluator,
            world_contract=architecture['world_contract'],
            scenario_contract=architecture.get('scenario_contract'),
            episodes=episodes, seed=VAL_SEED,
        )
        if cached is not None:
            precomputed_by_step[int(snap['vector_step'])] = cached
        else:
            missing_periodic.append(snap)
    if precomputed_by_step:
        print(json.dumps(dict(phase='validation_precomputed_reuse',
            reused_snapshots=len(precomputed_by_step),
            remaining_snapshots=len(missing_periodic),
            eval_devices=eval_devices)), flush=True)
    computed_rows = _run_snapshot_waves(
        phase='validation', wave_bank_dir=bank_dir, bank=bank, architecture=architecture,
        snapshots=missing_periodic, eval_devices=eval_devices, max_jobs=max_jobs,
        episodes=episodes, seed=VAL_SEED, smoke=smoke, e_max_j=config.e_max_j,
        battery_drain_enabled=config.battery_drain_enabled,
        continuous_aoi_penalty_w=config.continuous_aoi_penalty_w,
        lambda_b=config.lambda_b, w_aoi=config.w_aoi, allow_source_drift=allow_source_drift,
    )
    computed_by_step = {int(r['vector_step']): r for r in computed_rows}
    validations = []; files = []
    for snap in bank['snapshots']:
        step = int(snap['vector_step'])
        row = precomputed_by_step.get(step) or computed_by_step[step]
        if validations and row.get('case_map_sha256') != validations[0].get('case_map_sha256'):
            raise ValueError('Validation cohort case_map_sha256 drifted across waves')
        name = f'validation_step{row["vector_step"]:08d}.json'
        _atomic_json(root/name, row); files.append(name); validations.append(row)
    eligible = [(row, snap, bank_dir, 'periodic')
                for row, snap in zip(validations, bank['snapshots'])]
    extra_rows = _run_snapshot_waves(
        phase='validation_top20', wave_bank_dir=top_dir, bank=bank, architecture=architecture,
        snapshots=extra_candidates, eval_devices=eval_devices, max_jobs=max_jobs,
        episodes=episodes, seed=VAL_SEED, smoke=smoke, e_max_j=config.e_max_j,
        battery_drain_enabled=config.battery_drain_enabled,
        continuous_aoi_penalty_w=config.continuous_aoi_penalty_w,
        lambda_b=config.lambda_b, w_aoi=config.w_aoi, allow_source_drift=allow_source_drift,
    )
    extra_validations = []
    for row, snap in zip(extra_rows, extra_candidates):
        if row.get('case_map_sha256') != validations[0].get('case_map_sha256'):
            raise ValueError('Top20 validation cohort case_map_sha256 differs')
        name = f'validation_top20_step{row["vector_step"]:08d}.json'
        _atomic_json(root/name, row); files.append(name); extra_validations.append(row)
        eligible.append((row, snap, top_dir, 'top20_selection_only'))
    selected = sorted(eligible, key=lambda item: rank_validation(item[0]), reverse=True)[:20]
    if not selected:
        raise RuntimeError('No eligible validation snapshots for Top20 selection')
    _atomic_json(root/'top20_validation.json', dict(candidates=[item[0] for item in selected],
        ranking='V425_return_first_fair', heldout_used_for_selection=False))
    files.append('top20_validation.json')
    winner, snapshot, winner_dir, origin = selected[0]
    print(json.dumps(dict(phase='test', device=eval_devices[0], episodes=tests,
        selected_actor_step=winner['vector_step'])), flush=True)
    heldout = evaluate_wave(winner_dir, bank, architecture, [snapshot], device=eval_devices[0],
        episodes=tests, seed=TEST_SEED, smoke=smoke, e_max_j=config.e_max_j,
        battery_drain_enabled=config.battery_drain_enabled,
        continuous_aoi_penalty_w=config.continuous_aoi_penalty_w,
        lambda_b=config.lambda_b, w_aoi=config.w_aoi, allow_source_drift=allow_source_drift)[0]
    _atomic_json(root/'heldout_test.json', heldout); files.append('heldout_test.json')
    best = dict(best_actor_step=winner['vector_step'], best_actor_sha256=winner['actor_sha256'],
                best_actor_origin=origin)
    _atomic_json(root/'best_validation.json', best); files.append('best_validation.json')
    _atomic_json(root/'v424_runtime_contract.json', architecture)
    files.append('v424_runtime_contract.json')
    from baselines_clean.journal_v420 import append_records
    append_records(root/'validation_snapshots.jsonl', validations)
    files.append('validation_snapshots.jsonl')
    if extra_validations:
        append_records(root/'validation_top20_candidates.jsonl', extra_validations)
        files.append('validation_top20_candidates.jsonl')
    from baselines_clean.telemetry_v424 import reporter, archiver
    if args.wandb_online:
        from baselines_clean.v419_wandb_three_sections import evaluation_points, build_test_payload
        _h = bank.get('horizon')
        delivery = reporter(args, bank_dir.parent, algo=args.algo, seed=bank['seed'], train_envs=bank['train_envs'], horizon=_h)
        try:
            from baselines_clean.network_metrics_v425 import (
                resolve_initial_uncertainty, resolve_packet_ttl_ms, resolve_total_targets,
            )
            _tt = resolve_total_targets(contract=architecture)
            _ttl = resolve_packet_ttl_ms(contract=architecture)
            _iu = resolve_initial_uncertainty(contract=architecture)
            delivery.emit_evaluation(evaluation_points(
                validations, total_targets=_tt, packet_ttl_ms=_ttl, initial_uncertainty=_iu, horizon=_h))
            if not smoke:
                delivery.emit_test(build_test_payload(
                    heldout, best, wandb_module=delivery.wandb, total_targets=_tt,
                    packet_ttl_ms=_ttl, initial_uncertainty=_iu, horizon=_h))
        finally:
            delivery.close()
    result = dict(schema='V424_EVAL_RESULT_1', request_digest=fingerprint,
        evaluation_source_digest=evaluator, world_contract=architecture['world_contract'],
        validation_snapshots=len(validations), validation_episodes_per_snapshot=episodes,
        extra_top20_validation_candidates=len(extra_validations),
        selected_actor_origin=origin,
        test_episodes=tests, selected_actor_step=winner['vector_step'],
        reduced_smoke=smoke, production_pool_envs=None if smoke else 4000,
        eval_gpu_devices=eval_devices,
        precomputed_validation_hits=len(precomputed_by_step),
        max_allocated_envs=max([r['allocated_envs'] for r in validations + extra_validations + [heldout]]),
        batchnorm_buffers_unchanged=True, files={n: sha256_file(root/n) for n in files})
    _atomic_json(receipt, result)
    if args.compress_logs or args.hf_log_repo:
        archiver(args, root).close()
    if getattr(args, 'hf_log_repo', None) and getattr(args, 'hf_sync_artifacts', False):
        from baselines_clean.hf_artifact_sync_v425 import upload_run_artifacts_v425
        upload_run_artifacts_v425(root, repo_id=args.hf_log_repo,
            prefix=getattr(args, 'hf_run_prefix', None),
            visibility=args.hf_log_visibility, include_session=False)
    return result
