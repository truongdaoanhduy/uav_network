"""Deferred Actor150 -> paired Val100 -> deterministic Top20 -> held-out Test1000."""
import hashlib
import json
from pathlib import Path
from baselines_clean.v419_actor_bank import read_bank, _atomic_json, sha256_file
from baselines_clean.unified_e2e_common_v414 import _baseline_source_digest
from scripts.v419_deferred_val100_test1000 import rank_validation, VAL_SEED, TEST_SEED
from scripts.eval_pool4000.worker_v424 import evaluate_wave


def run(args, config):
    bank_dir = Path(args.bank_dir).resolve()
    root = Path(args.output_dir).resolve()
    bank = read_bank(bank_dir)
    if not bank.get('snapshots'):
        raise ValueError('V424 actor bank contains no snapshots')
    architecture = json.loads((bank_dir/'architecture_v424.json').read_text())
    smoke = args.profile == 'smoke'
    if (architecture.get('schema') != 'V424_ARCHITECTURE_1'
            or architecture.get('algo') != args.algo or bank['algo'] != args.algo
            or architecture.get('reduced_smoke') != smoke
            or architecture.get('source_digest') != _baseline_source_digest()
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
    fingerprint = hashlib.sha256(json.dumps([bank, architecture, args.profile, evaluator,
        episodes, tests, float(config.e_max_j)], sort_keys=True).encode()).hexdigest()
    receipt = root/'complete_v424.json'
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result.get('request_digest') != fingerprint:
            raise ValueError('Existing V424 evaluation belongs to a different actor bank')
        for name, digest in result['files'].items():
            if sha256_file(root/name) != digest:
                raise ValueError('Completed V424 evaluation file changed: '+name)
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
    max_jobs = len(bank['snapshots']) if smoke else 4000//episodes
    if max_jobs <= 0:
        raise ValueError(f'Invalid V424 wave batch size: max_jobs={max_jobs}')
    validations = []; files = []
    for offset in range(0, len(bank['snapshots']), max_jobs):
        snapshots = bank['snapshots'][offset:offset+max_jobs]
        wave = evaluate_wave(bank_dir, bank, architecture, snapshots, device=args.device,
            episodes=episodes, seed=VAL_SEED, smoke=smoke, e_max_j=config.e_max_j)
        for row in wave:
            if validations and row.get('case_map_sha256') != validations[0].get('case_map_sha256'):
                raise ValueError('Validation cohort case_map_sha256 drifted across waves')
            name = f'validation_step{row["vector_step"]:08d}.json'
            _atomic_json(root/name, row); files.append(name); validations.append(row)
    selected = sorted(validations, key=rank_validation, reverse=True)[:20]
    _atomic_json(root/'top20_validation.json', dict(candidates=selected,
        ranking='V419_predeclared_mission_first', heldout_used_for_selection=False))
    files.append('top20_validation.json')
    winner = selected[0]
    snapshot = next(s for s in bank['snapshots'] if s['vector_step'] == winner['vector_step'])
    heldout = evaluate_wave(bank_dir, bank, architecture, [snapshot], device=args.device,
        episodes=tests, seed=TEST_SEED, smoke=smoke, e_max_j=config.e_max_j)[0]
    _atomic_json(root/'heldout_test.json', heldout); files.append('heldout_test.json')
    best = dict(best_actor_step=winner['vector_step'], best_actor_sha256=winner['actor_sha256'])
    _atomic_json(root/'best_validation.json', best); files.append('best_validation.json')
    _atomic_json(root/'v424_runtime_contract.json', architecture)
    files.append('v424_runtime_contract.json')
    from baselines_clean.journal_v420 import append_records
    append_records(root/'validation_snapshots.jsonl', validations)
    files.append('validation_snapshots.jsonl')
    from baselines_clean.telemetry_v424 import reporter, archiver
    if args.wandb_online:
        from baselines_clean.v419_wandb_three_sections import evaluation_points, build_test_payload
        delivery = reporter(args, bank_dir.parent, algo=args.algo, seed=bank['seed'], train_envs=bank['train_envs'])
        try:
            delivery.emit_evaluation(evaluation_points(validations))
            if not smoke:
                delivery.emit_test(build_test_payload(heldout, best, wandb_module=delivery.wandb))
        finally:
            delivery.close()
    result = dict(schema='V424_EVAL_RESULT_1', request_digest=fingerprint,
        evaluation_source_digest=evaluator, world_contract=architecture['world_contract'],
        validation_snapshots=len(validations), validation_episodes_per_snapshot=episodes,
        test_episodes=tests, selected_actor_step=winner['vector_step'],
        reduced_smoke=smoke, production_pool_envs=None if smoke else 4000,
        batchnorm_buffers_unchanged=True, files={n: sha256_file(root/n) for n in files})
    _atomic_json(receipt, result)
    if args.compress_logs or args.hf_log_repo:
        archiver(args, root).close()
    return result
