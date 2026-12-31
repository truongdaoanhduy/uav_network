"""Versioned BN actor cohorts on the real V424 no-route world and independent seeds."""
import hashlib
import torch
from baselines_clean.runtime_v424 import make_world_v424, close_world_v424
from baselines_clean.v419_actor_bank import sha256_file
from baselines_clean.v419_deferred_eval_metrics import summarize_episode_rows
from scripts.eval_pool4000.actors import install_batched_actors
from scripts.eval_pool4000.seeded_worlds_v421 import prepare_independent_seed_bank
from scripts.eval_pool4000.seed_metadata_v421 import case_seeds, independent_metadata


def build_model(architecture, device):
    from baselines_clean.models_v424 import MATD3V424, MATD3ConfigV424
    from baselines_clean.masac_batchnorm_v423 import BatchNormMASACV423, BatchNormMASACConfigV423
    from baselines_clean.maddpg_v426 import MADDPGV426, MADDPGConfigV426
    from baselines_clean.mappo_v426 import MAPPOV426, MAPPOConfigV426
    from baselines_clean.facmac_v426 import FACMACV426, FACMACConfigV426
    cfg = dict(architecture['model_config'])
    cfg['hidden_dims'] = tuple(cfg['hidden_dims'])
    if cfg['experiment_version'] != 'V424_HARD_BOUNDARY_ZHANG_MAX_1':
        raise ValueError('Expected a V424 learner configuration')
    if architecture['algo'] == 'matd3':
        return MATD3V424(config=MATD3ConfigV424(**cfg), device=device)
    if architecture['algo'] == 'masac':
        return BatchNormMASACV423(config=BatchNormMASACConfigV423(**cfg), device=device)
    if architecture['algo'] == 'maddpg':
        return MADDPGV426(config=MADDPGConfigV426(**cfg), device=device)
    if architecture['algo'] == 'mappo':
        return MAPPOV426(config=MAPPOConfigV426(**cfg), device=device)
    if architecture['algo'] == 'facmac':
        return FACMACV426(config=FACMACConfigV426(**cfg), device=device)
    raise ValueError('Unknown V424 algorithm')


def buffers_digest(actor):
    h = hashlib.sha256()
    for name, value in sorted(actor.buffers_.items()):
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate_wave(bank_dir, bank, architecture, snapshots, **kwargs):
    if not kwargs['smoke']:
        from scripts.eval_pool4000.wave_process_v425 import evaluate_wave_isolated
        return evaluate_wave_isolated(bank_dir, bank, architecture, snapshots, **kwargs)
    return evaluate_wave_local(bank_dir, bank, architecture, snapshots, **kwargs)


def evaluate_wave_local(bank_dir, bank, architecture, snapshots, *, device, episodes, seed, smoke, e_max_j=None, battery_drain_enabled=None, continuous_aoi_penalty_w=None, lambda_b=None, w_aoi=None, allow_source_drift=False):
    sc = architecture.get('scenario_contract') or {}
    if battery_drain_enabled is None:
        battery_drain_enabled = bool(sc.get('battery_drain_enabled', False))
    if continuous_aoi_penalty_w is None:
        continuous_aoi_penalty_w = float(sc.get('continuous_aoi_penalty_w', 0.0))
    if lambda_b is None:
        lambda_b = float(sc.get('lambda_b', 0.0))
    if w_aoi is None:
        w_aoi = float(sc.get('w_aoi', 0.0))
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32, resolve_device, _baseline_source_digest
    from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
    from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.gpu.one_hop_checkpoint_v383 import source_digest
    from baselines_clean.provenance_v424 import world_contract_v424
    configure_strict_fp32()
    evaluator = evaluation_source_digest()
    if architecture.get('world_contract', {}).get('source_digest') != source_digest():
        raise ValueError('V424 physics source differs from training')
    if not allow_source_drift and architecture.get('source_digest') != _baseline_source_digest():
        raise ValueError('V424 actor architecture source mismatch')
    device = resolve_device(str(device))
    if not smoke and (device.type != 'cuda' or episodes not in (100, 1000, 4000)):
        raise ValueError('Production evaluation requires CUDA and Val100/Test1000/Test4000 cohorts')
    size = len(snapshots) * episodes
    if (not snapshots or size < 1 or size % episodes
            or len(snapshots) > size // episodes or (not smoke and size > 4000)):
        raise ValueError('Invalid V424 evaluation cohort layout')
    states = []
    for snapshot in snapshots:
        path = bank_dir/snapshot['file']
        if sha256_file(path) != snapshot['sha256']:
            raise ValueError('V424 actor SHA256 mismatch')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        for key in ('algo', 'seed', 'source_digest', 'horizon', 'obs_dim', 'cont_dim', 'disc_dim'):
            if payload.get(key) != bank[key]:
                raise ValueError('V424 actor metadata mismatch: '+key)
        if payload.get('vector_step') != snapshot['vector_step']:
            raise ValueError('V424 actor step mismatch')
        if architecture['model_config'].get('project_xy', False):
            raise ValueError('V424 box_tanh requires project_xy=False')
        if architecture['algo'] in ('matd3', 'maddpg', 'facmac'):
            mapping=snapshot.get('xy_mapping_v424', architecture['model_config']['xy_mapping_v424'])
            if mapping!='box_tanh':
                raise ValueError('V424 actor mapping must be box_tanh (BenchMARL/original tanh)')
        states.append(payload['actor_state'])
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states, actor_episodes = actor_cohorts(states, size=size, episodes=episodes, smoke=smoke)
    if device.type == 'cuda' and episodes >= 100:
        from scripts.eval_pool4000.memory_v421 import pool_capacity
        pool_capacity(int(torch.cuda.mem_get_info(device)[0]), requested_envs=size)
    reference = None
    host_snapshot = None
    if not smoke:
        from scripts.eval_pool4000.case_bank_v424 import obtain_case_snapshot_v424
        host_snapshot = obtain_case_snapshot_v424(directory=bank_dir.parent/'case_banks_v424',
            seed=seed, size=episodes, device=str(device), horizon=bank['horizon'],
            architecture=architecture, e_max_j=e_max_j,
            battery_drain_enabled=battery_drain_enabled,
            continuous_aoi_penalty_w=continuous_aoi_penalty_w,
            lambda_b=lambda_b, w_aoi=w_aoi)
    else:
        reference = make_world_v424(num_envs=1, horizon=bank['horizon'], device=device,
                                    seed=seed, e_max_j=e_max_j, battery_drain_enabled=battery_drain_enabled,
                                    continuous_aoi_penalty_w=continuous_aoi_penalty_w,
                                    lambda_b=lambda_b, w_aoi=w_aoi)
    pool = probe = None
    saved_launch = None
    try:
        if reference is not None and world_contract_v424(reference.world) != architecture['world_contract']:
            raise ValueError('V424 world physics parameters differ from training')
        pool = make_world_v424(num_envs=size, horizon=bank['horizon'], device=device, seed=seed, e_max_j=e_max_j,
                               battery_drain_enabled=battery_drain_enabled,
                               continuous_aoi_penalty_w=continuous_aoi_penalty_w,
                               lambda_b=lambda_b, w_aoi=w_aoi)
        if (pool._scenario_rule_v424.contract != architecture['scenario_contract']
                or world_contract_v424(pool.world) != architecture['world_contract']):
            raise ValueError('V424 evaluation scenario/source differs from training')
        if host_snapshot is not None:
            from scripts.eval_pool4000.bank_transfer_v421 import restore_bank_snapshot
            identity = restore_bank_snapshot(pool, host_snapshot)
            del host_snapshot
        else:
            identity = prepare_independent_seed_bank(pool, reference, case_seeds(seed, episodes),
                                                      repeats=size//episodes)
        saved_launch = pool.world._launch.original
        if reference is not None:
            close_world_v424(reference); reference=None
        model = build_model(architecture, device)
        install_batched_actors(model, states, actor_episodes)
        before = buffers_digest(model.actor)
        probe = PreciseEnergyEvalProbeV421(pool)
        oracle = evaluate_vectorized(model, pool, horizon=bank['horizon'], seed=seed,
                                     eval_tail_silent_steps=0)
        if oracle['eval_overflow'] != 0:
            raise RuntimeError('V424 evaluation MAC overflow')
        rows = probe.result()['episode_records']
        if buffers_digest(model.actor) != before:
            raise RuntimeError('BatchNorm statistics changed during evaluation')
        results = []
        for slot, snapshot in enumerate(snapshots):
            records = []
            for i, original in enumerate(rows[slot*episodes:(slot+1)*episodes]):
                row = dict(original)
                row.update(world_id=i, eval_case_id=i, eval_seed=seed+i,
                           map_sha256=identity['case_map_sha256'][i])
                records.append(row)
            results.append(dict(vector_step=snapshot['vector_step'],
                actor_sha256=snapshot['sha256'], requested_episodes=episodes,
                eval_seed_base=seed, eval_batch_envs=episodes,
                allocated_envs=size, metrics=summarize_episode_rows(records, target_count=probe.target_count),
                actor_layout=f'pool{len(states)}x{actor_episodes}',
                batchnorm_buffers_unchanged=True, evaluation_source_digest=evaluator,
                world_contract=architecture['world_contract'],
                scenario_contract=architecture['scenario_contract'],
                **independent_metadata(seed, episodes, identity['case_map_sha256'])))
        return results
    finally:
        if probe is not None:
            probe.close()
        if pool is not None:
            if saved_launch is not None:
                pool.world._launch = saved_launch
            close_world_v424(pool)
        if reference is not None:
            close_world_v424(reference)
