"""Collect a reproducible random-action real CPU World replay and its prefix.

This is a data-coverage intervention, not an on-policy convergence experiment.
The prefix and long dataset share identical initial transitions. True next_obs
is saved separately from reset_obs, using the production runner contract.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import time
import numpy as np
import torch
from baselines_clean import unified_e2e_train_eval_2xt4 as runner
from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter
from audit.v397_followup.audit_replay_v397 import audit


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--horizon', type=int, default=128)
    parser.add_argument('--prefix-steps', type=int, default=64)
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--out-prefix', type=Path, required=True)
    parser.add_argument('--compare-prefix', type=Path)
    args = parser.parse_args()
    if not 1 <= args.prefix_steps <= args.steps:
        parser.error('Require 1 <= prefix_steps <= steps')
    full_path = args.out_prefix.with_suffix('.npz')
    prefix_path = args.out_prefix.with_name(args.out_prefix.name + '_prefix').with_suffix('.npz')
    meta_path = args.out_prefix.with_suffix('.json')
    if any(path.exists() for path in (full_path, prefix_path, meta_path)):
        raise FileExistsError('Refusing to replace an existing dataset')
    full_path.parent.mkdir(parents=True, exist_ok=True)
    runner.configure_strict_fp32()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    env = runner.WarpOneHopZeroSyncAdapter(num_envs=args.envs, device='cpu', seed=args.seed,
        horizon=args.horizon, reward_mode='zhang_oracle_v392')
    obs = env.reset(seed=args.seed)
    adapter = Neighbor82ActionAdapter(cont_dim=4, disc_dim=8, project_xy=True,
        power_cap_w=.1, p_min_w=.025, p_max_w=.1)
    rows = {key: [] for key in ('obs', 'next_obs', 'act_cont', 'act_disc',
        'reward', 'terminated', 'truncated', 'valid_mask')}
    for step in range(args.steps):
        cont, disc = runner.sample_uniform_warmup_actions(obs, adapter, 8, xy_geometry='box')
        next_obs, reward, terminated, truncated, done, info = env.step(cont, disc, auto_reset=True)
        if (info['overflow'] != 0).any() or not torch.isfinite(reward).all():
            raise RuntimeError(f'Invalid World output at step {step}')
        values = dict(obs=obs, next_obs=next_obs, act_cont=cont, act_disc=disc,
            reward=reward, terminated=terminated, truncated=truncated,
            valid_mask=torch.ones(args.envs, dtype=torch.bool))
        for key, value in values.items():
            rows[key].append(value.detach().cpu().clone().numpy())
        obs = info['reset_obs']
        if (step + 1) % 128 == 0:
            print('COLLECT_PROGRESS', step + 1, 'wall_s', time.perf_counter() - started, flush=True)
    arrays = {key: np.stack(value) for key, value in rows.items()}
    prefix = {key: value[:args.prefix_steps] for key, value in arrays.items()}
    np.savez_compressed(full_path, **arrays)
    np.savez_compressed(prefix_path, **prefix)
    report = {
        'schema': 'V397_REAL_CPU_WORLD_RANDOM_REPLAY',
        'args': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'collector_sha256': digest(__file__),
        'runner_sha256': digest(inspect.getfile(runner)),
        'world_source_sha256': digest(inspect.getfile(type(env.world))),
        'world_config': asdict(env.world.params),
        'behavior': 'independent uniform box, then XY unit-disk projection, uniform valid routes',
        'full_audit': audit(full_path), 'prefix_audit': audit(prefix_path),
        'wall_s': time.perf_counter() - started,
        'prefix_relationship': 'all prefix arrays exactly equal corresponding leading full arrays',
        'scope': 'Different sampling coverage and sample reuse; fixed replay does not prove policy convergence.',
    }
    if args.compare_prefix:
        with np.load(args.compare_prefix, allow_pickle=False) as old:
            report['comparison_with_historical_prefix'] = {
                'path': str(args.compare_prefix), 'sha256': digest(args.compare_prefix),
                'per_array_equal': {key: key in old.files and np.array_equal(value, old[key])
                    for key, value in prefix.items()},
            }
    meta_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('DATASET_COMPLETED', json.dumps({'full': str(full_path), 'prefix': str(prefix_path),
        'count': report['full_audit']['world_transition_count'],
        'truncated': report['full_audit']['truncated_count'],
        'continuity_error': report['full_audit']['nonterminal_continuity_max_abs_error'],
        'metadata': str(meta_path), 'wall_s': report['wall_s']}), flush=True)


if __name__ == '__main__':
    main()
