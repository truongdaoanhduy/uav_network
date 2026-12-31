#!/usr/bin/env python3
"""Scalar-only HuggingFace Public -> W&B Online plotting bridge (V425).

Solves W&B connectivity on GPU nodes whose egress IP is blocked (e.g. GCP LB 403
on Vast/Clore) while preserving the strict architecture contract:
  - HuggingFace Public dataset = single source of truth for logs & checkpoints
  - W&B Online = strictly scalar-only comparison plots (zero files/artifacts)
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_clean.network_metrics_v425 import ONLINE_TEST_KEYS, online_history, DERIVED_NET_KEYS, WANDB_NET_KEYS, compute_derived_network_metrics, load_runtime_contract, resolve_initial_uncertainty, resolve_packet_ttl_ms, resolve_total_targets
from baselines_clean.wandb_curves_v425 import compute_test_table1_scalars, compute_training_episodes, extract_eval_network_scalars, extract_test_percentile_rows, extract_train_network_scalars

# Pure-Python metric key maps so the bridge runs on any CPU/CI host without torch or warp-lang.
_COMMON_KEYS = {
    'mean_episode_return': 'episode_return', 'episode_return_median': 'episode_return_median',
    'full15_success_rate': 'full15_success_rate', 'mean_gcs_true_targets': 'gcs_confirmed_targets',
    'mean_gcs_false_positive_cells': 'gcs_false_positive_cells',
    'mean_gcs_uncertainty_sum': 'gcs_uncertainty_sum', 'mean_safety_uav_step_events': 'safety_violations',
}
TRAIN_KEYS = {**_COMMON_KEYS, 'mean_gcs_matured_pdr_pct': 'gcs_matured_pdr_pct', 'mean_gcs_e2e_delay_ms': 'gcs_e2e_delay_ms', 'mean_episode_length': 'mean_episode_length'}
EVAL_KEYS = {**_COMMON_KEYS, 'gcs_matured_pdr_pct': 'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms': 'gcs_e2e_delay_ms'}
# Local extraction also feeds paper plots and offline diagnostics.
_EVAL_CORE = (
    'episode_return', 'gcs_confirmed_targets', 'gcs_uncertainty_sum', 'safety_violations',
    'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms', *WANDB_NET_KEYS,
)
_TEST_CORE = (
    'episode_return', 'gcs_confirmed_targets', 'gcs_uncertainty_sum', 'safety_violations',
    'gcs_matured_pdr_pct', 'ss_gcs_pdr_pct', 'pdr_weighted_pct', 'gcs_e2e_delay_ms', 'e2e_delay_ms_p95',
    'avg_hops', *WANDB_NET_KEYS,
)
_ESSENTIAL_KEYS = frozenset(
    {'training_episodes', 'env_step', 'test_percentile', 'Training/vector_step', 'Training/critic_loss', 'Training/actor_loss',
     'Evaluation/vector_step', 'Test/best_actor_step', 'Test/heldout_episodes', 'Test/cdf_pdr_pct', 'Test/cdf_e2e_delay_ms'}
    | {'Training/' + v for v in _EVAL_CORE}
    | {'Evaluation/' + v for v in _EVAL_CORE}
    | {'Test/' + v for v in _TEST_CORE}
)

def scalar(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f'Invalid plot scalar {name}')
    return float(value)

def _derived_kw(
    total_targets: float | None, packet_ttl_ms: float | None,
    initial_uncertainty: float | None = None, default_episode_length: float | None = None,
) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if total_targets is not None: kw['total_targets'] = total_targets
    if packet_ttl_ms is not None: kw['packet_ttl_ms'] = packet_ttl_ms
    if initial_uncertainty is not None: kw['initial_uncertainty'] = initial_uncertainty
    if default_episode_length is not None: kw['default_episode_length'] = default_episode_length
    return kw

def training_point(
    window: dict[str, Any], *, step: int, step_extra: dict[str, Any] | None = None,
    total_targets: float | None = None, packet_ttl_ms: float | None = None,
    initial_uncertainty: float | None = None, default_episode_length: float | None = None,
) -> dict[str, float]:
    pt: dict[str, float] = {'Training/vector_step': float(step)}
    for src, target in TRAIN_KEYS.items():
        v = scalar(window.get(src), name=target)
        if v is not None: pt['Training/' + target] = v
    dkw = _derived_kw(total_targets, packet_ttl_ms, initial_uncertainty, default_episode_length)
    for k, v in compute_derived_network_metrics(window, step_extra=step_extra, **dkw).items():
        pt['Training/' + k] = v
    return pt

def evaluation_points(
    plot_rows: list[dict[str, Any]], *, total_targets: float | None = None, packet_ttl_ms: float | None = None,
    initial_uncertainty: float | None = None, horizon: int = 200,
) -> list[dict[str, float]]:
    result: list[dict[str, float]] = []
    last = -1
    dkw = _derived_kw(total_targets, packet_ttl_ms, initial_uncertainty)
    for record in plot_rows:
        step = int(record['vector_step'])
        if step <= last or step < 0: raise ValueError('Evaluation vector steps not strictly ascending')
        last = step
        m = record['metrics']
        point: dict[str, float] = {'Evaluation/vector_step': float(step)}
        for src, name in EVAL_KEYS.items():
            v = scalar(m.get(src), name=src)
            if v is not None: point['Evaluation/' + name] = v
        for nk, nv in extract_eval_network_scalars(m, diagnostics=m.get('diagnostics'), horizon=horizon).items():
            point['Evaluation/' + nk] = nv
        for k, v in compute_derived_network_metrics(m, diagnostics=m.get('diagnostics'), **dkw).items():
            point['Evaluation/' + k] = v
        result.append(point)
    return result

LIGHTWEIGHT_TRAIN_FILES = ('v424_runtime_contract.json', 'wandb_three_sections_run.json', 'wandb_pending_scalars.jsonl', 'training_diagnostics.jsonl', 'fig10_training_windows.jsonl')
LIGHTWEIGHT_TRAIN_SHARD_DIRS = ('wandb_pending_scalars.jsonl.shards/', 'training_diagnostics.jsonl.shards/', 'fig10_training_windows.jsonl.shards/', 'precomputed_val_v425/')
LIGHTWEIGHT_EVAL_FILES = ('best_validation.json', 'heldout_test.json', 'validation_snapshots.jsonl', 'v424_runtime_contract.json')
LIGHTWEIGHT_EVAL_SHARD_DIRS = ('validation_snapshots.jsonl.shards/',)

def _strict_scalar_dict(raw: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, val in raw.items():
        skey = str(key)
        if skey not in _ESSENTIAL_KEYS or val is None or isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            out[skey] = float(val)
    return out

def _read_jsonl_or_shards(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    shards_dir = Path(str(path) + '.shards')
    index_file = shards_dir / 'index.json'
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding='utf8'))
        import zstandard as zstd
        dctx = zstd.ZstdDecompressor()
        for shard in index_data.get('shards', []):
            sf = shards_dir / shard['file']
            if not sf.is_file():
                continue
            raw = dctx.decompress(sf.read_bytes()) if shard.get('compression') == 'zstd' else sf.read_bytes()
            for line in raw.decode('utf8').splitlines():
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    if path.is_file() and path.stat().st_size > 0:
        for line in path.read_text(encoding='utf8').splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def _backfill_spool_section(
    merged: dict[str, float], pt: dict[str, Any], prefix: str,
    total_targets: float, packet_ttl_ms: float, initial_uncertainty: float, default_ep_len: float | None = None,
) -> dict[str, float]:
    ext = {k.removeprefix(prefix): v for k, v in merged.items() if isinstance(k, str) and k.startswith(prefix)}
    for k, v in pt.items():
        if isinstance(k, str) and k.startswith(prefix): ext.setdefault(k.removeprefix(prefix), v)
    if WANDB_NET_KEYS:
        is_ep = prefix in ('Evaluation/', 'Test/')
        derived = compute_derived_network_metrics(ext, diagnostics=ext if is_ep else None, step_extra=None if is_ep else ext, total_targets=total_targets, packet_ttl_ms=packet_ttl_ms, initial_uncertainty=initial_uncertainty, default_episode_length=None if is_ep else default_ep_len)
        arr_key, bits_key = ('sum_net_gcs_arrivals_events', 'sum_net_gcs_bits_events') if is_ep else ('net_gcs_arrivals_events', 'net_gcs_bits_events')
        if arr_key in ext and bits_key in ext and 'gcs_payload_pct' not in derived: merged.pop(prefix + 'gcs_payload_pct', None)
        merged.update(_strict_scalar_dict({prefix + k: v for k, v in derived.items()}))
    return merged

def _download_prefix_subset(
    api: Any, repo_id: str, prefix: str, dest: Path,
    exact_files: tuple[str, ...], shard_dirs: tuple[str, ...], token: str | None = None,
) -> list[str]:
    from huggingface_hub import snapshot_download
    clean = prefix.strip('/')
    patterns = [f'{clean}/{f}' for f in exact_files] + [f'{clean}/{sd}**' for sd in shard_dirs]
    snap = Path(snapshot_download(
        repo_id=repo_id, repo_type='dataset', token=token,
        allow_patterns=patterns, ignore_patterns=['*.parquet'],
    ))
    src_root = snap / clean
    downloaded: list[str] = []
    if not src_root.is_dir():
        return downloaded
    for path in sorted(src_root.rglob('*')):
        if not path.is_file() or path.suffix == '.parquet':
            continue
        rel = path.relative_to(src_root).as_posix()
        if rel in exact_files or any(rel.startswith(sd) for sd in shard_dirs):
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
            downloaded.append(rel)
    return downloaded

def _eval_dir_mismatch_reason(train_dir: Path | None, eval_dir: Path, pre_rows: dict[int, dict[str, Any]], val_rows: list[dict[str, Any]]) -> str | None:
    if train_dir is not None and (train_dir / 'v424_runtime_contract.json').is_file() and (eval_dir / 'v424_runtime_contract.json').is_file():
        td = (json.loads((train_dir / 'v424_runtime_contract.json').read_text(encoding='utf8')).get('world_contract') or {}).get('source_digest')
        ed = (json.loads((eval_dir / 'v424_runtime_contract.json').read_text(encoding='utf8')).get('world_contract') or {}).get('source_digest')
        if td and ed and td != ed:
            return f'world_contract.source_digest mismatch: train={td[:12]} eval={ed[:12]}'
    for r in val_rows:
        step = int(r['vector_step'])
        psha, vsha = (pre_rows.get(step) or {}).get('actor_sha256'), r.get('actor_sha256')
        if psha and vsha and psha != vsha:
            return f'actor_sha256 mismatch at step={step}: train={psha[:12]} eval={vsha[:12]}'
    if (eval_dir / 'best_validation.json').is_file():
        best = json.loads((eval_dir / 'best_validation.json').read_text(encoding='utf8'))
        bstep, bsha = best.get('best_actor_step'), best.get('best_actor_sha256')
        psha = (pre_rows.get(int(bstep)) or {}).get('actor_sha256') if bstep is not None else None
        if psha and bsha and psha != bsha:
            return f'best_actor_sha256 mismatch at step={bstep}: train={psha[:12]} eval={bsha[:12]}'
    return None

def extract_scalar_series(train_dir: Path | None, eval_dir: Path | None = None) -> dict[str, Any]:
    """Extract deduplicated, strictly scalar Training, Evaluation, and Test points."""
    train_by_step: dict[int, dict[str, float]] = {}
    eval_by_step: dict[int, dict[str, float]] = {}
    pre_rows: dict[int, dict[str, Any]] = {}
    test_point: dict[str, float] | None = None
    test_cdf: dict[str, list[list[float]]] = {}
    meta: dict[str, Any] = {'algo': None, 'seed': 44, 'horizon': None, 'train_envs': 1024, 'run_id': None, 'run_name': None, 'kaggle_account': None, 'num_param': None, 'max_gpu0_vram_gb': None, 'max_gpu1_vram_gb': None, 'completed_episodes': None}
    contract = load_runtime_contract(train_dir, eval_dir)
    total_targets, packet_ttl_ms, init_u = resolve_total_targets(contract=contract), resolve_packet_ttl_ms(contract=contract), resolve_initial_uncertainty(contract=contract)
    if isinstance(contract, dict):
        wp_p = (contract.get('world_contract') or {}).get('params') if isinstance(contract.get('world_contract'), dict) else {}
        sc = contract.get('scenario_contract') if isinstance(contract.get('scenario_contract'), dict) else {}
        if meta['algo'] is None and contract.get('algo'): meta['algo'] = contract['algo']
        for cand in (contract.get('num_envs'), contract.get('train_envs'), sc.get('train_envs')):
            if cand: meta['train_envs'] = int(cand); break
        for cand in (contract.get('horizon'), (wp_p or {}).get('horizon'), sc.get('horizon')):
            if cand: meta['horizon'] = int(cand); break
    if train_dir is not None and train_dir.is_dir():
        wp = train_dir / 'wandb_three_sections_run.json'
        if wp.is_file():
            ws = json.loads(wp.read_text(encoding='utf8'))
            for k in ('algo', 'seed', 'horizon', 'train_envs', 'run_id', 'run_name', 'kaggle_account', 'num_param', 'max_gpu0_vram_gb', 'max_gpu1_vram_gb', 'completed_episodes'):
                if ws.get(k) is not None: meta[k] = ws[k]
        h_val = meta.get('horizon')
        if not isinstance(h_val, (int, float)) or isinstance(h_val, bool) or int(h_val) <= 0:
            raise ValueError('Missing positive horizon in runtime contract or wandb_three_sections_run.json')
        h_int = int(h_val)
        diag_extra_by_step: dict[int, dict[str, Any]] = {}
        for row in _read_jsonl_or_shards(train_dir / 'training_diagnostics.jsonl'):
            pt = row.get('point', row)
            if 'Training/vector_step' in pt:
                step = int(pt['Training/vector_step'])
                ext = {k.removeprefix('Training/'): v for k, v in pt.items() if isinstance(k, str) and k.startswith('Training/')}
                diag_extra_by_step[step] = ext
                rec = _strict_scalar_dict({**pt, **{'Training/' + k: v for k, v in extract_train_network_scalars(ext, horizon=h_int).items()}})
                if WANDB_NET_KEYS:
                    rec.update(_strict_scalar_dict({'Training/' + k: v for k, v in compute_derived_network_metrics(ext, step_extra=ext, total_targets=total_targets, packet_ttl_ms=packet_ttl_ms, initial_uncertainty=init_u, default_episode_length=float(h_int)).items()}))
                train_by_step[step] = rec
        derived_train_keys = {'Training/' + k for k in DERIVED_NET_KEYS}
        for row in _read_jsonl_or_shards(train_dir / 'fig10_training_windows.jsonl'):
            step = int(row['train_outer_step_end'])
            step_ext = diag_extra_by_step.get(step)
            pt = _strict_scalar_dict(training_point(row, step=step, step_extra=step_ext, total_targets=total_targets, packet_ttl_ms=packet_ttl_ms, initial_uncertainty=init_u, default_episode_length=float(h_int)))
            merged = dict(train_by_step.get(step, {}))
            if step_ext is not None:
                merged.update(pt)
            else:
                merged.update({k: v for k, v in pt.items() if not (k in derived_train_keys and k in merged)})
            train_by_step[step] = merged

    eval_h = int(meta['horizon']) if isinstance(meta.get('horizon'), (int, float)) and not isinstance(meta.get('horizon'), bool) and int(meta['horizon']) > 0 else 200
    if train_dir is not None and (train_dir / 'precomputed_val_v425').is_dir():
        pre_rows = {int(r['vector_step']): r for jf in sorted((train_dir / 'precomputed_val_v425').glob('validation_step*.json'))
                    for r in [json.loads(jf.read_text(encoding='utf8'))] if isinstance(r, dict) and 'vector_step' in r and isinstance(r.get('metrics'), dict)}
        for pt in evaluation_points([pre_rows[k] for k in sorted(pre_rows)], total_targets=total_targets, packet_ttl_ms=packet_ttl_ms, initial_uncertainty=init_u, horizon=eval_h):
            eval_by_step[int(pt['Evaluation/vector_step'])] = _strict_scalar_dict(pt)

    if eval_dir is not None and eval_dir.is_dir():
        val_rows = _read_jsonl_or_shards(eval_dir / 'validation_snapshots.jsonl')
        mismatch_reason = _eval_dir_mismatch_reason(train_dir, eval_dir, pre_rows, val_rows)
        if mismatch_reason is not None:
            meta['skipped_stale_eval_dir'] = True
            meta['eval_mismatch_reason'] = mismatch_reason
            val_rows = []
        if val_rows:
            dedup_val: dict[int, dict[str, Any]] = {}
            for r in val_rows:
                dedup_val[int(r['vector_step'])] = r
            ordered = [dedup_val[k] for k in sorted(dedup_val)]
            for pt in evaluation_points(ordered, total_targets=total_targets, packet_ttl_ms=packet_ttl_ms, initial_uncertainty=init_u, horizon=eval_h):
                eval_by_step[int(pt['Evaluation/vector_step'])] = _strict_scalar_dict(pt)

        best_p = eval_dir / 'best_validation.json'
        test_p = eval_dir / 'heldout_test.json'
        if mismatch_reason is None and best_p.is_file() and test_p.is_file():
            best = json.loads(best_p.read_text(encoding='utf8'))
            test = json.loads(test_p.read_text(encoding='utf8'))
            metrics = test.get('metrics', {})
            pt_raw: dict[str, Any] = {
                'Test/best_actor_step': int(best['best_actor_step']),
                'Test/heldout_episodes': float(test.get('requested_episodes', len(metrics.get('episode_records', [])))),
            }
            for src, name in EVAL_KEYS.items():
                v = scalar(metrics.get(src), name=src)
                if v is not None:
                    pt_raw['Test/' + name] = v
            for key, value in metrics.get('diagnostics', {}).items():
                v = scalar(value, name=key)
                if v is not None:
                    pt_raw['Test/' + key] = v
            ep_recs = list(metrics.get('episode_records') or [])
            for k, v in compute_test_table1_scalars(metrics, ep_recs, horizon=eval_h).items():
                pt_raw['Test/' + k] = v
            test_cdf = extract_test_percentile_rows(ep_recs)
            for k, v in compute_derived_network_metrics(
                metrics, diagnostics=metrics.get('diagnostics'),
                total_targets=total_targets, packet_ttl_ms=packet_ttl_ms, initial_uncertainty=init_u,
            ).items():
                pt_raw['Test/' + k] = v
            test_point = _strict_scalar_dict(pt_raw)

    if train_dir is not None and train_dir.is_dir():
        for pt in _read_jsonl_or_shards(train_dir / 'wandb_pending_scalars.jsonl'):
            if 'Training/vector_step' in pt:
                step = int(pt['Training/vector_step'])
                merged = {**{k: v for k, v in _strict_scalar_dict(pt).items() if step not in train_by_step or k.removeprefix('Training/') not in WANDB_NET_KEYS}, **train_by_step.get(step, {})}
                train_by_step[step] = _backfill_spool_section(merged, pt, 'Training/', total_targets, packet_ttl_ms, init_u, float(h_int))
            elif 'Evaluation/vector_step' in pt:
                step = int(pt['Evaluation/vector_step'])
                merged_e = {**{k: v for k, v in _strict_scalar_dict(pt).items() if step not in eval_by_step or k.removeprefix('Evaluation/') not in WANDB_NET_KEYS}, **eval_by_step.get(step, {})}
                eval_by_step[step] = _backfill_spool_section(merged_e, pt, 'Evaluation/', total_targets, packet_ttl_ms, init_u)
            elif 'Test/best_actor_step' in pt:
                step_t, cur_step_t = int(pt['Test/best_actor_step']), int(test_point.get('Test/best_actor_step', -1)) if test_point is not None else -1
                if test_point is not None and cur_step_t == step_t:
                    merged_t = {**{k: v for k, v in _strict_scalar_dict(pt).items() if k.removeprefix('Test/') not in WANDB_NET_KEYS}, **test_point}
                elif test_point is None or step_t > cur_step_t:
                    merged_t = _strict_scalar_dict(pt)
                else:
                    continue
                test_point = _backfill_spool_section(merged_t, pt, 'Test/', total_targets, packet_ttl_ms, init_u)
    return {'meta': meta, 'training': [train_by_step[s] for s in sorted(train_by_step)], 'evaluation': [eval_by_step[s] for s in sorted(eval_by_step)], 'test': test_point, 'test_cdf': test_cdf}

def deterministic_run_id(entity: str | None, project: str, run_name: str) -> str:
    raw = f'{entity or ""}:{project}:{run_name}'.encode('utf8')
    return hashlib.sha256(raw).hexdigest()[:8]

def _default_state_file(run_id: str) -> Path:
    base = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache')))
    return base / 'uav_v425_wandb_bridge' / f'{run_id}.json'

def _load_cursor(path: Path | None) -> dict[str, Any]:
    if path is not None and path.is_file():
        try:
            data = json.loads(path.read_text(encoding='utf8'))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {'last_training_step': -1, 'last_evaluation_step': -1, 'test_published': False}

def _save_cursor(path: Path | None, cursor: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(cursor, indent=2, sort_keys=True), encoding='utf8')
    tmp.replace(path)

def _build_strict_settings(wandb_module: Any) -> Any:
    base = dict(base_url=os.environ.get('WANDB_BASE_URL', 'https://api.wandb.ai'),
                console='off', disable_code=True, disable_git=True,
                disable_job_creation=True, init_timeout=30, finish_timeout=30)
    extras = dict(x_save_requirements=False, x_disable_meta=True,
                  x_disable_stats=True, x_disable_machine_info=True,
                  ignore_globs=('*.pt', '*.ckpt', '*.jsonl', '*.zst'))
    try:
        return wandb_module.Settings(**base, **extras)
    except Exception:
        return wandb_module.Settings(**base)

def push_scalars_to_wandb(
    series: dict[str, Any], *, project: str, entity: str | None, algo: str, run_name: str,
    run_id: str | None = None, state_file: Path | None = None, dry_run: bool = False, wandb_module: Any = None,
) -> dict[str, Any]:
    effective_run_id = run_id or deterministic_run_id(entity, project, run_name)
    cursor = _load_cursor(state_file)
    last_train, last_eval, test_done = int(cursor.get('last_training_step', -1)), int(cursor.get('last_evaluation_step', -1)), bool(cursor.get('test_published', False))
    train_pts = [pt for pt in series['training'] if int(pt['Training/vector_step']) > last_train]
    eval_pts = [pt for pt in series['evaluation'] if int(pt['Evaluation/vector_step']) > last_eval]
    test_pt = None if test_done else series['test']
    train_envs = int(series['meta'].get('train_envs') or 1024)
    summary: dict[str, Any] = {
        'status': 'DRY_RUN' if dry_run else 'SYNC_DONE', 'algo': algo, 'project': project, 'entity': entity,
        'run_name': run_name, 'run_id': effective_run_id, 'training_points': len(train_pts),
        'evaluation_points': len(eval_pts), 'has_test': test_pt is not None, 'scalar_only': True,
    }
    if series['meta'].get('skipped_stale_eval_dir'):
        summary['skipped_stale_eval_dir'] = True
        summary['eval_mismatch_reason'] = series['meta'].get('eval_mismatch_reason')
    if dry_run:
        return summary
    if not train_pts and not eval_pts and test_pt is None:
        summary['status'] = 'NO_NEW_POINTS'
        return summary
    if wandb_module is None:
        import wandb as wandb_module
    acct = str(series['meta'].get('kaggle_account') or os.environ.get('KAGGLE_ACCOUNT') or 'local')
    cfg: dict[str, Any] = {'algo': algo, 'seed': int(series['meta'].get('seed') or 44), 'train_envs': train_envs, 'kaggle_account': acct}
    cfg.update({k: int(series['meta'][k]) for k in ('num_param', 'completed_episodes') if series['meta'].get(k) is not None})
    cfg.update({k: round(float(series['meta'][k]), 2) for k in ('max_gpu0_vram_gb', 'max_gpu1_vram_gb') if series['meta'].get(k) is not None})
    if test_pt is not None:
        cfg['best_actor_step'] = int(test_pt['Test/best_actor_step'])
        if test_pt.get('Test/heldout_episodes') is not None: cfg['heldout_episodes'] = int(test_pt['Test/heldout_episodes'])
    run = wandb_module.init(
        project=project, entity=entity, id=effective_run_id, name=run_name,
        resume='allow', mode='online', job_type='hf_to_wandb_scalar_bridge', save_code=False,
        config=cfg, settings=_build_strict_settings(wandb_module),
    )
    h_meta = series['meta'].get('horizon')
    if not isinstance(h_meta, (int, float)) or isinstance(h_meta, bool) or int(h_meta) <= 0: raise ValueError('Missing positive horizon in series metadata')
    horizon = int(h_meta)
    try:
        for h_ax in ('training_episodes', 'env_step', 'Training/vector_step', 'Evaluation/vector_step', 'Test/best_actor_step'):
            run.define_metric(h_ax, hidden=True)
        run.define_metric('Training/*', step_metric='env_step', step_sync=False, summary='none')
        run.define_metric('Evaluation/*', step_metric='env_step', step_sync=False, summary='none')
        for tk in ONLINE_TEST_KEYS:
            run.define_metric('Test/' + tk, step_metric='env_step', step_sync=False, summary='last')
        for pt in train_pts:
            step = int(pt['Training/vector_step'])
            pt = online_history(pt)
            if len(pt) > 1:
                run.log({**pt, 'training_episodes': compute_training_episodes(step, train_envs, horizon), 'env_step': float(step * train_envs)})
            last_train = max(last_train, step)
        for pt in eval_pts:
            step = int(pt['Evaluation/vector_step'])
            pt = online_history(pt)
            if len(pt) > 1:
                run.log({**pt, 'training_episodes': compute_training_episodes(step, train_envs, horizon), 'env_step': float(step * train_envs)})
            last_eval = max(last_eval, step)
        if test_pt is not None:
            step_t = int(test_pt['Test/best_actor_step'])
            log_test = {k: v for k, v in online_history(test_pt).items() if isinstance(v, (int, float))}
            run.log({**log_test, 'training_episodes': compute_training_episodes(step_t, train_envs, horizon), 'env_step': float(step_t * train_envs)})
            test_done = True
        summary['run_id'] = getattr(run, 'id', effective_run_id)
        summary['wandb_url'] = getattr(run, 'url', None)
    finally:
        run.finish()
    _save_cursor(state_file, {'run_id': summary['run_id'], 'last_training_step': last_train, 'last_evaluation_step': last_eval, 'test_published': test_done})
    return summary

def sync_once(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    api = HfApi(token=token)
    train_prefix = args.train_prefix
    if not train_prefix and args.run_name:
        ptr = f'runs/{args.run_name}/LATEST_SESSION.json'
        lp = hf_hub_download(repo_id=args.hf_repo, repo_type='dataset', filename=ptr, token=token)
        train_prefix = str(json.loads(Path(lp).read_text(encoding='utf8'))['prefix']).strip('/')
    with tempfile.TemporaryDirectory(prefix='hf2wandb_') as tmp:
        tmp_root = Path(tmp)
        train_dir: Path | None = None
        eval_dir: Path | None = None
        if train_prefix:
            train_dir = tmp_root / 'train'
            train_dir.mkdir()
            _download_prefix_subset(api, args.hf_repo, train_prefix, train_dir, LIGHTWEIGHT_TRAIN_FILES, LIGHTWEIGHT_TRAIN_SHARD_DIRS, token=token)
        if args.eval_prefix:
            eval_dir = tmp_root / 'eval'
            eval_dir.mkdir()
            _download_prefix_subset(api, args.hf_repo, args.eval_prefix, eval_dir, LIGHTWEIGHT_EVAL_FILES, LIGHTWEIGHT_EVAL_SHARD_DIRS, token=token)
        series = extract_scalar_series(train_dir, eval_dir)
    algo = args.algo or series['meta'].get('algo') or 'matd3'
    seed_val = series['meta'].get('seed', 44)
    horizon_val = series['meta'].get('horizon')
    if not isinstance(horizon_val, (int, float)) or isinstance(horizon_val, bool) or int(horizon_val) <= 0: raise ValueError('Missing positive horizon in extracted run metadata')
    run_name = args.wandb_run_name or series['meta'].get('run_name') or f'{str(algo).upper()}-H{horizon_val}-S{seed_val}'
    run_id = args.wandb_run_id or series['meta'].get('run_id') or deterministic_run_id(args.entity, args.project, str(run_name))
    state_file = None if args.no_state else (args.state_file or _default_state_file(run_id))
    result = push_scalars_to_wandb(
        series, project=args.project, entity=args.entity, algo=str(algo), run_name=str(run_name),
        run_id=run_id, state_file=state_file, dry_run=bool(args.dry_run),
    )
    result.update({'hf_repo': args.hf_repo, 'train_prefix': train_prefix, 'eval_prefix': args.eval_prefix})
    return result

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hf-repo', default='duy95/uav_v425_baselines')
    p.add_argument('--train-prefix', default=None)
    p.add_argument('--eval-prefix', default=None)
    p.add_argument('--run-name', default=None, help='Logical run name to resolve LATEST_SESSION.json on HF')
    p.add_argument('--algo', choices=['matd3', 'masac', 'maddpg', 'mappo', 'facmac'], default=None)
    p.add_argument('--project', default='uav_v425_baselines')
    p.add_argument('--entity', default='truongdaoanhduy-uit')
    p.add_argument('--wandb-run-name', default=None)
    p.add_argument('--wandb-run-id', default=None)
    p.add_argument('--state-file', type=Path, default=None, help='Cursor JSON file for idempotent --watch sync')
    p.add_argument('--no-state', action='store_true', help='Disable local cursor state tracking')
    p.add_argument('--watch', type=int, default=0, help='Poll interval in seconds (0 = single shot)')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    if not args.train_prefix and not args.eval_prefix and not args.run_name:
        p.error('Specify at least one of --train-prefix, --eval-prefix, or --run-name')

    while True:
        res = sync_once(args)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        if args.watch <= 0:
            return 0
        time.sleep(args.watch)

if __name__ == '__main__':
    raise SystemExit(main())
