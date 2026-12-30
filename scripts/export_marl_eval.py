"""Offline BenchMARL / marl-eval / rliable adapter & flexible post-hoc window aggregator.

Reads lossless per-episode training/eval/test logs (plain .jsonl/.json or .zst archives)
and exports:
  1) Standard instadeepai/marl-eval nested JSON + IQM & 95% bootstrap CI summary.
  2) Arbitrary window-size K (e.g. 4, 16, 32, 100) post-hoc aggregations from
     fig10_training_episodes.jsonl with exact packet-weighted PDR/delay.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_clean.network_metrics_v425 import (
    DERIVED_NET_KEYS,
    compute_derived_network_metrics,
    load_runtime_contract,
    resolve_initial_uncertainty,
    resolve_packet_ttl_ms,
    resolve_total_targets,
)

MARL_EVAL_METRICS = (
    'episode_return',
    'gcs_true_targets',
    'gcs_uncertainty_sum',
    'safety_uav_step_events',
    'full15_success',
    'gcs_matured_pdr_pct',
    'gcs_e2e_delay_ms',
    *DERIVED_NET_KEYS,
)


def _read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for suffix in ('.shards', '.archive'):
        archive = path.parent / (path.name + suffix)
        index_path = archive / 'index.json'
        if index_path.is_file():
            import zstandard as zstd
            dctx = zstd.ZstdDecompressor()
            index = json.loads(index_path.read_text(encoding='utf8'))
            for shard in index.get('shards', []):
                sf = archive / shard['file']
                if not sf.is_file():
                    continue
                comp = shard.get('compression')
                if comp == 'zstd' or (comp is None and sf.suffix == '.zst'):
                    with sf.open('rb') as raw, dctx.stream_reader(raw) as reader, io.TextIOWrapper(reader, encoding='utf8') as text:
                        rows.extend(json.loads(line) for line in text if line.strip())
                elif comp in (None, '', 'none'):
                    with sf.open('r', encoding='utf8') as text:
                        rows.extend(json.loads(line) for line in text if line.strip())
    if path.is_file():
        with path.open('r', encoding='utf8') as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    if not rows:
        return rows
    # Deduplicate when both .jsonl.archive and decompressed .jsonl coexist.
    seen: set[tuple[Any, ...]] = set()
    deduped: list[dict[str, Any]] = []
    for r in rows:
        if 'train_outer_step' in r and 'world_id' in r:
            key: tuple[Any, ...] = ('ep', int(r['train_outer_step']), int(r['world_id']))
        elif 'vector_step' in r:
            key = ('val', int(r['vector_step']))
        else:
            key = ('raw', json.dumps(r, sort_keys=True))
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


def compute_iqm(values: np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return float('nan')
    if n < 4:
        return float(arr.mean())
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    return float(arr[lo:hi].mean())


def bootstrap_summary(values: list[float], *, reps: int = 2000, seed: int = 0) -> dict[str, float | int]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return dict(n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(reps, arr.size))
    samples = arr[idx]
    iqms = np.array([compute_iqm(row) for row in samples], dtype=np.float64)
    means = samples.mean(axis=1)
    return dict(
        n=int(arr.size),
        mean=float(arr.mean()),
        std=float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        median=float(np.median(arr)),
        p25=float(np.percentile(arr, 25)),
        p75=float(np.percentile(arr, 75)),
        iqm=compute_iqm(arr),
        iqm_ci95_low=float(np.percentile(iqms, 2.5)),
        iqm_ci95_high=float(np.percentile(iqms, 97.5)),
        mean_ci95_low=float(np.percentile(means, 2.5)),
        mean_ci95_high=float(np.percentile(means, 97.5)),
    )


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _paired_diag_sum(
    diag_rows: list[dict[str, Any]],
    num_key: str,
    den_key: str,
) -> tuple[float, float] | None:
    num_total = 0.0
    den_total = 0.0
    matched = False
    for d in diag_rows:
        nv = _finite_float(d.get(num_key))
        dv = _finite_float(d.get(den_key))
        if nv is not None and dv is not None:
            num_total += nv
            den_total += dv
            matched = True
    if not matched or not (math.isfinite(num_total) and math.isfinite(den_total)):
        return None
    return (num_total, den_total)


def _extract_episode_metric_lists(
    episode_records: list[dict[str, Any]],
    *,
    total_targets: float | None = None,
    packet_ttl_ms: float | None = None,
    initial_uncertainty: float | None = None,
) -> dict[str, list[float]]:
    target_thresh = resolve_total_targets() if total_targets is None else float(total_targets)
    derived_kw: dict[str, Any] = {}
    if total_targets is not None:
        derived_kw['total_targets'] = total_targets
    if packet_ttl_ms is not None:
        derived_kw['packet_ttl_ms'] = packet_ttl_ms
    if initial_uncertainty is not None:
        derived_kw['initial_uncertainty'] = initial_uncertainty
    out: dict[str, list[float]] = {k: [] for k in MARL_EVAL_METRICS}
    for r in episode_records:
        out['episode_return'].append(float(r['episode_return']))
        out['gcs_true_targets'].append(float(r['gcs_true_targets']))
        out['gcs_uncertainty_sum'].append(float(r['gcs_uncertainty_sum']))
        out['safety_uav_step_events'].append(float(r['safety_uav_step_events']))
        out['full15_success'].append(1.0 if float(r['gcs_true_targets']) >= target_thresh else 0.0)
        pdr = _finite_float(r.get('gcs_matured_pdr_pct'))
        if pdr is not None:
            out['gcs_matured_pdr_pct'].append(pdr)
        delay = _finite_float(r.get('gcs_e2e_delay_ms'))
        if delay is not None:
            out['gcs_e2e_delay_ms'].append(delay)
        derived = compute_derived_network_metrics(r, diagnostics=r.get('diagnostics'), **derived_kw)
        for dk in DERIVED_NET_KEYS:
            val = _finite_float(derived.get(dk))
            if val is not None:
                out[dk].append(val)
    return {k: v for k, v in out.items() if v}


def export_marl_eval(
    eval_dir: Path,
    *,
    env_name: str,
    task_name: str,
    algo: str,
    seed: str,
    output_dir: Path,
    bootstrap_reps: int = 2000,
    train_envs: int = 1024,
    total_targets: float | None = None,
    packet_ttl_ms: float | None = None,
    initial_uncertainty: float | None = None,
) -> dict[str, Any]:
    contract = load_runtime_contract(eval_dir, eval_dir.parent)
    resolved_targets = (
        resolve_total_targets(contract=contract) if total_targets is None else float(total_targets)
    )
    resolved_ttl_ms = (
        resolve_packet_ttl_ms(contract=contract) if packet_ttl_ms is None else float(packet_ttl_ms)
    )
    resolved_init_u = (
        resolve_initial_uncertainty(contract=contract) if initial_uncertainty is None else float(initial_uncertainty)
    )
    val_rows = _read_jsonl_any(eval_dir / 'validation_snapshots.jsonl')
    if not val_rows:
        val_rows = [json.loads(p.read_text(encoding='utf8'))
                    for p in sorted(eval_dir.glob('validation_step*.json'))]
    val_rows.sort(key=lambda r: int(r['vector_step']))
    seed_key = str(seed) if str(seed).startswith('seed_') else f'seed_{seed}'
    seed_dict: dict[str, Any] = {}
    summary: dict[str, Any] = dict(
        env=env_name,
        task=task_name,
        algo=algo,
        seed=seed_key,
        train_envs=int(train_envs),
        ci_scope='within_seed_episode_bootstrap',
        ci_note='Single-seed episode-level bootstrap 95% CI (excludes between-seed variance; use >=10 seeds for algorithm-level stratified bootstrap per Gorsane et al. NeurIPS 2022).',
        steps={},
    )

    for row in val_rows:
        vec_step = int(row['vector_step'])
        eff_envs = int(row.get('train_envs') or train_envs)
        step_key = f'step_{vec_step}'
        records = row.get('metrics', {}).get('episode_records', [])
        per_metric = _extract_episode_metric_lists(
            records, total_targets=resolved_targets, packet_ttl_ms=resolved_ttl_ms,
            initial_uncertainty=resolved_init_u,
        )
        # Official instadeepai/marl-eval JSON schema requires integer `step_count` per step entry.
        seed_dict[step_key] = {'step_count': int(vec_step * eff_envs), **per_metric}
        summary['steps'][step_key] = {
            'step_count': int(vec_step * eff_envs),
            **{
                m: bootstrap_summary(vals, reps=bootstrap_reps)
                for m, vals in per_metric.items()
            },
        }

    test_path = eval_dir / 'heldout_test.json'
    if test_path.is_file():
        heldout = json.loads(test_path.read_text(encoding='utf8'))
        test_records = heldout.get('metrics', {}).get('episode_records', [])
        abs_metrics = _extract_episode_metric_lists(
            test_records, total_targets=resolved_targets, packet_ttl_ms=resolved_ttl_ms,
            initial_uncertainty=resolved_init_u,
        )
        seed_dict['absolute_metrics'] = abs_metrics
        summary['absolute_metrics'] = {
            m: bootstrap_summary(vals, reps=bootstrap_reps)
            for m, vals in abs_metrics.items()
        }

    marl_eval_payload = {env_name: {task_name: {algo: {seed_key: seed_dict}}}}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'marl_eval_metrics.json').write_text(
        json.dumps(marl_eval_payload, indent=2, sort_keys=True), encoding='utf8'
    )
    (output_dir / 'rliable_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding='utf8'
    )
    return summary


def aggregate_training_windows(
    episodes_jsonl: Path,
    *,
    window_size: int,
    output_dir: Path,
    total_targets: float | None = None,
    packet_ttl_ms: float | None = None,
    initial_uncertainty: float | None = None,
) -> list[dict[str, Any]]:
    if window_size < 1:
        raise ValueError('window_size must be >= 1')
    contract = load_runtime_contract(episodes_jsonl.parent, episodes_jsonl.parent.parent)
    resolved_targets = (
        resolve_total_targets(contract=contract) if total_targets is None else float(total_targets)
    )
    resolved_ttl_ms = (
        resolve_packet_ttl_ms(contract=contract) if packet_ttl_ms is None else float(packet_ttl_ms)
    )
    resolved_init_u = (
        resolve_initial_uncertainty(contract=contract) if initial_uncertainty is None else float(initial_uncertainty)
    )
    rows = _read_jsonl_any(episodes_jsonl)
    windows: list[dict[str, Any]] = []
    for idx in range(0, len(rows), window_size):
        chunk = rows[idx:idx + window_size]
        n = len(chunk)
        matured = [r for r in chunk if r.get('gcs_cohort_matured')]
        offered = sum(int(r['gcs_data_offered']) for r in matured)
        received = sum(int(r['gcs_data_received']) for r in matured)
        delay_rows = [r for r in chunk if r.get('gcs_cohort_valid') and (r.get('gcs_data_unique_arrivals') or 0) > 0]
        arrivals = sum(int(r['gcs_data_unique_arrivals']) for r in delay_rows)
        delay_us = sum(int(r['gcs_data_delay_sum_us']) for r in delay_rows)
        ep_lens = [fv for r in chunk if (fv := _finite_float(r.get('episode_length'))) is not None]
        entry: dict[str, Any] = dict(
            window_index=len(windows),
            episode_start=idx,
            episode_end=idx + n - 1,
            episodes=n,
            train_outer_step_start=int(chunk[0]['train_outer_step']),
            train_outer_step_end=int(chunk[-1]['train_outer_step']),
            mean_episode_return=float(np.mean([r['episode_return'] for r in chunk])),
            iqm_episode_return=compute_iqm(np.array([r['episode_return'] for r in chunk])),
            mean_gcs_true_targets=float(np.mean([r['gcs_true_targets'] for r in chunk])),
            mean_gcs_uncertainty_sum=float(np.mean([r['gcs_uncertainty_sum'] for r in chunk])),
            mean_safety_uav_step_events=float(np.mean([r['safety_uav_step_events'] for r in chunk])),
            full15_success_rate=float(np.mean([1.0 if r['gcs_true_targets'] >= resolved_targets else 0.0 for r in chunk])),
            gcs_matured_pdr_pct=(100.0 * received / offered) if offered > 0 else None,
            gcs_e2e_delay_ms=(delay_us / (1000.0 * arrivals)) if arrivals > 0 else None,
            **({'mean_episode_length': float(np.mean(ep_lens))} if ep_lens else {}),
        )
        diag_rows = [r['diagnostics'] for r in chunk if isinstance(r.get('diagnostics'), dict)]
        diag_sums: dict[str, float] = {}
        ss_hops_pair: tuple[float, float] | None = None
        if diag_rows:
            for k in sorted({key for d in diag_rows for key in d.keys()}):
                vals = [
                    fv for d in diag_rows
                    if k in d and (fv := _finite_float(d[k])) is not None
                ]
                if vals:
                    entry[f'mean_{k}'] = float(np.mean(vals))
            pair = _paired_diag_sum(diag_rows, 'sum_net_gcs_hops_events', 'sum_net_gcs_arrivals_events')
            if pair is not None:
                diag_sums['sum_net_gcs_hops_events'], diag_sums['sum_net_gcs_arrivals_events'] = pair
            bits_pair = _paired_diag_sum(diag_rows, 'sum_net_gcs_bits_events', 'sum_net_gcs_arrivals_events')
            if bits_pair is not None:
                diag_sums['sum_net_gcs_bits_events'] = bits_pair[0]
                diag_sums.setdefault('sum_net_gcs_arrivals_events', bits_pair[1])
            ack_pair = _paired_diag_sum(diag_rows, 'sum_net_ack_phy_ok_events', 'sum_net_ack_phy_fail_events')
            if ack_pair is not None:
                diag_sums['sum_net_ack_phy_ok_events'], diag_sums['sum_net_ack_phy_fail_events'] = ack_pair
            ss_pdr_pair = _paired_diag_sum(diag_rows, 'sum_net_ss_gcs_received_events', 'sum_net_ss_gcs_offered_events')
            if ss_pdr_pair is not None:
                diag_sums['sum_net_ss_gcs_received_events'], diag_sums['sum_net_ss_gcs_offered_events'] = ss_pdr_pair
            ss_delay_pair = _paired_diag_sum(diag_rows, 'sum_net_ss_gcs_delay_us_events', 'sum_net_ss_gcs_arrivals_events')
            if ss_delay_pair is not None:
                diag_sums['sum_net_ss_gcs_delay_us_events'], diag_sums['sum_net_ss_gcs_arrivals_events'] = ss_delay_pair
            ss_hops_pair = _paired_diag_sum(diag_rows, 'sum_net_ss_gcs_hops_events', 'sum_net_ss_gcs_arrivals_events')
        derived = compute_derived_network_metrics(
            entry, diagnostics=diag_sums,
            total_targets=resolved_targets, packet_ttl_ms=resolved_ttl_ms,
            initial_uncertainty=resolved_init_u,
        )
        if ss_hops_pair is not None:
            ss_hops_only = compute_derived_network_metrics({}, diagnostics={
                'sum_net_ss_gcs_hops_events': ss_hops_pair[0],
                'sum_net_ss_gcs_arrivals_events': ss_hops_pair[1],
            }, total_targets=resolved_targets, packet_ttl_ms=resolved_ttl_ms)
            if 'ss_avg_hops' in ss_hops_only:
                derived['ss_avg_hops'] = ss_hops_only['ss_avg_hops']
        for dk, dv in derived.items():
            entry[dk] = dv
        windows.append(entry)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f'training_windows_k{window_size}'
    (output_dir / f'{stem}.json').write_text(json.dumps(windows, indent=2, sort_keys=True), encoding='utf8')
    if windows:
        base_cols = (
            'window_index',
            'episode_start',
            'episode_end',
            'episodes',
            'train_outer_step_start',
            'train_outer_step_end',
            'mean_episode_return',
            'iqm_episode_return',
            'mean_gcs_true_targets',
            'mean_gcs_uncertainty_sum',
            'mean_safety_uav_step_events',
            'full15_success_rate',
            'gcs_matured_pdr_pct',
            'gcs_e2e_delay_ms',
            *DERIVED_NET_KEYS,
        )
        all_keys = {k for w in windows for k in w.keys()}
        fieldnames = [c for c in base_cols if c in all_keys] + sorted(all_keys - set(base_cols))
        with (output_dir / f'{stem}.csv').open('w', newline='', encoding='utf8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(windows)
    return windows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('marl-eval', 'window'), required=True)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--env-name', default='uav_v424')
    parser.add_argument('--task-name', default='hard_boundary_zhang_max')
    parser.add_argument('--algo', default='matd3')
    parser.add_argument('--seed', default='44')
    parser.add_argument('--window-size', type=int, default=16)
    parser.add_argument('--bootstrap-reps', type=int, default=2000)
    parser.add_argument('--train-envs', type=int, default=1024)
    args = parser.parse_args(argv)
    if args.mode == 'marl-eval':
        summary = export_marl_eval(
            args.input_dir, env_name=args.env_name, task_name=args.task_name,
            algo=args.algo, seed=args.seed, output_dir=args.output_dir,
            bootstrap_reps=args.bootstrap_reps, train_envs=args.train_envs,
        )
        print(json.dumps(dict(status='OK', mode='marl-eval', steps=len(summary['steps']),
                              has_test='absolute_metrics' in summary)))
    else:
        windows = aggregate_training_windows(
            args.input_dir / 'fig10_training_episodes.jsonl',
            window_size=args.window_size, output_dir=args.output_dir,
        )
        print(json.dumps(dict(status='OK', mode='window', window_size=args.window_size,
                              windows=len(windows))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
