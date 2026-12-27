"""Run each V424 production wave in a fresh interpreter, then release its CUDA context."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
from baselines_clean.v419_actor_bank import _atomic_json

ROOT = Path(__file__).resolve().parents[2]


def _digest(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _verify_wave_output(output: Path, request: dict, expected_count: int):
    result = json.loads(output.read_text())
    if (result.get('schema') != 'V425_ISOLATED_EVAL_WAVE_1'
            or result.get('request_digest') != _digest(request)
            or result.get('evaluation_source_digest') != request['evaluation_source_digest']
            or type(result.get('worker_pid')) is not int or result['worker_pid'] == os.getpid()
            or not isinstance(result.get('results'), list)
            or len(result['results']) != expected_count):
        raise ValueError('Isolated V424 wave identity/results mismatch')
    return result['results']


def _resolve_comm_params(source: dict, architecture: dict) -> tuple[bool, float, float, float]:
    sc = (architecture or {}).get('scenario_contract') or {}
    def _f(key: str) -> float:
        val = source.get(key)
        if val is None:
            val = sc.get(key, 0.0)
        return float(0.0 if val is None else val)
    bd = source.get('battery_drain_enabled')
    if bd is None:
        bd = sc.get('battery_drain_enabled', False)
    return bool(bd), _f('continuous_aoi_penalty_w'), _f('lambda_b'), _f('w_aoi')


def evaluate_wave_isolated(bank_dir, bank, architecture, snapshots, *, device,
                           episodes, seed, smoke, e_max_j=None, battery_drain_enabled=None,
                           continuous_aoi_penalty_w=None, lambda_b=None, w_aoi=None,
                           allow_source_drift=False):
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    battery_drain_enabled, continuous_aoi_penalty_w, lambda_b, w_aoi = _resolve_comm_params(
        dict(battery_drain_enabled=battery_drain_enabled, continuous_aoi_penalty_w=continuous_aoi_penalty_w,
             lambda_b=lambda_b, w_aoi=w_aoi), architecture
    )
    directory = Path(bank_dir).resolve().parent/'evaluation_workers_v425'/uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    request = dict(bank_dir=str(Path(bank_dir).resolve()), bank=bank,
        architecture=architecture, snapshots=snapshots, device=str(device),
        episodes=episodes, seed=seed, smoke=smoke, e_max_j=e_max_j,
        battery_drain_enabled=bool(battery_drain_enabled),
        continuous_aoi_penalty_w=float(continuous_aoi_penalty_w),
        lambda_b=float(lambda_b), w_aoi=float(w_aoi),
        allow_source_drift=bool(allow_source_drift),
        evaluation_source_digest=evaluation_source_digest())
    request_path, output = directory/'request.json', directory/'result.json'
    _atomic_json(request_path, request)
    with (directory/'worker.log').open('w') as log:
        subprocess.run([sys.executable, '-u', '-m', 'scripts.eval_pool4000.wave_process_v425',
            '--request', str(request_path), '--output', str(output)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return _verify_wave_output(output, request, len(snapshots))


def evaluate_waves_concurrent(wave_specs, *, cache_root=None):
    """Run multiple V424 waves concurrently across distinct GPUs with isolated Warp caches."""
    from scripts.eval_pool4000.coordinator import evaluation_source_digest, run_concurrent
    if not wave_specs:
        return []
    devices = [str(spec['device']) for spec in wave_specs]
    if len(set(devices)) != len(devices):
        raise ValueError('Concurrent V424 waves require distinct devices per batch')
    evaluator = evaluation_source_digest()
    jobs = []
    cache_paths = []
    records = []
    env_cache = os.environ.get('WARP_CACHE_PATH')
    for spec in wave_specs:
        bank_dir = Path(spec['bank_dir']).resolve()
        directory = bank_dir.parent / 'evaluation_workers_v425' / uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        request = dict(
            bank_dir=str(bank_dir), bank=spec['bank'],
            architecture=spec['architecture'], snapshots=spec['snapshots'],
            device=str(spec['device']), episodes=spec['episodes'],
            seed=spec['seed'], smoke=spec['smoke'], e_max_j=spec.get('e_max_j'),
            **dict(zip(
                ('battery_drain_enabled', 'continuous_aoi_penalty_w', 'lambda_b', 'w_aoi'),
                _resolve_comm_params(spec, spec['architecture']),
            )),
            allow_source_drift=bool(spec.get('allow_source_drift', False)),
            evaluation_source_digest=evaluator,
        )
        request_path = directory / 'request.json'
        output_path = directory / 'result.json'
        log_path = directory / 'worker.log'
        _atomic_json(request_path, request)
        cmd = [sys.executable, '-u', '-m', 'scripts.eval_pool4000.wave_process_v425',
               '--request', str(request_path), '--output', str(output_path)]
        jobs.append((cmd, log_path))
        dev_tag = str(spec['device']).replace(':', '_')
        base = (Path(cache_root) if cache_root is not None
                else (Path(env_cache) if env_cache else bank_dir.parent / 'evaluation_workers_v425' / 'warp_cache'))
        cache_paths.append(base / f'wave_{dev_tag}')
        records.append((output_path, request, len(spec['snapshots'])))
    run_concurrent(jobs, cache_paths=cache_paths)
    return [_verify_wave_output(out, req, n) for out, req, n in records]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text())
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    from scripts.eval_pool4000.worker_v424 import evaluate_wave_local
    if request['evaluation_source_digest'] != evaluation_source_digest():
        raise ValueError('Isolated V424 evaluator source differs from parent')
    if args.output.exists(): raise FileExistsError('Refusing to overwrite a wave result')
    results = evaluate_wave_local(Path(request['bank_dir']), request['bank'],
        request['architecture'], request['snapshots'], device=request['device'],
        episodes=request['episodes'], seed=request['seed'], smoke=request['smoke'],
        e_max_j=request['e_max_j'],
        allow_source_drift=bool(request.get('allow_source_drift', False)),
        **dict(zip(
            ('battery_drain_enabled', 'continuous_aoi_penalty_w', 'lambda_b', 'w_aoi'),
            _resolve_comm_params(request, request['architecture']),
        )))
    _atomic_json(args.output, dict(schema='V425_ISOLATED_EVAL_WAVE_1',
        request_digest=_digest(request), evaluation_source_digest=evaluation_source_digest(),
        worker_pid=os.getpid(), cuda_process_exits_after_wave=True, results=results))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
