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


def evaluate_wave_isolated(bank_dir, bank, architecture, snapshots, *, device,
                           episodes, seed, smoke, e_max_j=None):
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    directory = Path(bank_dir).resolve().parent/'evaluation_workers_v425'/uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    request = dict(bank_dir=str(Path(bank_dir).resolve()), bank=bank,
        architecture=architecture, snapshots=snapshots, device=str(device),
        episodes=episodes, seed=seed, smoke=smoke, e_max_j=e_max_j,
        evaluation_source_digest=evaluation_source_digest())
    request_path, output = directory/'request.json', directory/'result.json'
    _atomic_json(request_path, request)
    with (directory/'worker.log').open('w') as log:
        subprocess.run([sys.executable, '-u', '-m', 'scripts.eval_pool4000.wave_process_v425',
            '--request', str(request_path), '--output', str(output)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads(output.read_text())
    if (result.get('schema') != 'V425_ISOLATED_EVAL_WAVE_1'
            or result.get('request_digest') != _digest(request)
            or result.get('evaluation_source_digest') != request['evaluation_source_digest']
            or type(result.get('worker_pid')) is not int or result['worker_pid'] == os.getpid()
            or not isinstance(result.get('results'), list)
            or len(result['results']) != len(snapshots)):
        raise ValueError('Isolated V424 wave identity/results mismatch')
    return result['results']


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
        e_max_j=request['e_max_j'])
    _atomic_json(args.output, dict(schema='V425_ISOLATED_EVAL_WAVE_1',
        request_digest=_digest(request), evaluation_source_digest=evaluation_source_digest(),
        worker_pid=os.getpid(), cuda_process_exits_after_wave=True, results=results))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
