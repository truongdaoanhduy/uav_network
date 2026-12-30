"""Non-blocking secondary-GPU Val100 dispatcher during V424 production training.

On dual-GPU machines (e.g. Kaggle 2xT4), training runs on cuda:0 while cuda:1
evaluates completed 40-snapshot Val100 waves asynchronously in isolated child
processes. Training determinism, RNG state, and checkpoint format on cuda:0 are
completely untouched. Any background eval failure logs a warning without
interrupting training; Phase 2 (pipeline_v424.py) evaluates any missing waves.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

import torch

from baselines_clean.v419_actor_bank import _atomic_json

ROOT = Path(__file__).resolve().parents[1]


def _digest(request: dict) -> str:
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _parse_cuda_index(device: str) -> int | None:
    m = re.fullmatch(r'cuda(?::(0|[1-9][0-9]*))?', str(device).strip())
    if not m:
        return None
    return 0 if m.group(1) is None else int(m.group(1))


def resolve_async_eval_device(
    spec: str | None,
    *,
    train_device: str,
    profile: str,
    cuda_count: int | None = None,
) -> str | None:
    """Resolve optional secondary device for pipelined background Val100."""
    raw = 'auto' if spec is None else str(spec).strip().lower()
    if raw in ('', 'off', 'none', 'false', '0'):
        return None
    if raw == 'auto':
        if profile != 'production':
            return None
        train_idx = _parse_cuda_index(train_device)
        if train_idx is None:
            return None
        count = torch.cuda.device_count() if cuda_count is None else int(cuda_count)
        if count < 2:
            return None
        for idx in range(count):
            if idx != train_idx:
                return f'cuda:{idx}'
        return None
    if raw == 'cpu':
        return 'cpu'
    idx = _parse_cuda_index(raw)
    if idx is None:
        raise ValueError(f'Invalid --async-eval-device: {spec!r}')
    count = torch.cuda.device_count() if cuda_count is None else int(cuda_count)
    if idx >= count:
        raise ValueError(f'Requested --async-eval-device cuda:{idx} is not visible (count={count})')
    train_idx = _parse_cuda_index(train_device)
    if train_idx is not None and idx == train_idx:
        raise ValueError('Async eval device must differ from training device')
    return f'cuda:{idx}'


def precomputed_val_dir(run_root: Path | str) -> Path:
    return Path(run_root).resolve() / 'precomputed_val_v425'


def load_verified_precomputed_val(
    run_root: Path | str,
    *,
    snapshot: dict,
    evaluator: str,
    world_contract: dict,
    episodes: int,
    seed: int,
    scenario_contract: dict | None = None,
) -> dict | None:
    """Return a cryptographically verified precomputed Val100 row, or None."""
    path = precomputed_val_dir(run_root) / f'validation_step{int(snapshot["vector_step"]):08d}.json'
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding='utf8'))
    except (OSError, json.JSONDecodeError):
        return None
    if (not isinstance(row, dict)
            or row.get('vector_step') != snapshot.get('vector_step')
            or row.get('actor_sha256') != snapshot.get('sha256')
            or row.get('evaluation_source_digest') != evaluator
            or row.get('world_contract') != world_contract
            or (scenario_contract is not None and row.get('scenario_contract') != scenario_contract)
            or row.get('requested_episodes') != episodes
            or row.get('eval_seed_base') != seed
            or row.get('batchnorm_buffers_unchanged') is not True
            or not isinstance(row.get('metrics'), dict)):
        return None
    return row


class AsyncVal100DispatcherV425:
    """Dispatches non-blocking Val100 waves on a secondary GPU during training."""

    def __init__(
        self,
        *,
        run_root: Path | str,
        bank_dir: Path | str,
        architecture: dict,
        device: str,
        episodes: int,
        seed: int,
        smoke: bool,
        e_max_j: float | None,
        batch_size: int,
        battery_drain_enabled: bool | None = None,
        continuous_aoi_penalty_w: float | None = None,
        lambda_b: float | None = None,
        w_aoi: float | None = None,
        on_results=None,
    ) -> None:
        from scripts.eval_pool4000.coordinator import evaluation_source_digest

        self.run_root = Path(run_root).resolve()
        self.bank_dir = Path(bank_dir).resolve()
        self.architecture = architecture
        self.device = str(device)
        self.episodes = int(episodes)
        self.seed = int(seed)
        self.smoke = bool(smoke)
        self.e_max_j = e_max_j
        from scripts.eval_pool4000.wave_process_v425 import _resolve_comm_params
        (
            self.battery_drain_enabled,
            self.continuous_aoi_penalty_w,
            self.lambda_b,
            self.w_aoi,
        ) = _resolve_comm_params(
            dict(
                battery_drain_enabled=battery_drain_enabled,
                continuous_aoi_penalty_w=continuous_aoi_penalty_w,
                lambda_b=lambda_b,
                w_aoi=w_aoi,
            ),
            architecture,
        )
        self.batch_size = max(1, int(batch_size))
        self.evaluator = evaluation_source_digest()
        self.out_dir = precomputed_val_dir(self.run_root)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._active: dict | None = None
        self._done_sha: set[tuple[int, str]] = set()
        self._failed_sha: set[tuple[int, str]] = set()
        self._on_results = on_results
        self.completed_count = 0

    def _harvest_if_ready(self, *, wait: bool = False) -> None:
        if self._active is None:
            return
        proc: subprocess.Popen = self._active['proc']
        code = proc.wait() if wait else proc.poll()
        if code is None:
            return
        active = self._active
        self._active = None
        snaps = active['snapshots']
        if code != 0:
            for s in snaps:
                self._failed_sha.add((int(s['vector_step']), str(s['sha256'])))
            print(json.dumps(dict(
                phase='async_val_warning', device=self.device, exit_code=code,
                actor_steps=[s['vector_step'] for s in snaps],
                log=str(active['log_path']),
            )), flush=True)
            return
        try:
            result = json.loads(active['output_path'].read_text(encoding='utf8'))
            req = active['request']
            if (result.get('schema') != 'V425_ISOLATED_EVAL_WAVE_1'
                    or result.get('request_digest') != _digest(req)
                    or result.get('evaluation_source_digest') != req['evaluation_source_digest']
                    or type(result.get('worker_pid')) is not int
                    or result['worker_pid'] == os.getpid()
                    or not isinstance(result.get('results'), list)
                    or len(result['results']) != len(snaps)):
                raise ValueError('Async eval wave identity/results mismatch')
            validated: list[tuple[dict, dict]] = []
            for row, snap in zip(result['results'], snaps):
                if (not isinstance(row, dict)
                        or row.get('actor_sha256') != snap['sha256']
                        or row.get('vector_step') != snap['vector_step']
                        or row.get('batchnorm_buffers_unchanged') is not True
                        or not isinstance(row.get('metrics'), dict)):
                    raise ValueError('Async eval row contract/identity mismatch')
                validated.append((row, snap))
            harvested_rows: list[dict] = []
            for row, snap in validated:
                dest = self.out_dir / f'validation_step{int(row["vector_step"]):08d}.json'
                _atomic_json(dest, row)
                self._done_sha.add((int(snap['vector_step']), str(snap['sha256'])))
                self.completed_count += 1
                harvested_rows.append(row)
            if self._on_results is not None and harvested_rows:
                try:
                    self._on_results(harvested_rows)
                except Exception as cb_exc:
                    print(json.dumps(dict(
                        phase='async_val_callback_warning', error=str(cb_exc),
                    )), flush=True)
            shutil.rmtree(active['output_path'].parent, ignore_errors=True)
            print(json.dumps(dict(
                phase='async_val_completed', device=self.device,
                actor_steps=[s['vector_step'] for s in snaps],
                total_precomputed=self.completed_count,
            )), flush=True)
        except Exception as exc:
            for s in snaps:
                self._failed_sha.add((int(s['vector_step']), str(s['sha256'])))
            print(json.dumps(dict(
                phase='async_val_warning', device=self.device, error=str(exc),
                actor_steps=[s['vector_step'] for s in snaps],
            )), flush=True)

    def poll(self) -> None:
        """Non-blocking check to harvest completed async wave results immediately."""
        self._harvest_if_ready(wait=False)

    def maybe_poll_and_dispatch(self, bank_manifest: dict, *, flush: bool = False) -> bool:
        """Poll any active worker and launch a new wave when batch_size actors are ready (or any when flush=True)."""
        self._harvest_if_ready(wait=False)
        if self._active is not None:
            return False
        pending = []
        for snap in bank_manifest.get('snapshots', []):
            key = (int(snap['vector_step']), str(snap['sha256']))
            if key in self._done_sha or key in self._failed_sha:
                continue
            existing = load_verified_precomputed_val(
                self.run_root, snapshot=snap, evaluator=self.evaluator,
                world_contract=self.architecture['world_contract'],
                scenario_contract=self.architecture.get('scenario_contract'),
                episodes=self.episodes, seed=self.seed,
            )
            if existing is not None:
                self._done_sha.add(key)
                continue
            pending.append(snap)
        if not pending or (not flush and len(pending) < self.batch_size):
            return False
        batch = pending[:self.batch_size]
        bank_meta = {k: v for k, v in bank_manifest.items() if k != 'snapshots'}
        bank_meta['snapshots'] = batch
        work_dir = self.run_root / 'evaluation_workers_v425' / ('async_' + uuid4().hex)
        work_dir.mkdir(parents=True, exist_ok=False)
        request = dict(
            bank_dir=str(self.bank_dir), bank=bank_meta,
            architecture=self.architecture, snapshots=batch,
            device=self.device, episodes=self.episodes,
            seed=self.seed, smoke=self.smoke, e_max_j=self.e_max_j,
            battery_drain_enabled=self.battery_drain_enabled,
            continuous_aoi_penalty_w=self.continuous_aoi_penalty_w,
            lambda_b=self.lambda_b, w_aoi=self.w_aoi,
            evaluation_source_digest=self.evaluator,
        )
        request_path = work_dir / 'request.json'
        output_path = work_dir / 'result.json'
        log_path = work_dir / 'worker.log'
        _atomic_json(request_path, request)
        env = os.environ.copy()
        if not self.smoke:
            dev_tag = self.device.replace(':', '_')
            leaf = f'async_{dev_tag}'
            base_cache = Path(env.get('WARP_CACHE_PATH') or (self.run_root / 'evaluation_workers_v425' / 'warp_cache'))
            warp_cache_dir = (base_cache if base_cache.name == leaf else base_cache / leaf).resolve()
            warp_cache_dir.mkdir(parents=True, exist_ok=True)
            env['WARP_CACHE_PATH'] = str(warp_cache_dir)
        with log_path.open('wb') as log:
            proc = subprocess.Popen(
                [sys.executable, '-u', '-m', 'scripts.eval_pool4000.wave_process_v425',
                 '--request', str(request_path), '--output', str(output_path)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self._active = dict(
            proc=proc, request=request, snapshots=batch,
            output_path=output_path, log_path=log_path,
        )
        print(json.dumps(dict(
            phase='async_val_dispatched', device=self.device,
            episodes_per_actor=self.episodes,
            actor_steps=[s['vector_step'] for s in batch],
        )), flush=True)
        return True

    def finish(self, *, wait: bool) -> int:
        if wait:
            self._harvest_if_ready(wait=True)
        self.close()
        return self.completed_count

    def close(self) -> None:
        if self._active is None:
            return
        proc: subprocess.Popen = self._active['proc']
        self._active = None
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 5.0
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
