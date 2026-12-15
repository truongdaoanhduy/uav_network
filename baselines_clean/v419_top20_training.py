"""V419 bounded top-20 *training-candidate* actor bank, separate from Actor150.

Ranking uses the six completed-episode training metrics in a predeclared
lexicographic order (mission-first; missing matured PDR / delivered delay
rank below observed values). These candidates MUST receive paired Val100;
training telemetry is NEVER an unbiased policy-selection/test estimate.

The manifest owns <=20 Actor-only files. Full-session checkpoints also store
bytes of all winners to provide exact rollback if an earlier winner was evicted
in the meantime. Never publish these candidates to the convergence-plot feed.
"""
from __future__ import annotations

import hashlib
from copy import deepcopy
import math
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from baselines_clean.v419_actor_bank import (
    _atomic_json, read_bank, sha256_file,
)

SCHEMA = 'V419_TOP20_TRAINING_ACTORS_1'
CAPACITY = 20
METRIC_KEYS = (
    'mean_episode_return', 'mean_gcs_true_targets',
    'mean_gcs_uncertainty_sum', 'mean_safety_uav_step_events',
    'mean_gcs_matured_pdr_pct', 'mean_gcs_e2e_delay_ms',
)


def rank_training(window: dict, step: int) -> tuple[float, ...]:
    """Deterministic priorities: TP, safety, uncertainty, PDR, delay, return.

    PDR and E2E Delay are only considered if available. For each,
    unavailable ranks below a real observation rather than pretending to be
    zero PDR / zero latency. The first 3 criteria are mission/safety dominant.
    """
    n = int(window['completed_episodes'])
    if n < 1 or step <= 0:
        raise ValueError('Top20 candidate requires completed episodes and step>0')
    values = {k: window.get(k) for k in METRIC_KEYS}
    for k, v in values.items():
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                              or not math.isfinite(float(v))):
            raise ValueError(f'Nonfinite/non-numeric top20 metric: {k}')
    mandatory = METRIC_KEYS[:4]
    if any(values[k] is None for k in mandatory):
        raise ValueError('Top20 mission metrics missing')
    tp = float(values['mean_gcs_true_targets'])
    u = float(values['mean_gcs_uncertainty_sum'])
    s = float(values['mean_safety_uav_step_events'])
    if not (0 <= tp <= 15 and 0 <= u <= 400.01 and s >= 0):
        raise ValueError('Out-of-range top20 mission/safety metric')
    pdr = values['mean_gcs_matured_pdr_pct']
    delay = values['mean_gcs_e2e_delay_ms']
    if pdr is not None and not 0 <= float(pdr) <= 100.00001:
        raise ValueError('Top20 matured PDR out of range')
    if delay is not None and float(delay) < 0:
        raise ValueError('Top20 E2E delay out of range')
    return (tp, -s, -u,
            float(pdr) if pdr is not None else -1.0,
            -float(delay) if delay is not None else float('-inf'),
            float(values['mean_episode_return']), -int(step))


def read_top20(root: Path, *, require_complete: bool = True,
               verify_files: bool = True) -> dict:
    import json
    root = Path(root)
    bank = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    if bank.get('schema') != SCHEMA or bank.get('capacity') != CAPACITY:
        raise ValueError('Invalid top20 bank schema/capacity')
    if require_complete and not bank.get('complete'):
        raise ValueError('Top20 training bank incomplete')
    entries = bank.get('candidates')
    if not isinstance(entries, list) or len(entries) > CAPACITY:
        raise ValueError('Top20 candidate count exceeds capacity')
    steps = [int(e['vector_step']) for e in entries]
    if len(set(steps)) != len(steps):
        raise ValueError('Repeated top20 candidate step')
    scores = [rank_training(e['window_metrics'], e['vector_step']) for e in entries]
    if scores != sorted(scores, reverse=True):
        raise ValueError('Top20 manifest rank order not verified')
    for e in entries:
        filename = f"top20_step{int(e['vector_step']):08d}.pt"
        if e['file'] != filename:
            raise ValueError('Top20 file naming mismatch')
        p = root / filename
        if verify_files and (not p.is_file() or p.stat().st_size != e['bytes']
                             or sha256_file(p) != e['sha256']):
            raise ValueError(f'Top20 snapshot damaged: {filename}')
    return bank


class V419TrainingTop20:
    def __init__(self, root: Path, *, actor_bank: Any,
                 min_episodes: int = 8, restored_state: dict | None = None,
                 start_step: int = 0):
        if min_episodes < 1:
            raise ValueError('Top20 minimum completed episodes must be >=1')
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        actor_meta = dict(actor_bank.meta)
        self.meta = dict(schema=SCHEMA, capacity=CAPACITY, min_episodes=int(min_episodes),
                         actor_meta=actor_meta, rank_policy='V419_SIX_METRICS_MISSION_FIRST_1',
                         visibility='selection_only_no_wandb_plots')
        self.mf = self.root / 'manifest.json'
        if restored_state is None:
            if self.mf.exists() or any(self.root.iterdir()):
                raise FileExistsError('Top20 output exists; exact resume required or use a fresh run folder')
            self.manifest = {**self.meta, 'candidates':[], 'complete':False,
                             'final_step':None, 'last_considered_step':0}
            _atomic_json(self.mf, self.manifest)
        else:
            self._restore(restored_state, start_step=int(start_step))

    def consider(self, agent: Any, *, step: int, updates: int,
                 window: dict) -> bool:
        if self.manifest['complete']:
            raise ValueError('Cannot modify completed top20 bank')
        if step <= self.manifest['last_considered_step']:
            raise ValueError('Nonmonotone Top20 training step')
        if step != window['train_outer_step_end']:
            raise ValueError('Top20 metrics not aligned with current Actor')
        self.manifest['last_considered_step'] = int(step)
        if int(window['completed_episodes']) < self.meta['min_episodes']:
            _atomic_json(self.mf, self.manifest)
            return False
        rank = rank_training(window, step)
        winners = self.manifest['candidates']
        if len(winners) == CAPACITY and rank <= rank_training(
                winners[-1]['window_metrics'], winners[-1]['vector_step']):
            _atomic_json(self.mf, self.manifest)
            return False
        if any(x['vector_step'] == step for x in winners):
            raise ValueError('Repeated top20 candidate vector step')
        filename = f'top20_step{step:08d}.pt'
        path = self.root / filename
        if path.exists():
            raise FileExistsError('Existing top20 actor file, refusing overwrite')
        # Use same canonical metadata/weights as the Actor150 snapshot bank.
        import torch
        from dataclasses import asdict
        if (int(agent.obs_dim) != self.meta['actor_meta']['obs_dim']
                or int(agent.cont_dim) != self.meta['actor_meta']['cont_dim']
                or int(agent.disc_dim) != self.meta['actor_meta']['disc_dim']
                or asdict(agent.cfg).get('tau') != self.meta['actor_meta']['tau']):
            raise ValueError('Top20 Actor architecture/tau mismatch')
        weights = {k:v.detach().to('cpu', copy=True).contiguous()
                   for k, v in agent.actor.state_dict().items()}
        if not weights or any(not bool(torch.isfinite(t).all()) for t in weights.values()):
            raise ValueError('Invalid top20 actor weights')
        payload = dict(**self.meta['actor_meta'], vector_step=int(step),
                       optimizer_updates=int(updates),
                       completed_episodes=int(window['cumulative_completed_episodes']),
                       actor_state=weights)
        payload['schema'] = 'V419_ACTOR_ONLY_1'
        tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
        try:
            with tmp.open('wb') as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        entry = dict(file=filename, vector_step=int(step),
                     transitions=step*self.meta['actor_meta']['train_envs'],
                     optimizer_updates=int(updates),
                     completed_episodes=int(window['cumulative_completed_episodes']),
                     window_metrics={k:window[k] for k in METRIC_KEYS} | {
                         'completed_episodes':int(window['completed_episodes'])},
                     sha256=sha256_file(path), bytes=path.stat().st_size)
        winners.append(entry)
        winners.sort(key=lambda e: rank_training(e['window_metrics'],e['vector_step']),
                     reverse=True)
        evicted = winners.pop() if len(winners) > CAPACITY else None
        _atomic_json(self.mf, self.manifest)
        if evicted is not None:
            (self.root / evicted['file']).unlink()
        return True

    def finalize(self, step: int):
        if self.manifest['complete']:
            raise ValueError('Top20 already finalized')
        if self.manifest['last_considered_step'] > step:
            raise ValueError('Top20 final step predates last training window')
        self.manifest['complete'] = True
        self.manifest['final_step'] = int(step)
        _atomic_json(self.mf, self.manifest)

    def state_dict(self) -> dict:
        # Rolling full-session checkpoints retain all 20 winning Actor payloads;
        # otherwise a later eviction would make exact resume from an earlier
        # checkpoint impossible. 20 x ~0.38 MB is bounded and independent of replay.
        read_top20(self.root, require_complete=False)
        return dict(schema=SCHEMA, meta=deepcopy(self.meta),
                    manifest=deepcopy(self.manifest),
                    files={e['file']:(self.root / e['file']).read_bytes()
                           for e in self.manifest['candidates']})

    def _restore(self, state: dict, *, start_step: int):
        if state.get('schema') != SCHEMA or state.get('meta') != self.meta:
            raise ValueError('Top20 checkpoint metadata/schema mismatch')
        incoming = state.get('manifest')
        if (not isinstance(incoming, dict) or incoming.get('complete')
                or incoming.get('last_considered_step',-1) > start_step):
            raise ValueError('Cannot resume a finalized/future Top20 checkpoint')
        files = state.get('files', {})
        if set(files) != {x['file'] for x in incoming.get('candidates', [])}:
            raise ValueError('Top20 full checkpoint missing winning Actor bytes')
        for e in incoming['candidates']:
            b = files[e['file']]
            if (not isinstance(b, bytes) or len(b) != e['bytes']
                    or hashlib.sha256(b).hexdigest() != e['sha256']):
                raise ValueError('Corrupted Top20 checkpoint Actor bytes')
        if self.mf.exists():
            existing = read_top20(self.root, require_complete=False,
                                  verify_files=False)
            if existing.get('complete'):
                raise ValueError('Refusing to overwrite finalized top20 bank')
        # Quarantine exactly the files that the restored state does not own,
        # preserving their provenance even if an old winner was evicted.
        stray = [p for p in self.root.glob('top20_step*.pt')]
        if stray:
            q = self.root / f'orphaned_after_resume_at_{start_step:08d}_{uuid4().hex[:8]}'
            q.mkdir()
            for p in stray:
                p.replace(q / p.name)
        for e in incoming['candidates']:
            p = self.root / e['file']
            temp = p.with_name(p.name + '.' + uuid4().hex + '.tmp')
            try:
                temp.write_bytes(files[e['file']])
                os.replace(temp,p)
            finally:
                temp.unlink(missing_ok=True)
        self.manifest = deepcopy(incoming)
        _atomic_json(self.mf,self.manifest)
        read_top20(self.root,require_complete=False)
