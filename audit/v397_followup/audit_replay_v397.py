"""Inspect numerical and transition semantics of a time-major Neighbor82 NPZ."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    obs, next_obs = data['obs'], data['next_obs']
    action, route = data['act_cont'], data['act_disc'].astype(int)
    assert obs.shape == next_obs.shape and obs.ndim == 4
    assert action.shape[:3] == obs.shape[:3]
    assert route.shape == obs.shape[:3]
    mask = obs[..., -8:] > .5
    mask[..., 0] = True
    selected = np.take_along_axis(mask, route[..., None], axis=-1)[..., 0]
    done = data['terminated'].astype(bool) | data['truncated'].astype(bool)
    nonterminal = ~done[:-1]
    continuity = np.max(np.abs(next_obs[:-1] - obs[1:]), axis=(-1, -2))
    flat = obs.reshape(-1, obs.shape[-1])
    report = {
        'schema': 'V397_REAL_REPLAY_AUDIT',
        'dataset': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'statistics': {key: {'shape': list(value.shape), 'dtype': str(value.dtype),
            'all_finite': bool(np.isfinite(value).all()), 'min': float(value.min()),
            'max': float(value.max()), 'mean': float(value.mean()), 'std': float(value.std())}
            for key, value in data.items()},
        'observation_constant_feature_indices': np.flatnonzero(np.ptp(flat, axis=0) == 0).tolist(),
        'reward_quantiles_p0_p1_p5_p50_p95_p99_p100': np.quantile(data['reward'], [0, .01, .05, .5, .95, .99, 1]).tolist(),
        'alive_fraction': float((obs[..., 9] > .5).mean()),
        'xy_norm_max': float(np.linalg.norm(action[..., :2], axis=-1).max()),
        'xy_outside_unit_disk_count': int((np.linalg.norm(action[..., :2], axis=-1) > 1.000001).sum()),
        'route_invalid_count': int((~selected).sum()),
        'route_counts': np.bincount(route.ravel(), minlength=8).tolist(),
        'nonterminal_continuity_rows': int(nonterminal.sum()),
        'nonterminal_continuity_exact_equal_rows': int((continuity[nonterminal] == 0).sum()),
        'nonterminal_continuity_max_abs_error': float(continuity[nonterminal].max()) if nonterminal.any() else None,
        'unique_world_observation_rows': int(np.unique(obs.reshape(-1, obs.shape[-2] * obs.shape[-1]), axis=0).shape[0]),
        'terminated_count': int(data['terminated'].sum()),
        'truncated_count': int(data['truncated'].sum()),
        'world_transition_count': int(obs.shape[0] * obs.shape[1]),
        'scope': 'Numeric and structural checks only; no proof of reward correctness, adequate coverage or Markov state sufficiency.',
    }
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)
