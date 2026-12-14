"""A restored tensor accumulator must be consumed once on CPU."""
from types import SimpleNamespace
import torch
from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes


def test_cpu_handoff_accumulates_every_reward_and_resets_return():
    b = {k: torch.zeros(2, dtype=torch.uint8) for k in
         ['done', 'terminated', 'truncated', 'termination_reason']}
    b.update({k: torch.zeros(2, dtype=torch.int32) for k in ['episode_id', 'episode_step']})
    b.update({k: torch.zeros((2, 400), dtype=torch.uint8) for k in ['truth', 'gcs_tp', 'gcs_fp_ever']})
    w = SimpleNamespace(buffers=b)
    state = new_episode_state(2)
    state['_returns_t'] = torch.tensor([10., 20.], dtype=torch.float64)
    capture_completed_episodes(w, torch.tensor([5., 6.]), state)
    b['done'].fill_(1)
    capture_completed_episodes(w, torch.tensor([7., 8.]), state)
    assert [r['return'] for r in state['recent']] == [22., 34.]
    b['done'].zero_()
    capture_completed_episodes(w, torch.tensor([1., 2.]), state)
    assert state['returns'] == [1., 2.]
    assert '_returns_t' not in state
