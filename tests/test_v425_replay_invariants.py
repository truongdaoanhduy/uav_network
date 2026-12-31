"""Terminal states remain sampleable through repeated wraps on CPU and CUDA."""
import pytest
import torch
from baselines_clean.unified_e2e_agents_v414 import build_replay_buffer


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('all_terminal', [False, True])
def test_full_boundary_capacity_preserves_next_state_after_wrap(device, all_terminal):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    replay = build_replay_buffer(2, 5, 2, 12, 2, 0, torch.device(device))
    assert replay.boundary_capacity == replay.capacity == 10
    for step in range(23):
        code = torch.arange(2, device=device, dtype=torch.float32) + 2*step
        obs = code[:, None, None].expand(2, 2, 12).clone()
        nxt = obs + (0.5 if all_terminal else 2.)
        replay.add_step(obs=obs, next_obs=nxt,
            act_cont=torch.zeros(2, 2, 2, device=device), reward=code,
            terminated=torch.full((2,), all_terminal, device=device),
            truncated=torch.zeros(2, dtype=torch.bool, device=device))
    sample = replay.sample(512)
    assert bool(sample['valid_mask'].all())
    assert bool((sample['obs'][..., 0] >= 36).all())
    assert torch.equal(sample['next_obs'], sample['obs'] + (0.5 if all_terminal else 2.))


def test_training_v424_forwards_configured_boundary_capacity():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'baselines_clean'
    train_tree = ast.parse((root / 'training_v424.py').read_text(encoding='utf8'))
    delegate_calls = [n for n in ast.walk(train_tree) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name) and n.func.id == 'build_training_buffer_v426']
    assert len(delegate_calls) == 1
    helper_tree = ast.parse((root / 'mappo_training_v426.py').read_text(encoding='utf8'))
    calls = [n for n in ast.walk(helper_tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'build_replay_buffer']
    assert len(calls) == 1
    kw = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert kw.get('boundary_capacity') == 'int(args.boundary_capacity)'
