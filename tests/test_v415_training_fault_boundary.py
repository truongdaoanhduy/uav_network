"""Invalid transitions must not reach replay, normalization or optimizer."""
from types import SimpleNamespace
import pytest
import torch
from baselines_clean.unified_e2e_cli_v414 import build_parser
from baselines_clean import unified_e2e_training_v414 as runner
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter


@pytest.mark.parametrize('fault', ['overflow', 'reward_nan', 'obs_nan', 'action_nan'])
@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_real_world_training_rejects_fault_before_stateful_learning(monkeypatch, fault, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast GPU')
    env = WarpOneHopZeroSyncAdapter(1, device=device, horizon=8)
    step = env.step
    def corrupted_step(*args, **kwargs):
        result = list(step(*args, **kwargs))
        if fault == 'overflow':
            result[5]['overflow'].fill_(1)
        elif fault == 'reward_nan':
            result[1].fill_(float('nan'))
        elif fault == 'obs_nan':
            result[0][0, 0, 0] = float('nan')
        return tuple(result)
    monkeypatch.setattr(env, 'step', corrupted_step)
    calls = []
    class Agent:
        cfg = SimpleNamespace(xy_geometry='box')
        def update_normalizers(self, *args): calls.append('normalize')
        def reset_exploration_noise(self, *args): calls.append('noise')
        def update(self, *args):
            calls.append('update')
            return {}
    class Replay:
        def __len__(self): return 4
        def add_step(self, *args, **kwargs): calls.append('replay')
        def sample(self, *args): return {}
    monkeypatch.setattr(runner, '_make_env', lambda **kwargs: env)
    monkeypatch.setattr(runner, 'build_agent', lambda **kwargs: Agent())
    monkeypatch.setattr(runner, 'build_replay_buffer', lambda **kwargs: Replay())
    def act(*args, **kwargs):
        continuous = torch.zeros((1, 6, 5), device=device)
        if fault == 'action_nan': continuous[0, 0, 0] = float('nan')
        return continuous, torch.zeros((1, 6), dtype=torch.uint8, device=device)
    monkeypatch.setattr(runner, 'agent_act', act)
    args = build_parser().parse_args(['--device', device, '--mode', 'single_gpu',
        '--outer-steps', '1', '--warmup-outer-steps', '0', '--num-envs', '1',
        '--replay-steps-per-env', '4', '--batch-size', '1', '--eval-envs', '0',
        '--eval-interval', '0', '--log-interval', '25'])
    with pytest.raises(RuntimeError, match='Invalid.*(transition|episode)'):
        runner.run_training_process(args, device, 44)
    assert calls == [], f'Fault reached mutable training state: {calls}'


def test_production_cli_defaults_to_one_seed_and_91d_three_rf():
    args = build_parser().parse_args([])
    assert args.mode == 'single_gpu'
    assert args.seed == 44
    assert (args.obs_dim, args.cont_dim, args.disc_dim) == (91, 5, 8)
