import torch
from uav_baselines import run_world
from uav_baselines.replay import JointReplay


def test_evaluation_stops_counting_each_environment_at_its_first_done(monkeypatch):
    class UnequalEpisodes:
        def __init__(self, *args, **kwargs): self.t = 0
        def reset(self): return torch.zeros(2, 2, 1)
        def step(self, cont, disc, auto_reset=False):
            self.t += 1
            # Env 0 retains its terminal reward, as the real World does.
            done = torch.tensor([True, self.t >= 3])
            info = {k: torch.tensor([float(self.t), float(self.t)])
                    for k in ('coverage', 'aoi', 'gcs_offered', 'gcs_received')}
            return torch.zeros(2, 2, 1), torch.tensor([10., 1.]), done, done, done, info

    class Agent:
        def act(self, obs, deterministic=False): return torch.zeros(2, 2, 2), None
        def alive(self, obs): return torch.ones(obs.shape[:2], dtype=torch.bool)

    monkeypatch.setattr(run_world, 'measure', lambda agent, batch, seed: {
        'observed_environment_frames': len(batch['obs'])})
    result = run_world.evaluate(Agent(), UnequalEpisodes, 2, 5, 44)
    assert result['return_by_env'] == [10., 3.]
    assert result['mean_coverage'] == 2.  # Env 0 snapshot at step 1; env 1 at step 3.
    assert result['horizon_gcs_offered'] == 4.
    assert result['policy_diagnostics']['observed_environment_frames'] == 4


def test_replay_owns_terminal_observation_and_wraps_only_written_entries():
    ring = JointReplay(3, 44)
    terminal_obs = torch.tensor([[[10.]], [[20.]]])
    ring.add({'obs': torch.zeros_like(terminal_obs), 'next_obs': terminal_obs})
    terminal_obs.fill_(999.)  # Collector autoreset/storage reuse cannot change replay.
    assert set(ring.sample(100)['next_obs'].flatten().tolist()) == {10., 20.}
    ring.add({'obs': torch.ones(2, 1, 1), 'next_obs': torch.tensor([[[30.]], [[40.]]])})
    assert ring.size == 3
    assert set(ring.sample(100)['next_obs'].flatten().tolist()) == {20., 30., 40.}
