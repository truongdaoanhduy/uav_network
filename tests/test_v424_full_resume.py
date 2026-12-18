"""A real SIGTERM checkpoint must reproduce continuous V424 learning."""
import json
import os
import signal
import torch
import pytest


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_sigterm_resume_matches_continuous_weights_replay_world_and_progress(tmp_path, monkeypatch, algo):
    from scripts.presets.selected_v424 import main
    import baselines_clean.training_v424 as training
    reference = tmp_path/'continuous'; split = tmp_path/'split'
    def command(root):
        return ['train', '--algo', algo, '--profile', 'smoke', '--device', 'cpu',
                '--outer-steps', '16', '--checkpoint-dir', str(root), '--save-full-checkpoint']
    main(command(reference))
    factory = training.make_world_v424
    def stop_at_twelve(**kwargs):
        env = factory(**kwargs)
        original = env.step; ticks = [0]
        def step(*args, **kw):
            result = original(*args, **kw); ticks[0] += 1
            if ticks[0] == 12:
                os.kill(os.getpid(), signal.SIGTERM)
            return result
        env.step = step
        return env
    monkeypatch.setattr(training, 'make_world_v424', stop_at_twelve)
    main(command(split))
    assert (split/'interrupted_v424.json').is_file()
    monkeypatch.setattr(training, 'make_world_v424', factory)
    main(command(split) + ['--resume-from', str(split/'session.pt')])
    a = torch.load(reference/'session.pt', map_location='cpu', weights_only=False)
    b = torch.load(split/'session.pt', map_location='cpu', weights_only=False)
    for key in ('agent_state', 'replay_state', 'env_state', 'obs', 'step', 'total_updates'):
        equal(a[key], b[key])
    report_a = json.loads((reference/'complete_v424.json').read_text())
    report_b = json.loads((split/'complete_v424.json').read_text())
    assert report_a['completed_episodes'] == report_b['completed_episodes'] == 4
