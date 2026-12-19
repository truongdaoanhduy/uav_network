"""Real CUDA training, interrupted recovery, actor validation and held-out rollout."""
import json
import os
import signal
import pytest
import torch
from tests.test_v424_full_resume import equal


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_cuda_full_session_resume_and_deferred_evaluation(tmp_path, monkeypatch, algo):
    from scripts.presets.selected_v424 import main
    import baselines_clean.training_v424 as training
    reference, split = tmp_path/'continuous', tmp_path/'split'
    def command(root):
        return ['train', '--algo', algo, '--profile', 'smoke', '--device', 'cuda:0',
                '--outer-steps', '16', '--checkpoint-dir', str(root), '--save-full-checkpoint']
    main(command(reference))
    factory = training.make_world_v424
    def stop_at_twelve(**kwargs):
        env = factory(**kwargs)
        original = env.step
        ticks = [0]
        def step(*args, **kw):
            result = original(*args, **kw)
            ticks[0] += 1
            if ticks[0] == 12:
                os.kill(os.getpid(), signal.SIGTERM)
            return result
        env.step = step
        return env
    monkeypatch.setattr(training, 'make_world_v424', stop_at_twelve)
    main(command(split))
    monkeypatch.setattr(training, 'make_world_v424', factory)
    main(command(split) + ['--resume-from', str(split/'session.pt')])
    a = torch.load(reference/'session.pt', map_location='cpu', weights_only=False)
    b = torch.load(split/'session.pt', map_location='cpu', weights_only=False)
    for key in ('agent_state', 'replay_state', 'env_state', 'obs', 'step', 'total_updates'):
        equal(a[key], b[key])
    output = tmp_path/'eval'
    main(['evaluate', '--algo', algo, '--profile', 'smoke', '--device', 'cuda:0',
          '--bank-dir', str(split/'actor_bank'), '--output-dir', str(output)])
    result = json.loads((output/'complete_v424.json').read_text())
    assert result['test_episodes'] == 8
    assert result['validation_snapshots'] == 5
    assert result['batchnorm_buffers_unchanged'] is True
