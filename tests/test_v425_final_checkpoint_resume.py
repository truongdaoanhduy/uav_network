"""A completed session can continue in a fork without mutating its final banks."""
import json
import pytest
import torch
from tests.test_v424_full_resume import equal
from tests.test_v424_resume_output_forks import hashes


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_completed_checkpoint_resume_matches_continuous_training(tmp_path, device, algo):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    from scripts.presets.selected_v424 import main
    source, fork, reference = (tmp_path/name for name in ('source', 'fork', 'reference'))
    def command(root, steps):
        return ['train', '--algo', algo, '--profile', 'smoke', '--device', device,
                '--outer-steps', str(steps), '--checkpoint-dir', str(root),
                '--save-full-checkpoint']
    main(command(source, 8))
    before = hashes(source)
    main(command(fork, 16) + ['--resume-from', str(source/'session.pt')])
    assert hashes(source) == before
    main(command(reference, 16))
    a = torch.load(reference/'session.pt', map_location='cpu', weights_only=False)
    b = torch.load(fork/'session.pt', map_location='cpu', weights_only=False)
    for key in ('agent_state', 'replay_state', 'env_state', 'obs', 'step', 'total_updates'):
        equal(a[key], b[key])
    bank = json.loads((fork/'top20_bank/manifest.json').read_text())
    assert bank['complete'] and bank['final_step'] == 16


@pytest.mark.parametrize('final_step', [7, 9])
def test_finalized_top20_from_a_different_step_is_rejected(final_step):
    from baselines_clean.session_resume_v424 import resume_top20_state_v424
    from baselines_clean.top20_preflight_v420 import SCHEMA
    meta = dict(schema=SCHEMA, capacity=20, min_episodes=1)
    manifest = dict(meta, complete=True, final_step=final_step,
                    last_considered_step=6, candidates=[])
    state = dict(schema=SCHEMA, meta=meta, manifest=manifest, files={})
    with pytest.raises(ValueError, match='step mismatch'):
        resume_top20_state_v424(state, step=8, expected_meta=meta)
    assert state['manifest']['complete'] is True
