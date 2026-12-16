"""Malformed Top20 metadata must fail before touching a live bank."""
from copy import deepcopy
import pytest
from tests.test_v419_training_top20_bank import _bank, _Agent, _win
from baselines_clean.v419_top20_training import V419TrainingTop20


@pytest.mark.parametrize('fault', ['capacity', 'step', 'rank', 'filename', 'metadata'])
def test_malformed_top20_resume_preserves_every_existing_file(tmp_path, fault):
    actor, bank = _bank(tmp_path)
    bank.consider(_Agent(), step=25, updates=4, window=_win(25, 1))
    bank.consider(_Agent(), step=50, updates=8, window=_win(50, 2))
    state = deepcopy(bank.state_dict())
    if fault == 'capacity': state['manifest']['capacity'] = 21
    elif fault == 'step': state['manifest']['candidates'][0]['vector_step'] = 75
    elif fault == 'rank': state['manifest']['candidates'].reverse()
    elif fault == 'filename': state['manifest']['candidates'][0]['file'] = '../outside.pt'
    elif fault == 'metadata': state['manifest']['min_episodes'] = 99
    before = {p.relative_to(bank.root): p.read_bytes() for p in bank.root.rglob('*') if p.is_file()}
    with pytest.raises(ValueError):
        V419TrainingTop20(bank.root, actor_bank=actor, min_episodes=1,
                         restored_state=state, start_step=50)
    after = {p.relative_to(bank.root): p.read_bytes() for p in bank.root.rglob('*') if p.is_file()}
    assert before == after
