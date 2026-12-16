"""Historical compressed replay must fail before committing FP16 overflow."""
import pytest
import torch
from zhang_xue.learners.state_derived_replay import StateDerivedReplayBuffer


@pytest.mark.parametrize('bad',[70000.,float('nan'),float('inf')])
def test_state_derived_replay_rejects_unrepresentable_input_before_insertion(bad):
    replay=StateDerivedReplayBuffer(4,2,12,24,2,3,'cpu')
    obs=torch.zeros(1,2,12);obs[0,0,0]=bad
    with pytest.raises(ValueError,match='finite|FP16'):
        replay.add_batch(obs,obs.flatten(1),torch.zeros(1,2,2),torch.zeros(1,2,3),
            torch.zeros(1),obs,obs.flatten(1),torch.zeros(1),
            torch.ones(1,2,3,dtype=torch.bool),torch.ones(1,2,3,dtype=torch.bool))
    assert replay.ptr==replay.size==0
