"""The same learned RF coordinate reaches execution, all Q paths and entropy."""
import pytest
import torch
from torch.nn.functional import one_hot
from tests.test_v60_algorithm_smoke import _config, _batch
from uav_network.algorithms.core.action_utils import valid_destinations
from uav_network.algorithms.core.factorized_candidate import masac_individual_q, masac_shared_q
from uav_network.algorithms.masac.learner import MASAC


@pytest.fixture
def model():
    torch.manual_seed(44)
    config = _config('masac')
    config.network.power_control = 'learned'
    return MASAC(config, 21, 126)


@pytest.mark.parametrize('path', ['one', 'all', 'shared', 'sparse', 'factor_one', 'factor_shared'])
def test_silent_and_send_q_equal_direct_critic_action(model, path):
    state = torch.randn(2, 126)
    n, k = model.num_uavs, model.destinations
    continuous = torch.zeros(2, n, 3)
    continuous[0, :, -1] = .73
    continuous[1, :, -1] = -1.
    joint = torch.cat((continuous, one_hot(torch.ones(2, n, dtype=torch.long), k)), -1)
    critic = model.critics[0]
    def score(route):
        candidate = joint.clone()
        candidate[:, 0, 3:] = one_hot(torch.full((2,), route), k)
        return torch.minimum(*critic(state, candidate))
    expected = torch.stack([score(route) for route in range(k)], -1)
    if path == 'one':
        actual = model._expected_q_full(critic, state, joint, continuous[:, 0], 0)
    elif path == 'all':
        actual = model._expected_q_all_full(model.critics, state, joint, continuous)[:, 0]
    elif path == 'shared':
        actual = model._expected_q_shared_all_full(critic, state, joint, continuous)[:, 0]
    elif path == 'sparse':
        actual = model._expected_q_shared_valid_routes(
            critic, state, joint, continuous, torch.ones(2, n, k, dtype=torch.bool))[:, 0]
    elif path == 'factor_one':
        actual = masac_individual_q(critic, state, joint, continuous[:, 0], 0)
    else:
        actual = masac_shared_q(critic, state, joint, continuous)[:, 0]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_silent_only_active_rf_entropy_in_sample_and_temperature(model):
    batch = _batch()
    batch['observation'][:, :, -model.destinations:] = 0.
    obs = torch.from_numpy(batch['observation'][:, 0])
    actor = model.actors[0]
    mask = valid_destinations(obs, model.destinations)
    torch.manual_seed(121)
    _, parts, _, _ = actor.sample(model._actor_input(obs, 0), False, mask, return_parts=True)
    torch.manual_seed(121)
    _, logp, probs, _ = model._sample(actor, obs)
    torch.testing.assert_close(probs[:, 0], torch.ones(len(obs)))
    torch.testing.assert_close(logp, parts.sum(-1))
    report = model.update_actor(batch)
    assert report['target_continuous_entropy'] == pytest.approx(model.config.masac.target_continuous_entropy)
