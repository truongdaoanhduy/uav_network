"""Hybrid categorical ST relaxation must evaluate Q on executable one-hot routes."""
import torch
from uav_network.algorithms.matd3.learner import MATD3
from tests.test_v60_algorithm_smoke import _config, _batch


def test_masked_fp16_st_sample_is_one_hot_with_finite_gradient():
    torch.manual_seed(44)
    probs = torch.tensor([[0.25, 0.0, 0.75], [0.0, 1.0, 0.0]],
                         dtype=torch.float16, requires_grad=True)
    choices = MATD3._relaxed_destination(probs)
    assert choices.dtype == torch.float32
    assert torch.all((choices == 0.0) | (choices == 1.0))
    torch.testing.assert_close(choices.sum(-1), torch.ones(2))
    assert choices[0, 1] == 0.0 and choices[1, 1] == 1.0
    (choices[0] * torch.tensor([1., -2., 3.])).sum().backward()
    assert torch.isfinite(probs.grad).all()
    assert probs.grad.abs().sum() > 0


def test_critic_target_categorical_input_is_a_true_one_hot_action():
    torch.set_num_threads(1)
    torch.manual_seed(44)
    m = MATD3(_config('matd3'), 21, 126)
    with torch.no_grad():
        a = m.target_actions(torch.from_numpy(_batch()['next_observation']))
    disc = a[..., m.continuous_dim:]
    assert torch.all((disc == 0.0) | (disc == 1.0))
    torch.testing.assert_close(disc.sum(-1), torch.ones_like(disc[..., 0]))
