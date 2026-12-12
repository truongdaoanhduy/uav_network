"""Zero-width RF controls must match physically equivalent explicit fixed controls."""
import math

import pytest
import torch

from baselines_clean.matd3_benchmarl_fp32 import (
    CanonicalMATD3FP32, Neighbor82ActionAdapter,
)
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
from baselines_clean.flash_masac_dist_fp32 import FlashMASACDistFP32


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    from baselines_clean.unified_e2e_train_eval_2xt4 import configure_strict_fp32
    configure_strict_fp32()
    return torch.device(request.param)


def samples(device="cpu"):
    obs = torch.zeros(4, 2, 24)
    obs[..., 0] = 1
    obs[..., -8:] = 1
    batch = dict(obs=obs, next_obs=obs.clone(), act_cont=torch.zeros(4, 2, 4),
                act_disc=torch.zeros(4, 2, dtype=torch.uint8), reward=torch.zeros(4),
                terminated=torch.ones(4), truncated=torch.zeros(4),
                valid_mask=torch.ones(4, dtype=torch.bool))
    return {key: value.to(device) for key, value in batch.items()}


def make(algo, shared, fixed=None, geometry="box", device="cpu"):
    torch.manual_seed(397)
    common = dict(device=device, num_agents=2, obs_dim=24, cont_dim=4,
                  disc_dim=8, alive_obs_idx=0, share_param=shared,
                  p_min_w=.025, p_max_w=.1, power_cap_w=.025,
                  fixed_rf_power_w=fixed)
    if algo == "matd3":
        return CanonicalMATD3FP32(**common, hidden_dims=(16, 16),
                                 policy_delay=1, pre_tanh_l2_weight=.1)
    if algo == "masac":
        return CanonicalMASACFP32(**common, hidden_dims=(16, 16),
                                 xy_geometry=geometry)
    return FlashMASACDistFP32(**common, actor_hidden_dim=16, critic_hidden_dim=16,
                             actor_num_blocks=1, critic_num_blocks=1,
                             expansion=2, num_atoms=11, num_envs=4,
                             xy_geometry=geometry)


@pytest.mark.parametrize("fixed", [None, (.025, None), (None, .025)])
def test_constant_rf_action_has_zero_jacobian_and_is_not_learned(fixed, device):
    adapter = Neighbor82ActionAdapter(cont_dim=4, power_cap_w=.025,
                                     p_min_w=.025, p_max_w=.1,
                                     fixed_rf_power_w=fixed)
    raw = torch.tensor([[[.2, -.3, .4, -.5]]], device=device, requires_grad=True)
    out = adapter.apply_continuous(raw, torch.ones(1, 1, device=device, dtype=torch.bool))
    assert torch.equal(out[..., 2:], torch.full_like(out[..., 2:], -1.))
    out.sum().backward()
    assert torch.equal(raw.grad[..., 2:], torch.zeros_like(raw.grad[..., 2:]))
    assert adapter.learned_cont_mask == (True, True, False, False)


@pytest.mark.parametrize("cap", [.1, math.nextafter(.025, math.inf)])
def test_positive_rf_range_remains_learned_even_when_tiny(cap):
    adapter = Neighbor82ActionAdapter(cont_dim=4, power_cap_w=cap,
                                     p_min_w=.025, p_max_w=.1,
                                     fixed_rf_power_w=(None, .025))
    assert adapter.learned_cont_mask == (True, True, True, False)


@pytest.mark.parametrize("shared", [True, False])
def test_l2_excludes_zero_range_rf_from_penalty_and_gradient(shared, device):
    model = make("matd3", shared, device=device)
    with torch.no_grad():
        for p in model.actor.parameters():
            p.zero_()
        head = model.actor.mlp.net[-1]
        head.bias[..., :4].copy_(torch.tensor([2., 4., 10., 20.]))
        for p in model.critic.parameters():
            p.zero_()
        for p in model.target_critic.parameters():
            p.zero_()
    before = head.bias.detach().clone()
    result = model.update(samples(device))
    # Hand oracle: (2**2 + 4**2)/2 = 10; RF values 10 and 20 are irrelevant.
    assert result["pre_tanh_l2_penalty"].item() == pytest.approx(10.)
    assert torch.equal(head.bias.grad[..., 2:4], torch.zeros_like(head.bias.grad[..., 2:4]))
    assert torch.equal(head.bias[..., 2:4], before[..., 2:4])
    assert torch.all(head.bias[..., :2] < before[..., :2])


@pytest.mark.parametrize("algo", ["masac", "flash"])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("geometry", ["box", "radial_disk"])
def test_sac_entropy_matches_equivalent_explicit_fixed_rf(algo, shared, geometry, device):
    implicit = make(algo, shared, geometry=geometry, device=device)
    explicit = make(algo, shared, fixed=(.025, .025), geometry=geometry, device=device)
    b = samples(device)
    alive = implicit.adapter.get_alive_mask(b["obs"])
    torch.manual_seed(77)
    left = implicit._sample_policy(b["obs"], b["obs"], alive) if algo == "flash" else implicit._sample_policy(b["obs"], alive)
    torch.manual_seed(77)
    right = explicit._sample_policy(b["obs"], b["obs"], alive) if algo == "flash" else explicit._sample_policy(b["obs"], alive)
    assert torch.equal(left[0], right[0])  # physical actions are already identical
    assert torch.equal(left[1], right[1])  # their learned-space log density must agree
    assert implicit.target_entropy_c == explicit.target_entropy_c == -2.


@pytest.mark.parametrize("algo", ["matd3", "masac", "flash"])
@pytest.mark.parametrize("shared", [True, False])
def test_zero_range_and_explicit_fixed_have_identical_learner_updates(algo, shared, device):
    implicit = make(algo, shared, device=device)
    explicit = make(algo, shared, fixed=(.025, .025), device=device)
    for step in range(3):
        torch.manual_seed(700 + step)
        left = implicit.update(samples(device))
        torch.manual_seed(700 + step)
        right = explicit.update(samples(device))
        for name in left:
            assert torch.equal(left[name], right[name]), (step, name)
        for name, value in implicit.state_dict().items():
            assert torch.equal(value, explicit.state_dict()[name]), (step, name)
