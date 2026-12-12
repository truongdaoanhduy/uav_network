"""Independent math and invariance contracts for the reference ablations."""
import pytest
import torch
from audit.v397_followup.measure_causal_v397 import CausalMATD3Trial, critic_comparison, gradient_pressure
from audit.v397_followup.torchrl_safetanh_reference import safetanh_noeps
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32


@pytest.fixture(autouse=True)
def reset_trial_flags():
    CausalMATD3Trial.use_safe_tanh = CausalMATD3Trial.use_counterfactual = False
    yield
    CausalMATD3Trial.use_safe_tanh = CausalMATD3Trial.use_counterfactual = False


def make(cls):
    return cls(device='cpu', num_agents=2, obs_dim=12, disc_dim=2,
        cont_dim=4, hidden_dims=(16, 16), p_min_w=.025, p_max_w=.1, power_cap_w=.1)


def batch():
    generator = torch.Generator().manual_seed(224)
    obs = torch.randn(8, 2, 12, generator=generator)
    obs[..., 9] = 1
    obs[..., -2:] = 1
    return dict(obs=obs, next_obs=obs + 0., act_cont=torch.zeros(8, 2, 4),
        act_disc=torch.zeros(8, 2, dtype=torch.uint8), reward=torch.ones(8),
        terminated=torch.zeros(8), truncated=torch.zeros(8), valid_mask=torch.ones(8, dtype=torch.bool))


def test_safe_tanh_prevents_exact_boundary_but_not_near_boundary_saturation():
    z = torch.tensor([-100., -3., 0., 3., 100.], requires_grad=True)
    a = safetanh_noeps(z)
    a.sum().backward()
    assert (a.abs() < 1).all()
    assert (a[[0, 1, 3, 4]].abs() > .99).all()
    assert (z.grad > 0).all()
    assert z.grad[0] < 3e-6 and z.grad[-1] < 3e-6
    raw = z.detach().clone().requires_grad_(True)
    raw.tanh().sum().backward()
    assert raw.grad[0] == 0 and raw.grad[-1] == 0


def test_safe_tanh_matches_analytic_interior_gradient():
    z = torch.tensor([-.8, -.2, 0., .4, .9], requires_grad=True)
    a = safetanh_noeps(z)
    a.sum().backward()
    assert torch.equal(a, z.detach().tanh())
    assert torch.allclose(z.grad, 1 / z.detach().cosh().square(), rtol=1e-6, atol=1e-7)


def test_no_override_preserves_updates_and_diagnostics_preserve_rng():
    torch.manual_seed(44)
    baseline = make(CanonicalMATD3FP32)
    torch.manual_seed(44)
    trial = make(CausalMATD3Trial)
    data = batch()
    before = torch.get_rng_state().clone()
    diag = critic_comparison(trial, data)
    assert torch.equal(before, torch.get_rng_state())
    assert diag['true_overestimation_measured'] is False
    for step in range(4):
        torch.manual_seed(60 + step)
        expected = baseline.update(data)
        torch.manual_seed(60 + step)
        actual = trial.update(data)
        assert all(torch.equal(actual[k], expected[k]) for k in actual)
    assert all(torch.equal(x, y) for x, y in zip(baseline.parameters(), trial.parameters()))


def test_safe_actor_and_target_apply_reference_without_breaking_dead_mask():
    CausalMATD3Trial.use_safe_tanh = True
    agent = make(CausalMATD3Trial)
    with torch.no_grad():
        for actor in (agent.actor, agent.target_actor):
            actor.mlp.net[-1].weight.zero_()
            actor.mlp.net[-1].bias[:4].fill_(100.)
    obs = batch()['obs']
    for actor in (agent.actor, agent.target_actor):
        a, _, z = actor(obs, return_pre_tanh=True)
        assert (a.abs() < 1).all() and (a > .99).all()
        assert (z == 100).all()
    obs[:, 0, 9] = 0
    cont, disc = agent.act(obs, explore=False)
    assert torch.equal(cont[:, 0, :2], torch.zeros_like(cont[:, 0, :2]))
    assert torch.equal(cont[:, 0, 2:], -torch.ones_like(cont[:, 0, 2:]))
    assert (disc[:, 0] == 0).all()


def test_counterfactual_reuses_explicit_existing_configuration():
    CausalMATD3Trial.use_counterfactual = True
    agent = make(CausalMATD3Trial)
    assert agent.cfg.counterfactual_actor is True
    for _ in range(2):
        result = agent.update(batch())
    assert all(torch.isfinite(x) for x in result.values())


def test_safe_trial_rejects_incompatible_production_checkpoint(tmp_path):
    CausalMATD3Trial.use_safe_tanh = True
    agent = make(CausalMATD3Trial)
    CausalMATD3Trial.use_safe_tanh = False  # the harness resets factory defaults on exit
    with pytest.raises(RuntimeError, match='checkpoint'):
        agent.save(tmp_path / 'safe.pt')


@pytest.mark.parametrize('weight', [0., .3])
@pytest.mark.parametrize('direction', [-1., 1.])
def test_gradient_probe_separates_known_q_direction_from_regularizer(weight, direction):
    agent = make(CausalMATD3Trial)
    agent.cfg.pre_tanh_l2_weight = weight
    data = batch()
    raw = torch.ones(16, 6, requires_grad=True)
    cont = raw[:, :4].reshape(8, 2, 4).tanh()
    cont.retain_grad()
    loss = direction * cont.sum() + weight * raw[:, :4].square().mean()
    loss.backward()
    metrics = gradient_pressure(agent, data, raw, cont)
    assert metrics['active_values'] == 64
    assert metrics['outward_q_gradient_pct_all_active'] == (100. if direction < 0 else 0.)
    assert metrics['dloss_da_mean_abs'] == 1.
    assert metrics['chain_rule_max_abs_error'] < 1e-7
    assert metrics['dloss_dz_regularizer_mean_abs'] == pytest.approx(2 * weight / 64)
    assert metrics['gradient_direction_is_true_action_value_proof'] is False
