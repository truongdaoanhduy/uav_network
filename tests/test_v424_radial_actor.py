import copy
import math
import pytest
import torch


def model(mapping, disc_dim=0):
    from baselines_clean.models_v424 import build_model_v424
    torch.manual_seed(44)
    return build_model_v424('matd3', xy_mapping=mapping, num_agents=2, obs_dim=12,
        cont_dim=5, disc_dim=disc_dim, hidden_dims=(8,8), device='cpu')


def test_radial_mapping_preserves_radial_gradient_without_changing_rf_heads():
    m = model('radial_tanh')
    final = m.actor.mlp.net[-1]
    with torch.no_grad():
        final.weight.zero_(); final.bias.copy_(torch.tensor([3.,3.,.2,-.4,.6]))
    obs = torch.zeros(1,2,12); obs[...,9] = 1
    raw, _ = m.actor(obs)
    action = m.adapter.apply_continuous(raw, torch.ones(1,2,dtype=torch.bool))
    radius = math.sqrt(18.)
    assert float(action[0,0,:2].norm().detach()) == pytest.approx(math.tanh(radius), abs=1.e-7)
    grad = torch.autograd.grad(action[0,0,:2].norm(), final.bias)[0]
    expected = (1.-math.tanh(radius)**2)*3./radius
    assert grad[:2].tolist() == pytest.approx([expected,expected], rel=1.e-3)
    torch.testing.assert_close(raw[0,0,2:], torch.tanh(final.bias[2:]))


def test_legacy_control_keeps_exact_weights_and_actions():
    from baselines_clean.models_v423 import build_model_v423
    torch.manual_seed(44)
    old = build_model_v423('matd3', num_agents=2, obs_dim=12, cont_dim=5,
        disc_dim=0, hidden_dims=(8,8), device='cpu')
    control = model('legacy_projected')
    obs = torch.randn(3,2,12); obs[...,9] = 1
    torch.testing.assert_close(old.act(obs, explore=False)[0],
                               control.act(obs, explore=False)[0], rtol=0, atol=0)
    assert all(a is b for a,b in zip(control.actor.parameters(), control._actor_params))


def test_radial_origin_has_finite_derivative_and_checkpoint_identity(tmp_path):
    m = model('radial_tanh')
    last = m.actor.mlp.net[-1]
    with torch.no_grad():last.weight.zero_();last.bias.zero_()
    obs = torch.zeros(1,2,12);obs[...,9] = 1
    xy = m.actor(obs)[0][0,0,:2]
    assert torch.isfinite(torch.autograd.grad(xy.sum(), last.bias)[0]).all()
    path = tmp_path/'radial.pt';m.save(path)
    other = model('legacy_projected')
    with pytest.raises(ValueError):other.load(path)


def test_batched_evaluation_keeps_each_checkpoints_mapping():
    from scripts.eval_pool4000.actors import install_batched_actors
    old = model('legacy_projected', 8); radial = model('radial_tanh', 8)
    for m in (old, radial):
        with torch.no_grad():
            m.actor.mlp.net[-1].weight.zero_()
            m.actor.mlp.net[-1].bias.fill_(3.)
    states = [copy.deepcopy(m.actor.state_dict()) for m in (old, radial)]
    template = model('legacy_projected', 8)
    install_batched_actors(template, states, 2)
    obs = torch.zeros(4,2,12);obs[...,9] = 1
    actions = template.act(obs, explore=False)[0]
    assert actions[0,0,:2].norm() == pytest.approx(1., abs=1.e-7)
    assert actions[2,0,:2].norm() == pytest.approx(math.tanh(math.sqrt(18.)), abs=1.e-7)


def test_checkpoint_cannot_silently_flip_declared_action_mapping(tmp_path):
    m = model('radial_tanh'); path = tmp_path/'actor.pt'; m.save(path)
    payload = torch.load(path, weights_only=False)
    payload['model_state_dict']['actor._radial_xy_v424'].fill_(False)
    torch.save(payload, path)
    with pytest.raises(ValueError):
        m.load(path)
