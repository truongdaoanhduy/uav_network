import pytest
import torch


def model(mapping='box_tanh', disc_dim=0, algo='matd3'):
    from baselines_clean.models_v424 import build_model_v424
    torch.manual_seed(44)
    return build_model_v424(algo, xy_mapping=mapping, num_agents=2, obs_dim=12,
        cont_dim=5, disc_dim=disc_dim, hidden_dims=(8, 8), device='cpu')


def test_radial_and_legacy_projected_are_rejected_for_both_algos():
    from baselines_clean.models_v424 import build_model_v424
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    for bad in ('radial_tanh', 'legacy_projected'):
        with pytest.raises(ValueError):
            build_model_v424('matd3', xy_mapping=bad, device='cpu')
        with pytest.raises(ValueError):
            build_model_v424('masac', xy_mapping=bad, device='cpu')
    with pytest.raises(ValueError):
        build_model_v424('matd3', project_xy=True, device='cpu')
    with pytest.raises(ValueError):
        build_model_v424('masac', project_xy=True, device='cpu')
    with pytest.raises(ValueError):
        CanonicalMASACFP32(xy_geometry='radial_disk', device='cpu')
    with pytest.raises(ValueError):
        CanonicalMATD3FP32(xy_geometry='radial_disk', device='cpu')


def test_box_tanh_matd3_matches_v423_and_allows_unprojected_box_corners():
    from baselines_clean.models_v423 import build_model_v423
    torch.manual_seed(44)
    old = build_model_v423('matd3', num_agents=2, obs_dim=12, cont_dim=5,
        disc_dim=0, hidden_dims=(8, 8), device='cpu')
    control = model('box_tanh')
    assert control.cfg.xy_geometry == 'box' and control.cfg.project_xy is False
    assert control.adapter.project_xy is False
    obs = torch.randn(3, 2, 12); obs[..., 9] = 1
    torch.testing.assert_close(old.act(obs, explore=False)[0],
                               control.act(obs, explore=False)[0], rtol=0, atol=0)
    with torch.no_grad():
        control.actor.mlp.net[-1].weight.zero_()
        control.actor.mlp.net[-1].bias.fill_(5.0)
    corner, _ = control.act(obs, explore=False)
    assert float(corner[..., :2].norm(dim=-1).min()) > 1.35
    assert float(corner[..., :2].abs().max()) <= 1.0 + 1e-6
    assert all(a is b for a, b in zip(control.actor.parameters(), control._actor_params))


def test_masac_pure_box_tanh_exact_jacobian_and_updates():
    m = model('box_tanh', disc_dim=8, algo='masac')
    assert m.cfg.xy_geometry == 'box' and m.cfg.project_xy is False
    assert m.adapter.project_xy is False
    obs = torch.randn(4, 2, 12); obs[..., 9] = 1.0
    obs[..., -8:] = 1.0
    nxt = torch.randn(4, 2, 12); nxt[..., 9] = 1.0
    nxt[..., -8:] = 1.0
    with torch.no_grad():
        m.actor.mlp.net[-1].weight.zero_()
        m.actor.mlp.net[-1].bias[:2].fill_(5.0)
    cont, disc = m.act(obs, explore=False)
    assert float(cont[..., :2].norm(dim=-1).min()) > 1.35
    assert float(cont[..., :2].abs().max()) <= 1.0 + 1e-6
    batch = dict(obs=obs, next_obs=nxt, act_cont=cont, act_disc=disc,
                 reward=torch.zeros(4), terminated=torch.zeros(4))
    out = m.update(batch)
    assert all(torch.isfinite(v).all() for v in out.values())


def test_matd3_critic_polyak_zero_drift_on_empty_delayed_step():
    m = model('box_tanh', disc_dim=0, algo='matd3')
    obs = torch.randn(4, 2, 12); obs[..., 9] = 1.0
    nxt = torch.randn(4, 2, 12); nxt[..., 9] = 1.0
    valid_batch = dict(obs=obs, next_obs=nxt, act_cont=torch.zeros(4, 2, 5),
                       reward=torch.ones(4), terminated=torch.zeros(4))
    dead_obs = obs.clone(); dead_obs[..., 9] = 0.0
    empty_batch = dict(obs=dead_obs, next_obs=nxt, act_cont=torch.zeros(4, 2, 5),
                       reward=torch.zeros(4), terminated=torch.zeros(4))
    before = [p.detach().clone() for p in m.target_critic.parameters()]
    m.update(valid_batch)
    assert bool(m._critic_polyak_dirty.item()) is True
    m.update(empty_batch)
    assert bool(m._critic_polyak_dirty.item()) is True
    assert all(torch.equal(a, b) for a, b in zip(before, m.target_critic.parameters()))
    m.update(valid_batch)
    m.update(valid_batch)
    assert bool(m._critic_polyak_dirty.item()) is False
    assert any(not torch.equal(a, b) for a, b in zip(before, m.target_critic.parameters()))


def test_checkpoint_rejects_tampered_xy_mapping_config(tmp_path):
    m = model('box_tanh'); path = tmp_path / 'actor.pt'; m.save(path)
    payload = torch.load(path, weights_only=False)
    payload['config']['xy_mapping_v424'] = 'radial_tanh'
    torch.save(payload, path)
    with pytest.raises(ValueError):
        m.load(path)
