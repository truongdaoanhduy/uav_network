import pytest
import torch


def model(mapping='legacy_projected', disc_dim=0, algo='matd3'):
    from baselines_clean.models_v424 import build_model_v424
    torch.manual_seed(44)
    return build_model_v424(algo, xy_mapping=mapping, num_agents=2, obs_dim=12,
        cont_dim=5, disc_dim=disc_dim, hidden_dims=(8, 8), device='cpu')


def test_radial_tanh_and_radial_disk_are_rejected_for_both_algos():
    from baselines_clean.models_v424 import build_model_v424
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    with pytest.raises(ValueError):
        build_model_v424('matd3', xy_mapping='radial_tanh', device='cpu')
    with pytest.raises(ValueError):
        build_model_v424('masac', xy_mapping='radial_tanh', device='cpu')
    with pytest.raises(ValueError):
        CanonicalMASACFP32(xy_geometry='radial_disk', device='cpu')
    with pytest.raises(ValueError):
        CanonicalMATD3FP32(xy_geometry='radial_disk', device='cpu')


def test_legacy_control_keeps_exact_weights_and_actions():
    from baselines_clean.models_v423 import build_model_v423
    torch.manual_seed(44)
    old = build_model_v423('matd3', num_agents=2, obs_dim=12, cont_dim=5,
        disc_dim=0, hidden_dims=(8, 8), device='cpu')
    control = model('legacy_projected')
    obs = torch.randn(3, 2, 12); obs[..., 9] = 1
    torch.testing.assert_close(old.act(obs, explore=False)[0],
                               control.act(obs, explore=False)[0], rtol=0, atol=0)
    assert all(a is b for a, b in zip(control.actor.parameters(), control._actor_params))


def test_masac_box_tanh_with_xy_projection_bounds_disk_and_updates():
    m = model('legacy_projected', disc_dim=8, algo='masac')
    assert m.cfg.xy_geometry == 'box' and m.cfg.project_xy is True
    assert m.adapter.project_xy is True
    obs = torch.randn(4, 2, 12); obs[..., 9] = 1.0
    obs[..., -8:] = 1.0
    nxt = torch.randn(4, 2, 12); nxt[..., 9] = 1.0
    nxt[..., -8:] = 1.0
    cont, disc = m.act(obs, explore=False)
    assert float(cont[..., :2].norm(dim=-1).max()) <= 1.0 + 1e-6
    batch = dict(obs=obs, next_obs=nxt, act_cont=cont, act_disc=disc,
                 reward=torch.zeros(4), terminated=torch.zeros(4))
    out = m.update(batch)
    assert all(torch.isfinite(v).all() for v in out.values())


def test_checkpoint_rejects_tampered_xy_mapping_config(tmp_path):
    m = model('legacy_projected'); path = tmp_path / 'actor.pt'; m.save(path)
    payload = torch.load(path, weights_only=False)
    payload['config']['xy_mapping_v424'] = 'radial_tanh'
    torch.save(payload, path)
    with pytest.raises(ValueError):
        m.load(path)
