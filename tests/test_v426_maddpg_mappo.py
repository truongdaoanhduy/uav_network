"""Unit & end-to-end tests for V426 MADDPG and MAPPO baselines (4-algo parity)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _make_obs(b: int = 8, n: int = 6, o: int = 91, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn((b, n, o), generator=g, dtype=torch.float32) * 0.2
    obs[..., 9] = 1.0  # alive
    obs[..., -8:] = 0.0
    obs[..., -8] = 1.0  # SILENT always valid
    obs[..., -1] = 1.0  # GCS valid
    return obs


def _make_offpolicy_batch(b: int = 8, n: int = 6, o: int = 91, c: int = 5, d: int = 8):
    obs = _make_obs(b, n, o, seed=1)
    nxt = _make_obs(b, n, o, seed=2)
    return {
        "obs": obs,
        "next_obs": nxt,
        "act_cont": torch.tanh(torch.randn(b, n, c)),
        "act_disc": torch.zeros((b, n), dtype=torch.int64),
        "reward": torch.randn(b, dtype=torch.float32) * 10.0,
        "terminated": torch.zeros(b, dtype=torch.float32),
    }


def test_maddpg_single_critic_contract_bn_and_checkpoint(tmp_path: Path):
    from baselines_clean.models_v424 import build_model_v424
    from baselines_clean.health_diagnostics_v424 import HealthDiagnosticsV424

    m = build_model_v424("maddpg", device="cpu", num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=0.001, pre_tanh_reg=0.001)
    assert hasattr(m.critic, "q1") and not hasattr(m.critic, "q2")
    assert m.cfg.policy_delay == 1
    assert m.cfg.target_policy_noise == 0.0
    assert m.cfg.noise_clip == 0.0
    assert m.cfg.hidden_norm == "batchnorm"
    assert m.cfg.reward_scale == 0.001
    assert m.cfg.pre_tanh_reg == 0.001

    obs = _make_obs(4)
    before_bn = {k: v.clone() for k, v in m.actor.named_buffers() if "running_" in k}
    act_c, act_d = m.act(obs, explore=False)
    assert act_c.shape == (4, 6, 5) and act_d.shape == (4, 6)
    for k, v in m.actor.named_buffers():
        if "running_" in k:
            assert torch.equal(v, before_bn[k]), f"act() mutated BN buffer {k}"

    out = m.update(_make_offpolicy_batch(8))
    assert m.update_steps == 1
    assert bool(out["actor_updated"].item()) is True
    assert torch.isfinite(out["critic_loss"]) and torch.isfinite(out["actor_loss"])

    # Health diagnostics probe works with deterministic actor
    hd = HealthDiagnosticsV424(torch.device("cpu"))
    snap = hd.snapshot(m, obs)
    assert snap["policy_probe_xy_projection_rate"] == 0.0

    # Save & load checkpoint_v423 roundtrip
    ckpt = tmp_path / "maddpg.pt"
    m.save(ckpt)
    m2 = build_model_v424("maddpg", device="cpu", num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8, reward_scale=0.001, pre_tanh_reg=0.001)
    m2.load(ckpt, load_optimizers=True)
    assert m2.update_steps == 1
    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)


def test_gae_exact_boundaries_terminated_truncated_and_stagger():
    from baselines_clean.gae_warp_v426 import compute_gae_torch_v426, compute_gae_v426

    # T=4, E=1, A=1 hand-verified trajectory:
    # t=0: normal -> next_v = v[1]
    # t=1: truncated (stagger/timeout) -> next_v = boot[1], carry reset to 0
    # t=2: terminated -> next_v = 0, carry reset to 0
    # t=3: rollout boundary (not done) -> next_v = boot[3], carry = 0
    r = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[4.0]]])
    v = torch.tensor([[[0.5]], [[0.6]], [[0.7]], [[0.8]]])
    b = torch.tensor([[[9.0]], [[1.5]], [[9.0]], [[2.5]]])
    term = torch.tensor([[[0.0]], [[0.0]], [[1.0]], [[0.0]]])
    trunc = torch.tensor([[[0.0]], [[1.0]], [[0.0]], [[0.0]]])
    gamma, lam = 0.99, 0.95

    adv, ret = compute_gae_v426(r, v, b, term, trunc, gamma=gamma, gae_lambda=lam)
    adv_ref, ret_ref = compute_gae_torch_v426(r, v, b, term, trunc, gamma=gamma, gae_lambda=lam)
    assert torch.allclose(adv, adv_ref, atol=1e-6)
    assert torch.allclose(ret, ret_ref, atol=1e-6)

    exp_a3 = 4.0 + gamma * 2.5 - 0.8
    exp_a2 = 3.0 - 0.7
    exp_a1 = 2.0 + gamma * 1.5 - 0.6
    exp_a0 = (1.0 + gamma * 0.6 - 0.5) + gamma * lam * exp_a1
    expected = torch.tensor([[[exp_a0]], [[exp_a1]], [[exp_a2]], [[exp_a3]]])
    assert torch.allclose(adv, expected, atol=1e-5)
    assert torch.allclose(ret, expected + v, atol=1e-5)


def test_gae_warp_kernel_cpu_matches_pytorch_reference():
    import warp as wp
    from baselines_clean.gae_warp_v426 import _get_warp_gae_kernel, compute_gae_torch_v426

    g = torch.Generator().manual_seed(123)
    t, e, a = 50, 16, 6
    m = e * a
    r = torch.randn((t, e, a), generator=g, dtype=torch.float32)
    v = torch.randn((t, e, a), generator=g, dtype=torch.float32)
    b = torch.randn((t, e, a), generator=g, dtype=torch.float32)
    term = (torch.rand((t, e, a), generator=g) < 0.05).to(torch.float32)
    trunc = ((torch.rand((t, e, a), generator=g) < 0.10) & (term < 0.5)).to(torch.float32)

    adv_pt, ret_pt = compute_gae_torch_v426(r, v, b, term, trunc, gamma=0.99, gae_lambda=0.95)
    wp_mod, kernel = _get_warp_gae_kernel()
    adv_wp = torch.empty((t, m), dtype=torch.float32)
    ret_wp = torch.empty((t, m), dtype=torch.float32)
    wp_mod.launch(
        kernel,
        dim=m,
        inputs=[
            wp_mod.from_torch(r.contiguous().view(t, m), dtype=wp_mod.float32),
            wp_mod.from_torch(v.contiguous().view(t, m), dtype=wp_mod.float32),
            wp_mod.from_torch(b.contiguous().view(t, m), dtype=wp_mod.float32),
            wp_mod.from_torch(term.contiguous().view(t, m), dtype=wp_mod.float32),
            wp_mod.from_torch(trunc.contiguous().view(t, m), dtype=wp_mod.float32),
            wp_mod.from_torch(adv_wp, dtype=wp_mod.float32),
            wp_mod.from_torch(ret_wp, dtype=wp_mod.float32),
            t,
            0.99,
            0.95,
        ],
        device="cpu",
    )
    assert torch.allclose(adv_wp.view(t, e, a), adv_pt, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ret_wp.view(t, e, a), ret_pt, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp GPU GAE parity test")
def test_gae_warp_cuda_matches_pytorch_reference():
    from baselines_clean.gae_warp_v426 import compute_gae_torch_v426, compute_gae_v426

    g = torch.Generator(device="cuda").manual_seed(42)
    shape = (50, 64, 6)
    r = torch.randn(shape, generator=g, device="cuda", dtype=torch.float32)
    v = torch.randn(shape, generator=g, device="cuda", dtype=torch.float32)
    b = torch.randn(shape, generator=g, device="cuda", dtype=torch.float32)
    term = (torch.rand(shape, generator=g, device="cuda") < 0.05).to(torch.float32)
    trunc = ((torch.rand(shape, generator=g, device="cuda") < 0.10) & (term < 0.5)).to(torch.float32)

    adv_wp, ret_wp = compute_gae_v426(r, v, b, term, trunc, gamma=0.99, gae_lambda=0.95, use_warp=True)
    adv_pt, ret_pt = compute_gae_torch_v426(r, v, b, term, trunc, gamma=0.99, gae_lambda=0.95)
    assert torch.allclose(adv_wp, adv_pt, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ret_wp, ret_pt, atol=1e-5, rtol=1e-5)


def test_mappo_layernorm_ratio_parity_buffer_and_checkpoint(tmp_path: Path):
    from baselines_clean.models_v424 import build_model_v424
    from baselines_clean.mappo_buffer_v426 import OnPolicyRolloutBufferFP32

    with pytest.raises(ValueError, match="BatchNorm"):
        build_model_v424("mappo", device="cpu", hidden_norm="batchnorm")

    m = build_model_v424("mappo", device="cpu", rollout_steps=4, ppo_epochs=2, num_minibatches=2, reward_scale=0.001)
    assert m.cfg.hidden_norm == "layernorm"
    # Centralized V(s) takes 6*91=546 obs only, no actions
    first_linear = next(mod for mod in m.critic.modules() if isinstance(mod, torch.nn.Linear))
    assert first_linear.in_features == 6 * 91

    obs = _make_obs(4, seed=7)
    alive = m.adapter.get_alive_mask(obs)
    act_c, act_d, u_c, old_lp, val = m.act_with_info(obs, explore=True)
    new_lp, ent_c, ent_d, _ = m.evaluate_actions(obs, u_c, act_d, alive)
    ratio = torch.exp(new_lp - old_lp)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)
    assert torch.isfinite(ent_c).all() and torch.isfinite(ent_d).all()

    buf = OnPolicyRolloutBufferFP32(rollout_steps=4, num_envs=4, num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8, device="cpu")
    for t in range(4):
        obs_t = _make_obs(4, seed=10 + t)
        nxt_t = _make_obs(4, seed=20 + t)
        ac, ad, uc, lp, v = m.act_with_info(obs_t, explore=True)
        buf.add_step(
            obs=obs_t, u_cont=uc, act_cont=ac, act_disc=ad, old_log_prob=lp,
            values=v, bootstrap_values=m.evaluate_value(nxt_t),
            reward=torch.randn(4), terminated=torch.zeros(4), truncated=torch.zeros(4),
            alive=m.adapter.get_alive_mask(obs_t),
        )
    # Buffer checkpoint roundtrip
    buf_state = buf.state_dict()
    buf2 = OnPolicyRolloutBufferFP32(rollout_steps=4, num_envs=4, num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8, device="cpu")
    buf2.load_state_dict(buf_state)
    assert buf2.ptr == 4 and torch.equal(buf2.u_cont, buf.u_cont)

    metrics = m.update_from_rollout(buf, use_warp_gae=False)
    assert m.update_steps == 4  # 2 epochs * 2 minibatches
    for k, v in metrics.items():
        if v.is_floating_point():
            assert torch.isfinite(v), f"Non-finite MAPPO metric {k}"

    ckpt = tmp_path / "mappo.pt"
    m.save(ckpt)
    m2 = build_model_v424("mappo", device="cpu", rollout_steps=4, ppo_epochs=2, num_minibatches=2, reward_scale=0.001)
    m2.load(ckpt, load_optimizers=True)
    assert m2.update_steps == 4


@pytest.mark.parametrize("algo", ["maddpg", "mappo"])
def test_v426_smoke_train_resume_and_evaluate(algo: str, tmp_path: Path):
    ckpt_dir = tmp_path / f"{algo}_ckpt"
    eval_dir = tmp_path / f"{algo}_eval"

    # Phase 1: Train 6 outer steps + save full checkpoint
    r1 = subprocess.run(
        [
            sys.executable, "-m", "scripts.presets.selected_v424", "train",
            "--algo", algo, "--profile", "smoke", "--device", "cpu",
            "--async-eval-device", "none", "--seed", "44", "--outer-steps", "6",
            "--xy-mapping", "box_tanh", "--checkpoint-dir", str(ckpt_dir),
            "--save-full-checkpoint",
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert (ckpt_dir / "session.pt").is_file()
    assert (ckpt_dir / "complete_v424.json").is_file()

    # Phase 2: Resume to 10 outer steps
    resumed_dir = tmp_path / f"{algo}_ckpt_resumed"
    subprocess.run(
        [
            sys.executable, "-m", "scripts.presets.selected_v424", "train",
            "--algo", algo, "--profile", "smoke", "--device", "cpu",
            "--async-eval-device", "none", "--seed", "44", "--outer-steps", "10",
            "--xy-mapping", "box_tanh", "--checkpoint-dir", str(resumed_dir),
            "--resume-from", str(ckpt_dir / "session.pt"), "--save-full-checkpoint",
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert (resumed_dir / "actor_bank" / "manifest.json").is_file()
    rep = json.loads((resumed_dir / "complete_v424.json").read_text(encoding="utf8"))
    assert rep["vector_step"] == 10
    assert rep["total_updates"] > 0

    # Phase 3: Evaluate actor bank (tests BatchedActors vmap + worker_v424)
    subprocess.run(
        [
            sys.executable, "-m", "scripts.presets.selected_v424", "evaluate",
            "--algo", algo, "--profile", "smoke", "--device", "cpu",
            "--gpu-devices", "cpu", "--bank-dir", str(resumed_dir / "actor_bank"),
            "--output-dir", str(eval_dir),
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert (eval_dir / "best_validation.json").is_file()
    assert (eval_dir / "heldout_test.json").is_file()
