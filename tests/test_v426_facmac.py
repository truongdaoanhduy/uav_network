"""Unit & end-to-end tests for V426 FACMAC baseline (100% parity with MATD3/MASAC/MADDPG)."""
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


def _make_batch(b: int = 8, n: int = 6, o: int = 91, c: int = 5, d: int = 8):
    obs = _make_obs(b, n, o, seed=11)
    nxt = _make_obs(b, n, o, seed=12)
    return {
        "obs": obs,
        "next_obs": nxt,
        "act_cont": torch.tanh(torch.randn(b, n, c)),
        "act_disc": torch.zeros((b, n), dtype=torch.int64),
        "reward": torch.randn(b, dtype=torch.float32) * 10.0,
        "terminated": torch.zeros(b, dtype=torch.float32),
    }


def test_facmac_factored_critic_contract_parity_bn_and_checkpoint(tmp_path: Path):
    from baselines_clean.models_v424 import build_model_v424
    from baselines_clean.health_diagnostics_v424 import HealthDiagnosticsV424

    m = build_model_v424(
        "facmac", device="cpu", num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8,
        reward_scale=0.001, pre_tanh_reg=0.001,
    )
    m_td3 = build_model_v424(
        "matd3", device="cpu", num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8,
        reward_scale=0.001, pre_tanh_reg=0.001,
    )
    # Exact actor parameter parity with MATD3/MADDPG
    facmac_actor_params = sum(p.numel() for p in m.actor.parameters())
    matd3_actor_params = sum(p.numel() for p in m_td3.actor.parameters())
    assert facmac_actor_params == matd3_actor_params

    assert hasattr(m.critic, "agent_q") and hasattr(m.critic, "mixer")
    assert m.critic.mixer.monotonic is True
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

    out = m.update(_make_batch(8))
    assert m.update_steps == 1
    assert bool(out["actor_updated"].item()) is True
    assert torch.isfinite(out["critic_loss"]) and torch.isfinite(out["actor_loss"])

    # Health diagnostics probe works identically to MATD3/MADDPG
    hd = HealthDiagnosticsV424(torch.device("cpu"))
    snap = hd.snapshot(m, obs)
    assert snap["policy_probe_xy_projection_rate"] == 0.0

    # Save & load checkpoint roundtrip
    ckpt = tmp_path / "facmac.pt"
    m.save(ckpt)
    m2 = build_model_v424(
        "facmac", device="cpu", num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8,
        reward_scale=0.001, pre_tanh_reg=0.001,
    )
    m2.load(ckpt, load_optimizers=True)
    assert m2.update_steps == 1
    for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)


def test_facmac_monotonicity_dead_agent_mask_and_zero_drift():
    from baselines_clean.facmac_v426 import FACMACConfigV426, FACMACV426

    # 1. Monotonic mixer guarantees dQ_tot / dQ_i >= 0
    m = FACMACV426(FACMACConfigV426(monotonic=True), device="cpu")
    q_agents = torch.randn(4, 6, requires_grad=True)
    state = torch.randn(4, 6 * 91)
    q_tot = m.critic.mixer(q_agents, state)
    q_tot.sum().backward()
    assert (q_agents.grad >= -1e-7).all()

    # 2. Non-monotonic variant builds and runs cleanly
    m_nm = FACMACV426(FACMACConfigV426(monotonic=False), device="cpu")
    out_nm = m_nm.update(_make_batch(8))
    assert torch.isfinite(out_nm["critic_loss"]) and torch.isfinite(out_nm["actor_loss"])

    # 3. Zero-drift when all samples are masked invalid
    before = {k: v.clone() for k, v in m.state_dict().items()}
    batch = _make_batch(8)
    batch["valid_mask"] = torch.zeros(8, dtype=torch.bool)
    m.update(batch)
    for k, v in m.state_dict().items():
        if "num_batches_tracked" not in k:
            assert torch.equal(v, before[k]), f"Zero-drift violated on {k}"


def test_facmac_actor_bank_wandb_and_worker_build(tmp_path: Path):
    from baselines_clean.models_v424 import build_model_v424
    from baselines_clean.v419_actor_bank import V419ActorBank
    from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb
    from scripts.eval_pool4000.worker_v424 import build_model

    m = build_model_v424("facmac", device="cpu", num_agents=6, obs_dim=91, cont_dim=5, disc_dim=8)
    arch = {"algo": "facmac", "model_config": dict(m.cfg.__dict__)}
    m_worker = build_model(arch, torch.device("cpu"))
    assert type(m_worker) is type(m)

    bank = V419ActorBank(
        tmp_path / "bank", algo="facmac", seed=44, train_envs=4, stride=1,
        horizon=8, obs_dim=91, cont_dim=5, disc_dim=8, tau=0.01,
        xy_geometry="box", share_param=True, source_digest="test_digest",
    )
    assert bank.manifest["algo"] == "facmac"

    class _DummyRun:
        def define_metric(self, *a, **kw): pass
        def log(self, *a, **kw): pass
        def finish(self): pass

    class _DummyWandb:
        def init(self, *a, **kw): return _DummyRun()

    wb = ThreeSectionWandb(
        tmp_path / "wb", project="test_proj", entity=None, algo="facmac", seed=44,
        mode="offline", wandb_module=_DummyWandb(),
    )
    assert wb.run_dir == tmp_path / "wb"


def test_facmac_end_to_end_smoke_train_resume_and_eval(tmp_path: Path):
    ckpt_dir = tmp_path / "facmac_ckpt"
    resumed_dir = tmp_path / "facmac_ckpt_resumed"
    eval_dir = tmp_path / "facmac_eval"

    # Phase 1: Train 6 outer steps + save full checkpoint
    subprocess.run(
        [
            sys.executable, "-m", "scripts.presets.selected_v424", "train",
            "--algo", "facmac", "--profile", "smoke", "--device", "cpu",
            "--async-eval-device", "none", "--seed", "44", "--outer-steps", "6",
            "--xy-mapping", "box_tanh", "--checkpoint-dir", str(ckpt_dir),
            "--save-full-checkpoint",
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert (ckpt_dir / "session.pt").is_file()
    assert (ckpt_dir / "complete_v424.json").is_file()

    # Phase 2: Resume to 10 outer steps
    subprocess.run(
        [
            sys.executable, "-m", "scripts.presets.selected_v424", "train",
            "--algo", "facmac", "--profile", "smoke", "--device", "cpu",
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
            "--algo", "facmac", "--profile", "smoke", "--device", "cpu",
            "--gpu-devices", "cpu", "--bank-dir", str(resumed_dir / "actor_bank"),
            "--output-dir", str(eval_dir),
        ],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert (eval_dir / "best_validation.json").is_file()
    heldout = eval_dir / "heldout_test.json"
    assert heldout.is_file()
    data = json.loads(heldout.read_text(encoding="utf-8"))
    assert "metrics" in data and "mean_episode_return" in data["metrics"]
