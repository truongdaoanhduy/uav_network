"""V399 verification suite: anti-saturation, deterministic C51, S2-01..S2-05, and Q1 LayerNorm."""
from __future__ import annotations

import copy
import sys
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Dict, Optional

import pytest
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
_ZX_SRC = _ROOT / "research" / "zhang_xue" / "src"
for _p in (str(_ROOT), str(_ZX_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines_clean.fast_matd3_simbav2_fp32 import (
    FastMATD3SimbaV2FP32,
    c51_categorical_projection,
)
from baselines_clean.flash_masac_dist_fp32 import (
    FlashMASACDistFP32,
    c51_soft_bellman_projection,
)
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32, MASACConfig
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32, MATD3Config
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter,
    build_agent,
    build_parser,
    configure_strict_fp32,
)
from baselines_clean.zero_drift_distributional_fp32 import (
    c51_categorical_projection_deterministic,
    project_active_cont_head_,
)


def _make_batch(
    bsz: int = 16,
    num_agents: int = 6,
    obs_dim: int = 90,
    cont_dim: int = 4,
    disc_dim: int = 8,
    alive_mask: Optional[torch.Tensor] = None,
    seed: int = 123,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    obs = torch.randn((bsz, num_agents, obs_dim), generator=g, dtype=torch.float32)
    next_obs = torch.randn((bsz, num_agents, obs_dim), generator=g, dtype=torch.float32)
    if alive_mask is None:
        alive = torch.ones((bsz, num_agents), dtype=torch.bool)
    else:
        alive = alive_mask.to(dtype=torch.bool, device="cpu").clone()
    obs[:, :, 9] = alive.to(dtype=torch.float32)
    next_obs[:, :, 9] = alive.to(dtype=torch.float32)
    act_cont = torch.empty((bsz, num_agents, cont_dim), dtype=torch.float32).uniform_(-0.9, 0.9, generator=g)
    act_disc = torch.randint(0, disc_dim, (bsz, num_agents), generator=g, dtype=torch.int64)
    reward = torch.randn((bsz,), generator=g, dtype=torch.float32) * 50.0
    terminated = torch.zeros((bsz,), dtype=torch.float32)
    valid_disc = torch.ones((bsz, num_agents, disc_dim), dtype=torch.bool)
    return {
        "obs": obs.to(device),
        "next_obs": next_obs.to(device),
        "act_cont": act_cont.to(device),
        "act_disc": act_disc.to(device),
        "reward": reward.to(device),
        "terminated": terminated.to(device),
        "alive_mask": alive.to(device),
        "next_alive_mask": alive.to(device),
        "valid_disc_mask": valid_disc.to(device),
        "next_valid_disc_mask": valid_disc.to(device),
    }


# ---------------------------------------------------------------------------
# (a) S2-01: One-hop relay guard in event_finish_v383.py
# ---------------------------------------------------------------------------
def test_s2_01_one_hop_relay_guard_source_and_behavior() -> None:
    """Verify S2-01 restores V365 one-hop visited guard in event_finish_v383.py."""
    ef_path = _ZX_SRC / "zhang_xue" / "gpu" / "kernels" / "event_finish_v383.py"
    text = ef_path.read_text()
    assert "one_hop_guard_active" in text, "S2-01 one_hop_guard_active guard missing in event_finish_v383.py"
    try:
        from tests.test_v365_optional_one_hop_power import (
            test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav,
        )
    except Exception as exc:
        pytest.skip(f"V365 test helper unavailable: {exc}")
    test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav()


# ---------------------------------------------------------------------------
# (b) S2-02: Frozen backoff resumption for route_mode != 2 in events_v67.py
# ---------------------------------------------------------------------------
def test_s2_02_frozen_backoff_resumption() -> None:
    """Verify S2-02 restores frozen backoff resumption when route_mode != 2."""
    ev_path = _ZX_SRC / "zhang_xue" / "gpu" / "kernels" / "events_v67.py"
    compact = ev_path.read_text().replace(" ", "")
    assert "same_owner=s.frozen[e,r]!=wp.uint8(0)" in compact, (
        "S2-02 frozen backoff else-branch missing in events_v67.py"
    )
    try:
        from tests.test_v93_simultaneous_mac import (
            test_equal_slot_both_radios_start_before_carrier_sense_changes,
        )
    except Exception as exc:
        pytest.skip(f"V93 test helper unavailable: {exc}")
    test_equal_slot_both_radios_start_before_carrier_sense_changes("cpu", True, False)
    test_equal_slot_both_radios_start_before_carrier_sense_changes("cpu", True, True)


# ---------------------------------------------------------------------------
# (c) S2-03: share_critic=False cross-agent loss independence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["fast_matd3_simbav2", "flash_masac_dist"])
def test_s2_03_independent_critic_no_cross_agent_coupling(algo: str) -> None:
    """Killing agents 1..5 must NOT alter agent 0's critic gradients when share_critic=False."""
    def _build():
        torch.manual_seed(77)
        if algo == "fast_matd3_simbav2":
            return FastMATD3SimbaV2FP32(
                share_param=False, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
                num_envs=8, use_obs_norm=False, use_reward_norm=False,
                deterministic_c51=True, policy_delay=100,
            )
        return FlashMASACDistFP32(
            share_param=False, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
            num_envs=8, use_obs_norm=False, use_reward_norm=False,
            deterministic_c51=True, critic_warmup_updates=100,
        )
    a1 = _build()
    a2 = _build()

    alive_all = torch.ones((16, 6), dtype=torch.bool)
    alive_only0 = torch.zeros((16, 6), dtype=torch.bool)
    alive_only0[:, 0] = True

    b_all = _make_batch(bsz=16, alive_mask=alive_all, seed=42)
    b_only0 = copy.deepcopy(b_all)
    b_only0["alive_mask"] = alive_only0.clone()
    # Keep next_obs/obs identical so target distributions for agent 0 are identical;
    # only the critic loss mask valid_agent differs for agents 1..5.

    torch.manual_seed(999)
    a1.update(b_all)
    torch.manual_seed(999)
    a2.update(b_only0)

    # Compare agent 0's critic weights after one step
    if algo == "fast_matd3_simbav2":
        w1 = a1.critic.q1.embedder.dense.weight[0]
        w2 = a2.critic.q1.embedder.dense.weight[0]
    else:
        # EnsembleFlashSACCritic has 2*N ensemble slices: agent 0 is slice 0 (Q1) and slice N (Q2)
        w1 = a1.critic.embedder.dense.weight[0]
        w2 = a2.critic.embedder.dense.weight[0]

    assert torch.allclose(w1, w2, atol=1e-5, rtol=1e-5), (
        f"S2-03 failed for {algo}: max diff = {(w1 - w2).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# (d) S2-04: _pending_critic_mask across policy_delay steps
# ---------------------------------------------------------------------------
def test_s2_04_pending_critic_mask_across_policy_delay() -> None:
    """Agent 0 active on step 1 and dead on step 2 must still update target critic at step 2."""
    torch.manual_seed(11)
    agent = FastMATD3SimbaV2FP32(
        share_param=False,
        device="cpu",
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        num_envs=8,
        policy_delay=2,
        tau=0.5,
        use_obs_norm=False,
        use_reward_norm=False,
        deterministic_c51=True,
    )
    init_t_q1 = agent.target_critic.q1.embedder.dense.weight.detach().clone()

    # Step 1: only agent 0 alive
    m1 = torch.zeros((16, 6), dtype=torch.bool)
    m1[:, 0] = True
    agent.update(_make_batch(bsz=16, alive_mask=m1, seed=1))
    assert bool(agent._pending_critic_mask[0]) is True
    assert bool(agent._pending_critic_mask[1]) is False

    # Step 2: only agent 2 alive (agent 0 dead on step 2, agent 1 dead on both steps)
    m2 = torch.zeros((16, 6), dtype=torch.bool)
    m2[:, 2] = True
    agent.update(_make_batch(bsz=16, alive_mask=m2, seed=2))

    # Pending mask must be cleared after delayed Polyak step
    assert not bool(agent._pending_critic_mask.any())

    after_t_q1 = agent.target_critic.q1.embedder.dense.weight.detach()
    delta0 = (after_t_q1[0] - init_t_q1[0]).abs().max().item()
    delta1 = (after_t_q1[1] - init_t_q1[1]).abs().max().item()
    delta2 = (after_t_q1[2] - init_t_q1[2]).abs().max().item()
    assert delta0 > 0.0, "Agent 0 target critic missed delayed Polyak update!"
    assert delta2 > 0.0, "Agent 2 target critic missed delayed Polyak update!"
    assert delta1 == 0.0, f"Permanently dead agent 1 drifted by {delta1}!"


# ---------------------------------------------------------------------------
# (e) S2-05: CPU World post-reset _read_obs() gate
# ---------------------------------------------------------------------------
def test_s2_05_cpu_world_skips_redundant_read_obs() -> None:
    """Verify S2-05 gate skips post-reset _read_obs() on CPU when done.any() is False."""
    import inspect

    src = inspect.getsource(WarpOneHopZeroSyncAdapter._step_impl)
    assert (
        'if self.device.type == "cuda" or bool(done.any()):' in src
        or 'if self.device.type == "cuda" or bool(done.detach().numpy().any()):' in src
    )
    assert "reset_obs = next_obs" in src


# ---------------------------------------------------------------------------
# (f) Deterministic C51 exact parity (< 1e-6) + torch.use_deterministic_algorithms(True)
# ---------------------------------------------------------------------------
def test_deterministic_c51_parity_and_strict_determinism() -> None:
    """Chunked bmm C51 matches scatter_add_ < 1e-6 and passes use_deterministic_algorithms(True)."""
    torch.manual_seed(2026)
    bsz, n_ag, num_atoms = 32, 6, 101
    v_min, v_max, gamma = -10.0, 10.0, 0.99
    support = torch.linspace(v_min, v_max, num_atoms, dtype=torch.float32)
    probs = torch.softmax(torch.randn(bsz, n_ag, num_atoms, dtype=torch.float32), dim=-1)
    rew = torch.randn(bsz, n_ag, dtype=torch.float32) * 3.0
    not_done = torch.randint(0, 2, (bsz, n_ag), dtype=torch.float32)
    ent = torch.randn(bsz, n_ag, dtype=torch.float32) * 0.5

    ref_std = c51_categorical_projection(
        probs, rew, not_done, support, gamma=gamma, v_min=v_min, v_max=v_max
    )
    det_std = c51_categorical_projection_deterministic(
        probs, rew, not_done, gamma, support, v_min, v_max, chunk_size=17
    )
    assert (ref_std - det_std).abs().max().item() < 1e-6
    assert torch.allclose(det_std.sum(dim=-1), torch.ones(bsz, n_ag), atol=1e-5)

    ref_soft = c51_soft_bellman_projection(
        probs, rew, not_done, ent, support, gamma=gamma, v_min=v_min, v_max=v_max
    )
    det_soft = c51_categorical_projection_deterministic(
        probs, rew, not_done, gamma, support, v_min, v_max, chunk_size=17, entropy_term=ent
    )
    assert (ref_soft - det_soft).abs().max().item() < 1e-6
    assert torch.allclose(det_soft.sum(dim=-1), torch.ones(bsz, n_ag), atol=1e-5)

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        configure_strict_fp32(deterministic=True)
        for share in (True, False):
            batch = _make_batch(bsz=16, seed=7)
            torch.manual_seed(55)
            f1 = FastMATD3SimbaV2FP32(
                share_param=share, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
                num_envs=8, deterministic_c51=True, actor_head_bound_max=2.5,
            )
            m1 = f1.update(batch)
            torch.manual_seed(55)
            f2 = FastMATD3SimbaV2FP32(
                share_param=share, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
                num_envs=8, deterministic_c51=True, actor_head_bound_max=2.5,
            )
            m2 = f2.update(batch)
            assert torch.equal(m1["critic_loss"], m2["critic_loss"])

            torch.manual_seed(66)
            s1 = FlashMASACDistFP32(
                share_param=share, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
                num_envs=8, deterministic_c51=True,
            )
            ms1 = s1.update(batch)
            torch.manual_seed(66)
            s2 = FlashMASACDistFP32(
                share_param=share, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
                num_envs=8, deterministic_c51=True,
            )
            ms2 = s2.update(batch)
            assert torch.equal(ms1["critic_loss"], ms2["critic_loss"])
            assert "actor_sat95" in ms1 and "actor_sat99" in ms1 and "actor_tanh_grad_mean" in ms1
    finally:
        torch.use_deterministic_algorithms(prev_det)


# ---------------------------------------------------------------------------
# (g) FastMATD3SimbaV2FP32 head bound R=2.5 holds sat99==0% over 400 updates
# ---------------------------------------------------------------------------
def test_fast_matd3_head_bound_zero_sat99_and_zero_drift(tmp_path: Path) -> None:
    """Verify preset='v399_stable', Cauchy-Schwarz head bound, discrete invariance, and 400 updates."""
    # 1. Verify discrete logits untouched & inactive agents zero-drift in project_active_cont_head_
    for share in (True, False):
        agent = FastMATD3SimbaV2FP32(
            preset="v399_stable", share_param=share, device="cpu",
            actor_hidden_dim=32, critic_hidden_dim=32, num_envs=8,
        )
        assert agent.cfg.actor_head_bound_max == 2.5
        assert agent.cfg.critic_warmup_updates == 100
        assert agent.cfg.small_head_init is True
        assert agent.cfg.deterministic_c51 is True

        with torch.no_grad():
            agent.actor.head.weight.mul_(500.0)
            agent.actor.head.bias.fill_(10.0)
        if share:
            disc_w_before = agent.actor.head.weight[agent.cont_dim:, :].detach().clone()
            disc_b_before = agent.actor.head.bias[agent.cont_dim:].detach().clone()
            act_cnt = project_active_cont_head_(
                agent.actor.head, agent.cont_dim, 2.5, active_mask=torch.tensor(True)
            )
            assert int(act_cnt.item()) == 1
            assert torch.equal(agent.actor.head.weight[agent.cont_dim:, :], disc_w_before)
            assert torch.equal(agent.actor.head.bias[agent.cont_dim:], disc_b_before)
            w_norm = torch.linalg.vector_norm(agent.actor.head.weight[: agent.cont_dim, :], dim=-1)
            b_abs = agent.actor.head.bias[: agent.cont_dim].abs()
            assert (w_norm + b_abs).max().item() <= 2.5 + 1e-5
        else:
            mask = torch.tensor([True, False, True, False, False, False], dtype=torch.bool)
            before_w = agent.actor.head.weight.detach().clone()
            before_b = agent.actor.head.bias.detach().clone()
            act_cnt = project_active_cont_head_(
                agent.actor.head, agent.cont_dim, 2.5, active_mask=mask
            )
            assert int(act_cnt.item()) == 2
            # Inactive agents 1, 3, 4, 5 have exact zero drift
            assert torch.equal(agent.actor.head.weight[~mask], before_w[~mask])
            assert torch.equal(agent.actor.head.bias[~mask], before_b[~mask])
            # Discrete channels untouched for ALL agents
            assert torch.equal(agent.actor.head.weight[:, :, agent.cont_dim:], before_w[:, :, agent.cont_dim:])
            assert torch.equal(agent.actor.head.bias[:, :, agent.cont_dim:], before_b[:, :, agent.cont_dim:])
            # Active agents satisfy ||w_i||_2 + |b_i| <= 2.5
            w_norm = torch.linalg.vector_norm(agent.actor.head.weight[mask, :, : agent.cont_dim], dim=1)
            b_abs = agent.actor.head.bias[mask, :, : agent.cont_dim].squeeze(1).abs()
            assert (w_norm + b_abs).max().item() <= 2.5 + 1e-5

    # 2. Verify critic_warmup_updates freezes actor weights & gumbel_tau
    w_agent = FastMATD3SimbaV2FP32(
        share_param=True, device="cpu", actor_hidden_dim=32, critic_hidden_dim=32,
        num_envs=8, critic_warmup_updates=4, policy_delay=2,
        actor_head_bound_max=2.5, deterministic_c51=True,
    )
    init_actor_w = w_agent.actor.head.weight.detach().clone()
    tau0 = w_agent.current_gumbel_tau
    b_warm = _make_batch(bsz=16, seed=9)
    for _ in range(4):
        w_agent.update(b_warm)
    assert torch.equal(w_agent.actor.head.weight, init_actor_w)
    assert w_agent.current_gumbel_tau == tau0

    # 3. 400-update stress test holding sat99 == 0.0% and max|z| <= 2.501
    torch.manual_seed(399)
    stress_agent = FastMATD3SimbaV2FP32(
        share_param=True,
        device="cpu",
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        num_envs=8,
        actor_lr=3e-3,  # aggressive LR to stress saturation
        critic_lr=3e-4,
        policy_delay=2,
        actor_head_bound_max=2.5,
        small_head_init=True,
        critic_warmup_updates=0,
        deterministic_c51=True,
        use_obs_norm=False,
        use_reward_norm=False,
    )
    batch = _make_batch(bsz=16, seed=399)
    measured_steps = 0
    for _ in range(400):
        metrics = stress_agent.update(batch)
        measured = bool(metrics["actor_diagnostics_measured"].item())
        assert measured == (metrics["actor_diagnostics_count"].item() > 0)
        assert metrics["actor_sat99"].item() == 0.0
        if measured:
            measured_steps += 1
            assert metrics["actor_tanh_grad_mean"].item() >= 0.025
        else:
            # Zero is an unmeasured placeholder on critic-only steps, not an
            # observation of a saturated actor or proof of zero saturation.
            assert metrics["actor_diagnostics_count"].item() == 0
            assert metrics["actor_tanh_grad_mean"].item() == 0.0
    assert measured_steps == 200  # policy_delay=2, warmup=0; no vacuous pass

    with torch.no_grad():
        _, _, pre_tanh = stress_agent.actor(batch["obs"], return_pre_tanh=True)
        assert pre_tanh.abs().max().item() <= 2.501

    # 4. Checkpoint save/load round-trip
    ckpt_path = tmp_path / "fast_v399.pt"
    stress_agent.save(ckpt_path)
    loaded = FastMATD3SimbaV2FP32(
        share_param=True,
        device="cpu",
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        num_envs=8,
        actor_lr=3e-3,
        critic_lr=3e-4,
        policy_delay=2,
        actor_head_bound_max=2.5,
        small_head_init=True,
        critic_warmup_updates=0,
        deterministic_c51=True,
        use_obs_norm=False,
        use_reward_norm=False,
    )
    loaded.load(ckpt_path)
    assert torch.equal(loaded.head_bound_activation_count, stress_agent.head_bound_activation_count)
    assert loaded.update_steps == stress_agent.update_steps


# ---------------------------------------------------------------------------
# (h) CanonicalMATD3FP32 & CanonicalMASACFP32 preset='q1_layernorm'
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["matd3", "masac"])
@pytest.mark.parametrize("share_param", [True, False])
def test_canonical_q1_layernorm_preset_zero_drift_and_ckpt(
    algo: str, share_param: bool, tmp_path: Path
) -> None:
    """Verify q1_layernorm preset (if landed by Agent A) for zero dead-agent drift and ckpt round-trip."""
    cfg_cls = MATD3Config if algo == "matd3" else MASACConfig
    field_names = {f.name for f in dc_fields(cfg_cls)}
    if "use_layer_norm" not in field_names:
        pytest.skip(f"{cfg_cls.__name__} does not yet expose use_layer_norm (Coding Agent A pending)")

    kwargs = dict(
        share_param=share_param,
        device="cpu",
        hidden_dims=(32, 32),
        use_layer_norm=True,
    )
    if "preset" in field_names:
        kwargs["preset"] = "q1_layernorm"
    if "critic_warmup_updates" in field_names:
        kwargs["critic_warmup_updates"] = 0

    cls = CanonicalMATD3FP32 if algo == "matd3" else CanonicalMASACFP32
    torch.manual_seed(88)
    agent = cls(**kwargs)

    # Mask out agent 1 completely -> must have zero parameter drift when share_param=False
    alive = torch.ones((16, 6), dtype=torch.bool)
    alive[:, 1] = False
    batch = _make_batch(bsz=16, alive_mask=alive, seed=88)

    before_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    metrics = agent.update(batch)
    if algo == "matd3":
        metrics = agent.update(batch)  # trigger delayed actor step

    # All returned metrics must be tensors (zero host sync)
    for k, v in metrics.items():
        assert isinstance(v, torch.Tensor), f"Metric {k} is not a Tensor: {type(v)}"

    if not share_param:
        for name, param in agent.actor.named_parameters():
            if param.shape[0] == 6:
                assert torch.equal(param.detach()[1], before_sd[f"actor.{name}"][1]), (
                    f"Inactive agent 1 drifted in {algo} actor.{name}"
                )

    # Checkpoint round-trip
    ckpt = tmp_path / f"{algo}_ln_{share_param}.pt"
    agent.save(ckpt)
    agent2 = cls(**kwargs)
    agent2.load(ckpt)
    for k, v in agent.state_dict().items():
        assert torch.equal(v, agent2.state_dict()[k]), f"Checkpoint mismatch on {k}"


def test_cli_v399_flags_parse_and_build_agent() -> None:
    """Verify new CLI flags in unified_e2e_train_eval_2xt4.py parse cleanly and wire build_agent."""
    parser = build_parser()
    args = parser.parse_args([
        "--algo", "fast_matd3_simbav2",
        "--deterministic",
        "--q1-preset", "v399_stable",
        "--actor-head-bound-max", "2.5",
        "--critic-warmup-updates", "50",
    ])
    assert args.deterministic is True
    assert args.q1_preset == "v399_stable"
    assert args.actor_head_bound_max == 2.5
    assert args.critic_warmup_updates == 50

    agent = build_agent(
        algo=args.algo,
        share_param=True,
        num_agents=6,
        obs_dim=90,
        cont_dim=4,
        disc_dim=8,
        device=torch.device("cpu"),
        seed=44,
        num_envs=8,
        deterministic=args.deterministic,
        q1_preset=args.q1_preset,
        actor_head_bound_max=args.actor_head_bound_max,
        critic_warmup_updates=args.critic_warmup_updates,
    )
    assert agent.cfg.deterministic_c51 is True
    assert agent.cfg.actor_head_bound_max == 2.5
    assert agent.cfg.critic_warmup_updates == 50
    assert agent.cfg.small_head_init is True


def test_build_agent_q1_layernorm_preserves_pre_tanh_l2_and_num_envs() -> None:
    """Verifier-2 regression: build_agent must not zero q1_layernorm pre_tanh_l2_weight or drop num_envs."""
    import torch
    from baselines_clean.unified_e2e_train_eval_2xt4 import build_agent

    a_matd3 = build_agent(
        algo="matd3",
        num_agents=6,
        obs_dim=82,
        cont_dim=4,
        disc_dim=6,
        share_param=False,
        device=torch.device("cpu"),
        seed=44,
        num_envs=8,
        q1_preset="q1_layernorm",
    )
    assert a_matd3.cfg.preset == "q1_layernorm"
    assert a_matd3.cfg.use_layer_norm is True
    assert abs(float(a_matd3.cfg.pre_tanh_l2_weight) - 1e-3) < 1e-9
    assert int(a_matd3.cfg.num_envs) == 8

    a_masac = build_agent(
        algo="masac",
        num_agents=6,
        obs_dim=82,
        cont_dim=4,
        disc_dim=6,
        share_param=False,
        device=torch.device("cpu"),
        seed=44,
        num_envs=8,
        q1_preset="q1_layernorm",
    )
    assert a_masac.cfg.preset == "q1_layernorm"
    assert a_masac.cfg.use_layer_norm is True
    assert int(a_masac.cfg.num_envs) == 8
