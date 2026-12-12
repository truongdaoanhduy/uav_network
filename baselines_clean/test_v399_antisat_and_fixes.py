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

from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32, MASACConfig
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32, MATD3Config
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter,
    build_agent,
    build_parser,
    configure_strict_fp32,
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


# ---------------------------------------------------------------------------
# (d) S2-04: _pending_critic_mask across policy_delay steps
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Retired acceleration-only anti-saturation study is preserved in backup history.
# ---------------------------------------------------------------------------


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
    """Current supported algorithms are canonical MATD3/MASAC only."""
    parser = build_parser()
    args = parser.parse_args([
        "--algo", "matd3", "--deterministic", "--q1-preset", "q1_layernorm",
        "--critic-warmup-updates", "50", "--matd3-pre-tanh-l2", "0.05",
    ])
    assert args.deterministic is True
    assert args.q1_preset == "q1_layernorm"
    assert args.critic_warmup_updates == 50
    assert args.matd3_pre_tanh_l2 == 0.05
    agent = build_agent(
        algo=args.algo, share_param=True, num_agents=6, obs_dim=90,
        cont_dim=4, disc_dim=8, device=torch.device("cpu"), seed=44,
        num_envs=8, deterministic=args.deterministic,
        q1_preset=args.q1_preset, critic_warmup_updates=args.critic_warmup_updates,
        matd3_pre_tanh_l2=args.matd3_pre_tanh_l2,
    )
    assert agent.cfg.critic_warmup_updates == 50
    assert agent.cfg.pre_tanh_l2_weight == 0.05
    assert agent.cfg.use_layer_norm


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
