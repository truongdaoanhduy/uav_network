"""V214 opt-in READ-ONLY diagnostic of critic action gradients and 2-stage Warp shield.

Measures live Q1/Q2 derivatives w.r.t. 2-D action, not parameter gradients.
Does not call optimizer.step, alter parameters, sample replay, or consume RNG.
The baseline learner and V157 scenario remain byte-identical.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch


GRAD_SNAPSHOTS = frozenset((0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 320, 384, 448))
WORLD_SNAPSHOTS = frozenset((1, 64, 127, 128, 130, 160, 200, 239, 240, 500, 900, 1000))


def _num(x: torch.Tensor) -> float:
    return float(x.detach().float().mean().item())


def critic_action_probe(learner, batch: dict, *, n_samples: int = 64) -> dict:
    """Mirror actual MATD3 per-agent counterfactual Q1 input.

    For every agent, keep other agents' actions as sampled from REPLAY, replace
    its own action with the deterministic current policy action, and differentiate
    Q(s, (a_replay_-i, a_policy_i)) with respect to a_policy_i.
    Q2 is diagnostic only; canonical MATD3 actor still uses Q1.
    """
    dev = learner.device
    with torch.no_grad():
        obs = torch.as_tensor(batch["observation"][:n_samples], device=dev, dtype=torch.float32)
        state = torch.as_tensor(batch["state"][:n_samples], device=dev, dtype=torch.float32)
        actions = torch.as_tensor(batch["continuous"][:n_samples], device=dev, dtype=torch.float32)
    if obs.ndim != 3 or actions.shape != (obs.shape[0], learner.num_uavs, 2):
        raise ValueError(f"Wrong replay shapes {tuple(obs.shape)} {tuple(actions.shape)}")
    if state.shape != (obs.shape[0], learner.state_dim):
        raise ValueError(f"Wrong state shape {tuple(state.shape)}")
    if any(t.dtype != torch.float32 for t in (obs, state, actions)):
        raise ValueError("FP32 required")
    rows = []
    for i in range(learner.num_uavs):
        with torch.no_grad():
            z = learner.actors[i](obs[:, i, :])
            if learner.algorithm == "masac":
                z = z[..., :2]  # deterministic mean for SAC diagnostic only
            ai = torch.tanh(z)
        leaf = ai.detach().clone().requires_grad_(True)
        joint = torch.cat((actions[:, :i], leaf.unsqueeze(1), actions[:, i + 1:]), dim=1)
        inp = torch.cat((state, joint.reshape(len(state), -1)), dim=-1)
        q1 = learner.critics_q1[i](inp).squeeze(-1)
        q2 = learner.critics_q2[i](inp).squeeze(-1)
        d1 = torch.autograd.grad(q1.sum(), leaf, retain_graph=True)[0]
        d2 = torch.autograd.grad(q2.sum(), leaf)[0]
        with torch.no_grad():
            tanh_jac = 1.0 - ai.square()
            q_logit_force = d1 * tanh_jac
            norm = torch.linalg.vector_norm(ai, dim=-1, keepdim=True)
            is_disk = norm.squeeze(-1) > 1.0
            clip_ai = ai / norm.clamp_min(1.0)
            project_joint = torch.cat((actions[:, :i], clip_ai.unsqueeze(1), actions[:, i + 1:]), dim=1)
            project_in = torch.cat((state, project_joint.reshape(len(state), -1)), dim=-1)
            q1_projected = learner.critics_q1[i](project_in).squeeze(-1)
            shrink_joint = torch.cat((actions[:, :i], (0.9 * ai).unsqueeze(1), actions[:, i + 1:]), dim=1)
            shrink_in = torch.cat((state, shrink_joint.reshape(len(state), -1)), dim=-1)
            q1_shrink = learner.critics_q1[i](shrink_in).squeeze(-1)
            radial_force = (d1 * ai / norm.clamp_min(1e-6)).sum(-1)
            cosmic = torch.nn.functional.cosine_similarity(d1, d2, dim=-1, eps=1e-8)
            rows.append({
                "agent": i, "mean_abs_z": _num(z.abs()), "frac_tanh_gt_099": _num((ai.abs() > 0.99).float()),
                "frac_tanh_gt_095": _num((ai.abs() > 0.95).float()),
                "tanh_jac_mean": _num(tanh_jac), "mean_action_radius": _num(norm),
                "frac_radius_gt_1": _num(is_disk.float()),
                "dq1_da_abs_mean": _num(d1.abs()), "dq2_da_abs_mean": _num(d2.abs()),
                "dQ1_dz_abs_mean": _num(q_logit_force.abs()),
                "q1_outward_component_mean": _num(radial_force),
                "q1_outward_frac": _num(((d1 * torch.sign(ai)) > 0).float()),
                "q1_q2_grad_cos_mean": _num(cosmic),
                "q1_q2_grad_opposite_frac": _num((cosmic < 0).float()),
                "q1_mean": _num(q1), "q2_mean": _num(q2),
                "q1_diff_proposed_vs_unit_disk_projected_abs": _num((q1 - q1_projected).abs()),
                "q1_diff_proposed_vs_09_shrink_abs": _num((q1 - q1_shrink).abs()),
                "on_disk_outward_q1_mean": (_num(radial_force[is_disk]) if bool(is_disk.any()) else None),
            })
    # Check we didn't mutate any gradients by autograd.grad: this is guaranteed
    # by calling autograd.grad(..., inputs=leaf) rather than .backward().
    return {"updates": int(learner.updates), "algorithm": learner.algorithm,
            "n_samples": int(len(state)), "agents": rows,
            "mean_abs_z": sum(r["mean_abs_z"] for r in rows) / len(rows),
            "disk_clip_fraction_actor": sum(r["frac_radius_gt_1"] for r in rows) / len(rows),
            "dq1_da_abs_mean": sum(r["dq1_da_abs_mean"] for r in rows) / len(rows),
            "dQ1_dz_abs_mean": sum(r["dQ1_dz_abs_mean"] for r in rows) / len(rows),
            "q1_outward_frac": sum(r["q1_outward_frac"] for r in rows) / len(rows),
            "tanh_jac_mean": sum(r["tanh_jac_mean"] for r in rows) / len(rows),
            "saturation_099": sum(r["frac_tanh_gt_099"] for r in rows) / len(rows)}


@torch.no_grad()
def shield_runtime_probe(continuous: torch.Tensor, candidates: torch.Tensor,
                         v_safe: torch.Tensor, reward: torch.Tensor,
                         v_max: float) -> dict:
    """Metric-accurate separation:
       A: fraction of *component-clamped* 2-D action OUTSIDE the unit disk;
       B: actual (v_candidate - v_safe) shield correction after acceleration cap.
       The two are not interchangeable and neither proves Q-gradient error.
    """
    if continuous.ndim != 3 or continuous.shape[-1] != 2:
        raise ValueError("Expected actions [E,6,2]")
    a = continuous.float().clamp(-1.0, 1.0)
    norm = torch.linalg.vector_norm(a, dim=-1)
    sh = torch.linalg.vector_norm((candidates.float() - v_safe.float()) / v_max, dim=-1)
    q = {
        "worlds": int(continuous.shape[0]),
        "mean_action_radius": _num(norm),
        "unit_disk_clip_fraction": _num((norm > 1.0).float()),
        "mean_unit_disk_excess": _num((norm - 1.0).clamp_min(0.0)),
        "shield_intervention_fraction_1e3": _num((sh > 1e-3).float()),
        "shield_correction_l2_over_vmax": _num(sh),
        "shield_correction_sq_sum_per_env": _num(((candidates.float()-v_safe.float()) / v_max).square().sum(-1).sum(-1)),
        "world_reward_mean": _num(reward),
    }
    return q


def emit_jsonl(filepath: str | Path, entry: dict) -> None:
    p = Path(filepath)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
