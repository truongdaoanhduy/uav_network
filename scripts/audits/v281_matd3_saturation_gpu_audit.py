#!/usr/bin/env python3
"""V281 read-only MATD3 actor diagnostics on the *real V280 Warp rollout*.

Independent from learner implementation; dispatches unchanged canonical
MATD3 updates and samples z (before tanh) on training + frozen reference
observations. The first batch is pinned as a fixed distribution. Adds no
regularizer, normalization, gradient updates, or replay changes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNNER_DIR = ROOT / "scripts/gpu"
SCENARIO = ROOT / "research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml"
LEARNER_CONFIG = ROOT / "configs/learners/v85_canonical_matd3_masac_baseline.yaml"
MODES = ("zhang_local55", "ds_lean353", "full553")


def build_cmd(mode: str, forwarded: list[str]) -> list[str]:
    if mode not in MODES:
        raise ValueError("Unsupported actor observation mode")
    if "--algorithm" not in forwarded or forwarded[forwarded.index("--algorithm") + 1] != "matd3":
        raise ValueError("Diagnostic currently supports MATD3 only")
    for arg in forwarded:
        if any(arg == flag or arg.startswith(flag+"=") for flag in (
            "--actor-observation-mode", "--scenario", "--scenario-set",
            "--learner-config", "--baseline-mode", "--replay-action-mode",
            "--matd3-actor-bn", "--matd3-actor-hidden-bn", "--resume",
        )):
            raise ValueError("V281 fixed scenario/policy prohibits override: " + arg)
    return [
        "--scenario", str(SCENARIO),
        "--learner-config", str(LEARNER_CONFIG),
        "--baseline-mode", "canonical_continuous",
        "--replay-action-mode", "raw",
        "--actor-observation-mode", mode,
        *forwarded,
    ]


def actor_logits_diagnostics(actors, observations) -> dict[str, object]:
    """No gradient, no stochastic exploration, no alive gate; native tanh stats."""
    import torch
    with torch.no_grad():
        z = torch.stack([actor(observations[:, i]) for i, actor in enumerate(actors)], dim=1)
        if z.shape[-1] != 2:
            raise ValueError("MATD3 expected two pre-tanh XY logits per UAV")
        if not bool(torch.isfinite(z).all()):
            raise FloatingPointError("nonfinite actor logits")
        action = torch.tanh(z)
        der = 1.0 - action.square()
        abs_z = z.abs()
        fractions = (action.abs() > 0.99).float()
        percentiles = torch.quantile(abs_z.reshape(-1),torch.tensor([0.5,0.9,0.99],device=z.device))
        stats = {
            "samples": int(z.shape[0]),
            "num_uavs": int(z.shape[1]),
            "pre_tanh_abs_mean": float(abs_z.mean().item()),
            "pre_tanh_abs_max": float(abs_z.max().item()),
            "pre_tanh_abs_p50_p90_p99": [float(v) for v in percentiles.cpu().tolist()],
            "fraction_action_abs_gt_099": float(fractions.mean().item()),
            "fraction_tanh_derivative_lt_1e3": float((der<0.001).float().mean().item()),
            "tanh_derivative_mean": float(der.mean().item()),
            "per_agent_action_saturation": [float(v) for v in fractions.mean(dim=(0,2)).cpu().tolist()],
            "per_axis_action_saturation_xy": [float(v) for v in fractions.mean(dim=(0,1)).cpu().tolist()],
            "per_agent_tanh_action_mean_xy": [[float(v) for v in row] for row in action.mean(dim=0).cpu().tolist()],
            "per_agent_tanh_action_std_xy": [[float(v) for v in row] for row in action.std(dim=0,unbiased=False).cpu().tolist()],
            "per_agent_pretanh_mean_xy": [[float(v) for v in row] for row in z.mean(dim=0).cpu().tolist()],
            "alive_fraction": float((observations[...,9]>0.5).float().mean().item()),
        }
        if observations.shape[-1] == 55:
            f_mass, unknown_mass = observations[...,14], observations[...,15]
            stats["local_ds_mass_stats"] = {
                "mean_target_mass": float(f_mass.mean().item()),
                "mean_unknown_mass": float(unknown_mass.mean().item()),
                "target_mass_std": float(f_mass.std(unbiased=False).item()),
                "target_mass_gt_0_fraction": float((f_mass>0.).float().mean().item()),
                "unknown_mass_eq_1_fraction": float((unknown_mass >= 1.-1e-6).float().mean().item()),
            }
        return stats


def actor_gradient_norm(learner) -> float | None:
    import torch
    grads = [p.grad for p in learner.actors.parameters() if p.grad is not None]
    if not grads:
        return None
    return float(torch.sqrt(sum(g.detach().float().square().sum() for g in grads)).item())


def critic_action_gradient_probe(learner, batch, max_rows: int = 32) -> dict:
    """dQ_0/da_0, derivative of critic action input; no optimizer mutations."""
    import torch
    state = batch["state"][:max_rows].detach()
    action = batch["continuous"][:max_rows].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        q = learner.critics_q1[0](torch.cat((state, action.reshape(action.shape[0], -1)), dim=-1))
        dq_da = torch.autograd.grad(q.sum(), action, allow_unused=False)[0][:,0,:]
    return {
        "critic0_q_mean": float(q.detach().mean().item()),
        "critic0_dq_da0_norm_mean": float(dq_da.detach().norm(dim=-1).mean().item()),
        "critic0_dq_da0_norm_max": float(dq_da.detach().norm(dim=-1).max().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=MODES, default="zhang_local55")
    parser.add_argument("--probe-every-updates", type=int, default=25)
    parser.add_argument("--probe-output", type=Path, required=True)
    parser.add_argument("--probe-max-rows", type=int, default=64)
    args, forwarded = parser.parse_known_args()
    if args.probe_every_updates<1 or args.probe_max_rows<2:
        parser.error("probe interval and max rows must be positive")
    runner_argv = build_cmd(args.mode, forwarded)
    # Must remain the same train/eval behavior as run_v81.
    sys.path[:0] = [str(ROOT), str(RUNNER_DIR), str(ROOT / "research/zhang_xue/src")]

    import torch
    from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3
    import run_v81_real_rollout

    args.probe_output.parent.mkdir(parents=True,exist_ok=True)
    fixed = {}
    original_update = CanonicalContinuousMATD3.update
    started = time.monotonic()

    def instrument_update(self, batch):
        if "reference" not in fixed:
            fixed["reference"]=batch["observation"][:args.probe_max_rows].detach().clone()
        # This is the only call updating any model parameter.
        metrics = original_update(self,batch)
        if self.updates == 1 or self.updates % args.probe_every_updates == 0:
            x=batch["observation"][:args.probe_max_rows].detach()
            train=actor_logits_diagnostics(self.actors,x)
            frozen=actor_logits_diagnostics(self.actors,fixed["reference"])
            row={
                "updates": int(self.updates),
                "actor_optim_steps_per_agent": self.updates // self.policy_delay,
                "seconds_elapsed": round(time.monotonic()-started,3),
                "mode": args.mode,
                "train_batch": train,
                "frozen_reference": frozen,
                "actor_updated_this_step": "actor_loss" in metrics,
                "actor_gradient_norm": actor_gradient_norm(self) if "actor_loss" in metrics else None,
                "critic_action_gradient": critic_action_gradient_probe(self,batch),
                "losses": {k:float(v) for k,v in metrics.items()},
                "tensor_dtype": str(x.dtype),
            }
            if torch.cuda.is_available():
                device = x.device
                if device.type=="cuda":
                    row["cuda_max_allocated_gib"] = round(torch.cuda.max_memory_allocated(device)/2**30,3)
                    row["cuda_max_reserved_gib"] = round(torch.cuda.max_memory_reserved(device)/2**30,3)
            with args.probe_output.open("a") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            print("V281_PROBE",json.dumps({
                "updates":row["updates"],"mode":args.mode,
                "sat_train":round(train["fraction_action_abs_gt_099"],4),
                "sat_fixed":round(frozen["fraction_action_abs_gt_099"],4),
                "z":round(train["pre_tanh_abs_mean"],3),
                "dQda0":round(row["critic_action_gradient"]["critic0_dq_da0_norm_mean"],5),
            }),flush=True)
        return metrics

    CanonicalContinuousMATD3.update=instrument_update
    previous_argv=sys.argv
    sys.argv=[str(RUNNER_DIR/"run_v81_real_rollout.py"),*runner_argv]
    try:
        exit_code=run_v81_real_rollout.main()
    finally:
        CanonicalContinuousMATD3.update=original_update
        sys.argv=previous_argv
    return int(exit_code or 0)


if __name__=="__main__":
    raise SystemExit(main())
