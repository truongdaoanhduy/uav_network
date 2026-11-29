#!/usr/bin/env python3
"""V153 opt-in CPU experiment smoke, NOT baseline or Warp GPU training."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]

from uav_network.experimental.v152_action_profiles import (
    load_profile, cpu_components, frozen_integrity
)
from zhang_xue.communication.v153_next_hop import (
    TorchPacketHopActor, install_policy
)
from uav_network.algorithms.core.action_types import Action
from zhang_xue.learners.actor_adapter import step_from_policy_action

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enable-learned-routing", action="store_true")
    p.add_argument("--algorithm", choices=["matd3", "masac"], default="matd3")
    p.add_argument("--cpu-steps", type=int, default=2)
    a = p.parse_args()
    frozen_integrity(ROOT)
    if not a.enable_learned_routing:
        print(json.dumps({"status": "DISABLED_BY_DEFAULT",
            "baseline": "V151 XY-only Warp; no changes",
            "future_feature": "V153 real packet next-hop CPU only"}))
        return 0
    if a.cpu_steps < 1 or a.cpu_steps > 10:
        p.error("--cpu-steps must be 1..10 (smoke, not training)")
    prof = replace(load_profile(ROOT / "configs/actions/v152_xy_baseline.yaml"), backend="cpu")
    if prof.backend != "cpu" or prof.relay.enabled or prof.tx_power.enabled:
        raise RuntimeError("V153 CPU pilot requires XY-only CPU V152 baseline profile")
    env, learner, obs, mask = cpu_components(prof, ROOT, a.algorithm)
    routing_actor = TorchPacketHopActor(n_radio=env.net.radio_n, stochastic=False)
    install_policy(env, routing_actor)
    results = []
    for _ in range(a.cpu_steps):
        sampled = learner.act_batch(obs[None], deterministic=True)
        action = Action(sampled.continuous[0], sampled.destination[0])
        raw, _, mask, reward, terminated, truncated, info = step_from_policy_action(
            env, action, mask, power_control="fixed")
        results.append({"reward": float(reward),
                        "terminated": bool(terminated), "truncated": bool(truncated)})
        if terminated or truncated:
            break
        from zhang_xue.learners.actor_adapter import encode_actor_input_scalable
        obs = encode_actor_input_scalable(raw, mask)
    print(json.dumps({
        "status": "CPU_ENV_STEP_SMOKE_ONLY",
        "routing_policy_installed": bool(getattr(env.net, "_v153_packet_policy", None)),
        "network_packet_hop_decisions": getattr(env.net, "_v153_stats", {}).get("decisions", 0),
        "packet_hop_policy_trained": False,
        "warp_supported": False,
        "baseline_modified": False,
        "steps": results}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
