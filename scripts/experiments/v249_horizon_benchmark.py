"""Paired civilian search/rescue difficulty benchmark, fixed policies, no training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch


class Policy:
    def __init__(self, name, envs, device, seed):
        self.name, self.device = name, device
        self.rng = np.random.default_rng(seed)
        self.a = torch.zeros((envs, 6, 2), device=device)
        self.i = torch.zeros((envs, 6), dtype=torch.int64, device=device)
        self.last = torch.zeros_like(self.i)
        # A geometric, non-oracle sweep: each UAV owns a band, 2 tracks per
        # band. Fixed order and timeouts; it does not read wall/target state.
        waypoints = []
        for u in range(6):
            y = (u + .25) / 6
            y2 = (u + .75) / 6
            waypoints.append([(0.08, y), (0.92, y), (0.92, y2), (0.08, y2)])
        self.waypoints = torch.tensor(waypoints, dtype=torch.float32, device=device)
        self.u = torch.arange(6, device=device)[None, :]

    def action(self, obs, t):
        if self.name == "random20" and t % 20 == 0:
            self.a = torch.from_numpy(self.rng.uniform(-1, 1, self.a.shape).astype(np.float32)).to(self.device)
        elif self.name == "sweep":
            delta = self.waypoints[self.u, self.i] - obs[..., :2]
            advance = (delta.norm(dim=-1) < .024) | ((t - self.last) >= 145)
            self.i = (self.i + advance.long()) % 4
            self.last = torch.where(advance, t, self.last)
            delta = self.waypoints[self.u, self.i] - obs[..., :2]
            self.a = delta / delta.norm(dim=-1, keepdim=True).clamp_min(.016) * .80
        return self.a


@torch.no_grad()
def run(cfg, device, seed, envs, policy_name, noise, horizon):
    overrides = () if noise == "native" else ("mac_noise_power_w=4.0e-11",)
    p = GPUWorldV80Params.from_yaml(cfg, envs=envs, device=device, seed=seed,
                                    scenario_overrides=overrides, horizon=horizon)
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.startswith("cuda") else None
    with wp.ScopedStream(stream) if stream is not None else wp.ScopedDevice(device):
        w = WarpParallelMissionV80(p)
        b, n = w.buffers, w.network.data
        fingerprints = []
        for k, arr in [("truth", b["truth"]), ("position", b["positions"]),
                       ("buildings", w.build_wp), ("blackouts", w.blackout_wp)]:
            fingerprints.append((k, hashlib.sha256(arr.numpy().tobytes()).hexdigest()))
        policy = Policy(policy_name, envs, device, seed + 43011)
        own = torch.arange(6, device=device)
        active = torch.ones(envs, dtype=torch.bool, device=device)
        audit = torch.zeros((envs, 7), device=device, dtype=torch.float32)
        first_full = torch.zeros(envs, dtype=torch.int32, device=device)
        results = {}
        snapshots = {1000, horizon}
        for step in range(1, horizon + 1):
            obs = wp.to_torch(b["obs"])
            encoded = encode_actor_input_torch(obs, wp.to_torch(b["mask"]).float())
            motion = policy.action(obs, step - 1).contiguous()
            link = event_driven_comm_action_torch(encoded).to(torch.int32).contiguous()
            valid = active.float()
            audit[:, 0] += valid
            audit[:, 1] += ((obs[..., 5] == 0) & (obs[..., 4] > 0)).float().mean(1) * valid
            audit[:, 2] += ((obs[..., 10] == 0) & (obs[..., 4] > 0)).float().mean(1) * valid
            w.step(wp.from_torch(motion, dtype=wp.float32), wp.from_torch(link, dtype=wp.int32))
            audit[:, 3] += wp.to_torch(b["reward"]) * valid
            audit[:, 4] += (wp.to_torch(b["intervention"]) > 1e-7).float() * valid
            audit[:, 5] += (wp.to_torch(n["overflow"]) > 0).float()
            audit[:, 6] += (wp.to_torch(b["gcs_tp_active"]).sum(-1) / p.num_targets) * valid
            done = wp.to_torch(b["done"]).bool()
            reason = wp.to_torch(b["termination_reason"]).int()
            first_full = torch.where(active & ((reason & 4) != 0), step, first_full)
            active = active & ~done
            if step not in snapshots:
                continue
            def values(t):
                return t.detach().cpu().tolist()
            truth = wp.to_torch(b["truth"]).bool()
            seen = (wp.to_torch(n["ledger_gen"])[:, own, own] >= 0).any(1)
            legal = wp.to_torch(b["target_legal_mask"]).bool()
            generation = wp.to_torch(n["gcs_latest"])
            now = wp.to_torch(b["episode_step"]).float()
            ages = torch.where(generation >= 0, (now[:, None] - generation).clamp_min(0), now[:, None])
            normalizer = audit[:, 0].clamp_min(1)
            results[str(step)] = {
                "gcs_confirmed": values(wp.to_torch(b["gcs_tp_active"]).sum(-1)),
                "gcs_false": values(wp.to_torch(b["gcs_fp"]).sum(-1)),
                "local_true_observed": values((seen & truth).sum(-1)),
                "legal_coverage_pct": values(100 * (seen & legal).sum(-1) / legal.sum(-1)),
                "gcs_legal_coverage_pct": values(100 * ((generation >= 0) & legal).sum(-1) / legal.sum(-1)),
                "mean_legal_cell_aoi_s": values((ages * legal).sum(-1) / legal.sum(-1)),
                "aoi_unseen_rule": "episode step for unseen legal cells",
                "average_confirmation_fraction": values(audit[:, 6] / normalizer),
                "battery_min_pct": values(100 * wp.to_torch(b["battery"]).amin(-1) / p.e_max_j),
                "battery_mean_pct": values(100 * wp.to_torch(b["battery"]).mean(-1) / p.e_max_j),
                "battery_dead_count": values((wp.to_torch(b["battery"]) <= 0).sum(-1)),
                "disabled_radio_live_fraction": values(audit[:, 1] / normalizer),
                "no_gcs_route_live_fraction": values(audit[:, 2] / normalizer),
                "shield_intervention_worldstep_fraction": values(audit[:, 4] / normalizer),
                "overflow_steps": values(audit[:, 5]),
                "episode_step": values(wp.to_torch(b["episode_step"])),
                "termination_bitmask": values(reason),
                "first_full_tick_or_zero": values(first_full),
                "return": values(audit[:, 3]),
            }
        if any(results[str(horizon)]["overflow_steps"]):
            raise RuntimeError("MAC overflow: invalid benchmark run")
        return {"seed": seed, "n": envs, "device": device, "policy": policy_name, "noise": noise,
                "noise_w": p.noise_power_w, "map_fingerprints": dict(fingerprints), "snapshots": results}


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--device", default="cuda:0")
    pa.add_argument("--envs", type=int, default=12)
    pa.add_argument("--seeds", nargs="+", type=int, default=[10044, 10045, 10046])
    pa.add_argument("--configs", nargs="+", default=["native", "table1_noise"], choices=["native", "table1_noise"])
    pa.add_argument("--policies", nargs="+", default=["hover", "random20", "sweep"], choices=["hover", "random20", "sweep"])
    pa.add_argument("--horizon", type=int, default=1200, choices=[1000, 1200])
    pa.add_argument("--keep-rf-hover", action="store_true")
    args = pa.parse_args()
    cfg = Path("research/zhang_xue/configs") / ("scenario_v249_energy220k_h1200.yaml" if args.horizon == 1200 else "scenario_v242_energy220k_candidate.yaml")
    wp.init()
    torch.set_num_threads(1)
    for noise in args.configs:
        for policy in args.policies:
            if not args.keep_rf_hover and noise != "native" and policy == "hover":
                continue
            for seed in args.seeds:
                print("V249", json.dumps(run(cfg, args.device, seed, args.envs, policy, noise, args.horizon)), flush=True)


if __name__ == "__main__":
    main()
