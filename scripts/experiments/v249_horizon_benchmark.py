"""Paired civilian search/rescue difficulty benchmark, fixed policies, no training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import warp as wp

from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch


MOTION_FLAG_DEFAULTS = {
    "UAV_V215_DISK_MODE": "0",
    "UAV_V215_DISK_PENALTY_WEIGHT": "0",
    "UAV_V215_DISK_PENALTY_SQUARED": "0",
    "UAV_V218_ACCEL_MODE": "0",
}


def benchmark_motion_flags():
    flags = {name: os.environ.get(name, default) for name, default in MOTION_FLAG_DEFAULTS.items()}
    for name, default in MOTION_FLAG_DEFAULTS.items():
        # Float weight accepts equivalent textual zero; every other flag is a runtime enum.
        actual = float(flags[name]) if name.endswith("_WEIGHT") else flags[name]
        expected = 0.0 if name.endswith("_WEIGHT") else default
        if actual != expected:
            raise ValueError(f"Benchmark requires {name}={default}; got {flags[name]!r}")
    return flags


def pre_tick_live_exposure(obs, active, dt_s, funded=None):
    """Pre-tick survey of live units eligible to enter this mission tick."""
    live = (obs[..., 4] > 0) & active[:, None]
    if funded is not None:
        live &= funded
    return torch.stack((live.sum(-1),
                        (live & (obs[..., 5] == 0)).sum(-1),
                        (live & (obs[..., 10] == 0)).sum(-1)), dim=-1) * dt_s


def safe_mission_success(reason):
    # Full confirmation can coincide with battery exhaustion (bit 2), which
    # does not invalidate success. Collision/validation and MAC overflow do.
    return ((reason & 4) != 0) & ((reason & (1 | 16)) == 0)


def common_deadline_confirmation_auc(sample_sum, observed_ticks, last_fraction, deadline_tick):
    """Mean over ticks 1..deadline of post-step fractions; hold frozen last state after done."""
    return (sample_sum + (deadline_tick - observed_ticks) * last_fraction) / deadline_tick


def legal_cell_aoi_s(generation, legal, clock_tick, dt_s):
    ages = torch.where(generation >= 0,
                       (clock_tick[:, None] - generation).clamp_min(0),
                       clock_tick[:, None])
    return (ages * legal).sum(-1) / legal.sum(-1) * dt_s


def exposure_fraction(events, exposure):
    # Undefined for a zero-exposure world. JSON null is emitted by the caller.
    return [n / d if d else None for n, d in zip(events.tolist(), exposure.tolist())]


class TickMetrics:
    """World-level outcomes; sticky state is not an event count."""

    def __init__(self, envs, device, cells=400):
        self.first_factual_full = torch.zeros(envs, dtype=torch.int32, device=device)
        self.first_safe = torch.zeros_like(self.first_factual_full)
        self.first_overflow = torch.zeros_like(self.first_factual_full)
        self.false_rising_events = torch.zeros_like(self.first_factual_full)
        self.false_prev = torch.zeros((envs, cells), dtype=torch.bool, device=device)

    @property
    def overflow_worlds(self):
        return self.first_overflow > 0

    def observe(self, step, confirmed, targets, reason, overflow, false_active, active=None):
        if active is None:
            active = torch.ones_like(overflow)
        self.first_factual_full = torch.where(
            active & (confirmed == targets) & (self.first_factual_full == 0), step, self.first_factual_full)
        self.first_safe = torch.where(
            active & safe_mission_success(reason) & (self.first_safe == 0), step, self.first_safe)
        self.first_overflow = torch.where(
            active & overflow & (self.first_overflow == 0), step, self.first_overflow)
        self.false_rising_events += (active[:, None] & false_active & ~self.false_prev).sum(-1)
        self.false_prev = torch.where(active[:, None], false_active, self.false_prev)


class Policy:
    def __init__(self, name, envs, device, seed, *, world_ids=None):
        self.name, self.device = name, device
        self.seed = seed
        self.world_ids = tuple(range(envs) if world_ids is None else world_ids)
        if len(self.world_ids) != envs or len(set(self.world_ids)) != envs or any(i < 0 for i in self.world_ids):
            raise ValueError("world_ids must contain one distinct nonnegative ID per world")
        self.random_block = -1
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
        if self.name == "random20" and t // 20 != self.random_block:
            self.random_block = t // 20
            samples = np.stack([
                np.random.Generator(np.random.PCG64(np.random.SeedSequence((self.seed, world, self.random_block))))
                .uniform(-1, 1, (6, 2)).astype(np.float32)
                for world in self.world_ids
            ])
            self.a = torch.from_numpy(samples).to(self.device)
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
    motion_flags = benchmark_motion_flags()
    overrides = () if noise == "native" else ("mac_noise_power_w=4.0e-11",)
    p = GPUWorldV80Params.from_yaml(cfg, envs=envs, device=device, seed=seed,
                                    scenario_overrides=overrides, horizon=horizon)
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.startswith("cuda") else None
    with wp.ScopedStream(stream) if stream is not None else wp.ScopedDevice(device):
        w = WarpParallelMissionV80(p)
        # The V80 runtime injects at most one DATA offer per UAV per 1 s.
        # Other consumers retain the default disabled monitor.
        w.network.dims.enable_pdr_audit = 1
        b, n = w.buffers, w.network.data
        # An invalid reset is not a flown episode. Fail before collecting
        # exposure, reward or PDR instead of counting a frozen first call.
        reset_done = b["done"].numpy().astype(bool)
        if reset_done.any():
            bad = np.flatnonzero(reset_done)
            sample = bad[:16]
            reason = b["termination_reason"].numpy()[sample].tolist()
            safety = b["safety_reason"].numpy()[sample].tolist()
            raise RuntimeError(
                f"Benchmark reset rejected {len(bad)}/{envs} worlds before flight; "
                f"worlds={sample.tolist()} termination_reason={reason} safety_reason={safety}"
            )
        fingerprints = []
        for k, arr in [("truth", b["truth"]), ("position", b["positions"]),
                       ("buildings", w.build_wp), ("blackouts", w.blackout_wp)]:
            fingerprints.append((k, hashlib.sha256(arr.numpy().tobytes()).hexdigest()))
        policy = Policy(policy_name, envs, device, seed + 43011)
        own = torch.arange(6, device=device)
        active = torch.ones(envs, dtype=torch.bool, device=device)
        audit = torch.zeros((envs, 8), device=device, dtype=torch.float32)
        events = TickMetrics(envs, device)
        results = {}
        snapshots = {1000, horizon}
        for step in range(1, horizon + 1):
            obs = wp.to_torch(b["obs"])
            encoded = encode_actor_input_torch(obs, wp.to_torch(b["mask"]).float())
            motion = policy.action(obs, step - 1).contiguous()
            link = event_driven_comm_action_torch(encoded).to(torch.int32).contiguous()
            valid = active.float()
            audit[:, 0] += valid
            funded = (wp.to_torch(b["battery"]) >= w.full_step_reserve_j
                      if p.energy_full_step_preflight else None)
            audit[:, [7, 1, 2]] += pre_tick_live_exposure(obs, active, p.dt_s, funded)
            w.step(wp.from_torch(motion, dtype=wp.float32), wp.from_torch(link, dtype=wp.int32))
            audit[:, 3] += wp.to_torch(b["reward"]) * valid
            audit[:, 4] += (wp.to_torch(b["intervention"]) > 1e-7).float() * valid
            confirmed = wp.to_torch(b["gcs_tp_active"]).sum(-1)
            audit[:, 6] += (confirmed / p.num_targets) * valid
            done = wp.to_torch(b["done"]).bool()
            reason = wp.to_torch(b["termination_reason"]).int()
            false_active = wp.to_torch(b["gcs_fp"]).bool()
            events.observe(step, confirmed, p.num_targets, reason, wp.to_torch(n["overflow"]).bool(),
                           false_active, active)
            active = active & ~done
            if step not in snapshots:
                continue
            def values(t):
                return t.detach().cpu().tolist()
            truth = wp.to_torch(b["truth"]).bool()
            seen = (wp.to_torch(n["ledger_gen"])[:, own, own] >= 0).any(1)
            # Torch does not support every uint16 indexing operation. Bit-
            # cast to int16 before the nonzero test, preserving all bit patterns.
            local_positive = (wp.to_torch(n["ledger_pos"]).view(torch.int16)[:, own, own] != 0).any(1)
            local_true_sampled = values((seen & truth).sum(-1))
            legal = wp.to_torch(b["target_legal_mask"]).bool()
            generation = wp.to_torch(n["gcs_latest"])
            now = wp.to_torch(b["episode_step"]).float()
            confirmation_fraction = confirmed / p.num_targets
            disabled = exposure_fraction(audit[:, 1].cpu(), audit[:, 7].cpu())
            no_route = exposure_fraction(audit[:, 2].cpu(), audit[:, 7].cpu())
            normalizer = audit[:, 0].clamp_min(1)
            pdr_offered = values(wp.to_torch(n["pdr_gcs_offered"]))
            pdr_received = values(wp.to_torch(n["pdr_gcs_received"]))
            pdr_invalid = values(wp.to_torch(n["pdr_invalid"]).bool().any(-1))
            pdr = [received / offered if offered and not invalid and received <= offered else None
                   for offered, received, invalid in zip(pdr_offered, pdr_received, pdr_invalid)]
            results[str(step)] = {
                "gcs_confirmed": values(confirmed),
                "gcs_target_confirmation_fraction": values(confirmation_fraction),
                "gcs_data_packets_offered_before_queue": pdr_offered,
                "gcs_data_packets_from_cohort_received": pdr_received,
                "gcs_data_packet_pdr_by_snapshot": pdr,
                "gcs_data_packet_pdr_invalid": pdr_invalid,
                "all_targets_confirmed_at_snapshot": values(confirmed == p.num_targets),
                "safe_mission_success": values(events.first_safe > 0),
                "first_safe_success_tick_or_zero": values(events.first_safe),
                "gcs_false": values(false_active.sum(-1)),
                "gcs_false_active_at_snapshot": values(false_active.sum(-1)),
                "gcs_false_distinct_cells_ever": values(wp.to_torch(b["gcs_fp_ever"]).sum(-1)),
                "gcs_false_rising_events": values(events.false_rising_events),
                "gcs_true_confirmation_drops": values(wp.to_torch(b["gcs_tp_drops"])),
                "local_true_observed": local_true_sampled,
                "local_true_locations_sampled": local_true_sampled,
                "local_true_locations_with_positive_evidence_at_snapshot": values((local_positive & truth).sum(-1)),
                "legal_coverage_pct": values(100 * (seen & legal).sum(-1) / legal.sum(-1)),
                "gcs_legal_coverage_pct": values(100 * ((generation >= 0) & legal).sum(-1) / legal.sum(-1)),
                "legal_cell_count": values(legal.sum(-1)),
                "mean_legal_cell_aoi_s": values(legal_cell_aoi_s(generation, legal, now, p.dt_s)),
                "mean_legal_cell_aoi_common_deadline_s": values(legal_cell_aoi_s(
                    generation, legal, torch.full_like(now, step), p.dt_s)),
                "aoi_unseen_rule": "age since tick 0 for unseen legal cells",
                "average_confirmation_fraction": values(audit[:, 6] / normalizer),
                "confirmation_auc_observed_tick_mean": values(audit[:, 6] / normalizer),
                "confirmation_auc_common_deadline_tick_mean": values(common_deadline_confirmation_auc(
                    audit[:, 6], audit[:, 0], confirmation_fraction, step)),
                "battery_min_pct": values(100 * wp.to_torch(b["battery"]).amin(-1) / p.e_max_j),
                "battery_mean_pct": values(100 * wp.to_torch(b["battery"]).mean(-1) / p.e_max_j),
                "battery_dead_count": values((wp.to_torch(b["battery"]) <= 0).sum(-1)),
                "live_uav_seconds": values(audit[:, 7]),
                "disabled_radio_pre_tick_uav_seconds": values(audit[:, 1]),
                "no_advertised_gcs_route_pre_tick_uav_seconds": values(audit[:, 2]),
                "disabled_radio_pre_tick_live_fraction": disabled,
                "no_advertised_gcs_route_pre_tick_live_fraction": no_route,
                "disabled_radio_live_fraction": disabled,
                "no_gcs_route_live_fraction": no_route,
                "shield_intervention_worldstep_fraction": values(audit[:, 4] / normalizer),
                "overflow_steps": values(events.overflow_worlds.int()),
                "mac_overflow_rejected_step_count": values(events.overflow_worlds.int()),
                "first_mac_overflow_call_or_zero": values(events.first_overflow),
                "episode_step": values(wp.to_torch(b["episode_step"])),
                "termination_bitmask": values(reason),
                "first_full_tick_or_zero": values(events.first_factual_full),
                "first_factual_full_confirmation_tick_or_zero": values(events.first_factual_full),
                "return": values(audit[:, 3]),
            }
        if any(results[str(horizon)]["overflow_steps"]):
            raise RuntimeError("MAC overflow: invalid benchmark run; first overflowing call per world: "
                               + str(results[str(horizon)]["first_mac_overflow_call_or_zero"]))
        return {"seed": seed, "n": envs, "device": device, "policy": policy_name, "noise": noise,
                "noise_w": p.noise_power_w, "map_fingerprints": dict(fingerprints),
                "motion_env_flags": motion_flags, "dt_s": p.dt_s,
                "policy_rng": "PCG64 SeedSequence(policy_seed, world_id, 20-tick block)" if policy_name == "random20" else None,
                "policy_seed": policy.seed, "policy_world_ids": policy.world_ids,
                "metric_contract": {
                    "reset_rejection": "any initially terminal world aborts the benchmark before flight and reports reset reasons; no exposure or metrics published",
                    "local_observation": "local_true_observed aliases local_true_locations_sampled, which counts sampled true cells regardless of sign; positive evidence at snapshot is not local DS confirmation",
                    "first_full_tick_or_zero": "first factual all-target confirmation; separate from first safe success",
                    "false_positives": "active count, distinct cells ever active, and inactive-to-active transitions at committed tick observations, including reassertions",
                    "mac_overflow": "at most one rejected call per world; counter excludes subsequent sticky readings, invalidates run",
                    "radio": "sampled before each active-world tick; denominator is battery-positive UAV-seconds, excluding those retired by an enabled full-step energy preflight; null if zero",
                    "no_route": "no unexpired advertised GCS next hop at tick start, not RF reachability; legacy key is an alias",
                    "aoi": "mean over all legal cells, using latest GCS generation tick; base key uses episode clock, deadline key ages last known generations to snapshot deadline",
                    "confirmation_auc": "post-step active true-confirmation count / total true targets; common-deadline key pads with the final observed fraction after early termination",
                    "packet_pdr": "Warp simulated DATA destined to GCS only; unique offered (source, sequence) before queue admission vs same-cohort packets received at GCS before TTL and by snapshot or terminal cutoff. Includes queue drops and outstanding at cutoff in denominator; no drain. Retries/relays retain identity; excludes peer-destined DATA and control. Null for zero offers or invalid registry.",
                }, "snapshots": results}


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
