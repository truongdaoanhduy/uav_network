#!/usr/bin/env python3
"""V133 scoped nearly-deterministic SENSOR CPU/Warp parity diagnostic (G05).

This script probes selected motion/ledger/DS/mask/termination fields with synthetic
sensor probabilities near the endpoints. It does NOT synchronize MAC RNG/event
queues or establish full-network, all-observation, or universal world parity.
Original V132 G05 gate identifier retained for historical log compatibility.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DET_PD = 1.0 - 1e-12  # near 1, not exactly deterministic CPU; rounds to 1 in GPU float32
DET_PF = 1e-12        # near 0, not exactly zero; sensor RNG still draws


def run_probe(root: Path, output: Path, *, steps: int = 25, seed: int = 44, speed_mps: float = 5.0):
    sys.path[:0] = [str(root), str(root / "research/zhang_xue/src")]
    import warp as wp
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

    scenario = root / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"
    cfg = load_scenario(scenario)
    cfg.pd = DET_PD
    cfg.pf = DET_PF
    cpu = ZhangXue7NodePacketEnv(cfg)
    cpu.reset(seed=seed)

    par = GPUWorldV80Params.from_yaml(
        scenario, envs=1, device="cuda:0", seed=seed, pd=DET_PD, pf=DET_PF
    )
    gpu = WarpParallelMissionV80(par)
    assert np.allclose(cpu.positions, gpu.buffers["positions"].numpy()[0], atol=1e-5)
    wp.copy(
        gpu.buffers["truth"],
        wp.array(cpu.true_targets[None, :].astype(np.uint8), dtype=wp.uint8, device="cuda:0"),
    )

    acts = wp.zeros((1, 6, 2), dtype=wp.float32, device="cuda:0")
    dests = wp.zeros((1, 6), dtype=wp.int32, device="cuda:0")
    rows = []
    idx = np.arange(6)
    det_kin_cols = [0, 1, 2, 3, 5, 7, 8, 9]
    mac_core_cols = [4, 6, 10, 11, 12, 13]

    for step in range(1, steps + 1):
        xy_mps = np.zeros((6, 2), dtype=np.float32)
        xy_mps[:, 1] = speed_mps
        xy_norm = xy_mps / cfg.v_max_mps
        comm = np.zeros(6, np.int32) if step <= 2 else np.ones(6, np.int32)

        cpu_obs, _, cpu_mask, cpu_rew, cpu_term, cpu_trunc, cpu_info = cpu.step(xy_mps, comm)
        wp.copy(acts, wp.array(xy_norm[None, :, :], dtype=wp.float32, device="cuda:0"))
        wp.copy(dests, wp.array(comm[None, :], dtype=wp.int32, device="cuda:0"))
        gpu.step(acts, dests)

        gpu_obs = gpu.buffers["obs"].numpy()[0]
        obs_diff = np.abs(cpu_obs - gpu_obs)
        cpu_pos_cnt = cpu.net.ledger_pos[idx, idx, :]
        cpu_neg_cnt = cpu.net.ledger_neg[idx, idx, :]
        gpu_pos_cnt = gpu.network.data["ledger_pos"].numpy()[0][idx, idx, :]
        gpu_neg_cnt = gpu.network.data["ledger_neg"].numpy()[0][idx, idx, :]

        row = {
            "step": step,
            "pos_max_abs_m": float(np.max(np.abs(cpu.positions - gpu.buffers["positions"].numpy()[0]))),
            "vel_max_abs_mps": float(np.max(np.abs(cpu.velocities - gpu.buffers["velocities"].numpy()[0]))),
            "local_ledger_pos_mismatch": int(np.count_nonzero(cpu_pos_cnt != gpu_pos_cnt)),
            "local_ledger_neg_mismatch": int(np.count_nonzero(cpu_neg_cnt != gpu_neg_cnt)),
            "obs_det_kin_max_abs": float(np.max(obs_diff[:, det_kin_cols])),
            "obs_ds_map_500d_max_abs": float(np.max(obs_diff[:, 14:514])),
            "mask_mismatch_count": int(np.count_nonzero(cpu_mask != gpu.buffers["mask"].numpy()[0])),
            "term_mismatch": bool(cpu_term != bool(gpu.buffers["terminated"].numpy()[0])),
            "safety_mismatch": bool(cpu_info["safety_violation"] != bool(gpu.buffers["failed"].numpy()[0])),
            "battery_max_abs_j": float(np.max(np.abs(cpu.battery_j - gpu.buffers["battery"].numpy()[0]))),
            "gcs_tp_cpu": int(cpu_info["gcs_tp_active_confirmed"]),
            "gcs_tp_gpu": int(gpu.buffers["gcs_tp_active"].numpy()[0, cpu.true_targets].sum()),
            "reward_abs_diff": abs(float(cpu_rew) - float(gpu.buffers["reward"].numpy()[0])),
            "obs_mac_core_max_abs": float(np.max(obs_diff[:, mac_core_cols])),
            "obs_hello_35d_max_abs": float(np.max(obs_diff[:, 514:549])),
        }
        rows.append(row)
        if cpu_term or cpu_trunc or bool(gpu.buffers["done"].numpy()[0]):
            break

    tier_a_pass = all(
        r["pos_max_abs_m"] <= 1e-5
        and r["vel_max_abs_mps"] <= 1e-5
        and r["local_ledger_pos_mismatch"] == 0
        and r["local_ledger_neg_mismatch"] == 0
        and r["obs_det_kin_max_abs"] <= 1e-5
        and r["obs_ds_map_500d_max_abs"] <= 1e-5
        and r["mask_mismatch_count"] == 0
        and not r["term_mismatch"]
        and not r["safety_mismatch"]
        for r in rows
    )
    tier_b_pass = all(r["battery_max_abs_j"] <= 0.02 for r in rows)
    summary = {
        "gate": "G05_ZERO_SENSOR_RNG_WHOLE_WORLD_PARITY",
        "tier_a_deterministic_logic_pass": tier_a_pass,
        "tier_b_battery_fp32_pass": tier_b_pass,
        "tier_c_gcs_tp_exact_match": all(r["gcs_tp_cpu"] == r["gcs_tp_gpu"] for r in rows),
        "max_obs_ds_map_500d_diff": max(r["obs_ds_map_500d_max_abs"] for r in rows),
        "max_reward_abs_diff": max(r["reward_abs_diff"] for r in rows),
        "max_battery_error_j": max(r["battery_max_abs_j"] for r in rows),
        "max_hello_35d_diff": max(r["obs_hello_35d_max_abs"] for r in rows),
        "max_obs_mac_core_diff": max(r["obs_mac_core_max_abs"] for r in rows),
        "sensor_probabilities_near_deterministic_not_zero_rng": True,
        "MAC_rng_synchronized": False,
        "UavNetSim_SimPy_event_parity_verified": False,
        "full_world_all_observations_parity_verified": False,
        "scope_classification": "SCOPED_SENSOR_LIMIT_DETERMINISTIC_FIELDS_ONLY",
        "claim_limit": ("25-step single-seed synthetic near-deterministic sensor regime; "
                        "HELLO/MAC may diverge; does not prove whole-world or packet-event parity"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert tier_a_pass and tier_b_pass and summary["tier_c_gcs_tp_exact_match"], (
        f"Scoped deterministic-field parity FAILED: {summary}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=44)
    a = ap.parse_args()
    run_probe(a.source_root.resolve(), a.output, steps=a.steps, seed=a.seed)


if __name__ == "__main__":
    main()
