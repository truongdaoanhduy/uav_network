"""Civilian SAR comparison at 100 m, held-out maps and common action policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import warp as wp
import yaml

from scripts.experiments.v249_horizon_benchmark import run

CONFIG_DIR = Path(__file__).resolve().parents[2] / "research/zhang_xue/configs"
PROFILES = {
    "legacy12": CONFIG_DIR / "scenario_v251_energy220k_h1200_h100_legacy12.yaml",
    "rooftop": CONFIG_DIR / "scenario_v251_energy220k_h1200_h100_rooftop.yaml",
}


def validate_profiles():
    fixed, roof = (yaml.safe_load(path.read_text()) for path in PROFILES.values())
    assert fixed.pop("rf_obstacle_model") == "multi_obstacle"
    assert roof.pop("rf_obstacle_model") == "rooftop_knife_edge"
    assert fixed.pop("rf_per_building_loss_db") == 12
    roof.pop("rf_per_building_loss_db", None)  # never read by the rooftop PHY
    if fixed != roof:
        raise ValueError("Profiles may differ only in their RF obstacle model")
    actual = tuple(fixed[k] for k in ("uav_alt_m", "rect_building_height_m", "pd", "pf", "safety_horizon_s"))
    if actual != (100, 110, .90, .10, 1200):
        raise ValueError(f"Unexpected V251 flight, roof, sensing or horizon: {actual!r}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--envs", type=int, default=512)
    cli.add_argument("--seeds", nargs="+", type=int, default=[11012])
    cli.add_argument("--policy", choices=("random20", "sweep", "hover"), default="random20")
    cli.add_argument("--noise", choices=("native", "table1_noise"), default="native")
    cli.add_argument("--forward-only-o1", action="store_true")
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    validate_profiles()
    if args.forward_only_o1:
        from zhang_xue.gpu.kernels import events_v67

        wp.set_module_options({"enable_backward": False, "optimization_level": 1}, module=events_v67)
    wp.init()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in PROFILES.items()}
    for seed in args.seeds:
        out = {}
        for name, cfg in PROFILES.items():
            t0 = time.monotonic()
            print(f"START seed={seed} envs={args.envs} profile={name}", flush=True)
            out[name] = run(cfg, args.device, seed, args.envs, args.policy, args.noise, 1200)
            filename = f"{args.device.replace(':','')}-e{args.envs}-s{seed}-{args.policy}-{args.noise}-{name}.json"
            path = args.output_dir / filename
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out[name], allow_nan=False) + "\n")
            tmp.replace(path)
            pdr = out[name]["snapshots"]["1200"]
            if any(pdr["gcs_data_packet_pdr_invalid"]):
                raise RuntimeError(f"{name}: invalid PDR cohort; evidence saved to {path}")
            print(f"COMPLETE {name} elapsed_sec={time.monotonic()-t0:.2f}", flush=True)
        if out["legacy12"]["map_fingerprints"] != out["rooftop"]["map_fingerprints"]:
            raise RuntimeError("The RF profiles changed initial map, target, or spawn state")
        payload = {"config_sha256": config_hashes, "result": out}
        name = f"paired-{args.device.replace(':','')}-e{args.envs}-s{seed}-{args.policy}-{args.noise}.json"
        (args.output_dir / name).write_text(json.dumps(payload, allow_nan=False) + "\n")
        print(f"VERIFIED_PAIR {name}", flush=True)


if __name__ == "__main__":
    main()
