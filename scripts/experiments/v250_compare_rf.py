"""Paired test of fixed per-building attenuation versus rooftop-only diffraction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import warp as wp
import yaml

from scripts.experiments.v249_horizon_benchmark import run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--envs", type=int, default=6)
    cli.add_argument("--seeds", nargs="+", type=int, default=[10044, 10045])
    cli.add_argument("--forward-only-o1", action="store_true", help="Vast smoke compile profile, not a timing benchmark")
    args = cli.parse_args()
    if args.forward_only_o1:
        import zhang_xue.gpu.kernels.events_v67 as events
        wp.set_module_options({"enable_backward": False, "optimization_level": 1}, module=events)
    wp.init()
    torch.set_num_threads(1)
    p = Path("research/zhang_xue/configs")
    legacy = p / "scenario_v249_energy220k_h1200.yaml"
    candidate = p / "scenario_v250_energy220k_h1200_rooftop.yaml"
    base = yaml.safe_load(legacy.read_text())
    updated = yaml.safe_load(candidate.read_text())
    assert base.pop("rf_per_building_loss_db") == 12.0
    assert updated == {**base, "rf_obstacle_model": "rooftop_knife_edge"}
    for seed in args.seeds:
        lhs = run(legacy, args.device, seed, args.envs, "random20", "native", 1200)
        rhs = run(candidate, args.device, seed, args.envs, "random20", "native", 1200)
        if lhs["map_fingerprints"] != rhs["map_fingerprints"]:
            raise RuntimeError("RF profiles generated different initial maps")
        print("V250RF", json.dumps({"legacy12": lhs, "rooftop": rhs}), flush=True)


if __name__ == "__main__":
    main()
