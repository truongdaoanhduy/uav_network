"""Civilian SAR comparison at 100 m, held-out maps and common action policy."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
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
EXPECTED = (100, 110, .90, .10, 1200)


def validate_profiles(profiles=None, expected=None):
    profiles = PROFILES if profiles is None else profiles
    expected = EXPECTED if expected is None else tuple(expected)
    if set(profiles) != {"legacy12", "rooftop"}:
        raise ValueError("Paired benchmark requires exactly legacy12 and rooftop profiles")
    fixed, roof = (yaml.safe_load(profiles[name].read_text()) for name in ("legacy12", "rooftop"))
    fixed_model = fixed.pop("rf_obstacle_model", None)
    roof_model = roof.pop("rf_obstacle_model", None)
    if (fixed_model, roof_model) != ("multi_obstacle", "rooftop_knife_edge"):
        raise ValueError(f"Unexpected V251 RF profiles: {fixed_model!r}, {roof_model!r}")
    if fixed.pop("rf_per_building_loss_db", None) != 12:
        raise ValueError("Legacy V251 profile must use 12 dB per building")
    roof.pop("rf_per_building_loss_db", None)  # never read by the rooftop PHY
    if fixed != roof:
        raise ValueError("Profiles may differ only in their RF obstacle model")
    actual = tuple(fixed[k] for k in ("uav_alt_m", "rect_building_height_m", "pd", "pf", "safety_horizon_s"))
    if actual != expected:
        raise ValueError(f"Unexpected flight, roof, sensing or horizon: {actual!r}; expected {expected!r}")


@contextmanager
def reserve_artifact_paths(pair_path, profile_paths):
    """Refuse to mix attempts, even when two runners share an output directory."""
    lock = pair_path.with_suffix(".lock")
    message = "Benchmark artifacts already exist or are reserved; use a fresh --output-dir"
    try:
        with lock.open("x"):
            pass
    except FileExistsError as exc:
        raise FileExistsError(f"{message}: {lock}") from exc
    try:
        for path in (pair_path, *profile_paths):
            if os.path.lexists(path):
                raise FileExistsError(f"{message}: {path}")
        yield
    finally:
        lock.unlink(missing_ok=True)


def publish_json(path, payload):
    """Create an immutable artifact atomically after serializing it completely."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as handle:
        staging = Path(handle.name)
        try:
            handle.write(json.dumps(payload, allow_nan=False) + "\n")
            handle.close()
            os.link(staging, path)  # atomically create only; never replace an existing result
        finally:
            staging.unlink()


def main(profiles=None, expected=None):
    profiles = PROFILES if profiles is None else profiles
    expected = EXPECTED if expected is None else tuple(expected)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--envs", type=int, default=512)
    cli.add_argument("--seeds", nargs="+", type=int, default=[11012])
    cli.add_argument("--policy", choices=("random20", "sweep", "hover"), default="random20")
    cli.add_argument("--noise", choices=("native", "table1_noise"), default="native")
    cli.add_argument("--forward-only-o1", action="store_true")
    cli.add_argument("--output-dir", type=Path, required=True,
                     help="Use a fresh directory for each attempt. Existing results are never replaced.")
    args = cli.parse_args()
    validate_profiles(profiles, expected)
    horizon = expected[-1]
    if args.forward_only_o1:
        from zhang_xue.gpu.kernels import events_v67

        wp.set_module_options({"enable_backward": False, "optimization_level": 1}, module=events_v67)
    wp.init()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in profiles.items()}
    for seed in args.seeds:
        stem = f"{args.device.replace(':','')}-e{args.envs}-s{seed}-{args.policy}-{args.noise}"
        pair_path = args.output_dir / f"paired-{stem}.json"
        profile_paths = {name: args.output_dir / f"{stem}-{name}.json" for name in profiles}
        with reserve_artifact_paths(pair_path, profile_paths.values()):
            out = {}
            for name in ("legacy12", "rooftop"):
                cfg = profiles[name]
                t0 = time.monotonic()
                print(f"START seed={seed} envs={args.envs} profile={name}", flush=True)
                out[name] = run(cfg, args.device, seed, args.envs, args.policy, args.noise, horizon)
                path = profile_paths[name]
                publish_json(path, out[name])
                pdr = out[name]["snapshots"][str(horizon)]
                if any(pdr["gcs_data_packet_pdr_invalid"]):
                    raise RuntimeError(f"{name}: invalid PDR cohort; evidence saved to {path}")
                print(f"COMPLETE {name} elapsed_sec={time.monotonic()-t0:.2f}", flush=True)
            if out["legacy12"]["map_fingerprints"] != out["rooftop"]["map_fingerprints"]:
                raise RuntimeError("The RF profiles changed initial map, target, or spawn state")
            publish_json(pair_path, {"config_sha256": config_hashes, "result": out})
            print(f"VERIFIED_PAIR {pair_path.name}", flush=True)


if __name__ == "__main__":
    main()
