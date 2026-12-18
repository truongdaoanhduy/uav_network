"""Owner-selected V421 baseline; delegates to existing production entrypoints."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/baselines/selected_v421.yaml"


@dataclass(frozen=True)
class SelectedBaseline:
    schema: str = "V421_SELECTED_BASELINE_1"
    contact_rule: str = "v421_closed"
    train_seed: int = 44
    precision: str = "fp32"
    hidden_norm: str = "none"
    observation_normalization: bool = False
    reward_normalization: bool = False
    reward_mode: str = "auto"
    reward_debit_refund: bool = False
    pre_tanh_reg: float = 0.0
    pre_tanh_reduction: str = "agent_mean"
    train_envs: int = 1024
    batch_size: int = 2048
    replay_capacity: int = 1000000
    boundary_capacity: int = 0
    utd: int = 4
    tau: float = 0.01
    horizon: int = 1000
    actor_snapshot_stride: int = 150
    eval_backend: str = "pool4000"
    eval_envs_per_gpu: int = 4000
    validation_episodes: int = 100
    test_episodes: int = 1000
    actor_layout: str = "pool40x100"
    seed_protocol: str = "V421_INDEPENDENT_EPISODE_SEEDS_1"

    @classmethod
    def load(cls, path):
        import yaml
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        except yaml.YAMLError as error:
            raise ValueError("Invalid selected baseline YAML") from error
        expected = asdict(cls())
        if not isinstance(data, dict) or set(data) != set(expected):
            raise ValueError("Selected baseline requires exactly the declared YAML fields")
        for key, value in expected.items():
            actual = data[key]
            numeric = type(value) is float and type(actual) in (int, float)
            if (not numeric and type(actual) is not type(value)) or actual != value:
                raise ValueError(f"Selected baseline setting differs: {key}")
        return cls(**data)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "evaluate"))
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--algo", choices=("matd3", "masac"), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-devices", default="auto")
    p.add_argument("--outer-steps", type=int)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--bank-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--compress-logs", action="store_true")
    p.add_argument("--wandb-online", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def make_command(args, config):
    if re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", args.device) is None:
        raise ValueError("Selected production baseline requires CUDA; use legacy tools for CPU diagnostics")
    if args.phase == "train":
        if args.outer_steps is None or args.outer_steps < 1 or args.checkpoint_dir is None:
            raise ValueError("Train requires positive --outer-steps and --checkpoint-dir")
        if args.bank_dir is not None or args.output_dir is not None:
            raise ValueError("Train does not accept evaluation paths")
        cmd = [sys.executable, str(ROOT / "scripts/v421_train_only_utd4.py"),
               "--algo", args.algo, "--seed", str(config.train_seed),
               "--contact-rule", config.contact_rule, "--pre-tanh-reg", str(config.pre_tanh_reg),
               "--actor-snapshot-every", str(config.actor_snapshot_stride),
               "--outer-steps", str(args.outer_steps), "--device", args.device,
               "--checkpoint-dir", str(args.checkpoint_dir.expanduser().resolve())]
    else:
        if args.bank_dir is None or args.output_dir is None:
            raise ValueError("Evaluate requires --bank-dir and --output-dir")
        if args.outer_steps is not None or args.checkpoint_dir is not None:
            raise ValueError("Evaluate does not train or accept training paths")
        cmd = [sys.executable, str(ROOT / "scripts/v419_deferred_val100_test1000.py"),
               "--bank-dir", str(args.bank_dir.expanduser().resolve()),
               "--output-dir", str(args.output_dir.expanduser().resolve()),
               "--device", args.device, "--eval-backend", config.eval_backend,
               "--gpu-devices", args.gpu_devices, "--eval-batch-envs", str(config.validation_episodes),
               "--validation-episodes", str(config.validation_episodes),
               "--test-episodes", str(config.test_episodes), "--seed-protocol", config.seed_protocol]
    if args.compress_logs:
        cmd.append("--compress-logs")
    if args.wandb_online:
        cmd.extend(["--wandb-online", "--wandb-project", "uav-v421"])
    return cmd


def validate_bank(args, config):
    bank = json.loads((args.bank_dir.expanduser().resolve() / "manifest.json").read_text())
    for key, expected in (("algo", args.algo), ("seed", config.train_seed),
                          ("contact_rule", config.contact_rule),
                          ("pre_tanh_reg", config.pre_tanh_reg)):
        if key not in bank or bank[key] != expected:
            raise ValueError(f"Actor bank differs from selected baseline: {key}")
    # The existing evaluator still checks source digest, checkpoint bytes and full bank validity.


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        config = SelectedBaseline.load(args.config)
        command = make_command(args, config)
        if args.dry_run:
            print(json.dumps({"status": "PLAN_ONLY", "baseline": asdict(config),
                              "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                              "algo": args.algo, "command": command,
                              "bank_checked": False}, indent=2))
            return 0
        if args.phase == "evaluate":
            validate_bank(args, config)
    except (ValueError, OSError) as error:
        p.error(str(error))
    return subprocess.run(command, cwd=ROOT, check=False).returncode
