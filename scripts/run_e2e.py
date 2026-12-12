#!/usr/bin/env python3
"""One explicit, reproducible entrypoint for the existing UAV World end-to-end flows.

This launcher DOES NOT implement a new simulator or learner. It delegates to
the source-controlled CPU V399R1 prototype or the V395/V399 unified FP32 runner.
Run data and checkpoints are always written outside the Git working tree.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
CPU_PACKAGE = REPO_ROOT / "baselines" / "matd3_masac"
CPU_WORLD_RUNNER = "uav_baselines.run_world"
UNIFIED_RUNNER = REPO_ROOT / "baselines_clean" / "unified_e2e_train_eval_2xt4.py"
CPU_ALGOS = ("matd3", "masac")
UNIFIED_ALGOS = CPU_ALGOS + ("fast_matd3_simbav2", "flash_masac_dist")
RESERVED_CPU_FLAGS = ("--config", "--world-root", "--out", "--seed")
RESERVED_UNIFIED_FLAGS = (
    "--algo", "--seed", "--mode", "--device", "--learner-device",
    "--world-device", "--checkpoint-dir", "--use-warp-world",
    "--synthetic-self-test", "--self-test",
)


def parse_cli(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    values = list(sys.argv[1:] if argv is None else argv)
    extras: list[str] = []
    if "--" in values:
        boundary = values.index("--")
        extras = values[boundary + 1:]
        values = values[:boundary]
    p = argparse.ArgumentParser(
        description="UAV E2E (real CPU World) or V399 unified FP32 trainer, without rewriting scientific code.",
        epilog="Pass underlying runner options after --, e.g. -- --steps 8 --warmup 2.",
    )
    p.add_argument("--backend", choices=("cpu-world", "fp32-unified"), default="cpu-world")
    p.add_argument("--algo", choices=UNIFIED_ALGOS, default="matd3")
    p.add_argument("--output", type=Path, help="New output directory OUTSIDE the git repository.")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--config", type=Path, help="CPU World config (absolute or relative to baseline package).")
    p.add_argument("--smoke", action="store_true", help="Small REAL CPU World test; not synthetic.")
    p.add_argument("--self-test", action="store_true", help="Synthetic test in fp32-unified only; NOT real World.")
    p.add_argument("--mode", choices=("single_gpu", "dual_seed", "train_plus_async_eval"),
                   default="single_gpu", help="Unified runner mode.")
    p.add_argument("--learner-device", help="Unified learner device; CPU for self-test, else cuda:0.")
    p.add_argument("--world-device", default="cpu",
                   help="Unified real World device; default CPU to avoid claiming GPU World validation.")
    p.add_argument("--q1-preset", choices=("vanilla", "q1_layernorm", "v399_stable"),
                   help="Optional V399 unified learner preset. Omit to preserve upstream vanilla.")
    p.add_argument("--dry-run", action="store_true", help="Print exact command, do not create output or train.")
    args = p.parse_args(values)
    if args.backend == "cpu-world":
        if args.algo not in CPU_ALGOS:
            p.error("cpu-world supports only matd3/masac. Use fp32-unified for the two accelerated models.")
        if args.self_test or args.q1_preset or args.learner_device or args.mode != "single_gpu" or args.world_device != "cpu":
            p.error("cpu-world does not take unified runner settings.")
    else:
        if args.config is not None or args.smoke:
            p.error("fp32-unified does not take --config or --smoke. Use --self-test for synthetic smoke.")
    prohibited = RESERVED_CPU_FLAGS if args.backend == "cpu-world" else RESERVED_UNIFIED_FLAGS
    for token in extras:
        if any(token == f or token.startswith(f + "=") for f in prohibited):
            p.error("The launcher owns this flag; supply its value before --: " + token)
    if args.seed < 0:
        p.error("--seed must be nonnegative")
    return args, extras


def build_plan(args: argparse.Namespace, extras: Sequence[str]) -> dict:
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path.home() / "uav_e2e_runs" / (
            f"{stamp}_{args.backend}_{args.algo}_seed{args.seed}"
        )
    else:
        output = args.output.expanduser()
    output = output.resolve()
    if output == REPO_ROOT or REPO_ROOT in output.parents:
        raise ValueError("Output must be outside the Git repository to protect checkpoints and run evidence.")
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a fresh path: {output}")
    env = os.environ.copy()
    extra_pythonpath = [
        str(REPO_ROOT),
        str(REPO_ROOT / "research" / "zhang_xue" / "src"),
        str(CPU_PACKAGE / "src"),
    ]
    if env.get("PYTHONPATH"):
        extra_pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(extra_pythonpath)
    if args.backend == "cpu-world":
        conf = args.config or Path("configs") / f"{args.algo}_vanilla.json"
        conf = conf.expanduser()
        if not conf.is_absolute():
            conf = CPU_PACKAGE / conf
        conf = conf.resolve()
        if not conf.is_file():
            raise FileNotFoundError(f"Missing baseline config: {conf}")
        env["CUDA_VISIBLE_DEVICES"] = ""
        command = [
            sys.executable, "-m", CPU_WORLD_RUNNER,
            "--config", str(conf), "--world-root", str(REPO_ROOT),
            "--out", str(output / "experiment"), "--seed", str(args.seed),
        ]
        if args.smoke:
            command.extend([
                "--steps", "8", "--warmup", "2", "--num-envs", "1",
                "--horizon", "12", "--eval-horizon", "8",
                "--batch", "8", "--capacity", "64",
            ])
        protocol = "real_v399r1_neighbor82_cpu_world"
    else:
        learner_device = args.learner_device or ("cpu" if args.self_test else "cuda:0")
        command = [
            sys.executable, str(UNIFIED_RUNNER),
            "--algo", args.algo, "--mode", args.mode,
            "--device", learner_device, "--seed", str(args.seed),
            "--checkpoint-dir", str(output / "checkpoints"),
        ]
        if args.q1_preset is not None:
            command.extend(["--q1-preset", args.q1_preset])
        if args.self_test:
            command.append("--self-test")
            protocol = "synthetic_neighbor82_self_test_NOT_real_world"
        else:
            command.extend(["--use-warp-world", "--world-device", args.world_device])
            protocol = "v399_unified_real_warp_world_gpu_or_cpu"
    command.extend(extras)
    return dict(
        backend=args.backend, algorithm=args.algo, seed=args.seed,
        protocol=protocol, dry_run=args.dry_run, output=str(output),
        command=command, cwd=str(REPO_ROOT), env=env,
    )


def _git_commit() -> str | None:
    proc = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          text=True, capture_output=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else None


def run_plan(plan: dict) -> int:
    printable = {k: v for k, v in plan.items() if k != "env"}
    printable["command_display"] = shlex.join(plan["command"])
    printable["git_commit"] = _git_commit()
    if plan["dry_run"]:
        print(json.dumps(printable, indent=2, ensure_ascii=False))
        return 0
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "E2E_LAUNCH.json"
    log = output / "E2E_RUN.log"
    printable["started_utc"] = datetime.now(timezone.utc).isoformat()
    printable["status"] = "running"
    manifest.write_text(json.dumps(printable, indent=2, ensure_ascii=False) + "\n")
    print("E2E source:", printable["git_commit"], flush=True)
    print("E2E protocol:", plan["protocol"], flush=True)
    print("E2E log:", log, flush=True)
    print("E2E command:", printable["command_display"], flush=True)
    returncode = 1
    try:
        with log.open("x", encoding="utf-8") as handle:
            with subprocess.Popen(
                plan["command"], cwd=plan["cwd"], env=plan["env"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    handle.write(line)
                    handle.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                returncode = proc.wait()
    except KeyboardInterrupt:
        returncode = 130
        raise
    except Exception as exc:
        printable["exception"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        printable["finished_utc"] = datetime.now(timezone.utc).isoformat()
        printable["exit_code"] = returncode
        printable["status"] = "success" if returncode == 0 else "failed"
        manifest.write_text(json.dumps(printable, indent=2, ensure_ascii=False) + "\n")
    return returncode


def main(argv: Sequence[str] | None = None) -> int:
    args, extras = parse_cli(argv)
    try:
        plan = build_plan(args, extras)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"E2E preflight error: {exc}", file=sys.stderr)
        return 2
    return run_plan(plan)


if __name__ == "__main__":
    raise SystemExit(main())
