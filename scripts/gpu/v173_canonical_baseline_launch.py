#!/usr/bin/env python3
"""V173 canonical-only V157 launcher: no algorithm/YAML changes.

Explicitly use frozen canonical_continuous.py (MATD3/MASAC), constant LR and
raw transition replay. Prior V157 defaults (V147/V149) remain available only
through their original launcher. Dry-run is the default.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.gpu import v157_launch as prior

SCENARIO_SHA = prior.EXPECTED_V157
RUNS = ROOT / "outputs/v173_canonical_baseline_runs"


def frozen_pin_checks() -> dict[str, bool]:
    return {
        str(path.relative_to(ROOT)): prior.hashfile(path) == digest
        for path, digest in (
            (prior.V157, prior.EXPECTED_V157),
            (prior.CANONICAL, prior.EXPECTED_CANONICAL),
            (prior.V147, prior.EXPECTED_V147),
            (prior.V149, prior.EXPECTED_V149),
            (prior.V149_ADAM, prior.EXPECTED_V149_ADAM),
            (prior.LEARNER_CFG, prior.EXPECTED_LEARNER_CFG),
        )
    }


def full_state_min_free_bytes(*, replay_capacity: int, obs_dim: int) -> int:
    """Conservative capacity for atomic replacement: old state + .partial + reserve."""
    from scripts.gpu.v140_training_recipe import replay_bytes
    replay = replay_bytes(replay_capacity, obs_dim, compact=True)
    # 2 full copies (old and atomic .partial) + Warp/learner/checkpoint reserve.
    return 2 * replay + 8 * 1024**3


def require_checkpoint_disk_budget(available: int, required: int) -> None:
    if available < required:
        raise RuntimeError(
            f"Full-state checkpoint needs >= {required/1024**3:.1f} GiB free "
            f"disk storage for atomic replacement, found {available/1024**3:.1f} GiB. "
            "Use larger persistent disk or leave --checkpoint-interval 0; "
            "model-only snapshots are not a full-state resume."
        )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm", choices=("masac", "matd3", "both"), default="both")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--steps", type=int, default=1000,
                   help="Steps PER episode; must match V157 H1000")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--world-device", default="cuda:0")
    p.add_argument("--learner-device", default="cuda:0")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--validation-every-episodes", type=int, default=1000)
    p.add_argument("--validation-episodes", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=1000)
    p.add_argument("--keep-snapshots", type=int, default=3)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--checkpoint-interval", type=int, default=0,
                   help="Full-state snapshots every N VECTOR steps; requires ample disk")
    p.add_argument("--resume-state", type=Path,
                   help="Complete P02 state bundle from an interrupted same-seed run")
    p.add_argument("--resume-save-checkpoint", type=Path,
                   help="Original --save-checkpoint PATH for P02 identity match")
    p.add_argument("--runs-dir", type=Path, default=RUNS)
    p.add_argument("--offline-ok", action="store_true",
                   help="Use offline W&B/HF mirror when credentials absent")
    p.add_argument("--execute", action="store_true",
                   help="Actually launch billable training; otherwise print dry-run plan")
    return p


def parse_args(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if (args.episodes < 1 or args.steps != 1000 or args.log_interval < 1
            or args.validation_every_episodes < 1 or args.validation_episodes < 1
            or args.eval_episodes < 1 or args.keep_snapshots < 1
            or args.checkpoint_interval < 0):
        p.error("V173 requires positive counts, H1000 and nonnegative checkpoint interval")
    if not 0 <= args.seed <= 2**31-1-200_000:
        p.error("Seed must fit int32 after deriving held-out seeds (+200000)")
    if bool(args.resume_state) != bool(args.resume_save_checkpoint):
        p.error("Resume needs BOTH --resume-state and --resume-save-checkpoint")
    if args.resume_state:
        if args.algorithm == "both" or args.checkpoint_interval == 0:
            p.error("Resume requires one algorithm and the original --checkpoint-interval")
        if not args.resume_state.is_file():
            p.error("Missing full-state resume bundle: " + str(args.resume_state))
    # Fixed production pilot budget and baseline choices, matching V157 except masks/LR.
    args.replay_capacity = 500_000
    args.learning_starts = 131_072
    args.updates_per_step = 4
    args.matd3_uniform_warmup = 131_072
    args.v149_per_agent_alpha = False
    args.require_online = not args.offline_ok
    args.episode_steps = 1000
    args.hf_archive_interval = 600.0
    args.wandb_entity = "truongdaoanhduy-uit"
    args.wandb_project = "uav_search_target"
    args.hf_repo = "duy95/uav-search-diagnostics"
    return args


def training_command(args, alg: str, folder: Path) -> list[str]:
    if alg not in ("masac", "matd3"):
        raise ValueError("Unknown canonical algorithm " + str(alg))
    if args.v149_per_agent_alpha:
        raise ValueError("V173 refuses V149 and V147 masked variants")
    cmd = prior.command(args, alg, folder)
    assert "--v149-per-agent-alpha" not in cmd and "--v147-inactive-agent-mask" not in cmd
    # This is a runner-only setting; canonical learner code/YAML is not modified.
    cmd += ["--lr-schedule", "constant",
            "--world-device", args.world_device,
            "--learner-device", args.learner_device]
    ci = cmd.index("--checkpoint-interval")
    cmd[ci + 1] = str(args.checkpoint_interval)
    if args.resume_state is not None:
        mp = cmd.index("--save-checkpoint")
        cmd[mp + 1] = str(args.resume_save_checkpoint)
        cmd += ["--resume", str(args.resume_state)]
    return cmd


def dry_plan(args, alg: str, folder: Path, run_id: str) -> dict:
    return dict(
        run_id=run_id, algorithm=alg, episodes=args.episodes,
        seed=args.seed, steps_per_episode=1000,
        scenario_path=str(prior.V157), scenario_sha256=SCENARIO_SHA,
        canonical_learner_file=str(prior.CANONICAL),
        canonical_learner_sha256=prior.EXPECTED_CANONICAL,
        canonical_lr_schedule="constant",
        replay_action_mode="raw",
        masked_v147_v149_variants=False,
        replay_capacity=500_000, replay_device="cpu",
        envs=args.envs, batch_size=args.batch_size, learning_starts=131_072,
        world_device=args.world_device, learner_device=args.learner_device,
        updates_per_vector_step=4,
        full_state_resume_enabled=bool(args.checkpoint_interval),
        checkpoint_interval_vector_steps=args.checkpoint_interval,
        full_state_min_free_gib=round(full_state_min_free_bytes(
            replay_capacity=500_000, obs_dim=553)/1024**3, 2),
        checkpoint_warning=("Model-only checkpoints cannot resume all RNG/replay/world state"
                            if not args.checkpoint_interval else None),
        output_dir=str(folder), training_command=training_command(args, alg, folder),
        tracking_command=prior.monitor_command(args, alg, folder, run_id),
        wandb_mode="online" if os.getenv("WANDB_API_KEY") else "offline",
        hf_mode="online" if os.getenv("HF_TOKEN") else "local_zip_only",
    )


def run_one(args, alg: str) -> int:
    run_id = "v173" + uuid.uuid4().hex[:12]
    folder = args.runs_dir / f"v173_canonical_{alg}_seed{args.seed}_{run_id}"
    plan = dry_plan(args, alg, folder, run_id)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "execution_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT),
        str(ROOT / "research/zhang_xue/src"),env.get("PYTHONPATH", "")))
    with (folder/"training.stdout.log").open("a") as tlog, (
        folder/"tracking.stdout.log").open("a") as mlog:
        mirror = subprocess.Popen(plan["tracking_command"],cwd=ROOT,env=env,
                                  stdout=mlog,stderr=subprocess.STDOUT)
        try:
            rc = subprocess.run(plan["training_command"],cwd=ROOT,env=env,
                                stdout=tlog,stderr=subprocess.STDOUT).returncode
            try:
                mirror.wait(timeout=120 if rc == 0 else 30)
            except subprocess.TimeoutExpired:
                mirror.terminate()
                mirror.wait(timeout=10)
            record = dict(training_exit_code=rc, mirror_exit_code=mirror.returncode,
                          run_id=run_id, folder=str(folder))
            (folder/"supervisor_result.json").write_text(json.dumps(record,indent=2)+"\n")
            print(json.dumps(record,indent=2),flush=True)
            return rc if rc else (0 if mirror.returncode == 0 else 5)
        finally:
            if mirror.poll() is None:
                mirror.terminate()
                mirror.wait(timeout=10)


def preflight(args) -> None:
    # V157 legacy remains E1024/B2048. V180 extends only the canonical path;
    # never weaken the legacy V157 launcher or the six frozen byte-level pins.
    for path in (prior.RUNNER, prior.MIRROR, prior.V157, prior.CANONICAL,
                 prior.V147, prior.V149, prior.V149_ADAM, prior.LEARNER_CFG):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not all(frozen_pin_checks().values()):
        raise RuntimeError("V173 canonical frozen SHA mismatch")
    # V200 deliberately permits its own bounded E/B matrix; don't accidentally
    # apply the earlier V173 E/B restriction before the V200 validator runs.
    if getattr(args,"v200_flex_baseline",False):
        if not getattr(args,"v196_fast_t4_profile",False):
            raise ValueError("V200 flex requires the explicit fast CUDA profile")
    elif (args.envs, args.batch_size) not in ((1024, 2048), (4096, 8192)):
        raise ValueError("Canonical budgets limited to E1024/B2048 or E4096/B8192")
    if getattr(args,"v196_fast_t4_profile",False):
        if getattr(args,"v200_flex_baseline",False):
            # V200 explicitly opts into the vetted E/B/U/R pilot matrix.  The
            # V196 fixed-profile 1,024,000-row check must not reject valid
            # Kaggle T4x2 **full-FP32** R=524,288 already validated by the
            # V200 launcher and by the real replay-VRAM budget preflight.
            # Revalidate here rather than skipping source or GPU checks.
            from scripts.gpu.v200_flexible_config import validate_budget
            validate_budget(envs=args.envs,batch_size=args.batch_size,
                updates_per_step=args.updates_per_step,
                episodes=args.episodes,replay_capacity=args.replay_capacity,
                learning_starts=args.learning_starts,
                snapshot_stride=args.v200_snapshot_stride)
        else:
            # Legacy V196/V197 fixed profile remains byte-for-byte strict.
            expected_replay=524_288 if getattr(args,"v197_vast_1gpu",False) else 1_024_000
            if ((args.envs,args.batch_size,args.replay_capacity,args.learning_starts)
                !=(1024,2048,expected_replay,131_072)):
                raise ValueError("V196 fast T4x2 experimental replay budget mismatch")
    elif args.replay_capacity != 500_000 or args.learning_starts != 131_072:
        raise ValueError("Canonical CPU replay/learning starts must remain frozen")
    for name in (args.world_device, args.learner_device):
        if name not in ("cuda:0", "cuda:1"):
            raise ValueError("Device must be cuda:0 or cuda:1")
    if args.require_online and not os.getenv("WANDB_API_KEY"):
        raise RuntimeError("W&B online requested but WANDB_API_KEY missing")
    if args.require_online and not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF online requested but HF_TOKEN missing")


def main(argv=None) -> int:
    args = parse_args(argv)
    preflight(args)
    if args.execute:
        # Before starting a multi-hour run, guard against atomically replacing
        # a ~13GiB replay checkpoint on a 32GiB ephemeral Vast disk.
        probe=args.runs_dir
        while not probe.exists():
            probe=probe.parent
        free=shutil.disk_usage(probe).free
        if free < 5*1024**3:
            raise RuntimeError("V173 needs >=5GiB free disk for model snapshots")
        if args.checkpoint_interval:
            require_checkpoint_disk_budget(free,full_state_min_free_bytes(
                replay_capacity=args.replay_capacity,obs_dim=553))
        args.runs_dir.mkdir(parents=True,exist_ok=True)
    for alg in (("masac","matd3") if args.algorithm == "both" else (args.algorithm,)):
        code = run_one(args,alg)
        if code:return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
