"""Bounded continuation of the existing isolated V396 noinline-all trial.

The production tree is not rewritten. A warm cache is permitted; all trial
Python source hashes and exact process arguments are retained in the receipt.
Passing eight steps is a smoke result, not parity or convergence evidence.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time


STARTUP_PROBE_SHA256 = 'f18d0de6f812aa5a7d339a75a010bc6aa68a2ec193bb178b4c6e58dc367afa6d'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--budget-s", type=int, default=600)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--max-unroll", type=int)
    parser.add_argument("--cuda-output", choices=("ptx", "cubin"))
    parser.add_argument("--optimization-level", type=int, choices=(0, 1, 2, 3))
    args = parser.parse_args()
    root = args.trial_root.resolve()
    assert root.is_dir() and args.cache_dir.is_dir()
    probe = root / 'probe_world_startup_v396.py'
    probe_sha = hashlib.sha256(probe.read_bytes()).hexdigest()
    if probe_sha != STARTUP_PROBE_SHA256:
        raise ValueError('Incompatible startup probe: expected the retained '
                         'probe_world_startup_v396_f18d0de6.py copied into the isolated trial. '
                         f'Expected {STARTUP_PROBE_SHA256}, got {probe_sha}.')
    command = [sys.executable, "-u", str(probe),
               "--device", "cuda:0", "--cache-dir", str(args.cache_dir.resolve())]
    if args.forward_only:
        command.append("--forward-only")
    if args.max_unroll is not None:
        if args.max_unroll < 0:
            parser.error("max-unroll must be nonnegative")
        command.extend(["--max-unroll", str(args.max_unroll)])
    if args.cuda_output is not None:
        command.extend(["--cuda-output", args.cuda_output])
    if args.optimization_level is not None:
        command.extend(["--optimization-level", str(args.optimization_level)])
    prefix = args.out_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    log = prefix.with_suffix(".log")
    receipt_path = prefix.with_suffix(".json")
    if log.exists() or receipt_path.exists():
        raise FileExistsError(prefix)
    source_hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + ":" + str(root / "research/zhang_xue/src")
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    start = time.perf_counter()
    timed_out = False
    with log.open("w") as stream:
        proc = subprocess.Popen(command, cwd=root, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=args.budget_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = 124
    lines = log.read_text(errors="replace").splitlines()
    def events(marker):
        result = []
        for line in lines:
            if line.startswith(marker + " "):
                try:
                    result.append(json.loads(line[len(marker) + 1:]))
                except ValueError:
                    result.append(line)
        return result
    receipt = {"schema": "V397_BOUNDED_CUDA_WORLD_TRIAL", "command": command,
               "startup_probe_sha256": probe_sha,
               "cwd": str(root), "cache_dir": str(args.cache_dir),
               "warm_cache_allowed": True, "budget_s": args.budget_s,
               "forward_only": args.forward_only,
               "max_unroll": args.max_unroll,
               "cuda_output": args.cuda_output,
               "optimization_level": args.optimization_level,
               "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "wall_s": time.perf_counter() - start, "exit_code": code,
               "timed_out": timed_out, "source_hashes": source_hashes,
               "world_pass_markers": events("REAL_NEIGHBOR82_CUDA_WORLD_PASS"),
               "cuda_steps_observed": sum(line.startswith("REAL_CUDA_STEP ") for line in lines),
               "build_starts": events("CUDA_BUILD_START"),
               "build_ends": events("CUDA_BUILD_END"),
               "production_source_modified_by_this_launcher": False,
               "scientific_parity_proven": False, "convergence_proven": False,
               "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items()
                      if k not in ("source_hashes", "build_starts", "build_ends")}, indent=2), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
