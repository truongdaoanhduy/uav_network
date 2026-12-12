"""One experiment at a time; 1000-update follow-up to the 200-update matrix."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

CASES = {
    "baseline": ["--weight", "0"],
    "l2_0.1": ["--weight", "0.1"],
    "l2_1": ["--weight", "1"],
    "actor_lr_0.00003": ["--weight", "0", "--actor-lr", "0.00003"],
    "feature_norm": ["--weight", "0", "--experimental-actor-feature-norm"],
    "feature_norm_l2_0.1": ["--weight", "0.1", "--experimental-actor-feature-norm"],
    "feature_norm_native": ["--weight", "0", "--actor-feature-norm"],
    "feature_norm_native_l2_0.1": ["--weight", "0.1", "--actor-feature-norm"],
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", type=int, nargs="+", default=[44])
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--updates", type=int, default=1000)
    a = p.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in a.seeds:
        for case in a.cases:
            label = f"seed{seed}_{case}"
            output = a.outdir / (label + ".json")
            command = [
                sys.executable, "-u", "audit/v396_matd3_followup/measure_matd3.py",
                "--mode", "offline", "--device", a.device, "--dataset", a.dataset,
                "--data-origin", "real_neighbor82_cpu_warp_seed44_random_actions",
                "--seed", str(seed), "--updates", str(a.updates), "--every", "100",
                "--out", str(output),
            ] + CASES[case]
            started = time.time()
            with (a.outdir / (label + ".log")).open("w") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            row = dict(label=label, command=command, exit_code=result.returncode,
                       wall_s=time.time()-started)
            if result.returncode == 0:
                report = json.loads(output.read_text())
                trajectory = report["trajectory"]
                row.update(
                    final_sat=trajectory[-1]["tanh099_pct_active"],
                    sampled_peak_sat=max(t["tanh099_pct_active"] or 0 for t in trajectory),
                    final_derivative=trajectory[-1]["derivative_mean_active"],
                    abs_z_max=trajectory[-1]["abs_z_max"],
                    final_features=trajectory[-1]["penultimate_feature_norm"],
                )
            records.append(row)
            (a.outdir / "index.json").write_text(json.dumps(records, indent=2)+"\n")
            print(json.dumps(row), flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)
if __name__ == "__main__":
    main()
