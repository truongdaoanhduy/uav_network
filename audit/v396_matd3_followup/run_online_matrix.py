"""Run actual Neighbor82 online comparisons sequentially (no convergence claim)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--outdir",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--world-device",choices=["cpu","cuda:0"])
    p.add_argument("--warp-cache-dir")
    p.add_argument("--experimental-cpu-no-avx",action="store_true")
    p.add_argument("--seeds",nargs="+",type=int,default=[44,45,46])
    p.add_argument("--outer-steps",type=int,default=320)
    p.add_argument("--cases",nargs="+",choices=["baseline","feature_norm","feature_norm_l2_0.1"],
                   default=["baseline","feature_norm","feature_norm_l2_0.1"])
    a=p.parse_args()
    a.outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in a.seeds:
        for case in a.cases:
            label=f"seed{seed}_{case}"
            weight=.1 if case=="feature_norm_l2_0.1" else 0
            command=[sys.executable,"-u","audit/v396_matd3_followup/measure_matd3.py",
                     "--mode","online","--device",a.device,"--seed",str(seed),
                     "--weight",str(weight),"--outer-steps",str(a.outer_steps),
                     "--envs","8","--warmup","32","--horizon","128","--every","20",
                     "--out",str(a.outdir/(label+".json"))]
            if case!="baseline":
                command.append("--actor-feature-norm")
            if a.world_device:
                command.extend(["--world-device",a.world_device])
            if a.warp_cache_dir:
                command.extend(["--warp-cache-dir",a.warp_cache_dir])
            if a.experimental_cpu_no_avx:
                command.append("--experimental-cpu-no-avx")
            start=time.time()
            with (a.outdir/(label+".log")).open("w") as stream:
                completed=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
            row=dict(label=label,command=command,exit_code=completed.returncode,
                     wall_s=time.time()-start)
            if not completed.returncode:
                report=json.loads((a.outdir/(label+".json")).read_text())
                trajectory=report["trajectory"]
                row.update(final_sat=trajectory[-1]["tanh099_pct_active"],
                           sampled_peak_sat=max(t["tanh099_pct_active"] or 0 for t in trajectory),
                           final_derivative=trajectory[-1]["derivative_mean_active"],
                           abs_z_max=trajectory[-1]["abs_z_max"],
                           eval=report["run_summary"]["last_eval"])
            rows.append(row)
            (a.outdir/"index.json").write_text(json.dumps(rows,indent=2)+"\n")
            print(json.dumps(row),flush=True)
            if completed.returncode:
                raise SystemExit(completed.returncode)
if __name__=="__main__":
    main()
