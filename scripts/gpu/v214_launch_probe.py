#!/usr/bin/env python3
"""Start a V214 opt-in, 240-step GPU causal measurement with strict vanilla controls.

No run uses or changes the final 20,000-episode training mode; deliberate bounded
stop at 240 is checked against old proven runner behavior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT/"research/zhang_xue/src")):
    if p not in sys.path: sys.path.insert(0,p)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("matd3","masac","matd3_preg"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    assert sha(ROOT/"uav_network/algorithms/baselines/canonical_continuous.py")=="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
    assert sha(ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml")=="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"
    if args.out.exists(): raise FileExistsError("Refusing overwrite: "+str(args.out))
    args.out.mkdir(parents=True)
    from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
    alg="masac" if args.mode=="masac" else "matd3"
    cmd,metadata=plan_command(algorithm=alg,mode="raw",output_dir=args.out,steps=240,
                              actor_lr=.0003,policy_delay=2)
    if args.mode=="matd3_preg": cmd.append("--v213-matd3-pre-tanh-reg")
    cmd[1]=str(ROOT/"scripts/gpu/v214_observe_runner.py")
    # Exact baseline guard. Experimental p_reg never leaked into vanilla controls.
    assert cmd[cmd.index("--learning-starts")+1]=="131072"
    assert cmd[cmd.index("--replay-backend")+1]=="cuda_compact_fp32"
    assert cmd[cmd.index("--fp32-matmul-precision")+1]=="highest"
    assert cmd[cmd.index("--replay-action-mode")+1]=="raw"
    assert cmd[cmd.index("--updates-per-step")+1]=="4"
    assert cmd[cmd.index("--batch-size")+1]=="2048"
    assert ("--v213-matd3-pre-tanh-reg" in cmd)==(args.mode=="matd3_preg")
    (args.out/"worker_command.json").write_text(json.dumps(cmd,ensure_ascii=False,indent=2)+"\n")
    env=dict(os.environ)
    env.update({"WANDB_MODE":"disabled","V214_LOG_DIR":str(args.out),
                "PYTHONPATH":str(ROOT)+os.pathsep+str(ROOT/"research/zhang_xue/src")})
    start=time.monotonic()
    with (args.out/"console.log").open("w") as f:
        proc=subprocess.run(cmd,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    bounded=args.out/"bounded_result.json"
    if not bounded.exists():
        raise AssertionError("Missing bounded_result.json. "+(args.out/"console.log").read_text()[-3500:])
    result=json.loads(bounded.read_text())
    assert proc.returncode==1, f"Unexpected trainer exit {proc.returncode}"
    assert result["error"]=="Training episode goal unmet by max vector steps: 0/20000"
    assert result["overflow_checked_steps"]==240
    assert result["v183_replay_backend"]=="cuda_compact_fp32"
    assert result["updates"]==452
    action=[json.loads(i) for i in (args.out/"critic_action_gradient.jsonl").read_text().splitlines() if i]
    motion=[json.loads(i) for i in (args.out/"world_shield_layers.jsonl").read_text().splitlines() if i]
    assert len(action)>=10 and len(motion)>=8, (len(action),len(motion))
    from scripts.gpu.v206_actor_saturation_probe import evaluate
    checkpoints={}
    for st in (0,100,200):
        p=args.out/f"actors/actor_step{st:08d}.pt"
        checkpoints[str(st)]=evaluate(checkpoint=p,algorithm=alg)
    out={"mode":args.mode,"vanilla":args.mode!="matd3_preg",
         "fp32":True, "actor_lr":.0003, "critic_lr":.0003,
         "policy_delay":(2 if alg=="matd3" else None), "envs":1024,
         "batch":2048, "updates_per_vector_step":4, "seed":44,
         "train_episodes_completed":0, "vector_steps":240,
         "learner_updates":452, "duration_sec":time.monotonic()-start,
         "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
         "actor_checkpoint_probes":checkpoints,
         "critic_action_live_measurements":[{k:v for k,v in r.items() if k!="agents"} for r in action],
         "shield_layers_live_measurements":motion,
         "scope":"Read-only live measurements; NOT unique causal identification, NOT 20k training or Val100"}
    (args.out/"V214_VERIFIED_RESULT.json").write_text(json.dumps(out,indent=2)+"\n")
    print("V214_GPU_VERIFIED",json.dumps({"mode":args.mode,"last":out["critic_action_live_measurements"][-1],
          "last_shield":motion[-1],"actor200":checkpoints["200"]["action_abs_gt_099"]}),flush=True)


if __name__=="__main__":main()
