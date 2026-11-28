#!/usr/bin/env python3
"""Safely launch pinned canonical V103/V105 learner with live V138 observer.

All flags after a literal double-dash are forwarded to the pinned V135
launcher (which still enforces --execute and two scope acknowledgements).
W&B/HF failures never delete local original run logs.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from v138_live_metrics_bridge import Observer

ROOT=Path(__file__).resolve().parents[2]
PINNED=ROOT/"scripts/gpu/v135_locked_ds_pair_launcher.py"

def value(items,flag):
 if flag not in items:raise ValueError("required forwarded flag absent: "+flag)
 i=items.index(flag)
 if i+1>=len(items):raise ValueError("missing value for "+flag)
 return items[i+1]

def main(argv=None):
 raw=list(sys.argv[1:] if argv is None else argv)
 if "--" not in raw:raise SystemExit("Separate options from pinned launcher flags with --")
 cut=raw.index("--")
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--run-id",required=True)
 p.add_argument("--spool",required=True,type=Path)
 p.add_argument("--wandb-mode",choices=("disabled","offline","online"),default="disabled")
 p.add_argument("--wandb-entity",default=os.getenv("WANDB_ENTITY",""))
 p.add_argument("--wandb-project",default=os.getenv("WANDB_PROJECT","uav_search_target"))
 p.add_argument("--hf-mode",choices=("disabled","local","upload"),default="local")
 p.add_argument("--hf-repo",default="duy95/uav-search-diagnostics")
 p.add_argument("--hf-chunk-records",type=int,default=120)
 p.add_argument("--poll-seconds",type=float,default=5)
 p.add_argument("--preflight-only",action="store_true")
 args=p.parse_args(raw[:cut]);forward=raw[cut+1:]
 if not forward:raise ValueError("missing pinned runner CLI")
 algorithm=value(forward,"--algorithm")
 profile=value(forward,"--profile")
 envs=int(value(forward,"--envs"))
 seed=int(value(forward,"--seed"))
 result=Path(value(forward,"--output")).resolve()
 if args.preflight_only:
  probe=[x for x in forward if x not in (
       "--execute","--accept-synthetic-scope","--accept-physics-limitations")]
  cmd=[sys.executable,str(PINN),*probe]
  print("V138_PINNED_PREFLIGHT_ONLY",json.dumps(cmd))
  return subprocess.run(cmd,cwd=ROOT,check=False).returncode
 for flag in ("--execute","--accept-synthetic-scope","--accept-physics-limitations"):
  if flag not in forward:raise ValueError("training requires pinned launcher "+flag)
 if result.exists() or result.with_suffix(".progress.jsonl").exists():
  raise FileExistsError("refusing to overwrite any previous run")
 args.spool.mkdir(parents=True,exist_ok=False)
 observer=Observer(result,algorithm=algorithm,profile=profile,seed=seed,envs=envs,
   run_id=args.run_id,spool=args.spool,wandb_mode=args.wandb_mode,
   wandb_entity=args.wandb_entity,wandb_project=args.wandb_project,
   hf_mode=args.hf_mode,hf_repo=args.hf_repo,chunk_records=args.hf_chunk_records)
 command=[sys.executable,str(PINNED),*forward]
 (args.spool/"LAUNCH_COMMAND.json").write_text(json.dumps({
   "launcher":str(PINNED),"algorithm":algorithm,"profile":profile,
   "envs":envs,"seed":seed,"output":str(result),
   "command":command,"wandb_mode":args.wandb_mode,
   "hf_mode":args.hf_mode},indent=2)+"\n")
 status=1;error=None
 try:
  with (args.spool/"TRAINER_STDOUT.log").open("w") as output:
   process=subprocess.Popen(command,cwd=ROOT,stdout=output,
                             stderr=subprocess.STDOUT,env=os.environ.copy())
   count=-1
   while process.poll() is None:
    n=observer.poll()
    if n!=count:
     print("V138_LIVE_METRIC_EVENTS",n,flush=True)
     count=n
    time.sleep(max(0.25,args.poll_seconds))
   status=int(process.returncode)
 except BaseException as e:
  error=type(e).__name__
  if "process" in locals() and process.poll() is None:
   process.terminate()
   try:process.wait(timeout=15)
   except subprocess.TimeoutExpired:process.kill()
 finally:
  summary=observer.finish()
  summary["pinned_launcher_exit_code"]=status
  summary["observer_error_type"]=error
  (args.spool/"V138_RUN_FATE.json").write_text(json.dumps(summary,indent=2)+"\n")
 print("V138_RUN_FATE",json.dumps({
   "status":summary["training_status"],"exit_code":status,
   "wandb_url":summary["wandb_url"],"hf_url":summary["hf_url"],
   "hf_verified_chunks":summary["hf_uploaded_parts"],
   "train_events":summary["event_counts"]["train"],"eval_events":summary["event_counts"]["eval"],
   "spool":str(args.spool)},ensure_ascii=False))
 return status if error is None else 1

if __name__=="__main__":raise SystemExit(main())
