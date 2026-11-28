#!/usr/bin/env python3
"""V137 BenchMARL-style *honest* seed-stratified checkpoint-evaluation plots.

Reads actual P02/V137 result.json and .validation.jsonl; never fabricate y values,
interpolate missing timesteps, or confuse environment steps with optimizer steps.
No imports from the canonical learning algorithm. Matplotlib is optional for CSV.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS={
 "return":("Raw evaluated episodic return",""),
 "gcs_delivery_pct":("GCS-confirmed target delivery","%"),
 "team_coverage_pct":("Team coverage","%"),
 "false_confirmed_cells":("False confirmed cells","cells"),
 "battery_pct":("Mean battery remaining","%"),
 "full15_success":("All 15 targets delivered","fraction"),
 "safety_failed":("Safety failure","fraction"),
}
STATUS_OK=("V84_ROLLOUT_COMPLETED","V87_ROLLOUT_COMPLETED","COMPLETED")

def sha_file(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for buf in iter(lambda:f.read(1024*1024),b""):h.update(buf)
 return h.hexdigest()

def parse_run(spec,*,require_snapshots=False):
 parts=spec.split(":",3)
 if len(parts)!=4:raise ValueError("Expected --run ALG:TRAIN_SEED:PROFILE:result.json")
 alg,seed,profile,filename=parts
 if alg not in ("matd3","masac"):raise ValueError("unknown algorithm "+alg)
 if profile not in ("v103","v105"):raise ValueError("unknown profile "+profile)
 seed=int(seed); p=Path(filename).resolve()
 if not p.exists():raise FileNotFoundError(p)
 out=json.loads(p.read_text())
 if out.get("algorithm")!=alg or int(out.get("seed",-1))!=seed:
  raise ValueError("algorithm/seed mismatch in "+str(p))
 if out.get("status") not in STATUS_OK:
  raise ValueError("not completed: "+str(p)+" status="+str(out.get("status")))
 if str(out.get("baseline_mode"))!="canonical_continuous":
  raise ValueError("not canonical baseline: "+str(p))
 path=str(out.get("scenario_path",""))
 scenario_verified=False
 if path:
  if "scenario_"+profile+"_" not in Path(path).name:
   raise ValueError("scenario does not match declared profile: "+str(p))
  scenario_verified=True
 elif out.get("scenario"):
  if "scenario_"+profile+"_" not in str(out["scenario"]):
   raise ValueError("scenario profile mismatch: "+str(p))
  scenario_verified=True
 # Legacy logs without source scenario are marked unverified; no false provenance.
 vector_path=p.with_suffix(".validation.jsonl")
 if not vector_path.exists():raise FileNotFoundError(vector_path)
 envs=int(out["envs"]); rows=[]
 for n,line in enumerate(vector_path.read_text().splitlines(),1):
  if not line.strip():continue
  row=json.loads(line);step=int(row["vector_step"])
  x=int(row.get("true_transition_count",step*envs))
  if x!=step*envs:raise ValueError("vector-to-transition mismatch "+str(p))
  if rows and x<=rows[-1]["x"]:raise ValueError("nonmonotonic eval timesteps "+str(p))
  ev=row["evaluation"]
  if ev.get("deterministic") is not True:raise ValueError("not deterministic eval")
  if int(ev.get("completed_episodes",0))<1:raise ValueError("no completed eval episode")
  if int(ev.get("eval_seed",-1))==seed:raise ValueError("training/eval seed leakage")
  item={"x":x,"vector_step":step,
        "score":{m:float(ev["metrics"][m]["mean"]) for m in METRICS},
        "episodes":int(ev["completed_episodes"]),
        "eval_seed":int(ev["eval_seed"])}
  for m,v in item["score"].items():
   if not math.isfinite(v):raise ValueError("nonfinite "+m)
  if require_snapshots:
   sn=Path(row["model_snapshot_path"])
   if not sn.is_file():raise FileNotFoundError(sn)
   if sha_file(sn)!=row["model_snapshot_sha256"]:raise ValueError("snapshot SHA mismatch "+str(sn))
   item["snapshot_sha256"]=row["model_snapshot_sha256"]
   item["snapshot_path"]=str(sn)
  rows.append(item)
 if len(rows)<2:raise ValueError("need >=2 independent eval checkpoints to draw curve")
 return {"algorithm":alg,"training_seed":seed,"profile":profile,"result_path":str(p),
         "validation_path":str(vector_path),"episodes_per_eval":[r["episodes"] for r in rows],
         "envs":envs,"rows":rows,
         "normalization_candidate":bool(out.get("reward_normalization",False)),
         "status":out.get("status"),
         "input_sha256":sha_file(vector_path),
         "scenario_path":path,"profile_verified_from_run_metadata":scenario_verified}

def seed_interval(data,seed,rep=2000):
 """Basic cluster bootstrap over TRAINING seeds; never bootstrap eval episodes."""
 rng=np.random.default_rng(seed)
 a=np.asarray(data,dtype=float)
 if len(a)<3:return (None,None)
 idx=rng.integers(0,len(a),size=(rep,len(a)))
 values=a[idx].mean(axis=1)
 return tuple(map(float,np.quantile(values,[.025,.975])))

def collect(runs,metric,*,bootstrap_seed=2026,bootstrap_replicates=2000,anchor=None):
 grouped=defaultdict(list)
 for r in runs:grouped[r["algorithm"]].append(r)
 output=[]
 for alg,items in sorted(grouped.items()):
  # Intersect actual exact evaluation steps, never interpolate between snapshots.
  common=set(z["x"] for z in items[0]["rows"])
  for item in items[1:]:common.intersection_update(z["x"] for z in item["rows"])
  if len(common)<2:raise ValueError("need >=2 COMMON checkpoints for "+alg)
  for x in sorted(common):
   values=[]
   for item in items:
    row=next(r for r in item["rows"] if r["x"]==x)
    val=row["score"][metric]
    if anchor is not None:val=(val-anchor[0])/(anchor[1]-anchor[0])
    values.append(val)
   low,high=seed_interval(values,bootstrap_seed+x,bootstrap_replicates)
   output.append(dict(algorithm=alg,metric=metric,timesteps=x,
    n_independent_training_seeds=len(values),mean=float(np.mean(values)),
    median=float(np.median(values)),ci_lower=low,ci_upper=high,
    ci_level=.95 if low is not None else None,
    ci_eligible=len(values)>=3,
    source="actual deterministic checkpoint validation",
    seed_values=values))
 return output

def plot(aggregate,metric,profile,dest,*,normalized=False):
 import matplotlib
 matplotlib.use("Agg")
 from matplotlib import pyplot as plt
 fig,ax=plt.subplots(figsize=(9.2,5.3),layout="constrained")
 for alg in sorted({r["algorithm"] for r in aggregate}):
  items=[r for r in aggregate if r["algorithm"]==alg]
  xs=np.asarray([v["timesteps"] for v in items])/1e6
  ys=np.asarray([v["mean"] for v in items])
  count=items[0]["n_independent_training_seeds"]
  ln,=ax.plot(xs,ys,marker="o",markersize=3.5,linewidth=1.8,
              label=alg.upper()+" (n="+str(count)+" seeds)")
  if all(v["ci_eligible"] for v in items):
   ax.fill_between(xs,[v["ci_lower"] for v in items],
                   [v["ci_upper"] for v in items],alpha=.17,color=ln.get_color(),
                   label="95% seed bootstrap" if alg=="matd3" else None)
 ax.set_xlabel("Environment transitions (millions); = vector steps × parallel envs")
 ylabel=METRICS[metric][0]+(" (normalized by external anchors)" if normalized else "")
 if not normalized and METRICS[metric][1]:ylabel+=" ("+METRICS[metric][1]+")"
 ax.set_ylabel(ylabel)
 ax.set_title(profile.upper()+" | Deterministic checkpoint evaluation — "+metric)
 ax.grid(alpha=.22)
 ax.legend(loc="best",fontsize=9)
 if any(not r["ci_eligible"] for r in aggregate):
  ax.text(.02,.02,"PILOT / <3 independent TRAINING seeds: no confidence band",
          transform=ax.transAxes,fontsize=9,
          bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=".7"))
 if metric=="full15_success" and not normalized:ax.set_ylim(-.04,1.04)
 fig.savefig(dest.with_suffix(".png"),dpi=180)
 fig.savefig(dest.with_suffix(".svg"))
 plt.close(fig)

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--run",action="append",required=True,help="ALGORITHM:TRAIN_SEED:PROFILE:result.json")
 p.add_argument("--profile",choices=("v103","v105"),required=True)
 p.add_argument("--output-dir",required=True,type=Path)
 p.add_argument("--metric",action="append",choices=tuple(METRICS),default=None)
 p.add_argument("--require-checkpoint-snapshots",action="store_true")
 p.add_argument("--normalized-low",type=float)
 p.add_argument("--normalized-high",type=float)
 p.add_argument("--bootstrap-seed",type=int,default=2026)
 p.add_argument("--bootstrap-replicates",type=int,default=2000)
 args=p.parse_args(argv)
 if (args.normalized_low is None)!=(args.normalized_high is None):
  p.error("normalization requires BOTH fixed exogenous high and low anchors")
 if args.normalized_low is not None:
  if args.normalized_high<=args.normalized_low:p.error("invalid anchors")
  # Avoid using data-dependent best/worst over the submitted methods.
  if args.metric and any(m!="return" for m in args.metric):p.error("normalization only defined for raw return")
 anchor=(args.normalized_low,args.normalized_high) if args.normalized_low is not None else None
 runs=[parse_run(x,require_snapshots=args.require_checkpoint_snapshots) for x in args.run]
 if len({(r["algorithm"],r["training_seed"],r["profile"]) for r in runs})!=len(runs):
  p.error("Duplicate training seed in same algorithm/profile")
 if any(r["profile"]!=args.profile for r in runs):p.error("cannot mix V103 and V105 curves")
 outdir=args.output_dir;outdir.mkdir(parents=True,exist_ok=True)
 allrows=[]
 for metric in args.metric or ["return","gcs_delivery_pct","team_coverage_pct","full15_success"]:
  if anchor is not None and metric!="return":p.error("normalize only raw return")
  rows=collect(runs,metric,bootstrap_seed=args.bootstrap_seed,
               bootstrap_replicates=args.bootstrap_replicates,anchor=anchor)
  allrows.extend(rows)
  plot(rows,metric,args.profile,outdir/(metric+("_normalized" if anchor else "")),normalized=anchor is not None)
 with (outdir/"aggregated_checkpoint_eval.csv").open("w",newline="") as f:
  writer=csv.DictWriter(f,fieldnames=[
   "algorithm","metric","timesteps","n_independent_training_seeds","mean","median",
   "ci_lower","ci_upper","ci_level","ci_eligible","source"])
  writer.writeheader()
  writer.writerows({k:r[k] for k in writer.fieldnames} for r in allrows)
 record={"status":"REAL_EVAL_LOGS_PLOTTED","profile":args.profile,
  "runs":runs,"bootstrap_unit":"independent training run / seed, not eval episode",
  "bootstrap_replicates":args.bootstrap_replicates,
  "bootstrap_seed":args.bootstrap_seed,
  "95CI_policy":"Only >=3 independent TRAINING seeds; otherwise none",
  "x_axis":"env transitions=vector steps*env count",
  "interpolation":"none, intersection of actual checkpoint x",
  "normalized_return_anchor":anchor,
  "raw_reward_must_not_be_labeled_normalized":anchor is None,
  "sample_efficiency_paper_quality":all(r["ci_eligible"] for r in allrows),
  "rows":allrows}
 (outdir/"curve_provenance.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
 print(json.dumps({"status":record["status"],"algorithms":sorted(set(r["algorithm"] for r in runs)),
        "training_seeds":{alg:sorted(r["training_seed"] for r in runs if r["algorithm"]==alg)
              for alg in sorted(set(r["algorithm"] for r in runs))},
        "source_runs":len(runs),"rows":len(allrows),
        "publication_quality":record["sample_efficiency_paper_quality"],
        "output_dir":str(outdir)},sort_keys=True))
 return 0

if __name__=="__main__":raise SystemExit(main())
