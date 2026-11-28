#!/usr/bin/env python3
"""P03 held-out evaluation: seed-cluster hierarchical IQM + percentile bootstrap.

This is NOT rliable's multi-task stratified bootstrap; it is a single-scenario
seed-cluster variant. Each training seed (not each heldout episode) is an
independent experimental unit. Report uncertainty honestly at low seed counts.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

METRICS=("return","gcs_delivery_pct","team_coverage_pct","full15_success",
         "safety_failed","false_confirmed_cells","battery_pct")

def iqm(values):
    arr=np.sort(np.asarray(values,dtype=np.float64))
    n=arr.size
    if not n:raise ValueError("No values for IQM")
    x=np.arange(n,dtype=np.float64)
    w=np.maximum(0.0,np.minimum(x+1,0.75*n)-np.maximum(x,0.25*n))
    return float(np.dot(w,arr)/(0.5*n))

def extract_record(path,expected_seed,expected_eval_seed,selection,expected_alg):
    d=json.loads(Path(path).read_text())
    if d.get("algorithm") is not None and d["algorithm"]!=expected_alg:
        raise ValueError("Algorithm mismatch for "+str(path))
    if selection=="final":
        ev=d.get("heldout_evaluation")
    elif selection=="best":
        ev=d.get("evaluation",d.get("heldout_evaluation"))
    else:raise ValueError("Selection must be 'final' or 'best'")
    if not isinstance(ev,dict) or "episode_records" not in ev:
        raise ValueError("Per-episode held-out records required: "+str(path))
    if int(ev.get("eval_seed",-1))!=int(expected_eval_seed):
        raise ValueError("Heldout eval seed mismatch: "+str(path))
    count=int(ev.get("completed_episodes",0))
    if count!=int(ev.get("eval_episodes_requested",-1)) or count<1:
        raise ValueError("Incomplete episode evaluation: "+str(path))
    records={}
    for k in METRICS:
        vals=np.asarray(ev["episode_records"].get(k,[]),dtype=np.float64)
        if vals.ndim!=1 or len(vals)!=count or not np.all(np.isfinite(vals)):
            raise ValueError("Missing/invalid episode records: "+k+" "+str(path))
        records[k]=vals
    return records

def summarize_seed_clusters(seed_runs,reps=3000,boot_seed=2026):
    """With one scenario, bootstrap training seeds THEN episodes within seeds."""
    keys=sorted(seed_runs)
    if len(keys)<2:raise ValueError("Need >=2 training seeds; 3-5+ recommended")
    rng=np.random.default_rng(int(boot_seed))
    results={}
    for metric in METRICS:
        arrays=[seed_runs[k][metric] for k in keys]
        means=np.array([a.mean() for a in arrays],dtype=np.float64)
        observed_iqm=iqm(means)
        observed_mean=float(means.mean())
        iqms=np.empty(reps)
        avg=np.empty(reps)
        for j in range(reps):
            picks=rng.integers(0,len(keys),len(keys))
            vals=np.array([rng.choice(arrays[i],size=len(arrays[i]),replace=True).mean()
                           for i in picks],dtype=np.float64)
            iqms[j]=iqm(vals)
            avg[j]=vals.mean()
        results[metric]={
          "iqm_of_training_seed_means":observed_iqm,
          "iqm_ci95":[float(np.percentile(iqms,2.5)),float(np.percentile(iqms,97.5))],
          "mean_of_training_seed_means":observed_mean,
          "mean_ci95":[float(np.percentile(avg,2.5)),float(np.percentile(avg,97.5))],
          "training_seeds":len(keys),
          "heldout_episodes_total":int(sum(len(a) for a in arrays)),
          "per_seed_means":{str(k):float(v) for k,v in zip(keys,means)},
        }
    return results

def run(manifest, *, expected_eval_seed=10044,reps=3000,boot_seed=2026,min_seeds=3):
    spec=json.loads(Path(manifest).read_text())
    if not isinstance(spec,list):raise ValueError("Manifest must be a list")
    groups={}
    for item in spec:
        algorithm=item["algorithm"].lower()
        selection=item["selection"].lower()
        if algorithm not in ("matd3","masac"):
            raise ValueError("Unsupported algorithm")
        if selection not in ("best","final"):raise ValueError("Unsupported selection")
        seed=int(item["seed"])
        group=groups.setdefault((algorithm,selection),{})
        if seed in group:raise ValueError("Duplicate training seed in one algorithm/selection")
        path=Path(item["path"])
        if not path.is_absolute():path=Path(manifest).parent/path
        group[seed]=extract_record(path,seed,expected_eval_seed,selection,algorithm)
    output={"method":"hierarchical percentile bootstrap; resample training seeds first, then heldout episodes",
            "distinct_training_seed_is_statistical_unit":True,
            "not_multi_task_rliable_stratified_bootstrap":True,
            "bootstrap_replicates":int(reps),"bootstrap_rng_seed":int(boot_seed),
            "heldout_seed":int(expected_eval_seed),
            "results":{}}
    for (algorithm,selection),records in sorted(groups.items()):
        if len(records)<min_seeds:
            raise ValueError(f"{algorithm}/{selection} only {len(records)} seeds, need at least {min_seeds}")
        output["results"][algorithm+"_"+selection]=summarize_seed_clusters(
            records,reps=reps,boot_seed=boot_seed)
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--eval-seed",type=int,default=10044)
    p.add_argument("--bootstrap-reps",type=int,default=3000)
    p.add_argument("--bootstrap-seed",type=int,default=2026)
    p.add_argument("--min-seeds",type=int,default=3)
    a=p.parse_args()
    if a.output.exists():p.error("Output already exists")
    if a.bootstrap_reps<100 or a.min_seeds<2:p.error("Bootstrap reps>=100, min seeds>=2")
    res=run(a.manifest,expected_eval_seed=a.eval_seed,
            reps=a.bootstrap_reps,boot_seed=a.bootstrap_seed,min_seeds=a.min_seeds)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"output":str(a.output),"groups":list(res["results"])},indent=2))

if __name__=="__main__":main()
