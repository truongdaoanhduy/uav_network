#!/usr/bin/env python3
"""V151 actual-checkpoint sample efficiency curves, 1 seed; no invented CI/normalization."""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
def load(spec):
    label,p=spec.split(":",1)
    p=Path(p).resolve()
    if p.suffix==".json" and not p.name.endswith(".validation.jsonl"):
        p=p.with_suffix(".validation.jsonl")
    if not p.is_file():raise FileNotFoundError(p)
    rows=[]
    for n,line in enumerate(p.read_text().splitlines(),1):
        if not line.strip():continue
        d=json.loads(line);v=d["evaluation"]
        if v.get("deterministic") is not True:raise ValueError(f"{p}:{n} eval nondeterministic")
        n_ep=int(v["completed_episodes"])
        if n_ep<1:raise ValueError(f"{p}:{n} completed no evaluation episodes")
        x=int(d["true_transition_count"]);step=int(d["vector_step"]);envs=int(d["envs"])
        if x!=step*envs:raise ValueError("world transitions axis is not vector steps × envs")
        if rows and x<=rows[-1]["x"]:raise ValueError("nonmonotonic transitions")
        score=v["metrics"]
        ret=float(score["return"]["mean"])
        if not math.isfinite(ret):raise ValueError("nonfinite episodic return")
        rows.append({"x":x,"vector_step":step,"train_episodes":int(d.get("training_episodes_completed",0)),
                     "eval_episodes":n_ep,"return_mean":ret,"return_iqm":float(score["return"]["iqm"]),
                     "return_std":float(score["return"]["std"]),
                     "delivery_pct":float(score["gcs_delivery_pct"]["mean"]),
                     "coverage_pct":float(score["team_coverage_pct"]["mean"]),
                     "full15_success":float(score["full15_success"]["mean"])})
    if not rows:raise ValueError("no real validation checkpoint data")
    return label,p,rows
def analysis(specs,low=None,high=None,ema_alpha=1.0):
    if (low is None)!=(high is None):raise ValueError("normalization needs BOTH externally fixed anchors")
    if low is not None and (not math.isfinite(low) or not math.isfinite(high) or high<=low):
        raise ValueError("invalid fixed reward anchors")
    if not 0<ema_alpha<=1:raise ValueError("ema_alpha must be in (0,1]")
    bundle=[];points=[]
    for spec in specs:
        label,p,rows=load(spec)
        sm=None
        for d in rows:
            y=(d["return_mean"]-low)/(high-low) if low is not None else d["return_mean"]
            sm=y if sm is None else ema_alpha*y+(1-ema_alpha)*sm
            points.append({"algorithm":label,"train_seed":44,**d,
                           "plot_value":y,"plot_ema":sm,"normalized":low is not None})
        bundle.append({"label":label,"validation_jsonl":str(p),
                       "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"points":len(rows)})
    return bundle,points
def emit(specs,out,low=None,high=None,ema_alpha=1.0):
    records,points=analysis(specs,low,high,ema_alpha)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (out/"sample_efficiency_points.csv").open("w",newline="") as f:
        fields=["algorithm","train_seed","x","vector_step","train_episodes","eval_episodes",
                "return_mean","return_iqm","return_std","delivery_pct","coverage_pct","full15_success",
                "plot_value","plot_ema","normalized"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(points)
    meta={"status":"REAL_CHECKPOINT_EVAL_ONLY","runs":records,"source_points":len(points),
          "y_axis":"Normalized episodic return" if low is not None else "RAW episodic return",
          "x_axis":"World transitions (millions) = vector steps × parallel environments",
          "normalization_fixed_exogenous_anchors":[low,high] if low is not None else None,
          "single_training_seed_no_seed_CI":True,"EMA_ALPHA":ema_alpha,
          "no_missing_points_interpolated":True,
          "important":"A single training seed cannot support 95% across-seed confidence bands"}
    (out/"plot_manifest.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9.5,5.4),layout="constrained")
        for record in records:
            vals=[p for p in points if p["algorithm"]==record["label"]]
            xs=[p["x"]/1e6 for p in vals]
            ys=[p["plot_ema"] for p in vals]
            ax.plot(xs,ys,marker="o",markersize=3,linewidth=1.8,
                    label=f'{record["label"]} (n=1 seed)')
            if ema_alpha<1:
                ax.plot(xs,[p["plot_value"] for p in vals],alpha=.2,linewidth=.7)
        ax.set_xlabel("Number of collected world transitions (millions)")
        ax.set_ylabel(meta["y_axis"])
        ax.set_title("V151 | Deterministic validation on 100 episodes per checkpoint")
        ax.grid(alpha=.22);ax.legend(loc="best")
        ax.text(.02,.02,"1 training seed: pilot only; no across-seed confidence interval",
                transform=ax.transAxes,fontsize=8)
        fig.savefig(out/"sample_efficiency.png",dpi=180)
        fig.savefig(out/"sample_efficiency.svg")
        plt.close(fig)
        meta["plot_generated"]=True
    except ImportError:meta["plot_generated"]=False
    (out/"plot_manifest.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    return meta
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",action="append",required=True,help="ALGORITHM:result.json or validation.jsonl")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--normalized-low",type=float)
    p.add_argument("--normalized-high",type=float)
    p.add_argument("--ema-alpha",type=float,default=1.0)
    a=p.parse_args()
    print(json.dumps(emit(a.run,a.output_dir,a.normalized_low,a.normalized_high,a.ema_alpha),indent=2))
if __name__=="__main__":main()
