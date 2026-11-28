#!/usr/bin/env python3
"""V135 DS-only independent-vs-correlated sensing sensitivity analysis.

A synthetic stress test of *evidence independence* using the actual V133
Dempster-Shafer count-to-mass code, not an estimate of real UAV sensor noise.
No source canonical modification, no paper-derived fitted rho. Revisit 20
times of a cell; truth=empty/T. The correlated Markov-resampling model
preserves marginal Pf/Pd but repeats the prior outcome with probability rho.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from zhang_xue.belief.dempster_shafer import counts_to_canonical_ds_stable

def wilson(y:int,n:int,z:float=1.959963984540054):
    p=y/n
    d=1+z*z/n
    center=(p+z*z/(2*n))/d
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0.,center-radius)),float(min(1.,center+radius))]

def study(seed:int=44,replicates:int=30000,visits:int=20,
          pd:float=.85,pf:float=.03,mass:float=.80,
          cutoff:float=.90,uncertainty:float=.20):
    if replicates<100 or visits<2 or visits>1000:raise ValueError("Invalid study dimensions")
    if not (0<pf<pd<1 and 0<mass<1):raise ValueError("Invalid probabilities")
    if not (0<cutoff<1 and 0<uncertainty<1):raise ValueError("Invalid DS thresholds")
    # Exact original CPU DS code, tabulated for all 0..N counts.
    positive=np.zeros((visits+1,visits+1),dtype=np.float64)
    ignorance=np.zeros_like(positive)
    for n in range(visits+1):
        for p in range(visits+1-n):
            mt,_,mu=counts_to_canonical_ds_stable(p,n,mass,mass)
            positive[p,n]=mt;ignorance[p,n]=mu
    valid=(positive>=cutoff)&(ignorance<=uncertainty)
    out=[]
    for true_target in (False,True):
        marginal=pd if true_target else pf
        for rho in (0.0,0.50,0.95,1.0):
            rng=np.random.default_rng(seed+int(true_target)*100000+int(rho*10000))
            prev=np.zeros(replicates,dtype=np.bool_)
            p=np.zeros(replicates,dtype=np.int32)
            n=np.zeros(replicates,dtype=np.int32)
            ever=np.zeros(replicates,dtype=np.bool_)
            first=np.full(replicates,-1,dtype=np.int16)
            for v in range(visits):
                fresh=rng.random(replicates)<marginal
                obs=fresh if v==0 else np.where(rng.random(replicates)<rho,prev,fresh)
                prev=obs
                p+=obs.astype(np.int32)
                n+=(~obs).astype(np.int32)
                active=valid[p,n]
                first=np.where((first<0)&active,v+1,first)
                ever|=active
            active=valid[p,n]
            count_ever=int(ever.sum())
            count_active=int(active.sum())
            out.append(dict(
                truth="TARGET" if true_target else "EMPTY",
                rho=rho,replicates=replicates,visits=visits,
                base_sensor_positive_marginal=marginal,
                ds_mass_per_positive_negative=mass,
                first_confirm_as_early_as=2,
                ever_confirmed_count=count_ever,
                ever_confirmed_probability=count_ever/replicates,
                ever_confirmed_wilson95=wilson(count_ever,replicates),
                active_final_confirmed_count=count_active,
                active_final_confirmed_probability=count_active/replicates,
                active_final_wilson95=wilson(count_active,replicates),
                first_confirmation_visit_mean_conditional=(
                    float(first[ever].mean()) if count_ever else None),
            ))
    indep_two_fp=pf*pf
    correlated_two_fp_at_rho1=pf
    return dict(
        context="synthetic controlled temporal-correlation stress, NOT calibration of V133 sensor",
        implementation_source="zhang_xue.belief.dempster_shafer.counts_to_canonical_ds_stable",
        assumptions="repeat last binary outcome with probability rho; otherwise fresh Bernoulli with same Pd/Pf",
        seed=seed,replicates=replicates,visits=visits,
        nominal_pd=pd,nominal_pf=pf,reliability_mass=mass,
        confirm_th=cutoff,ignorance_ceiling=uncertainty,
        theoretical_two_FP_independent=indep_two_fp,
        theoretical_two_FP_fully_correlated=correlated_two_fp_at_rho1,
        raw_runs=out,
        decisions=[
            "The current V133 generator is independent/keyed per step; this study deliberately introduces noncanonical positive serial correlation.",
            "Do not increase mf/me, change reward, or claim field-accurate TP/FP rates based on these sensitivity values.",
            "If field sensor shows positive temporal correlation, use provenance-aware evidence/decorrelation as a separately benchmarked scenario variant.",
            "False confirmation in a cell is NOT the same as false delivery at GCS; MAC connectivity and ground-truth ledger are excluded.",
        ],
    )

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--replicates",type=int,default=30000)
    p.add_argument("--visits",type=int,default=20)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error("Refuse overwrite")
    st=time.perf_counter()
    data=study(args.seed,args.replicates,args.visits)
    data["wall_seconds"]=time.perf_counter()-st
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for row in data["raw_runs"]:
        print("V135_DS_TEMPORAL_STRESS",json.dumps(row,allow_nan=False),flush=True)
    print("V135_DS_STRESS_COMPLETE",data["wall_seconds"],args.output,flush=True)

if __name__=="__main__":main()
