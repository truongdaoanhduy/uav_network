"""Inspect recorded inputs before changing learner preprocessing."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from uav_baselines import Config,MATD3
from uav_baselines.experiment import seed_cpu

p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed_cpu(44)
with np.load(a.dataset,allow_pickle=False) as f:
    obs=f['obs'].reshape(-1,6,90).copy();valid=f['valid_mask'].reshape(-1).astype(bool)
alive=obs[...,9]>.5;x=obs[alive & valid[:,None]].astype(np.float64)
mean=x.mean(0);std=x.std(0);constant=np.flatnonzero(np.ptp(x,axis=0)<1e-10)
rows=[dict(index=j,min=float(x[:,j].min()),max=float(x[:,j].max()),mean=float(mean[j]),
           std=float(std[j]),unique_values=int(np.unique(x[:,j]).size)) for j in range(x.shape[1])]
initial={}
for act in ['tanh','relu']:
    torch.manual_seed(44);agent=MATD3(Config(agents=6,obs_dim=90,cont_dim=4,disc_dim=8,alive_index=9,activation=act))
    with torch.no_grad():
        h=torch.from_numpy(x.astype(np.float32));layers=[]
        for module in agent.actor.nets[0].body:
            before=h;h=module(h)
            if isinstance(module,(torch.nn.Tanh,torch.nn.ReLU)):
                derivative=1-h.square() if isinstance(module,torch.nn.Tanh) else (before>0).float()
                layers.append(dict(type=type(module).__name__,pre_abs_max=float(before.abs().max()),
                    mean_local_derivative=float(derivative.mean()),zero_local_derivative_pct=float((derivative==0).float().mean()*100),
                    tanh_sat99_pct=float((h.abs()>.99).float().mean()*100) if act=='tanh' else None))
        initial[act]=layers
d=dict(seed=44,dataset_sha256=hashlib.sha256(a.dataset.read_bytes()).hexdigest(),valid_agent_observations=len(x),
       raw_min=float(x.min()),raw_max=float(x.max()),global_mean=float(x.mean()),global_std=float(x.std()),
       nonfinite=int((~np.isfinite(x)).sum()),outside_minus1_plus1_pct=float(np.mean(np.abs(x)>1)*100),
       constant_feature_indices=constant.tolist(),constant_feature_values=mean[constant].tolist(),
       feature_stats=rows,initial_hidden=initial,
       scope='Actual recorded dataset and untrained networks only; initial ReLU check changes both networks but measures actor only; no training')
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in d.items() if k!='feature_stats'},indent=2))
