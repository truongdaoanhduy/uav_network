"""Microbenchmark PHY update E1024; includes CPU RNG transfer for V271 trial.

For fixed positions only, NOT a full learner, MAC, or complete vector step.
"""
import argparse
import json
from time import perf_counter
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from scripts.audits.v271_sinr_shadow_multipath_gpu import attach_shadow_multipath_world


def bench(model:str,envs:int,n:int,device:str,scenario:str):
    params=GPUWorldV80Params.from_yaml(scenario,envs=envs,seed=44,device=device)
    world=attach_shadow_multipath_world(model,44)(params)
    for _ in range(5):world._update_phy()
    wp.synchronize_device(device)
    times=[]
    for _ in range(n):
        t=perf_counter();world._update_phy();wp.synchronize_device(device)
        times.append((perf_counter()-t)*1000)
    return {'model':model,'envs':envs,'samples':n,'median_ms':float(np.median(times)),
            'mean_ms':float(np.mean(times)),'p95_ms':float(np.quantile(times,.95))}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--envs',type=int,default=1024)
    p.add_argument('--n',type=int,default=40)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--scenario',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    out=[bench(model,a.envs,a.n,a.device,a.scenario) for model in ('base','shadow','multipath','full')]
    for row in out:print('V271_PHY_PERF',json.dumps(row),flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
