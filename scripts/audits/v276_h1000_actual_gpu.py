"""Actual GPU world H1000 hover paired seeded episode check; no learner/ground-truth policy."""
from __future__ import annotations
import argparse,json,time
import numpy as np,warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80

def run(envs,seed,cooldown,steps):
    path='research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
    overrides=(f'sensor_revisit_cooldown_steps={cooldown}',)
    params=GPUWorldV80Params.from_yaml(path,envs=envs,device='cuda:0',seed=seed,scenario_overrides=overrides)
    w=WarpParallelMissionV80(params)
    a=wp.zeros((envs,6,2),dtype=wp.float32,device='cuda:0')
    d=wp.array(np.ones((envs,6),dtype=np.int32),dtype=wp.int32,device='cuda:0')
    snapshots=[]
    t0=time.monotonic()
    truth_at_reset=w.buffers['truth'].numpy().copy()
    initial_positions=w.buffers['positions'].numpy().copy()
    for i in range(steps):
        w.step(a,d)
        if i+1 in (100,500,steps):
            b=w.buffers
            fp=b['gcs_fp_ever'].numpy().sum(axis=1)
            tp=b['gcs_tp'].numpy().sum(axis=1)
            gen=w.network.data['ledger_gen'].numpy()
            own=np.zeros((envs,400),bool)
            for u in range(6):own |= gen[:,u,u,:]>=0
            snaps=dict(step=i+1,mean_gcs_ever_fp=float(fp.mean()),max_fp=int(fp.max()),
                worlds_with_fp=int((fp>0).sum()),mean_gcs_tp=float(tp.mean()),
                mean_team_seen_cells=float(own.sum(axis=1).mean()),
                min_battery_j=float(b['battery'].numpy().min()),
                finished=int((b['done'].numpy()>0).sum()),fail=int((b['failed'].numpy()>0).sum()),
                overflow=int((w.network.data['overflow'].numpy()>0).sum()),
                finite=bool(np.isfinite(b['obs'].numpy()).all() and np.isfinite(b['reward'].numpy()).all()))
            snapshots.append(snaps)
            print('HOVER',seed,cooldown,snaps,flush=True)
    out={'seed':seed,'cooldown':cooldown,'envs':envs,'steps':steps,'elapsed_s':time.monotonic()-t0,
         'snapshots':snapshots,'initial_truth_checksum':int(truth_at_reset.sum()),'initial_positions_checksum':float(initial_positions.sum())}
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--envs',type=int,default=32)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--output',default='/tmp/v276_h1000_gpu_actual.json')
    x=p.parse_args()
    r=[]
    for seed in (44,45):
        for cooldown in (0,5):
            r.append(run(x.envs,seed,cooldown,x.steps))
    with open(x.output,'w') as f:json.dump({'experiment':'V275 actual GPU H1000 stationary UAV benchmark, zero XY action; only cooldown varied','run':r},f,indent=2)
    print('RESULT_FILE',x.output,flush=True)

if __name__=='__main__':main()
