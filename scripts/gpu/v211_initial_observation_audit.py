"""Reproduce step0 channel-range and input norm audit on the REAL V157 Warp world.

This diagnostic is separate from training, does not mutate source or simulation.
Use `PYTHONPATH=$PWD:$PWD/research/zhang_xue/src python ...` on CUDA host.
"""
from __future__ import annotations
import json,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'research/zhang_xue/src'):
    if str(path) not in sys.path:sys.path.insert(0,str(path))
from scripts.gpu.v211_observation_preprocess import MODES,transform

def main():
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    wp.init()
    params=GPUWorldV80Params.from_yaml(
        ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
        envs=64,device='cuda:0',seed=44)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
        world=WarpParallelMissionV80(params)
        world.guard()
    obs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),
                                wp.to_torch(world.buffers['mask']).float()).float()
    assert tuple(obs.shape)==(64,6,553)
    slices={'telemetry':(0,14),'m_T':(14,114),'m_F':(114,214),'m_U':(214,314),
            'AoI':(314,414),'own_loc':(414,514),'hello':(514,549),'mask':(549,553)}
    def measure(x):
        return {'min':float(x.min()),'max':float(x.max()),'mean':float(x.mean()),
               'ones_per_uav':float((x==1).sum(dim=-1).float().mean()),
               'L2_mean':float(torch.linalg.vector_norm(x,dim=-1).mean())}
    out={'protocol':'V157 t0 seed44 64 worlds x 6 UAVs FP32 raw encoder',
         'shape':list(obs.shape),
         'groups':{name:measure(obs[...,a:b]) for name,(a,b) in slices.items()},
         'hypothesis_tests':{}}
    for mode in MODES:
        z=transform(obs,mode)
        if mode!='raw':assert torch.equal(z[...,549:553],obs[...,549:553])
        mean=z.mean(dim=(0,1))
        mapz=z[...,14:514]
        out['hypothesis_tests'][mode]={
            'map_mean':float(mapz.mean()),
            'map_L2_mean':float(torch.linalg.vector_norm(mapz,dim=-1).mean()),
            'full_obs_L2_mean':float(torch.linalg.vector_norm(z,dim=-1).mean()),
            'uncentered_mean_vector_squared_norm':float(mean.square().sum()),
            'map_mean_vector_squared_norm':float(mapz.mean(dim=(0,1)).square().sum()),
            'obs_min':float(z.min()),'obs_max':float(z.max())}
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
