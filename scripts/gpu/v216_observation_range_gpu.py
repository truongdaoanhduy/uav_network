"""Real V157 64 GPU-world observation range audit for opt-in preprocessing.

Do NOT confuse declared Box bounds with empirical distribution. Report true
physical raw ranges and each mode's FP32 min/max, mask retention and L2.
"""
from __future__ import annotations
import json,sys,math
from pathlib import Path
import torch,warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
from scripts.gpu.v211_observation_preprocess import transform,SUPPORTED_MODES

SLICES={"telemetry":(0,14),"belief_true":(14,114),"belief_false":(114,214),
 "belief_unknown":(214,314),"age":(314,414),"own_cell_onehot":(414,514),
 "hello":(514,549),"saved_gcs_distance":(549,550),"action_mask":(550,553)}

def describe(x):
    return dict(min=float(x.min()),max=float(x.max()),mean=float(x.mean()),
      positive_outside_1=float((x>1.0).float().mean()),
      negative_outside_m1=float((x< -1.0).float().mean()),
      zero_fraction=float((x==0.0).float().mean()),
      l2_mean=float(torch.linalg.vector_norm(x,dim=-1).mean()))

def main():
    wp.init()
    dev=torch.device('cuda:0')
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision('highest')
    params=GPUWorldV80Params.from_yaml(
      ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
      envs=64,device='cuda:0',seed=44)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
        w=WarpParallelMissionV80(params);w.guard()
    outcome={}
    generator=torch.Generator(device=dev).manual_seed(1234)
    for step in range(49):
        if step in (0,1,4,12,24,48):
            raw=encode_actor_input_torch(
                wp.to_torch(w.buffers['obs']),
                wp.to_torch(w.buffers['mask']).float()).float()
            assert raw.shape==(64,6,553)
            result={}
            for mode in ('raw','map_affine','reference_center','semantic_minmax','semantic_centered'):
                z=transform(raw,mode)
                assert z.shape==raw.shape and z.dtype==torch.float32
                assert torch.equal(z[...,414:514],raw[...,414:514]) or mode=='map_affine'
                assert torch.equal(z[...,550:553],raw[...,550:553])
                result[mode]={'whole':describe(z),
                    'groups':{g:describe(z[...,a:b]) for g,(a,b) in SLICES.items()}}
            outcome[str(step)]=result
        if step==48:break
        action=torch.rand((64,6,2),device=dev,dtype=torch.float32,generator=generator).mul_(2).sub_(1)
        disc=torch.zeros((64,6),device=dev,dtype=torch.int32)
        w.step(wp.from_torch(action),wp.from_torch(disc))
    p=Path('/workspace/v216_evidence/REAL_GPU_OBSERVATION_RANGE_64W_49STEPS.json')
    p.parent.mkdir(parents=True,exist_ok=True)
    res={"source":"Real V157 Warp RTX3060 64 worlds, 49 steps, random action (diagnostic ONLY), seed44",
         "observation_shape":[64,6,553],"FP32":True,"samples":outcome,
         "note":"This diagnostic is NOT a trained policy distribution."}
    p.write_text(json.dumps(res,indent=2)+'\n')
    print("GPU_OBS_RANGE_AUDIT_PASS",p)
    for t in ('0','24','48'):
        for mode in ('raw','semantic_minmax','semantic_centered'):
            d=outcome[t][mode]['whole']
            print('step',t,mode, 'min',round(d['min'],5),'max',round(d['max'],5),'L2',round(d['l2_mean'],4),'fracoutside',round(d['positive_outside_1']+d['negative_outside_m1'],6))
if __name__=='__main__':main()
