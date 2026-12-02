#!/usr/bin/env python3
"""Real RTX CUDA counterfactual: square->disk BEFORE and AFTER V80 accel+shield."""
from __future__ import annotations
import json,os,sys
from pathlib import Path
import numpy as np
import torch,warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.gpu.v215_disk_math import square_to_disk
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80, GPUWorldV80Params
from zhang_xue.gpu.kernels.mission_v80_shield import _decode_disk_v215

@wp.kernel
def decoder_kernel(a:wp.array2d(dtype=wp.float32), out:wp.array2d(dtype=wp.float32), mode:int):
    t=wp.tid()
    d=_decode_disk_v215(a[t,0],a[t,1],mode)
    out[t,0]=d[0];out[t,1]=d[1]

def _world():
    cfg=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',envs=16,device='cuda:0',seed=44)
    return WarpParallelMissionV80(cfg)

def _t(world,k):return wp.to_torch(world.buffers[k]).clone()

def main():
    wp.init()
    assert torch.cuda.is_available()
    paired={}
    for mode in (0,1,2,3):
        os.environ['UAV_V215_DISK_MODE']=str(mode)
        os.environ['UAV_V215_DISK_PENALTY_WEIGHT']='0'
        pair_summaries=[]
        for xx,yy in (((.8,.8),(1.,1.)),((.1,.1),(.2,.2))):
            a=np.array([xx,yy],dtype=np.float32)
            inp=torch.tensor(a,device='cuda:0',dtype=torch.float32)
            out=torch.zeros_like(inp)
            wp.launch(decoder_kernel,dim=2,inputs=[wp.from_torch(inp),wp.from_torch(out),mode],device='cuda:0')
            decoded=out.cpu().numpy().tolist()
            cpu=square_to_disk(a,mode).tolist()
            assert np.max(np.abs(np.asarray(cpu)-np.asarray(decoded)))<3e-6,(mode,cpu,decoded)
            w1,w2=_world(),_world()
            a1=torch.tensor(xx,device='cuda:0',dtype=torch.float32).reshape(1,1,2).expand(16,6,2).contiguous()
            a2=torch.tensor(yy,device='cuda:0',dtype=torch.float32).reshape(1,1,2).expand(16,6,2).contiguous()
            disc=torch.zeros((16,6),dtype=torch.int32,device='cuda:0')
            for w,a in ((w1,a1),(w2,a2)):
                w.step(wp.from_torch(a),wp.from_torch(disc))
            diffs={}
            for k in ('candidates','v_safe','positions','velocities','reward'):
                diffs[k]=float((_t(w1,k).float()-_t(w2,k).float()).abs().max().item())
            item={'proposed':[[float(n) for n in xx],[float(n) for n in yy]],
                  'decoded_u':decoded,
                  'decoded_nominal_speed_difference_mps':float(np.linalg.norm((np.asarray(cpu[0])-np.asarray(cpu[1]))*15)),
                  'after_acceleration_and_shield_maxdiff':diffs}
            pair_summaries.append(item)
        paired[str(mode)]=pair_summaries
    out={'gpu':'RTX3060','seed':44,'worlds':16,'fp32':True,'before_accel_decoder_verified_CPU_GPU':True,
         'pairs':paired,'interpretation': 'One-to-one of square-to-disk decoder does NOT guarantee action-to-candidate injective because v_max+acceleration cap. Differentiability also not proof of improved learning.'}
    p=Path('/workspace/v215_evidence/REAL_GPU_V215_DECODER_ALIASING_MATRIX.json')
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(out,indent=2)+'\n')
    print('GPU_V215_MATRIX_SUCCESS',json.dumps(out),flush=True)

if __name__=='__main__':main()
