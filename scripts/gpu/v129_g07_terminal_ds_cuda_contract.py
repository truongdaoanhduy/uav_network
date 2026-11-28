#!/usr/bin/env python3
"""V129 actual CPU/CUDA G07 counterexample with explicit source path inspection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
import zhang_xue.gpu.kernels.mission_v79_kernels as kernels

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario',default='research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml')
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[2]
    expected=(root/'research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py').resolve()
    actual=Path(kernels.__file__).resolve()
    if actual != expected:
        raise RuntimeError(f'STALE_IMPORT: {actual} != {expected}. Set PYTHONPATH=research/zhang_xue/src:.')
    print('SOURCE_VERIFIED',actual,flush=True)
    p=GPUWorldV80Params.from_yaml(args.scenario,envs=1,device=args.device,seed=44)
    w=WarpParallelMissionV80(p)
    b=w.buffers;n=w.network.state
    tid=np.flatnonzero(b['truth'].numpy()[0]);assert len(tid)==15
    lat=b['gcs_tp'].numpy().copy();lat[0,tid]=1
    wp.copy(b['gcs_tp'],wp.array(lat,dtype=wp.uint8,device=args.device))
    pos=n.ledger_pos.numpy().copy();neg=n.ledger_neg.numpy().copy();gen=n.ledger_gen.numpy().copy()
    pos[0,6,0,tid]=2;neg[0,6,0,tid[0]]=2;gen[0,6,0,tid]=0
    wp.copy(n.ledger_pos,wp.array(pos,dtype=wp.uint16,device=args.device))
    wp.copy(n.ledger_neg,wp.array(neg,dtype=wp.uint16,device=args.device))
    wp.copy(n.ledger_gen,wp.array(gen,dtype=wp.int16,device=args.device))
    acts=wp.zeros((1,6,2),dtype=wp.float32,device=args.device)
    comm=wp.zeros((1,6),dtype=wp.int32,device=args.device)
    w.step(acts,comm)
    x={'ever':int(b['gcs_tp'].numpy()[0,tid].sum()),'active':int(b['gcs_tp_active'].numpy()[0,tid].sum()),
       'terminated':int(b['terminated'].numpy()[0]),'reason':int(b['termination_reason'].numpy()[0])}
    print('FIRST',x,flush=True)
    assert x['ever']==15 and x['active']==14 and x['terminated']==0 and not (x['reason']&4),x
    neg=n.ledger_neg.numpy().copy();neg[0,6,0,tid[0]]=0
    wp.copy(n.ledger_neg,wp.array(neg,dtype=wp.uint16,device=args.device))
    w.step(acts,comm)
    y={'ever':int(b['gcs_tp'].numpy()[0,tid].sum()),'active':int(b['gcs_tp_active'].numpy()[0,tid].sum()),
       'terminated':int(b['terminated'].numpy()[0]),'reason':int(b['termination_reason'].numpy()[0])}
    print('SECOND',y,flush=True)
    assert y['active']==15 and y['terminated']==1 and bool(y['reason']&4),y
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'gate':'V129_G07_GPU_ADVERSARIAL','source':str(actual),'first':x,'second':y,
        'status':'PASS','scope':'Adversarial DS success fixture; NOT whole-world CPU-Warp parity'},indent=2)+'\n')
    print('V129_G07_GPU_PASS',flush=True)
if __name__ == '__main__': main()
