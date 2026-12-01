#!/usr/bin/env python3
"""Compare 12 independent Adam vs 2 fused Adam; does NOT enable in training.

A controlled kernel/optimizer parity microbenchmark with shared deterministic grads;
save/load compatibility and full CTDE update not validated.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--repeats',type=int,default=30)
    args=p.parse_args()
    import torch
    from copy import deepcopy
    from uav_network.algorithms.configuration.loader import load_learner_config
    from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision('highest')
    cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    torch.manual_seed(41)
    a=IndependentBMMMATD3(cfg,553,3318,'cuda:0')
    b=IndependentBMMMATD3(cfg,553,3318,'cuda:0')
    for k in ('actors','critics_q1','critics_q2','target_actors','target_q1','target_q2'):
        getattr(b,k).load_state_dict(getattr(a,k).state_dict())
    actors=list(b.actors.parameters())
    critics=[param for module in (*b.critics_q1,*b.critics_q2) for param in module.parameters()]
    m_actor=torch.optim.Adam(actors,lr=3e-4,fused=True)
    m_critic=torch.optim.Adam(critics,lr=3e-4,fused=True)
    fixedgrads={}
    for pa,pb in zip(a.parameters(),b.parameters()):
        if pa.requires_grad:
            g=torch.randn_like(pa)*.005
            fixedgrads[id(pa)]=g
            fixedgrads[id(pb)]=g.clone()
    # one MATD3 delayed actor step for each 2 critic steps
    n=args.warmup+args.repeats
    timer={'separate12':[],'merged2_fused':[]}
    for step in range(n):
        both_actor=(step%2==1)
        for kind,model,opts in (
            ('separate12',a,([*a.critic_opts]+([*a.actor_opts] if both_actor else []))),
            ('merged2_fused',b,([m_critic]+([m_actor] if both_actor else []))),
        ):
            for param in model.parameters():
                if param.requires_grad:
                    # Reapply identically generated gradient; actor delayed.
                    param.grad=fixedgrads[id(param)]
            torch.cuda.synchronize()
            tic=time.perf_counter()
            for opt in opts:opt.step()
            torch.cuda.synchronize()
            if step>=args.warmup:timer[kind].append(1000*(time.perf_counter()-tic))
    pairs=list(zip(a.parameters(),b.parameters()))
    delta=max(float((p-q).abs().max().item()) for p,q in pairs)
    relative=max(float(((p-q).abs()/q.abs().clamp_min(1e-5)).max().item()) for p,q in pairs)
    records={}
    for kind,v in timer.items():
        records[kind]={'median_ms':round(statistics.median(v),5),
                       'mean_ms':round(statistics.mean(v),5),
                       'p90_ms':round(sorted(v)[int(.9*(len(v)-1))],5)}
    result={'hardware':torch.cuda.get_device_name(),'fp32_matmul_precision':'highest',
            'scope':'optimizer.step() only; fixed synthetic gradients, not CTDE update or E2E',
            'independent_optimizer_count':12,'merged_fused_optimizer_count':2,
            'delayed_actor_schedule':'every 2 updates',
            'repeats':args.repeats,'warmup':args.warmup,
            'results':records,
            'ratio_separate_over_fused':records['separate12']['median_ms']/records['merged2_fused']['median_ms'],
            'max_param_absolute_delta':delta,'max_param_relative_delta':relative,
            'bit_exact':delta==0.,
            'merge_compatible_with_canonical_checkpoint':'NOT_VERIFIED',
            'not_enabled_in_training':True}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
