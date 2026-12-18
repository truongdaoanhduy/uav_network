"""Measure allocation order without changing queues, population or preflight."""
from pathlib import Path
import argparse,gc,json,time,sys
ROOT=Path('/root/uav-v421-pool4000');sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
from baselines_clean.runtime_guards_v421 import make_env_v421
from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
p=argparse.ArgumentParser();p.add_argument('--order',required=True);args=p.parse_args()
configure_strict_fp32();device=torch.device('cuda:0');torch.cuda.set_device(device)
stages=[]
def snap(name):
    torch.cuda.synchronize()
    row=dict(stage=name,free_total=list(torch.cuda.mem_get_info()),torch_allocated=torch.cuda.memory_allocated(),
        torch_reserved=torch.cuda.memory_reserved())
    stages.append(row);print(json.dumps(row),flush=True)
def make(n):
    return make_env_v421(use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,disc_dim=8,horizon=1000,
        device=device,seed=1000000044,reward_mode='auto',strict_host_checks=False)
snap('before')
try:
    if args.order=='pool_first':
        pool=make(4000);snap('pool4000_created')
        reference=make(1);snap('reference_created')
    else:
        reference=make(1);snap('reference_created')
        pool=make(4000);snap('pool4000_created')
    assert pool.world.network.data['q_used'].shape[2]==200
    obs=pool.reset(seed=1000000044)
    cont=torch.zeros(4000,6,5,device=device);disc=torch.zeros(4000,6,dtype=torch.uint8,device=device)
    for _ in range(2):
        nxt,reward,term,trunc,done,info=pool.step(cont,disc,auto_reset=False)
        assert torch.isfinite(reward).all() and not info['overflow'].any()
    snap('two_real_4000_world_steps_completed')
    result=dict(status='PASS',order=args.order,stages=stages,allocated_envs=4000,reference_envs=1,queue_capacity=200)
except Exception as error:
    snap('construction_rejected')
    result=dict(status='REJECTED',order=args.order,stages=stages,error=repr(error))
output=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_pipeline')/('memory_'+args.order+'.json')
output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if args.order=='reference_first' and result['status']!='PASS':raise SystemExit(1)
