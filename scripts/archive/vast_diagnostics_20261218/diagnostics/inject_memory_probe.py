"""Trace true per-kernel memory at Eval4000; optionally bound inject grid via grid-stride."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path('/root/uav-v421-pool4000');sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch,warp as wp
from baselines_clean import unified_e2e_evaluation_v414 as evaluation
from scripts.eval_pool8100.worker import run_worker
p=argparse.ArgumentParser();p.add_argument('--max-blocks',type=int,default=0);a=p.parse_args()
out=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_pipeline')
request_path=out/'deferred/pool4000/wave0000_gpu00_7d0f2342afe75d0d.request.json'
request=json.loads(request_path.read_text());events=[]
def memory(stage,**extra):
    torch.cuda.synchronize()
    row=dict(stage=stage,free_total=list(torch.cuda.mem_get_info()),torch_allocated=torch.cuda.memory_allocated(),
        torch_reserved=torch.cuda.memory_reserved(),**extra)
    events.append(row);print(json.dumps(row),flush=True)
class ProbeComplete(Exception):pass
def probe(agent,pool,**kwargs):
    memory('before_reset')
    obs=pool.reset(seed=kwargs['seed']);memory('after_reset')
    cont,disc=agent.act(obs,explore=False);memory('after_policy_action')
    original=pool.world._launch;seen=set()
    def trace(kernel,dim,args):
        if kernel.key not in seen:
            seen.add(kernel.key)
            try:props=wp.get_cuda_kernel_properties(kernel,device=pool.world.device,block_dim=256)
            except Exception as error:props=dict(error=repr(error))
            memory('before_kernel',kernel=kernel.key,dim=dim,properties=props)
        if a.max_blocks==-1 and kernel.key=='inject_v67_unfailed':
            return original(kernel,(dim[0],1),args)
        if a.max_blocks>0 and kernel.key=='inject_v67_unfailed':
            return wp.launch(kernel,dim=dim,inputs=args,device=pool.world.device,max_blocks=a.max_blocks)
        return original(kernel,dim,args)
    pool.world._launch=trace
    for tick in range(2):
        nxt,reward,term,trunc,done,info=pool.step(cont,disc,auto_reset=False)
        assert torch.isfinite(reward).all() and not info['overflow'].any()
        memory('real_4000_step_completed',tick=tick+1)
    raise ProbeComplete()
evaluation.evaluate_vectorized=probe
status='UNKNOWN'
try:run_worker(request)
except ProbeComplete:status='TWO_STEPS_PASS'
except Exception as error:
    status='FAILED';events.append(dict(error=repr(error)));print(repr(error),flush=True)
(out/('inject_memory_blocks'+str(a.max_blocks)+'.json')).write_text(json.dumps(dict(status=status,events=events),indent=2)+'\n')
if status!='TWO_STEPS_PASS':raise SystemExit(1)
