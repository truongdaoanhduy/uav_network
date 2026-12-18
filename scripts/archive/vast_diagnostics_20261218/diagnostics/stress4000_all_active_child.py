"""Memory stress: 4000 active worlds, two real checkpoints replicated across 40 cohorts."""
from pathlib import Path
import json,sys
ROOT=Path('/root/uav-v421-pool4000');sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
from baselines_clean import unified_e2e_evaluation_v414 as evaluation
from scripts.eval_pool8100.worker import run_worker
from scripts.eval_pool8100.coordinator import evaluation_source_digest
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_pipeline')
digest=evaluation_source_digest()
requests=[json.loads(p.read_text()) for p in (base/'deferred/pool4000').glob('*.request.json')]
request=next(r for r in requests if r['evaluation_source_digest']==digest)
assert len(request['jobs'])==2
request['jobs']=request['jobs']*20
result=dict(allocated_envs=4000,active_envs=4000,logical_cohorts=40,unique_checkpoints=2,
    repeated_checkpoints_for_memory_stress=True,full_evaluation=False,ticks=0)
class Completed(Exception):pass
def stress(agent,pool,**kwargs):
    obs=pool.reset(seed=kwargs['seed'])
    assert not pool.wp.to_torch(pool.world.buffers['done']).any()
    for _ in range(2):
        cont,disc=agent.act(obs,explore=False)
        nxt,reward,term,trunc,done,info=pool.step(cont,disc,auto_reset=False)
        assert torch.isfinite(reward).all() and not info['overflow'].any()
        obs=info['reset_obs'];result['ticks']+=1
    torch.cuda.synchronize()
    result['free_total_bytes']=list(torch.cuda.mem_get_info())
    result['status']='PASS'
    raise Completed()
evaluation.evaluate_vectorized=stress
try:run_worker(request)
except Completed:pass
(base/'stress4000_active_two_ticks.json').write_text(json.dumps(result,indent=2)+'\n')
assert result.get('status')=='PASS'
print(json.dumps(result),flush=True)
