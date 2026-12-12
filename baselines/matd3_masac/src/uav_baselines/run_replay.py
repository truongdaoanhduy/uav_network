"""One-seed, fixed-budget comparison on the existing real UAV replay."""
import argparse
from dataclasses import asdict
import hashlib
import time
import numpy as np
import torch
from pathlib import Path
from .experiment import seed_cpu,load_config,make_agent,measure,state_hash,write_json

DATA_SHA='7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=44)
    p.add_argument('--updates',type=int,default=1000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--log-every',type=int,default=100);a=p.parse_args()
    if min(a.updates,a.batch,a.log_every)<1:p.error('budgets must be positive')
    a.out.mkdir(parents=True,exist_ok=False);seed_cpu(a.seed)
    algo,cfg,doc=load_config(a.config)
    sha=hashlib.sha256(a.dataset.read_bytes()).hexdigest()
    if sha!=DATA_SHA:raise ValueError('Replay SHA256 differs from the verified dataset')
    with np.load(a.dataset,allow_pickle=False) as f:
        data={k:torch.from_numpy(f[k].copy()).flatten(0,1).contiguous() for k in f.files}
    for k,v in data.items():
        if v.is_floating_point() and not torch.isfinite(v).all():raise ValueError('nonfinite '+k)
    data['act_disc']=data['act_disc'].long()
    agent=make_agent(algo,cfg,a.seed)
    valid=data['valid_mask'].bool()
    if valid.ndim==1:valid=valid[:,None]
    agent.obs_stats.observe(data['obs'],agent.alive(data['obs'])&valid)
    schedule=torch.randint(data['obs'].shape[0],(a.updates,a.batch),
                           generator=torch.Generator().manual_seed(a.seed+100000))
    np.save(a.out/'minibatch_schedule.npy',schedule.numpy(),allow_pickle=False)
    protocol=dict(algorithm=algo,config=asdict(cfg),config_document=doc,base_seed=a.seed,
                  repeats=1,critic_update_budget=a.updates,batch=a.batch,dataset_sha256=sha,
                  schedule_sha256=state_hash(schedule),init_actor_sha256=state_hash(agent.actor.state_dict()),
                  init_critic_sha256=state_hash(agent.critic.state_dict()),
                  normalizer='fit once on training replay; then frozen' if cfg.obs_normalization else 'disabled',torch=torch.__version__,device='cpu',
                  scope='Offline stability/prototype only; not online convergence or multi-seed validation')
    write_json(a.out/'PROTOCOL.json',protocol)
    torch.manual_seed(a.seed+3000);started=time.perf_counter();trace=[]
    with (a.out/'trace.jsonl').open('x') as f:
        def log(metrics=None):
            row=measure(agent,data,a.seed)
            if metrics is not None:row['update_metrics']=metrics
            trace.append(row)
            f.write(__import__('json').dumps(row,allow_nan=False)+'\n');f.flush()
            print(__import__('json').dumps(dict(updates=agent.critic_updates,
                  **row['deterministic_mean']['overall'])),flush=True)
            if row['nonfinite_parameters']:raise FloatingPointError('Nonfinite model parameter')
        log()
        for step,indices in enumerate(schedule,1):
            metrics=agent.update({k:v[indices] for k,v in data.items()})
            if any(not np.isfinite(v) for v in metrics.values() if isinstance(v,(float,int))):
                raise FloatingPointError('Nonfinite training metric')
            if step%a.log_every==0 or step==a.updates:log(metrics)
    snapshot=agent.checkpoint();torch.save(snapshot,a.out/'learner.pt')
    final=dict(protocol=protocol,elapsed_s=time.perf_counter()-started,initial=trace[0],final=trace[-1],
               max_observed_sat99_pct=max(x['deterministic_mean']['overall']['sat99_pct'] for x in trace),
               max_observed_zero_gradient_pct=max(x['deterministic_mean']['overall']['zero_component_gradient_pct'] for x in trace),
               learner_state_sha256=state_hash(snapshot),checkpoint_scope='CPU learner and Torch RNG only')
    write_json(a.out/'RESULT.json',final)
    print('COMPLETED '+str(a.out),flush=True)


if __name__=='__main__':main()
