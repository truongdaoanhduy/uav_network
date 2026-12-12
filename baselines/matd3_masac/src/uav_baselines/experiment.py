"""Experiment helpers: one base seed, separate reproducible random streams."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .matd3 import MATD3
from .masac import MASAC
from .diagnostics import saturation_report
from .activation_diagnostics import hidden_report,q_gradient_report


def seed_cpu(seed):
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_config(path):
    doc=json.loads(Path(path).read_text())
    algo=doc['algorithm']
    if algo not in ('matd3','masac'):raise ValueError('Only MATD3 and MASAC are supported')
    cfg=Config(**doc['config'])
    if cfg.device!='cpu':raise ValueError('This verified runner is CPU-only; GPU remains a separate experiment')
    return algo,cfg,doc


def make_agent(algo,cfg,seed):
    torch.manual_seed(seed)
    return (MATD3 if algo=='matd3' else MASAC)(cfg)


def state_hash(state):
    h=hashlib.sha256()
    def walk(x):
        if isinstance(x,torch.Tensor):
            h.update(str((tuple(x.shape),str(x.dtype))).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(str(k).encode());walk(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:walk(v)
        else:h.update(repr(x).encode())
    walk(state);return h.hexdigest()


@torch.no_grad()
def measure(agent,data,seed):
    raw=data['obs'];valid=data.get('valid_mask',torch.ones(raw.shape[0],dtype=torch.bool))
    if valid.ndim==1:valid=valid[:,None].expand(-1,agent.cfg.agents)
    alive=agent.alive(raw)&valid.bool()
    values=agent.actor(agent.obs_stats(raw))
    mean_logits=values[0]
    report=dict(critic_updates=agent.critic_updates,actor_updates=agent.actor_updates,
                deterministic_mean=saturation_report(mean_logits,alive),
                actor_sha256=state_hash(agent.actor.state_dict()),
                nonfinite_parameters=sum(int((~torch.isfinite(p)).sum()) for p in agent.parameters()),
                head_weight_norms=[float(n.head.weight.norm()) for n in agent.actor.nets])
    report['hidden_activations']=hidden_report(agent,data)
    if isinstance(agent,MATD3):report['q_gradient_probe']=q_gradient_report(agent,data)
    if isinstance(agent,MASAC):
        # Monitoring consumes its own fixed random stream and cannot alter training RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+700000)
            _,_,_,_,z,_,_=agent.policy(raw)
        report['sampled_policy']=saturation_report(z,alive)
        report['alpha_cont']=float(agent.alpha_cont)
        report['alpha_disc']=float(agent.alpha_disc)
        report['scale_mean']=float(values[1][alive].mean())
    return report


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
