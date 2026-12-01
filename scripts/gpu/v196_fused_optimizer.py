"""Opt-in CUDA fused Adam replacement BEFORE any optimizer has stepped.

Do not advertise an empirically unmeasured speedup. This changes optimizer
backend only, not gradient math, and is only enabled on the experimental profile.
"""
from __future__ import annotations


def enable_fused_adam(learner):
    import torch
    if torch.device(learner.device).type != 'cuda':
        raise RuntimeError('V196 fused optimizer requires a CUDA learner')
    names=('actor_opts','critic_opts')
    total=0
    for name in names:
        originals=getattr(learner,name,[])
        revised=[]
        for optimizer in originals:
            if type(optimizer) is not torch.optim.Adam or optimizer.state:
                raise RuntimeError('Only fresh canonical torch.optim.Adam supported')
            if len(optimizer.param_groups)!=1:
                raise RuntimeError('Fused Adam requires a single param group')
            group=optimizer.param_groups[0]
            kwargs={key:group[key] for key in ('lr','betas','eps','weight_decay','amsgrad','maximize')}
            revised.append(torch.optim.Adam(group['params'],fused=True,**kwargs))
            total+=1
        setattr(learner,name,revised)
    if getattr(learner,'alpha_opt',None) is not None:
        opt=learner.alpha_opt
        if type(opt) is not torch.optim.Adam or opt.state or len(opt.param_groups)!=1:
            raise RuntimeError('Unexpected MASAC alpha optimizer')
        p=opt.param_groups[0]
        kwargs={key:p[key] for key in ('lr','betas','eps','weight_decay','amsgrad','maximize')}
        learner.alpha_opt=torch.optim.Adam(p['params'],fused=True,**kwargs)
        total+=1
    if not total or any(not v.defaults.get('fused') for group in
            [*([*getattr(learner,x,[])] for x in names),
             *([[learner.alpha_opt]] if getattr(learner,'alpha_opt',None) is not None else [])]
            for v in group):
        raise RuntimeError('Not all optimizers converted to fused CUDA Adam')
    return total
