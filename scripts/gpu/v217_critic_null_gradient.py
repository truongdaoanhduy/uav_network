#!/usr/bin/env python3
"""V217 read-only Q gradient test versus physically null action-ray pairs.

On original replay samples after the unchanged update: critic Q(s,a) at
four signed radial pairs (.8,.8) -> (1,1), true identical projected velocity
for ALL physical states. Also compare autograd with central finite difference
ON THE CRITIC (sanity, not an empirical ground truth target).
"""
from __future__ import annotations
import math
import torch
SNAPS=frozenset((1,2,8,32,64,128,192,256,448))
QUADS=((-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.))
def avg(x):return float(x.detach().float().mean())
def mag(x):return float(x.detach().float().abs().mean())
def q_of(critic,state,actions,agent,proposed):
    full=torch.cat((actions[:,:agent],proposed.unsqueeze(1),actions[:,agent+1:]),dim=1)
    return critic(torch.cat((state,full.reshape(len(full),-1)),dim=-1)).squeeze(-1)
def one_agent(learner,obs,state,acts,i):
    q1=learner.critics_q1[i];q2=learner.critics_q2[i]
    with torch.no_grad():
        z=learner.actors[i](obs[:,i]);z=z[...,:2] if learner.algorithm=='masac' else z
        a=torch.tanh(z)
        a_inner=a*.9
        radial_ok=(torch.linalg.vector_norm(a,dim=-1)>1+1e-4)&(torch.linalg.vector_norm(a_inner,dim=-1)>1+1e-4)
        p1=q_of(q1,state,acts,i,a)
        c1=q_of(q1,state,acts,i,a_inner)
        p2=q_of(q2,state,acts,i,a)
        c2=q_of(q2,state,acts,i,a_inner)
        valid=radial_ok
        policy_noninv1=mag((p1-c1)[valid]) if bool(valid.any()) else None
        policy_noninv2=mag((p2-c2)[valid]) if bool(valid.any()) else None
    with torch.enable_grad():
        leaf=a.detach().clone().requires_grad_(True)
        qp=q_of(q1,state,acts,i,leaf)
        gr=torch.autograd.grad(qp.sum(),leaf)[0]
        unit=a/(torch.linalg.vector_norm(a,dim=-1,keepdim=True).clamp_min(1e-6))
        radial=(gr*unit).sum(dim=-1)
        own_radial=avg(radial[valid]) if bool(valid.any()) else None
    res=[]
    n=len(state);eps=.001
    for sx,sy in QUADS:
        vec=torch.tensor((sx,sy),dtype=torch.float32,device=state.device)
        start=vec*.8;end=vec
        unit=vec/math.sqrt(2)
        batchstart=start.unsqueeze(0).expand(n,2)
        batchend=end.unsqueeze(0).expand(n,2)
        batchmid=(vec*.9).unsqueeze(0).expand(n,2).detach().clone().requires_grad_(True)
        with torch.no_grad():
            q1_start=q_of(q1,state,acts,i,batchstart)
            q1_end=q_of(q1,state,acts,i,batchend)
            q2_start=q_of(q2,state,acts,i,batchstart)
            q2_end=q_of(q2,state,acts,i,batchend)
        midpoint=q_of(q1,state,acts,i,batchmid)
        grad=torch.autograd.grad(midpoint.sum(),batchmid)[0]
        directional=(grad*unit).sum(dim=-1)
        with torch.no_grad():
            low=q_of(q1,state,acts,i,batchmid.detach()-eps*unit)
            high=q_of(q1,state,acts,i,batchmid.detach()+eps*unit)
            finite_diff=(high-low)/(2*eps)
            diff=(directional-finite_diff).abs()
            res.append(dict(quadrant=(sx,sy),q1_equiv_abs=mag(q1_start-q1_end),
                  q2_equiv_abs=mag(q2_start-q2_end),
                  q1_equiv_signed=avg(q1_end-q1_start),
                  grad_radial_abs=mag(directional),grad_radial_signed=avg(directional),
                  finite_difference_abs=mag(finite_diff),
                  autograd_vs_fd_mae=mag(diff),
                  max_abs_analytic_fd=float(diff.max()),
                  finite_diff_eps=eps,valid_physically_equivalent=True))
    return dict(agent=i,policy_z_abs=mag(z),policy_saturation=avg((a.abs()>.99).float()),
        on_policy_physically_null_fraction=avg(radial_ok.float()),
        on_policy_q1_noninvariance_abs=policy_noninv1,
        on_policy_q2_noninvariance_abs=policy_noninv2,
        on_policy_q1_radial_grad_mean=own_radial,quadrant_tests=res)
def diagnostic(learner,batch,n_samples=64):
    with torch.no_grad():
        obs=torch.as_tensor(batch['observation'][:n_samples],device=learner.device,dtype=torch.float32)
        state=torch.as_tensor(batch['state'][:n_samples],device=learner.device,dtype=torch.float32)
        acts=torch.as_tensor(batch['continuous'][:n_samples],device=learner.device,dtype=torch.float32)
    assert tuple(obs.shape)==(n_samples,6,553)
    assert tuple(state.shape)==(n_samples,3318)
    assert tuple(acts.shape)==(n_samples,6,2)
    agents=[one_agent(learner,obs,state,acts,i) for i in range(6)]
    rows=[x for ag in agents for x in ag['quadrant_tests']]
    policy=[ag['on_policy_q1_noninvariance_abs'] for ag in agents
             if ag['on_policy_q1_noninvariance_abs'] is not None]
    return dict(algorithm=learner.algorithm,updates=int(learner.updates),
       batch_n=n_samples,agents_n=6,precision='FP32',
       probe_source='Read-only after original optimizer update on original replay minibatch',
       scope='Q invariance on physically null disk ray and autograd-vs-critic numerical FD; not true multistep return gradient',
       q1_equiv_abs_mean=sum(x['q1_equiv_abs'] for x in rows)/len(rows),
       q2_equiv_abs_mean=sum(x['q2_equiv_abs'] for x in rows)/len(rows),
       q1_radial_gradient_abs_mean=sum(x['grad_radial_abs'] for x in rows)/len(rows),
       autograd_vs_central_fd_mae=sum(x['autograd_vs_fd_mae'] for x in rows)/len(rows),
       onpolicy_null_fraction_mean=sum(ag['on_policy_physically_null_fraction'] for ag in agents)/6,
       onpolicy_q1_noninvariance_abs_mean=sum(policy)/len(policy) if policy else None,
       agents=agents)
