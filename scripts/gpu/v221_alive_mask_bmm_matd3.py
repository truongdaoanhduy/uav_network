"""V221 OPT-IN alive-gated Actor loss intervention. NEVER imported by vanilla trainer.
Identical to V199 BMM MATD3 except predicted action and loss are masked by active obs[:,i,9],
and optimizer skips updates when the entire minibatch for an agent is inactive.
"""
from __future__ import annotations
import torch
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3, _batch, _fwd, _critic_fwd, _joint_inputs, _counterfactuals, _step, _polyak

_ORIGINAL=IndependentBMMMATD3.update

def masked_update(self,batch):
    self.updates+=1
    obs,nobs,state,nstate,act,rew,term=_batch(self,batch)
    n=self.num_uavs
    with torch.no_grad():
        mu=torch.tanh(_fwd(self.target_actors,nobs.transpose(0,1).contiguous()))
        next_actions=[]
        for i in range(n):
            noise=(torch.randn_like(mu[i])*self.target_noise_std).clamp(-self.target_noise_clip,self.target_noise_clip)
            alive=(nobs[:,i,9:10]>0.5).to(mu.dtype)
            next_actions.append((mu[i]+noise).clamp(-1.,1.)*alive)
        q_in=_joint_inputs(nstate,torch.stack(next_actions,dim=1),n)
        tq=torch.minimum(_critic_fwd(self,self.target_q1,q_in),_critic_fwd(self,self.target_q2,q_in))
        targets=rew[None,:]+self.gamma*(1.-term[None,:])*tq
    q_in=_joint_inputs(state,act,n)
    q1=_critic_fwd(self,self.critics_q1,q_in)
    q2=_critic_fwd(self,self.critics_q2,q_in)
    per=(q1-targets).square().mean(dim=1)+(q2-targets).square().mean(dim=1)
    _step(per.sum(),self.critic_opts)
    out={'critic_loss':float(per.detach().mean())}
    if self.updates%self.policy_delay==0:
        for c in self.critics_q1:c.requires_grad_(False)
        try:
            predicted=torch.tanh(_fwd(self.actors,obs.transpose(0,1).contiguous()))
            alive=(obs.transpose(0,1)[...,9]>0.5).to(predicted.dtype)
            predicted=predicted*alive.unsqueeze(-1)
            inp=_counterfactuals(state,act,predicted)
            q_pi=_critic_fwd(self,self.critics_q1,inp)
            per_actor=-(q_pi*alive).sum(dim=1)/alive.sum(dim=1).clamp_min(1.0)
            for opt in self.actor_opts: opt.zero_grad(set_to_none=True)
            per_actor.sum().backward()
            for idx,opt in enumerate(self.actor_opts):
                if bool(alive[idx].any()):
                    opt.step()
            out['actor_loss']=float(per_actor.detach().mean())
            out['v221_batch_inactive_fraction']=float((1-alive).mean().detach())
        finally:
            for c in self.critics_q1:c.requires_grad_(True)
        _polyak(self,with_actor=True)
    return out

class AliveMaskedIndependentBMMMATD3(IndependentBMMMATD3):
    update=masked_update
