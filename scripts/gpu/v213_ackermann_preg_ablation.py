"""Opt-in V213 Ackermann-style pre-tanh logit regularizer (NEVER baseline).

This is a separate learner class enabled only by --v213-matd3-pre-tanh-reg.
Regularizer source: JohannesAck/MATD3implementation, matd3/matd3/trainer/matd3.py
original: -E[Q1] + 1e-3 * mean(act_pd.flatparam()**2).
Core canonical_continuous.py and V199 vanilla classes are unchanged.
"""
from __future__ import annotations
import torch
from scripts.gpu.v199_independent_bmm import (
    IndependentBMMMATD3, _batch, _fwd, _critic_fwd,
    _joint_inputs, _counterfactuals, _step, _polyak,
)

PRE_TANH_L2=1e-3


class AckermannPRegMATD3(IndependentBMMMATD3):
    """Six independent vanilla TD3 critics, *experimental* policy loss + pre-tanh L2."""

    v213_ablation="ackermann_pre_tanh_l2_1e-3"

    def update(self,batch):
        self.updates+=1
        obs,nobs,state,nstate,act,rew,term=_batch(self,batch)
        n=self.num_uavs
        with torch.no_grad():
            mu=torch.tanh(_fwd(self.target_actors,nobs.transpose(0,1).contiguous()))
            next_actions=[]
            for i in range(n):
                noise=(torch.randn_like(mu[i])*self.target_noise_std).clamp(
                    -self.target_noise_clip,self.target_noise_clip)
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
                raw=_fwd(self.actors,obs.transpose(0,1).contiguous())
                predicted=torch.tanh(raw)
                inp=_counterfactuals(state,act,predicted)
                unreg=-_critic_fwd(self,self.critics_q1,inp).mean(dim=1)
                penalty=PRE_TANH_L2*raw.square().mean(dim=(1,2))
                per_actor=unreg+penalty
                _step(per_actor.sum(),self.actor_opts)
                out['actor_loss']=float(per_actor.detach().mean())
                out['v213_pre_tanh_l2_penalty']=float(penalty.detach().mean())
                out['v213_raw_abs_mean']=float(raw.detach().abs().mean())
            finally:
                for c in self.critics_q1:c.requires_grad_(True)
            _polyak(self,with_actor=True)
        return out
