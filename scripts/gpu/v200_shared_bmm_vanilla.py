"""Shared-parameter actor baseline with *the SAME loss as original V192*.

Contrast: V196 shared BMM masks inactive actor/alpha gradients; V199
independent BMM uses unmasked V192/canonical actor and alpha loss. This opt-in
class removes that PS-versus-IP confound without changing the frozen scenario.
Both shared and independent use one identical per-agent loss definition.
"""
from __future__ import annotations
import torch
from scripts.gpu.v199_independent_bmm import _counterfactuals
from scripts.gpu.v196_batched_critics import (
 SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC,
 _as_batch,_critics_forward,_gradient_step,
 _finish_amp_update,polyak_foreach,
)


class SharedActorBMMVanillaMATD3(SharedActorBatchedCriticMATD3):
    """Parameter-sharing ablation: same actor loss as V192 SharedActorMATD3."""
    def update(self,batch):
        self.updates+=1
        obs,nobs,state,nstate,act,rew,term=_as_batch(self,batch)
        n=self.num_uavs;b=state.shape[0]
        with torch.no_grad():
            nact=[]
            for i in range(n):
                mu=torch.tanh(self.target_actors[0](nobs[:,i]))
                eps=(torch.randn_like(mu)*self.target_noise_std).clamp(-self.target_noise_clip,self.target_noise_clip)
                alive=(nobs[:,i,9:10]>0.5).to(mu.dtype)
                nact.append((mu+eps).clamp(-1.,1.)*alive)
            ni=torch.cat([nstate,torch.cat(nact,dim=-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
            targets=rew[None,:]+self.gamma*(1.-term[None,:])*torch.minimum(
                _critics_forward(self,self.target_q1,ni),_critics_forward(self,self.target_q2,ni))
        ci=torch.cat([state,act.reshape(b,-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
        q1=_critics_forward(self,self.critics_q1,ci)
        q2=_critics_forward(self,self.critics_q2,ci)
        per=(q1-targets).square().mean(1)+(q2-targets).square().mean(1)
        for opt in self.critic_opts:opt.zero_grad(set_to_none=True)
        _gradient_step(self,per.sum(),self.critic_opts)
        result={'critic_loss':float(per.detach().mean())}
        if self.updates%self.policy_delay==0:
            for critic in self.critics_q1:critic.requires_grad_(False)
            try:
                predicted=torch.stack([torch.tanh(self.actors[0](obs[:,i])) for i in range(n)])
                # V192 does NOT mask the counterfactual action for inactive UAVs.
                ai=_counterfactuals(state,act,predicted)
                # NO actor alive weighting: source V192 loss is mean over all agents & rows.
                loss=-_critics_forward(self,self.critics_q1,ai).mean()
                self.actor_opts[0].zero_grad(set_to_none=True)
                _gradient_step(self,loss,self.actor_opts)
                result['actor_loss']=float(loss.detach())
            finally:
                for critic in self.critics_q1:critic.requires_grad_(True)
            with torch.no_grad():
                for src,tgt in ((self.actors,self.target_actors),
                                (self.critics_q1,self.target_q1),
                                (self.critics_q2,self.target_q2)):
                    polyak_foreach(src,tgt,self.tau)
        _finish_amp_update(self)
        return result


class SharedActorBMMVanillaMASAC(SharedActorBatchedCriticMASAC):
    """Parameter-sharing ablation: same actor & alpha loss as V192 SharedActorMASAC."""
    def update(self,batch):
        self.updates+=1
        obs,nobs,state,nstate,act,rew,term=_as_batch(self,batch)
        n=self.num_uavs;b=state.shape[0]
        alpha=self.log_alpha.exp().detach()
        with torch.no_grad():
            ns=[];nlp=[]
            for i in range(n):
                aa,lp=self._sample_agent(i,nobs[:,i])
                alive=(nobs[:,i,9]>0.5).to(aa.dtype)
                ns.append(aa*alive[:,None]);nlp.append(lp*alive)
            ni=torch.cat([nstate,torch.cat(ns,dim=-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
            tq=torch.minimum(_critics_forward(self,self.target_q1,ni),
                             _critics_forward(self,self.target_q2,ni))
            targets=rew[None,:]+self.gamma*(1.-term[None,:])*(tq-alpha[:,None]*torch.stack(nlp))
        ci=torch.cat([state,act.reshape(b,-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
        q1=_critics_forward(self,self.critics_q1,ci)
        q2=_critics_forward(self,self.critics_q2,ci)
        per=.5*((q1-targets).square().mean(1)+(q2-targets).square().mean(1))
        for opt in self.critic_opts:opt.zero_grad(set_to_none=True)
        _gradient_step(self,per.sum(),self.critic_opts)
        for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(False)
        try:
            logps=[]
            acts=[]
            for i in range(n):
                a,lp=self._sample_agent(i,obs[:,i])
                acts.append(a);logps.append(lp)
            # Match V192: all counterfactual actions participate in gradient.
            ai=_counterfactuals(state,act,torch.stack(acts))
            qpi=torch.minimum(_critics_forward(self,self.critics_q1,ai),
                              _critics_forward(self,self.critics_q2,ai))
            logps=torch.stack(logps)
            # Original V192 MASAC actor averages all 6 losses; never skip inactive.
            loss=(alpha[:,None]*logps-qpi).mean()
            self.actor_opts[0].zero_grad(set_to_none=True)
            _gradient_step(self,loss,self.actor_opts)
        finally:
            for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(True)
        # Same per-UAV entropy target and per-UAV log_alpha Adam as V192.
        alpha_loss=-(self.log_alpha[:,None]*(logps.detach()+self.target_entropy)).mean(1).sum()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward();self.alpha_opt.step()
        with torch.no_grad():
            for src,tgt in ((self.critics_q1,self.target_q1),(self.critics_q2,self.target_q2)):
                polyak_foreach(src,tgt,self.tau)
        _finish_amp_update(self)
        return {'critic_loss':float(per.detach().mean()),
                'actor_loss':float(loss.detach()),
                'alpha_mean':float(self.log_alpha.exp().detach().mean())}
