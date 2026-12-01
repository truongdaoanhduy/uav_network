"""Opt-in CUDA-friendly execution of the ORIGINAL independent-actor CTDE learners.

Six independent actors, six independent Q1/Q2 networks and six actor/critic
optimizers. Scalar MSE Bellman and actor losses are unchanged. This file only
batches independent network GEMMs; no reward, architecture, policy or scenario edits.
"""
from __future__ import annotations
import math
from contextlib import nullcontext
import torch
import numpy as np
from uav_network.algorithms.core.action_types import Action
from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
from torch.nn import functional as F
from torch.distributions import Normal
from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3, CanonicalContinuousMASAC,
)
from scripts.gpu.v196_batched_critics import batched_ensemble_forward


def _batch(obj, batch):
    fields=('observation','next_observation','state','next_state','continuous','reward','terminated')
    return tuple(torch.as_tensor(batch[k],device=obj.device,dtype=torch.float32) for k in fields)


def _fwd(nets, inputs):
    return batched_ensemble_forward(nets,inputs)


def _critic_fwd(obj,nets,inputs):
    context=(torch.autocast('cuda',dtype=torch.bfloat16) if getattr(obj,'_v199_amp_bf16',False)
             else nullcontext())
    with context:
        result=_fwd(nets,inputs)
    return result.float()


class _BF16CriticMixin:
    def enable_amp_bf16(self):
        if self.device.type!='cuda' or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Independent BF16 critic GEMM requires Ampere+ CUDA GPU')
        self._v199_amp_bf16=True
        return True


def _joint_inputs(state, actions, n):
    return torch.cat((state,actions.reshape(state.shape[0],-1)),dim=-1).unsqueeze(0).expand(n,-1,-1)


def _counterfactuals(state, act, predicted):
    # predicted is [N,B,A]; no detached action for the selected agent.
    n,b,_=predicted.shape
    joint=act.unsqueeze(0).expand(n,-1,-1,-1).clone()
    indices=torch.arange(n,device=predicted.device)
    joint[indices,:,indices,:]=predicted
    return torch.cat((state.unsqueeze(0).expand(n,-1,-1),joint.reshape(n,b,-1)),dim=-1)


def _step(loss, opts):
    for opt in opts: opt.zero_grad(set_to_none=True)
    loss.backward()
    for opt in opts: opt.step()


def _polyak(obj, with_actor):
    groups=[(obj.critics_q1,obj.target_q1),(obj.critics_q2,obj.target_q2)]
    if with_actor: groups.insert(0,(obj.actors,obj.target_actors))
    with torch.no_grad():
        for src,dst in groups:
            # Same EMA equation; faster grouped CUDA kernel launches. May differ by FP rounding.
            torch._foreach_lerp_(list(dst.parameters()),list(src.parameters()),obj.tau)


def _sample_out(out, act_dim, deterministic=False):
    mean,logstd=out[...,:act_dim],out[...,act_dim:].clamp(-20.,2.)
    dist=Normal(mean,logstd.exp(),validate_args=False)
    raw=mean if deterministic else dist.rsample()
    action=torch.tanh(raw)
    log_jac=2.*(math.log(2.)-raw-F.softplus(-2.*raw))
    return action,(dist.log_prob(raw)-log_jac).sum(dim=-1)


class _BatchedActorMixin:
    """Same independent parameters and action distribution, batched inference GEMMs."""
    def act_batch(self, observations, deterministic=False, step=0, *, return_tensors=False):
        with torch.no_grad():
            obs=torch.as_tensor(observations,device=self.device,dtype=torch.float32)
            raw=_fwd(self.actors,obs.transpose(0,1).contiguous())
            if self.algorithm=='matd3':
                # Exactly one [B,N,A] noise draw, as canonical act_batch().
                cont=torch.tanh(raw).transpose(0,1).contiguous()
                if not deterministic:
                    cont=(cont+torch.randn_like(cont)*self.exploration_noise_std).clamp(-1.,1.)
            else:
                # Keep separate policy Normal draws in UAV index order, matching canonical RNG usage.
                acts=[_sample_out(raw[i],self.act_dim,deterministic)[0]
                      for i in range(self.num_uavs)]
                cont=torch.stack(acts,dim=1)
            cont=(cont*(obs[...,9:10]>0.5).to(obs.dtype)).contiguous()
            dest=event_driven_comm_action_torch(obs)
            if return_tensors:
                return Action(cont,dest)
            return Action(cont.cpu().numpy(),dest.cpu().numpy().astype(np.int64))


class IndependentBMMMATD3(_BatchedActorMixin,_BF16CriticMixin,CanonicalContinuousMATD3):
    """Numerically equivalent to CanonicalContinuousMATD3, no weight sharing."""
    def update(self,batch):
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
                raw_logits=_fwd(self.actors,obs.transpose(0,1).contiguous())
                predicted=torch.tanh(raw_logits)
                inp=_counterfactuals(state,act,predicted)
                per_actor=-_critic_fwd(self,self.critics_q1,inp).mean(dim=1)
                lam=float(getattr(self,'v210_proposed_pre_tanh_reg',0.0))
                if lam:
                    # V210 proposed loss: direct raw logit penalty, whose gradient
                    # is nonzero even after tanh is saturated; NOT canonical TD3.
                    reg_per_actor=raw_logits.square().mean(dim=(1,2))
                    per_actor=per_actor+lam*reg_per_actor
                    out['v210_regularization_term']=float(reg_per_actor.detach().mean())
                    out['v210_regularization_weight']=lam
                _step(per_actor.sum(),self.actor_opts)
                out['actor_loss']=float(per_actor.detach().mean())
            finally:
                for c in self.critics_q1:c.requires_grad_(True)
            _polyak(self,with_actor=True)
        return out


class IndependentBMMMASAC(_BatchedActorMixin,_BF16CriticMixin,CanonicalContinuousMASAC):
    """Numerically equivalent to CanonicalContinuousMASAC, no weight sharing."""
    def update(self,batch):
        self.updates+=1
        obs,nobs,state,nstate,act,rew,term=_batch(self,batch)
        n=self.num_uavs
        alpha=self.log_alpha.exp().detach()
        with torch.no_grad():
            actor_raw=_fwd(self.actors,nobs.transpose(0,1).contiguous())
            next_a=[];next_lp=[]
            for i in range(n):
                a,lp=_sample_out(actor_raw[i],self.act_dim)
                alive=(nobs[:,i,9:10]>0.5).to(a.dtype)
                next_a.append(a*alive)
                next_lp.append(lp*alive.squeeze(-1))
            next_in=_joint_inputs(nstate,torch.stack(next_a,dim=1),n)
            tq=torch.minimum(_critic_fwd(self,self.target_q1,next_in),_critic_fwd(self,self.target_q2,next_in))
            targets=rew[None,:]+self.gamma*(1.-term[None,:])*(tq-alpha[:,None]*torch.stack(next_lp))
        q_in=_joint_inputs(state,act,n)
        q1=_critic_fwd(self,self.critics_q1,q_in)
        q2=_critic_fwd(self,self.critics_q2,q_in)
        per=.5*((q1-targets).square().mean(1)+(q2-targets).square().mean(1))
        _step(per.sum(),self.critic_opts)
        for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(False)
        try:
            actor_raw=_fwd(self.actors,obs.transpose(0,1).contiguous())
            actions=[]; logps=[]
            for i in range(n):
                a,lp=_sample_out(actor_raw[i],self.act_dim)
                actions.append(a);logps.append(lp)
            inp=_counterfactuals(state,act,torch.stack(actions))
            qpi=torch.minimum(_critic_fwd(self,self.critics_q1,inp),_critic_fwd(self,self.critics_q2,inp))
            logps=torch.stack(logps)
            per_actor=(alpha[:,None]*logps-qpi).mean(1)
            _step(per_actor.sum(),self.actor_opts)
        finally:
            for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(True)
        # The original independent MASAC has ONE vector log_alpha Adam optimizer.
        alpha_loss=-(self.log_alpha[:,None]*(logps.detach()+self.target_entropy)).mean(1).sum()
        _step(alpha_loss,[self.alpha_opt])
        _polyak(self,with_actor=False)
        return {'critic_loss':float(per.detach().mean()),
                'actor_loss':float(per_actor.detach().mean()),
                'alpha_mean':float(self.log_alpha.exp().detach().mean())}
