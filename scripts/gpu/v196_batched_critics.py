"""V196 opt-in six *independent* centralized twin critics, evaluated via batched BMM.

Each critic retains its original weights/optimizer, team reward and target, so
this is not a shared team critic architecture and does not change critic count.
Only forward/backward schedule is vectorized. Also removes the V192 dead-agent
actor/alpha gradient bug (a separately documented mask ablation).
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from scripts.gpu.v192_shared_actor import SharedActorMATD3,SharedActorMASAC


def batched_ensemble_forward(networks:nn.ModuleList, inputs:torch.Tensor)->torch.Tensor:
    """Return [N,B,1] for N independent plain-ReLU MLPs; weights remain trainable."""
    count=len(networks)
    if inputs.ndim!=3 or inputs.shape[0]!=count:
        raise ValueError('Expected [critics,batch,features] input')
    types=[type(layer) for layer in networks[0]]
    if types[-1] is not nn.Linear or any(t not in (nn.Linear,nn.ReLU) for t in types):
        raise ValueError('Only canonical linear-ReLU critics supported')
    if any([type(layer) for layer in net]!=types for net in networks):
        raise ValueError('Critic ensemble architectures differ')
    h=inputs
    for j,typ in enumerate(types):
        if typ is nn.ReLU:
            h=F.relu(h)
        else:
            weights=torch.stack([net[j].weight for net in networks],dim=0)
            biases=torch.stack([net[j].bias for net in networks],dim=0)
            h=torch.bmm(h,weights.transpose(1,2))+biases[:,None,:]
    return h.squeeze(-1)


def polyak_foreach(src:nn.Module,tgt:nn.Module,tau:float)->None:
    ps=list(src.parameters());pt=list(tgt.parameters())
    if len(ps)!=len(pt):raise RuntimeError('Target/source parameter mismatch')
    torch._foreach_lerp_(pt,ps,float(tau))


def _critics_forward(obj,nets,inputs):
    # Keep all Bellman losses, terminal/entropy arithmetic in FP32.  Only the
    # expensive affine GEMMs execute under FP16 autocast on CUDA/Turing.
    if getattr(obj,'_v196_amp_fp16',False) or getattr(obj,'_v197_amp_bf16',False):
        dtype=torch.bfloat16 if getattr(obj,'_v197_amp_bf16',False) else torch.float16
        with torch.autocast(device_type='cuda',dtype=dtype):
            return batched_ensemble_forward(nets,inputs).float()
    return batched_ensemble_forward(nets,inputs)


def _gradient_step(obj,loss,optimizers):
    scaler=getattr(obj,'_v196_grad_scaler',None)
    if scaler is None:
        loss.backward()
        for opt in optimizers:opt.step()
    else:
        scaler.scale(loss).backward()
        for opt in optimizers:scaler.step(opt)
        # Shared GradScaler is updated ONCE per learner iteration, after
        # every critic/actor optimizer was stepped (PyTorch AMP contract).


def _finish_amp_update(obj):
    scaler=getattr(obj,'_v196_grad_scaler',None)
    if scaler is not None:
        scaler.update()


def _as_batch(obj,batch):
    obs=torch.as_tensor(batch['observation'],dtype=torch.float32,device=obj.device)
    next_obs=torch.as_tensor(batch['next_observation'],dtype=torch.float32,device=obj.device)
    state=torch.as_tensor(batch['state'],dtype=torch.float32,device=obj.device)
    next_state=torch.as_tensor(batch['next_state'],dtype=torch.float32,device=obj.device)
    act=torch.as_tensor(batch['continuous'],dtype=torch.float32,device=obj.device)
    rew=torch.as_tensor(batch['reward'],dtype=torch.float32,device=obj.device)
    term=torch.as_tensor(batch['terminated'],dtype=torch.float32,device=obj.device)
    return obs,next_obs,state,next_state,act,rew,term


def _joint_counterfactuals(actor,obj,obs,act):
    n=obj.num_uavs
    actions=[];masks=[]
    for i in range(n):
        mu=actor(i,obs[:,i])
        alive=(obs[:,i,9]>0.5).to(mu.dtype)
        masks.append(alive)
        # Each agent's independent critic sees its own action replaced.
        a=act.clone()
        a[:,i]=mu*alive.unsqueeze(-1)
        actions.append(a.reshape(obs.shape[0],-1))
    return torch.stack(actions),torch.stack(masks)


class SharedActorBatchedCriticMATD3(SharedActorMATD3):
    """Shared actor; six independent Q1/Q2 heads; one BMM ensemble call per pass."""
    def enable_amp_fp16(self):
        if getattr(self,'_v197_amp_bf16',False):
            raise RuntimeError('FP16 and BF16 modes are mutually exclusive')
        if self.device.type!='cuda':
            raise RuntimeError('FP16 AMP requires CUDA learner; never emulate on CPU')
        self._v196_grad_scaler=torch.amp.GradScaler('cuda',enabled=True)
        self._v196_amp_fp16=True
        return True

    def enable_amp_bf16(self):
        # Opt-in, full FP32 Bellman loss / actor / alpha. BF16 avoids FP16
        # overflow on Ampere/RTX3060, and does not require GradScaler.
        if self.device.type!='cuda' or not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 autocast requires supported CUDA GPU')
        if getattr(self,'_v196_amp_fp16',False):
            raise RuntimeError('FP16 and BF16 modes are mutually exclusive')
        self._v197_amp_bf16=True
        return True

    def update(self,batch):
        self.updates+=1
        obs,nobs,state,nstate,act,rew,term=_as_batch(self,batch)
        n=self.num_uavs; b=state.shape[0]
        with torch.no_grad():
            nact=[]
            for i in range(n):
                mu=torch.tanh(self.target_actors[0](nobs[:,i]))
                eps=(torch.randn_like(mu)*self.target_noise_std).clamp(-self.target_noise_clip,self.target_noise_clip)
                alive=(nobs[:,i,9:10]>0.5).to(mu.dtype)
                nact.append((mu+eps).clamp(-1,1)*alive)
            ni=torch.cat([nstate,torch.cat(nact,dim=-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
            target_q=torch.minimum(_critics_forward(self,self.target_q1,ni),
                                   _critics_forward(self,self.target_q2,ni))
            targets=rew.unsqueeze(0)+self.gamma*(1-term.unsqueeze(0))*target_q
        current=torch.cat([state,act.reshape(b,-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
        q1=_critics_forward(self,self.critics_q1,current)
        q2=_critics_forward(self,self.critics_q2,current)
        per=(q1-targets).square().mean(1)+(q2-targets).square().mean(1)
        for opt in self.critic_opts:opt.zero_grad(set_to_none=True)
        _gradient_step(self,per.sum(),self.critic_opts) # Per-critic gradients retain original scale.
        metrics={'critic_loss':float(per.detach().mean())}
        if self.updates%self.policy_delay==0:
            for critic in self.critics_q1:critic.requires_grad_(False)
            try:
                actions,alive=_joint_counterfactuals(
                    lambda i,o:torch.tanh(self.actors[0](o)),self,obs,act)
                inp=torch.cat([state.unsqueeze(0).expand(n,-1,-1),actions],dim=-1)
                qpi=_critics_forward(self,self.critics_q1,inp)
                counts=alive.sum(1)
                valid=counts>0
                if bool(valid.any()):
                    terms=-(qpi*alive).sum(1)/counts.clamp_min(1)
                    loss=terms[valid].mean()
                    self.actor_opts[0].zero_grad(set_to_none=True)
                    _gradient_step(self,loss,self.actor_opts)
                    metrics['actor_loss']=float(loss.detach())
                else:
                    metrics['actor_skipped_all_dead']=1.0
            finally:
                for critic in self.critics_q1:critic.requires_grad_(True)
            with torch.no_grad():
                for src,tgt in ((self.actors,self.target_actors),
                                (self.critics_q1,self.target_q1),(self.critics_q2,self.target_q2)):
                    polyak_foreach(src,tgt,self.tau)
        _finish_amp_update(self)
        return metrics


class SharedActorBatchedCriticMASAC(SharedActorMASAC):
    """Six independent soft twin critics; mask dead actor and alpha losses."""
    def enable_amp_fp16(self):
        if getattr(self,'_v197_amp_bf16',False):
            raise RuntimeError('FP16 and BF16 modes are mutually exclusive')
        if self.device.type!='cuda':
            raise RuntimeError('FP16 AMP requires CUDA learner; never emulate on CPU')
        self._v196_grad_scaler=torch.amp.GradScaler('cuda',enabled=True)
        self._v196_amp_fp16=True
        return True

    def enable_amp_bf16(self):
        # Opt-in, full FP32 Bellman loss / actor / alpha. BF16 avoids FP16
        # overflow on Ampere/RTX3060, and does not require GradScaler.
        if self.device.type!='cuda' or not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 autocast requires supported CUDA GPU')
        if getattr(self,'_v196_amp_fp16',False):
            raise RuntimeError('FP16 and BF16 modes are mutually exclusive')
        self._v197_amp_bf16=True
        return True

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
            next_in=torch.cat([nstate,torch.cat(ns,dim=-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
            qt=torch.minimum(_critics_forward(self,self.target_q1,next_in),
                             _critics_forward(self,self.target_q2,next_in))
            target=rew[None,:]+self.gamma*(1-term[None,:])*(qt-alpha[:,None]*torch.stack(nlp))
        cur_in=torch.cat([state,act.reshape(b,-1)],dim=-1).unsqueeze(0).expand(n,-1,-1)
        q1=_critics_forward(self,self.critics_q1,cur_in)
        q2=_critics_forward(self,self.critics_q2,cur_in)
        per=.5*((q1-target).square().mean(1)+(q2-target).square().mean(1))
        for opt in self.critic_opts:opt.zero_grad(set_to_none=True)
        _gradient_step(self,per.sum(),self.critic_opts)
        for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(False)
        try:
            logps=[]
            def actor(i,local):
                aa,lp=self._sample_agent(i,local)
                logps.append(lp)
                return aa
            actions,alive=_joint_counterfactuals(actor,self,obs,act)
            inp=torch.cat([state.unsqueeze(0).expand(n,-1,-1),actions],dim=-1)
            qpi=torch.minimum(_critics_forward(self,self.critics_q1,inp),
                              _critics_forward(self,self.critics_q2,inp))
            logps=torch.stack(logps)
            counts=alive.sum(1);valid=counts>0
            if bool(valid.any()):
                terms=((alpha[:,None]*logps-qpi)*alive).sum(1)/counts.clamp_min(1)
                loss=terms[valid].mean()
                self.actor_opts[0].zero_grad(set_to_none=True)
                _gradient_step(self,loss,self.actor_opts)
                actor_loss=float(loss.detach())
            else:
                actor_loss=None
        finally:
            for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(True)
        if bool(valid.any()):
            # alpha gradients must exclude dead-UAV log probabilities.
            detached=logps.detach()
            alpha_terms=-(self.log_alpha[:,None]*(detached+self.target_entropy)*alive).sum(1)/counts.clamp_min(1)
            alpha_loss=alpha_terms[valid].sum()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
        with torch.no_grad():
            for src,tgt in ((self.critics_q1,self.target_q1),(self.critics_q2,self.target_q2)):
                polyak_foreach(src,tgt,self.tau)
        out={'critic_loss':float(per.detach().mean()),'alpha_mean':float(self.log_alpha.exp().mean())}
        if actor_loss is not None:out['actor_loss']=actor_loss
        else:out['actor_skipped_all_dead']=1.0
        _finish_amp_update(self)
        return out
