"""V295: explicit per-agent continuous MATD3 (Ackermann Alg.1, Lowe MADDPG).

Designed by reading BenchMARL's Maddpg actor/centralized value topology,
OpenAI MADDPG, Ackermann's MATD3 paper and TF1 source, and Fujimoto's TD3.
This is NOT a copy of BenchMARL's DDPGLoss: that loss contains one critic,
not MATD3's clipped twin critics or delayed actor/target update.

UAV MAC is *not* trained: local observation -> event_driven_comm_action_torch.
This is a 2D-XY continuous MATD3 baseline. The communication rule is part
of the environment dynamics; state includes the local masks that drive it.

Training defaults to the V293 cooperative team's scalar reward; independent
per-agent rewards [B,N] are also accepted, as in the original paper.
"""
from __future__ import annotations
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from uav_network.algorithms.baselines.canonical_continuous import (
    _plain_relu_mlp, _assert_canonical_config, event_driven_comm_action_torch,
)
from uav_network.algorithms.core.action_types import Action


class BenchMARLMATD3Reference:
    algorithm = 'matd3'
    checkpoint_format = 'v295_paper_maddpg_td3_ctde_xy2_fixedcomm95_sharedteam_fp32'
    baseline_mode = 'v295_matd3_continuous_2d_fixed_comm'
    expected_obs_dim = 95  # frozen V295 ABI; V331 explicit subclass overrides

    def __init__(self, config, observation_dim: int, state_dim: int, device='cpu',
                 *, reward_mode='shared_team', actor_pre_tanh_regularization=1e-3):
        _assert_canonical_config(config, 'matd3')
        if reward_mode not in ('shared_team','per_agent'):
            raise ValueError('reward_mode must be shared_team or per_agent')
        self.config=deepcopy(config)
        self.device=torch.device(device)
        self.num_uavs=int(config.world.num_uavs)
        self.obs_dim=int(observation_dim)
        self.state_dim=int(state_dim)
        if (self.num_uavs!=6 or self.obs_dim!=self.expected_obs_dim
                or self.state_dim!=6*self.expected_obs_dim):
            raise ValueError(
                f'{type(self).__name__} locked to 6 UAV × {self.expected_obs_dim}D Actor, '
                f'{6*self.expected_obs_dim}D joint state')
        a=config.matd3
        self.gamma=float(a.gamma)
        self.tau=float(a.tau)
        self.policy_delay=int(a.policy_delay)
        self.target_noise_std=float(a.target_noise_std)
        self.target_noise_clip=float(a.target_noise_clip)
        self.exploration_noise_std=float(a.exploration_noise_std)
        self.grad_clip_norm=float(a.grad_clip_norm)
        self.reward_mode=reward_mode
        # Ackermann TF1 MATD3 author's source uses 1e-3 * mean(policy params^2).
        # Applied to raw 2D actor XY pre-tanh logits, never to communication.
        self.actor_pre_tanh_regularization=float(actor_pre_tanh_regularization)
        if self.actor_pre_tanh_regularization < 0:
            raise ValueError('actor regularization must be nonnegative')
        n=self.num_uavs
        self.actors=nn.ModuleList([_plain_relu_mlp(self.obs_dim,a.hidden_sizes,2) for _ in range(n)]).to(self.device)
        self.critics_q1=nn.ModuleList([_plain_relu_mlp(self.state_dim+2*n,a.hidden_sizes,1) for _ in range(n)]).to(self.device)
        self.critics_q2=nn.ModuleList([_plain_relu_mlp(self.state_dim+2*n,a.hidden_sizes,1) for _ in range(n)]).to(self.device)
        self.target_actors=deepcopy(self.actors).requires_grad_(False)
        self.target_q1=deepcopy(self.critics_q1).requires_grad_(False)
        self.target_q2=deepcopy(self.critics_q2).requires_grad_(False)
        self.actor_opts=[torch.optim.Adam(actor.parameters(),lr=a.learning_rate) for actor in self.actors]
        self.critic_opts=[torch.optim.Adam(list(q1.parameters())+list(q2.parameters()),lr=a.learning_rate)
                          for q1,q2 in zip(self.critics_q1,self.critics_q2)]
        self.updates=0

    def parameters(self):
        for group in (self.actors,self.critics_q1,self.critics_q2):
            yield from group.parameters()

    def act_batch(self,observations,deterministic=False,step=0,*,return_tensors=False):
        with torch.no_grad():
            obs=torch.as_tensor(observations,dtype=torch.float32,device=self.device)
            if obs.ndim!=3 or tuple(obs.shape[1:])!=(self.num_uavs,self.obs_dim):
                raise ValueError(f'{type(self).__name__} requires [B,6,{self.obs_dim}] local observations')
            z=torch.stack([actor(obs[:,i]) for i,actor in enumerate(self.actors)],dim=1)
            xy=torch.tanh(z)
            if not deterministic:
                xy=(xy+torch.randn_like(xy)*self.exploration_noise_std).clamp(-1.,1.)
            active=obs[...,9]>0.5
            xy=(xy*active.unsqueeze(-1)).contiguous()
            dest=event_driven_comm_action_torch(obs)
            dest=torch.where(active,dest,torch.zeros_like(dest)).contiguous()
            if return_tensors:
                return Action(xy,dest)
            return Action(xy.cpu().numpy(),dest.cpu().numpy().astype(np.int64))

    def _validated(self,batch):
        inputs={key:torch.as_tensor(batch[key],device=self.device,dtype=torch.float32)
                for key in ('observation','next_observation','state','next_state',
                            'continuous','reward','terminated')}
        x=inputs['observation'];b=x.shape[0]
        n=self.num_uavs
        if x.shape!=(b,n,self.obs_dim) or inputs['next_observation'].shape!=x.shape:
            raise ValueError('Invalid per-agent observation or next observation')
        if any(inputs[key].shape!=(b,self.state_dim) for key in ('state','next_state')):
            raise ValueError('Invalid centralized joint observation')
        if inputs['continuous'].shape!=(b,n,2):
            raise ValueError('Invalid joint continuous action')
        r=inputs['reward'];t=inputs['terminated']
        if r.shape==(b,):
            if self.reward_mode!='shared_team':
                raise ValueError('Per-agent reward required: [B,N]')
            r=r[:,None].expand(b,n)
        elif r.shape!=(b,n):
            raise ValueError('Reward must be [B] team or [B,N] agent rewards')
        if t.shape==(b,):
            t=t[:,None].expand(b,n)
        elif t.shape!=(b,n):
            raise ValueError('terminated must be [B] or [B,N]')
        if not all(torch.isfinite(v).all() for v in inputs.values()):
            raise ValueError('Non-finite MATD3 replay transition')
        if not bool(((t==0)|(t==1)).all()):
            raise ValueError('terminated must be binary')
        if not bool((inputs['continuous'].abs()<=1.000001).all()):
            raise ValueError('Action exceeds normalized [-1,1]')
        inputs['reward']=r
        inputs['terminated']=t
        return inputs

    @torch.no_grad()
    def _target_joint_action(self,next_obs):
        acts=[]
        for i,actor in enumerate(self.target_actors):
            a=torch.tanh(actor(next_obs[:,i]))
            noise=(torch.randn_like(a)*self.target_noise_std).clamp(
                -self.target_noise_clip,self.target_noise_clip)
            a=(a+noise).clamp(-1.,1.)
            a=a*(next_obs[:,i,9:10]>0.5)
            acts.append(a)
        return torch.stack(acts,dim=1)

    @torch.no_grad()
    def _targets(self,v):
        future_actions=self._target_joint_action(v['next_observation'])
        next_joint=torch.cat([v['next_state'],future_actions.flatten(1)],dim=-1)
        return [v['reward'][:,i]+self.gamma*(1.-v['terminated'][:,i])*
                torch.minimum(self.target_q1[i](next_joint).squeeze(-1),
                              self.target_q2[i](next_joint).squeeze(-1))
                for i in range(self.num_uavs)]

    def update(self,batch):
        v=self._validated(batch)
        self.updates+=1
        joint=torch.cat([v['state'],v['continuous'].flatten(1)],dim=-1)
        targets=self._targets(v)
        critic_losses=[]
        for i,(q1,q2,opt) in enumerate(zip(self.critics_q1,self.critics_q2,self.critic_opts)):
            error1=F.mse_loss(q1(joint).squeeze(-1),targets[i])
            error2=F.mse_loss(q2(joint).squeeze(-1),targets[i])
            loss=error1+error2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.grad_clip_norm>0:
                nn.utils.clip_grad_norm_(list(q1.parameters())+list(q2.parameters()),self.grad_clip_norm)
            opt.step()
            critic_losses.append(float(loss.detach()))
        metrics={'critic_loss':sum(critic_losses)/self.num_uavs}
        if self.updates%self.policy_delay==0:
            actor_losses=[]
            for i,(actor,q1,opt) in enumerate(zip(self.actors,self.critics_q1,self.actor_opts)):
                # Actor i changes ONLY a_i; all other agents' replay actions
                # are held constant, as MADDPG Eq.(5) and MATD3 Alg.1 require.
                q1.requires_grad_(False)
                try:
                    z=actor(v['observation'][:,i])
                    own_action=torch.tanh(z)*(v['observation'][:,i,9:10]>0.5)
                    joint_actions=v['continuous'].detach().clone()
                    joint_actions[:,i]=own_action
                    q_input=torch.cat([v['state'],joint_actions.flatten(1)],dim=-1)
                    actor_loss=-q1(q_input).mean()
                    if self.actor_pre_tanh_regularization:
                        actor_loss=actor_loss+self.actor_pre_tanh_regularization*z.square().mean()
                    opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    if self.grad_clip_norm>0:
                        nn.utils.clip_grad_norm_(actor.parameters(),self.grad_clip_norm)
                    opt.step()
                    actor_losses.append(float(actor_loss.detach()))
                finally:
                    q1.requires_grad_(True)
            metrics['actor_loss']=sum(actor_losses)/self.num_uavs
            with torch.no_grad():
                z=torch.stack([self.actors[i](v['observation'][:,i]) for i in range(self.num_uavs)],dim=1)
                metrics['motion_saturation_fraction']=float((torch.tanh(z).abs()>0.99).float().mean())
                metrics['motion_pre_tanh_abs_mean']=float(z.abs().mean())
                for sources,targets_modules in ((self.actors,self.target_actors),
                                                (self.critics_q1,self.target_q1),
                                                (self.critics_q2,self.target_q2)):
                    for source,target in zip(sources.parameters(),targets_modules.parameters()):
                        target.mul_(1.-self.tau).add_(source,alpha=self.tau)
        return metrics

    def save(self,path):
        torch.save({'format':self.checkpoint_format,'config':self.config.to_dict(),
                    'obs_dim':self.obs_dim,'state_dim':self.state_dim,'updates':self.updates,
                    'reward_mode':self.reward_mode,'actor_pre_tanh_regularization':self.actor_pre_tanh_regularization,
                    'actors':self.actors.state_dict(),'critics_q1':self.critics_q1.state_dict(),
                    'critics_q2':self.critics_q2.state_dict(),
                    'target_actors':self.target_actors.state_dict(),
                    'target_q1':self.target_q1.state_dict(),'target_q2':self.target_q2.state_dict(),
                    'actor_opts':[v.state_dict() for v in self.actor_opts],
                    'critic_opts':[v.state_dict() for v in self.critic_opts]},path)

    @classmethod
    def load(cls,path,device='cpu'):
        from uav_network.algorithms.configuration.schema import LearnerConfig
        ckpt=torch.load(path,map_location=device,weights_only=True)
        if ckpt.get('format')!=cls.checkpoint_format:
            raise ValueError('Not a V295 MATD3 reference checkpoint' if cls is BenchMARLMATD3Reference
                             else f'Not a {cls.__name__} checkpoint')
        obj=cls(LearnerConfig.from_dict(ckpt['config']),ckpt['obs_dim'],ckpt['state_dim'],device,
                reward_mode=ckpt['reward_mode'],
                actor_pre_tanh_regularization=ckpt['actor_pre_tanh_regularization'])
        obj.updates=int(ckpt['updates'])
        for name in ('actors','critics_q1','critics_q2','target_actors','target_q1','target_q2'):
            getattr(obj,name).load_state_dict(ckpt[name])
        for k in ('actor_opts','critic_opts'):
            for opt,sd in zip(getattr(obj,k),ckpt[k]):opt.load_state_dict(sd)
        return obj
