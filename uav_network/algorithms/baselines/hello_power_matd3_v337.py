"""V337 trainable *auxiliary* HELLO-power policy, CTDE twin-critic TD3.

Not the unchanged V336 2D motion MATD3 baseline. A shared, decentralized
per-UAV HELLO-power actor feeds a team-level twin centralized critic. This
uses deterministic continuous TD3, delayed actor, target smoothing and Polyak
updates (no Gumbel, no invented discrete MATD3 baseline).
"""
from __future__ import annotations

from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

HELLO_POWER_MIN_W = .025
HELLO_POWER_MAX_W = .50
N_UAV = 6


def _mlp(input_dim:int,output_dim:int):
    return nn.Sequential(nn.Linear(input_dim,128),nn.ReLU(),
                         nn.Linear(128,128),nn.ReLU(),nn.Linear(128,output_dim))


def normalized_to_w(action:torch.Tensor)->torch.Tensor:
    return HELLO_POWER_MIN_W+(HELLO_POWER_MAX_W-HELLO_POWER_MIN_W)*((action+1.)/2.)


class HelloPowerMATD3V337:
    """Shared-actor CTDE TD3 auxiliary RF policy; frozen external motion controller."""
    def __init__(self,obs_dim:int,device:str='cpu',seed:int=44):
        self.device=torch.device(device)
        torch.manual_seed(seed)
        self.obs_dim=int(obs_dim)
        self.actor=_mlp(self.obs_dim,1).to(self.device)
        self.actor_target=deepcopy(self.actor).requires_grad_(False)
        self.critic1=_mlp(6*(self.obs_dim+1),1).to(self.device)
        self.critic2=_mlp(6*(self.obs_dim+1),1).to(self.device)
        self.critic1_target=deepcopy(self.critic1).requires_grad_(False)
        self.critic2_target=deepcopy(self.critic2).requires_grad_(False)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.critic_opt=torch.optim.Adam(list(self.critic1.parameters())+list(self.critic2.parameters()),lr=3e-4)
        self.updates=0
        self.gamma=.99
        self.tau=.005
        self.policy_delay=2
        self.target_noise_std=.2
        self.target_noise_clip=.5

    def act(self,obs:torch.Tensor,*,noise_std:float=.15,deterministic:bool=False)->torch.Tensor:
        if obs.ndim!=3 or tuple(obs.shape[1:])!=(N_UAV,self.obs_dim):
            raise ValueError('HELLO actor requires local (E,6,D) observations')
        with torch.no_grad():
            action=torch.tanh(self.actor(obs.to(self.device))).squeeze(-1)
            if not deterministic and noise_std>0:
                action=(action+noise_std*torch.randn_like(action)).clamp(-1.,1.)
            return action

    def _q(self,critic,obs:torch.Tensor,act:torch.Tensor):
        if act.shape!=obs.shape[:2]:
            raise ValueError('HELLO action must be (B,6)')
        x=torch.cat((obs,act.unsqueeze(-1)),dim=-1).flatten(1)
        return critic(x).squeeze(-1)

    def update(self,obs,action,reward,next_obs,done)->dict:
        o=obs.to(self.device).float();a=action.to(self.device).float()
        r=reward.to(self.device).float().reshape(-1)
        no=next_obs.to(self.device).float();d=done.to(self.device).float().reshape(-1)
        if o.ndim!=3 or tuple(o.shape[1:])!=(6,self.obs_dim) or no.shape!=o.shape or a.shape!=o.shape[:2] or r.shape!=(len(o),) or d.shape!=r.shape:
            raise ValueError('Invalid HELLO CTDE transition batch')
        with torch.no_grad():
            next_act=torch.tanh(self.actor_target(no)).squeeze(-1)
            smoothing=(torch.randn_like(next_act)*self.target_noise_std).clamp(-self.target_noise_clip,self.target_noise_clip)
            next_act=(next_act+smoothing).clamp(-1.,1.)
            target=r+self.gamma*(1.-d)*torch.minimum(
                self._q(self.critic1_target,no,next_act),
                self._q(self.critic2_target,no,next_act))
        q1=self._q(self.critic1,o,a);q2=self._q(self.critic2,o,a)
        loss=F.mse_loss(q1,target)+F.mse_loss(q2,target)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite HELLO Q loss')
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.critic1.parameters())+list(self.critic2.parameters()),10.)
        self.critic_opt.step()
        self.updates+=1
        actor_loss=None
        if self.updates%self.policy_delay==0:
            # freeze critics' parameters for deterministic actor update
            for p in self.critic1.parameters():p.requires_grad_(False)
            own=torch.tanh(self.actor(o)).squeeze(-1)
            a_loss=-self._q(self.critic1,o,own).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(),10.)
            self.actor_opt.step()
            for p in self.critic1.parameters():p.requires_grad_(True)
            actor_loss=float(a_loss.detach())
            with torch.no_grad():
                for src,dst in ((self.actor,self.actor_target),
                                (self.critic1,self.critic1_target),
                                (self.critic2,self.critic2_target)):
                    for p,q in zip(src.parameters(),dst.parameters()):
                        q.lerp_(p,self.tau)
        return {'critic_loss':float(loss.detach()),'actor_loss':actor_loss,'updates':self.updates}


class HelloReplayV337:
    """Bounded vectorized transition replay; stores device tensors, not simulator truth."""
    def __init__(self,capacity:int=4096):
        self.capacity=int(capacity)
        if self.capacity<2:raise ValueError('capacity must >=2')
        self.samples=[]
        self.position=0

    def add(self,obs,action,reward,next_obs,done):
        data=tuple(t.detach().clone() for t in (obs,action,reward,next_obs,done))
        if len(self.samples)<self.capacity:self.samples.append(data)
        else:self.samples[self.position]=data
        self.position=(self.position+1)%self.capacity

    def sample(self,batch_size:int):
        if not self.samples:raise ValueError('Replay empty')
        indices=torch.randint(len(self.samples),(batch_size,)).tolist()
        return tuple(torch.stack([self.samples[i][k] for i in indices]) for k in range(5))
