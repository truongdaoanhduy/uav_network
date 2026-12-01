"""V192 opt-in actor parameter-sharing CTDE for frozen V157 XY-only scenario.

All six UAVs invoke ONE actor on their OWN local observations, with ONE Adam
optimizer and exactly ONE actor step per update (MATD3 policy delay applies).
Centralized Q1/Q2 stay independent per UAV and see the 6-UAV joint state/action.
No alteration to canonical_continuous.py, actor input, reward, shield or network.
"""
from __future__ import annotations

from copy import deepcopy
import math

from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3, CanonicalContinuousMASAC,
)


FORMAT='v192_shared_actor_'


def _tie_actors(obj, *, target:bool):
    import torch
    from torch import nn
    n=obj.num_uavs
    if n!=6 or obj.act_dim!=2:
        raise ValueError('V192 sharing supports exactly six XY-only UAV actors')
    shared=obj.actors[0]
    obj.actors=nn.ModuleList([shared for _ in range(n)])
    if target:
        target_shared=deepcopy(shared).requires_grad_(False)
        obj.target_actors=nn.ModuleList([target_shared for _ in range(n)])
    obj.actor_opts=[torch.optim.Adam(shared.parameters(), lr=getattr(obj.config,obj.algorithm).learning_rate)]
    obj.parameter_sharing='actor_all_6'
    obj.shared_actor=True
    assert len({id(actor) for actor in obj.actors})==1
    assert len({id(p) for p in obj.actors.parameters()})==len(list(obj.actors.parameters()))


def _save(obj,path):
    import torch
    data={
        'format':FORMAT+obj.algorithm,
        'sharing':'actor_all_6',
        'config':obj.config.to_dict(),
        'obs_dim':obj.obs_dim,'state_dim':obj.state_dim,'updates':obj.updates,
        'shared_actor':obj.actors[0].state_dict(),
        'critics_q1':obj.critics_q1.state_dict(),
        'critics_q2':obj.critics_q2.state_dict(),
        'target_q1':obj.target_q1.state_dict(),
        'target_q2':obj.target_q2.state_dict(),
        'actor_opts':[obj.actor_opts[0].state_dict()],
        'critic_opts':[o.state_dict() for o in obj.critic_opts],
    }
    if obj.algorithm=='matd3':
        data['target_shared_actor']=obj.target_actors[0].state_dict()
    else:
        data['log_alpha']=obj.log_alpha.detach().cpu()
        data['alpha_opt']=obj.alpha_opt.state_dict()
    torch.save(data,path)


def _load(cls,path,device):
    import torch
    from uav_network.algorithms.configuration.schema import LearnerConfig
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('format')!=FORMAT+cls.algorithm or checkpoint.get('sharing')!='actor_all_6':
        raise ValueError('Checkpoint is not V192 shared actor '+cls.algorithm)
    config=LearnerConfig.from_dict(checkpoint['config'])
    obj=cls(config,checkpoint['obs_dim'],checkpoint['state_dim'],device=device)
    obj.updates=int(checkpoint['updates'])
    obj.actors[0].load_state_dict(checkpoint['shared_actor'],strict=True)
    for name in ('critics_q1','critics_q2','target_q1','target_q2'):
        getattr(obj,name).load_state_dict(checkpoint[name],strict=True)
    if cls.algorithm=='matd3':
        obj.target_actors[0].load_state_dict(checkpoint['target_shared_actor'],strict=True)
    else:
        with torch.no_grad():obj.log_alpha.copy_(checkpoint['log_alpha'].to(obj.device))
        obj.alpha_opt.load_state_dict(checkpoint['alpha_opt'])
    if len(checkpoint['actor_opts'])!=1 or len(checkpoint['critic_opts'])!=obj.num_uavs:
        raise ValueError('Invalid V192 shared optimizer/checkpoint cardinality')
    obj.actor_opts[0].load_state_dict(checkpoint['actor_opts'][0])
    for optimizer,state in zip(obj.critic_opts,checkpoint['critic_opts']):
        optimizer.load_state_dict(state)
    return obj


class SharedActorMATD3(CanonicalContinuousMATD3):
    """Single shared deterministic actor, six separate centralized twin critics."""

    def __init__(self,config,observation_dim:int,state_dim:int,device:str='cpu'):
        super().__init__(config,observation_dim,state_dim,device)
        _tie_actors(self,target=True)

    def save(self,path):_save(self,path)

    @classmethod
    def load(cls,path,device:str='cpu'):
        return _load(cls,path,device)

    def update(self,batch):
        import torch
        from torch.nn import functional as F
        self.updates+=1
        obs=torch.as_tensor(batch['observation'],dtype=torch.float32,device=self.device)
        next_obs=torch.as_tensor(batch['next_observation'],dtype=torch.float32,device=self.device)
        state=torch.as_tensor(batch['state'],dtype=torch.float32,device=self.device)
        next_state=torch.as_tensor(batch['next_state'],dtype=torch.float32,device=self.device)
        act=torch.as_tensor(batch['continuous'],dtype=torch.float32,device=self.device)
        rew=torch.as_tensor(batch['reward'],dtype=torch.float32,device=self.device)
        term=torch.as_tensor(batch['terminated'],dtype=torch.float32,device=self.device)
        bsz=state.shape[0];n=self.num_uavs
        with torch.no_grad():
            next_actions=[]
            for i in range(n):
                mu=torch.tanh(self.target_actors[0](next_obs[:,i]))
                eps=(torch.randn_like(mu)*self.target_noise_std).clamp(-self.target_noise_clip,self.target_noise_clip)
                alive=(next_obs[:,i,9:10]>0.5).to(mu.dtype)
                next_actions.append((mu+eps).clamp(-1.,1.)*alive)
            next_in=torch.cat([next_state,torch.cat(next_actions,dim=-1)],dim=-1)
        cur_in=torch.cat([state,act.reshape(bsz,-1)],dim=-1)
        c_losses=[]
        for i in range(n):
            with torch.no_grad():
                tq=torch.minimum(self.target_q1[i](next_in),self.target_q2[i](next_in)).squeeze(-1)
                target=rew+self.gamma*(1.-term)*tq
            q1=self.critics_q1[i](cur_in).squeeze(-1)
            q2=self.critics_q2[i](cur_in).squeeze(-1)
            critic_loss=F.mse_loss(q1,target)+F.mse_loss(q2,target)
            self.critic_opts[i].zero_grad(set_to_none=True)
            critic_loss.backward()
            if self.grad_clip_norm>0:
                torch.nn.utils.clip_grad_norm_(list(self.critics_q1[i].parameters())+
                                               list(self.critics_q2[i].parameters()),self.grad_clip_norm)
            self.critic_opts[i].step()
            c_losses.append(float(critic_loss.detach()))
        metrics={'critic_loss':sum(c_losses)/n}
        if self.updates%self.policy_delay==0:
            # Freeze critic weights, but KEEP dQ/da in the computational graph.
            for critic in self.critics_q1:critic.requires_grad_(False)
            try:
                terms=[]
                for i in range(n):
                    joint=act.clone()
                    joint[:,i]=torch.tanh(self.actors[0](obs[:,i]))
                    q_pi=self.critics_q1[i](torch.cat([state,joint.reshape(bsz,-1)],dim=-1)).squeeze(-1)
                    terms.append(-q_pi.mean())
                loss=torch.stack(terms).mean()
                self.actor_opts[0].zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip_norm>0:
                    torch.nn.utils.clip_grad_norm_(self.actors[0].parameters(),self.grad_clip_norm)
                self.actor_opts[0].step()  # EXACTLY ONE Adam step across all UAVs
                metrics['actor_loss']=float(loss.detach())
            finally:
                for critic in self.critics_q1:critic.requires_grad_(True)
            with torch.no_grad():
                for src,dst in ((self.actors,self.target_actors),
                                (self.critics_q1,self.target_q1),(self.critics_q2,self.target_q2)):
                    for ps,pt in zip(src.parameters(),dst.parameters()):
                        pt.mul_(1.-self.tau).add_(ps,alpha=self.tau)
        return metrics


class SharedActorMASAC(CanonicalContinuousMASAC):
    """Single stochastic actor and Adam; six independent twin critics/alphas."""

    def __init__(self,config,observation_dim:int,state_dim:int,device:str='cpu'):
        super().__init__(config,observation_dim,state_dim,device)
        _tie_actors(self,target=False)

    def save(self,path):_save(self,path)

    @classmethod
    def load(cls,path,device:str='cpu'):
        return _load(cls,path,device)

    def update(self,batch):
        import torch
        from torch.nn import functional as F
        self.updates+=1
        obs=torch.as_tensor(batch['observation'],dtype=torch.float32,device=self.device)
        next_obs=torch.as_tensor(batch['next_observation'],dtype=torch.float32,device=self.device)
        state=torch.as_tensor(batch['state'],dtype=torch.float32,device=self.device)
        next_state=torch.as_tensor(batch['next_state'],dtype=torch.float32,device=self.device)
        act=torch.as_tensor(batch['continuous'],dtype=torch.float32,device=self.device)
        rew=torch.as_tensor(batch['reward'],dtype=torch.float32,device=self.device)
        term=torch.as_tensor(batch['terminated'],dtype=torch.float32,device=self.device)
        bsz=state.shape[0];n=self.num_uavs
        alpha=self.log_alpha.exp().detach()
        with torch.no_grad():
            next_a=[];next_lp=[]
            for i in range(n):
                a_i,lp_i=self._sample_agent(i,next_obs[:,i])
                alive=(next_obs[:,i,9:10]>0.5).to(a_i.dtype)
                next_a.append(a_i*alive)
                next_lp.append(lp_i*alive.squeeze(-1))
            next_in=torch.cat([next_state,torch.cat(next_a,dim=-1)],dim=-1)
        cur_in=torch.cat([state,act.reshape(bsz,-1)],dim=-1)
        c_losses=[]
        for i in range(n):
            with torch.no_grad():
                tq=torch.minimum(self.target_q1[i](next_in),self.target_q2[i](next_in)).squeeze(-1)
                target=rew+self.gamma*(1.-term)*(tq-alpha[i]*next_lp[i])
            q1=self.critics_q1[i](cur_in).squeeze(-1)
            q2=self.critics_q2[i](cur_in).squeeze(-1)
            critic_loss=.5*(F.mse_loss(q1,target)+F.mse_loss(q2,target))
            self.critic_opts[i].zero_grad(set_to_none=True)
            critic_loss.backward()
            if self.grad_clip_norm>0:
                torch.nn.utils.clip_grad_norm_(list(self.critics_q1[i].parameters())+
                                               list(self.critics_q2[i].parameters()),self.grad_clip_norm)
            self.critic_opts[i].step()
            c_losses.append(float(critic_loss.detach()))
        for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(False)
        try:
            terms=[];logps=[]
            for i in range(n):
                a_i,lp_i=self._sample_agent(i,obs[:,i])
                joint=act.clone();joint[:,i]=a_i
                inp=torch.cat([state,joint.reshape(bsz,-1)],dim=-1)
                q_pi=torch.minimum(self.critics_q1[i](inp),self.critics_q2[i](inp)).squeeze(-1)
                terms.append((alpha[i]*lp_i-q_pi).mean())
                logps.append(lp_i.detach())
            loss=torch.stack(terms).mean()
            self.actor_opts[0].zero_grad(set_to_none=True)
            loss.backward()
            if self.grad_clip_norm>0:
                torch.nn.utils.clip_grad_norm_(self.actors[0].parameters(),self.grad_clip_norm)
            self.actor_opts[0].step()  # EXACTLY ONE Adam step across all UAVs
        finally:
            for critic in (*self.critics_q1,*self.critics_q2):critic.requires_grad_(True)
        alpha_loss=sum(-(self.log_alpha[i]*(logps[i]+self.target_entropy)).mean() for i in range(n))
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for src,dst in ((self.critics_q1,self.target_q1),(self.critics_q2,self.target_q2)):
                for ps,pt in zip(src.parameters(),dst.parameters()):
                    pt.mul_(1.-self.tau).add_(ps,alpha=self.tau)
        return {'critic_loss':sum(c_losses)/n,'actor_loss':float(loss.detach()),
                'alpha_mean':float(self.log_alpha.exp().mean())}
