"""V344 research hybrid CTDE MATD3: XY2 + P_HELLO + P_DATA + 8-way DATA destination.

Core: six individual decentralized actors, each with continuous 4D and eight
categorical logits; each has two *centralized* critics Q1/Q2. TD3 clipped
Double-Q targets, continuous-only target-policy smoothing, delayed actor and
Polyak updates. Destination is an explicit *discrete* policy, trained with
straight-through Gumbel-Softmax; this is NOT vanilla continuous MATD3 nor
identical to source paper/BenchMARL MADDPG. All categorical masks are received
HELLO/DSDV-derived local observations and enforced again at Warp injection.
"""
from __future__ import annotations

from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F

N=6
D=8
CONT=4


def _mlp(inp:int,out:int):
    return nn.Sequential(nn.Linear(inp,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,out))


class HybridMATD3V344:
    def __init__(self,*,obs_dim:int=95,device:str='cpu',seed:int=44,
                 fixed_hello_power_w:float|None=None,
                 max_learned_power_w:float=.1,
                 fixed_data_power_w:float|None=None,learn_ack_power:bool=False):
        # V370 opt-in only: 90D drops 5 redundant derived peer-distances
        # while keeping every decoded HELLO field, DSDV recipient mask and
        # both local previous RF settings. Frozen 95D remains the default.
        if type(obs_dim) is not int or obs_dim not in (96,95,94,93,91,90,89,88,61,60,59,58):
            raise ValueError('V344/V370/V376 actor ABI requires canonical/compact fixed-radio observation (58–95D)')
        # V376 pruned schemas are NOT interchangeable with learned-radio
        # models: 58/88/93 have removed both previous RF settings;
        # 59/89/94 have removed only previous HELLO setting.
        # These schemas are valid at the frozen 0.1W physical baseline.
        if obs_dim in (58,88,93) and not (
            fixed_hello_power_w==.1 and fixed_data_power_w==.1):
            raise ValueError('V376 2D-pruned observation requires fixed HELLO and DATA at 0.1W')
        if obs_dim in (59,89,94) and not (
            fixed_hello_power_w==.1 and fixed_data_power_w is None):
            raise ValueError('V376 1D-pruned observation requires only fixed HELLO at 0.1W')
        if (not isinstance(max_learned_power_w,(float,int))
            or not math.isfinite(max_learned_power_w)
            or not .025<max_learned_power_w<=.5):
            raise ValueError('max_learned_power_w must be finite in (.025,0.5]')
        if type(learn_ack_power) is not bool:
            raise ValueError('learn_ack_power must be bool')
        if learn_ack_power and (fixed_hello_power_w is not None or fixed_data_power_w is not None):
            raise ValueError('V392 ACK head only supports learned_both to preserve fixed-radio ABIs')
        if obs_dim in (96,91,61) and not learn_ack_power:
            raise ValueError('ACK prior observation requires learned ACK head')
        self.learn_ack_power=learn_ack_power
        self.cont_dim=CONT+int(learn_ack_power)
        self.learned_power_max_w=float(max_learned_power_w)
        # Mapping of learned tanh power head [-1,+1] into ORIGINAL critic
        # radio-action coordinates [-1,-1+2*(P_CAP-.025)/(.5-.025)].
        # Both actor policy/target/critic and physical PHY share this mapping;
        # no hard-clamp with a fictional gradient outside the allowed range.
        self._learned_power_scale=(self.learned_power_max_w-.025)/(.5-.025)
        self.obs_dim=obs_dim;self.device=torch.device(device)
        # V368 opt-in: retain the same 95D observation, 4D executed action
        # and critic input, but REMOVE the HELLO head from actor outputs.
        # The actor actually learns only XY2 + DATA_POWER1 + recipient8.
        if fixed_hello_power_w is not None:
            if not math.isfinite(fixed_hello_power_w) or not .025<=fixed_hello_power_w<=.5:
                raise ValueError('fixed HELLO power must be finite in [0.025,0.5] W')
            self.fixed_hello_normalized=2.*(fixed_hello_power_w-.025)/(.5-.025)-1.
        else:
            self.fixed_hello_normalized=None
        # V372 opt-in: no radio heads at all in fixed HELLO+DATA control.
        # Both XY and categorical next-hop remain trainable by actual MATD3.
        if fixed_data_power_w is not None:
            if fixed_hello_power_w is None:
                raise ValueError('fixed_data requires fixed_hello: partial fixed DATA not supported')
            if (not isinstance(fixed_data_power_w,(float,int))
                or not math.isfinite(fixed_data_power_w)
                or not .025<=fixed_data_power_w<=.5):
                raise ValueError('fixed DATA power must be finite in [.025,.5] W')
            self.fixed_data_normalized=2.*(fixed_data_power_w-.025)/(.5-.025)-1.
        else:
            self.fixed_data_normalized=None
        self.actor_policy_cont_dim=(2 if self.fixed_data_normalized is not None
            else 3 if self.fixed_hello_normalized is not None else self.cont_dim)
        self.gamma=.99;self.tau=.005;self.policy_delay=2
        self.target_noise=.2;self.target_noise_clip=.5;self.gumbel_tau=1.
        self.updates=0
        # T2-24: reproducible initialization without modifying external RNG.
        # Forking CUDA state uses the selected device only, never other GPUs.
        seed_devices=([self.device.index if self.device.index is not None else torch.cuda.current_device()]
                      if self.device.type=='cuda' else [])
        with torch.random.fork_rng(devices=seed_devices,enabled=True):
            torch.manual_seed(seed)
            self.actors=nn.ModuleList([_mlp(obs_dim,self.actor_policy_cont_dim+D) for _ in range(N)]).to(self.device)
            q_in=N*(obs_dim+self.cont_dim+D)
            self.critic1=nn.ModuleList([_mlp(q_in,1) for _ in range(N)]).to(self.device)
            self.critic2=nn.ModuleList([_mlp(q_in,1) for _ in range(N)]).to(self.device)
        self.target_actors=deepcopy(self.actors).requires_grad_(False)
        self.target_critic1=deepcopy(self.critic1).requires_grad_(False)
        self.target_critic2=deepcopy(self.critic2).requires_grad_(False)
        self.actor_opt=[torch.optim.Adam(m.parameters(),lr=3e-4) for m in self.actors]
        self.critic_opt=[torch.optim.Adam(list(a.parameters())+list(b.parameters()),lr=3e-4)
                         for a,b in zip(self.critic1,self.critic2)]

    def _as_obs(self,obs):
        o=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
        if o.ndim!=3 or o.shape[1:]!=(N,self.obs_dim) or not bool(torch.isfinite(o).all()):
            raise ValueError(f'Expected finite (B,6,{self.obs_dim}) local observation')
        mask=o[...,-D:]>.5
        if not bool(mask[...,0].all()):
            raise ValueError('SILENT must always be an allowed fallback')
        for u in range(N):
            if bool(mask[:,u,u+1].any()):
                raise ValueError('Recipient mask includes self; reject unsafe actor input')
        return o,mask

    @staticmethod
    def _project_executed_xy(continuous):
        """Mirror V283 Zhang force-disk projection in *all* actor/Q paths.

        The Warp world executes a=(ax,ay)/max(1,||a||) before applying
        a_max, so the critic MUST see that same action, not the unexecuted
        component-clipped square. Projection is differentiable for TD3.
        Radio control dimensions are independent and are not normalized.
        """
        xy=continuous[...,:2]
        xy=xy/torch.linalg.vector_norm(xy,dim=-1,keepdim=True).clamp_min(1.)
        return torch.cat((xy,continuous[...,2:]),dim=-1)

    def _policy_to_executed_cont(self,policy_cont):
        # V371: cap *both* learned PHY powers to the same 100mW ceiling.
        # Affine compression is differentiable for MATD3 and applies to
        # acting, target-policy smoothing and delayed actor updates.
        if self._learned_power_scale!=1.:
            radios=-1.+(policy_cont[...,2:]+1.)*self._learned_power_scale
            policy_cont=torch.cat((policy_cont[...,:2],radios),dim=-1)
        # In fixed HELLO mode the learned DATA head is index 2, while the
        # executed/replay 4D ABI remains [XY, P_HELLO_FIXED, P_DATA].
        if self.fixed_hello_normalized is not None:
            fixed=torch.full_like(policy_cont[...,:1],self.fixed_hello_normalized)
            policy_cont=torch.cat((policy_cont[...,:2],fixed,policy_cont[...,2:]),dim=-1)
        if self.fixed_data_normalized is not None:
            fixed_data=torch.full_like(policy_cont[...,:1],self.fixed_data_normalized)
            policy_cont=torch.cat((policy_cont[...,:3],fixed_data),dim=-1)
        return self._project_executed_xy(policy_cont)

    @staticmethod
    def _mask_inactive_cont(continuous,active):
        inactive=torch.cat((torch.zeros_like(continuous[...,:2]),
                            -torch.ones_like(continuous[...,2:])),dim=-1)
        return torch.where(active.unsqueeze(-1),continuous,inactive)

    @staticmethod
    def _logits(raw_logits,mask):
        return raw_logits.masked_fill(~mask,-1.e9)

    @torch.no_grad()
    def act(self,obs,*,epsilon:float=.2,noise_std:float=.1,deterministic:bool=False):
        if not 0<=epsilon<=1 or noise_std<0:
            raise ValueError('Invalid exploration parameters')
        o,mask=self._as_obs(obs)
        raw=torch.stack([m(o[:,i]) for i,m in enumerate(self.actors)],dim=1)
        # Exploration noise is applied ONLY to learned heads, never HELLO fixed.
        policy_cont=torch.tanh(raw[...,:self.actor_policy_cont_dim])
        if not deterministic and noise_std:
            policy_cont=(policy_cont+torch.randn_like(policy_cont)*noise_std).clamp(-1.,1.)
        continuous=self._policy_to_executed_cont(policy_cont)
        logits=self._logits(raw[...,self.actor_policy_cont_dim:],mask)
        choices=logits.argmax(-1)
        if not deterministic and epsilon>0:
            # Sampling only from *observed* valid recipients, never oracle IDs.
            candidates=torch.rand_like(logits).masked_fill(~mask,-1.)
            random_choice=candidates.argmax(-1)
            explore=torch.rand_like(choices.float())<epsilon
            choices=torch.where(explore,random_choice,choices)
        active=o[...,9]>.5
        continuous=self._mask_inactive_cont(continuous,active)
        choices=torch.where(active,choices,torch.zeros_like(choices))
        onehot=F.one_hot(choices,D).float()
        if not bool(mask.gather(-1,choices.unsqueeze(-1)).all()):
            raise RuntimeError('Categorical actor selected unknown peer')
        return {'continuous':continuous,'destination':choices,'one_hot':onehot}

    @staticmethod
    def _joint(obs,continuous,one_hot):
        return torch.cat((obs,continuous,one_hot),dim=-1).flatten(1)

    def _validated(self,batch):
        required=('observation','next_observation','continuous','one_hot','reward','terminated')
        if any(k not in batch for k in required):
            raise ValueError('Missing hybrid replay transition')
        o,m=self._as_obs(batch['observation'])
        no,nm=self._as_obs(batch['next_observation'])
        c=torch.as_tensor(batch['continuous'],dtype=torch.float32,device=self.device)
        d=torch.as_tensor(batch['one_hot'],dtype=torch.float32,device=self.device)
        r=torch.as_tensor(batch['reward'],dtype=torch.float32,device=self.device)
        t=torch.as_tensor(batch['terminated'],dtype=torch.float32,device=self.device)
        b=o.shape[0]
        if no.shape!=o.shape or c.shape!=(b,N,self.cont_dim) or d.shape!=(b,N,D) or r.shape!=(b,) or t.shape!=(b,):
            raise ValueError('Invalid hybrid replay shapes')
        if not all(bool(torch.isfinite(v).all()) for v in (c,d,r,t)):
            raise ValueError('Nonfinite hybrid replay')
        if bool((torch.linalg.vector_norm(c[...,:2],dim=-1)>1.00001).any()):
            raise ValueError('Replay contains unexecuted out-of-disk XY force')
        if bool((c.abs()>1.000001).any()) or not bool(((t==0)|(t==1)).all()):
            raise ValueError('Hybrid action or terminal flag out of bounds')
        if not bool((d.sum(-1)-1.).abs().max()<1e-5) or not bool(((d==0)|(d==1)).all()):
            raise ValueError('Categorical replay must be one-hot')
        if bool(((d>.5)&(~m)).any()):
            raise ValueError('Replay contains forbidden recipient')
        cap=-1.0+2.0*self._learned_power_scale
        for coordinate,fixed in ((2,self.fixed_hello_normalized),(3,self.fixed_data_normalized)):
            if fixed is None and bool((c[...,coordinate]>cap+2e-6).any()):
                raise ValueError('Replay learned RF action exceeds effective power cap')
        if self.learn_ack_power and bool((c[...,4]>cap+2e-6).any()):
            raise ValueError('Replay learned ACK action exceeds effective power cap')
        if self.fixed_hello_normalized is not None:
            expected=torch.where(o[...,9]>.5,
                torch.full_like(c[...,2],self.fixed_hello_normalized),
                -torch.ones_like(c[...,2]))
            if bool(((c[...,2]-expected).abs()>2e-6).any()):
                raise ValueError('Replay fixed HELLO action differs from real policy')
        if self.fixed_data_normalized is not None:
            expected_data=torch.where(o[...,9]>.5,
                torch.full_like(c[...,3],self.fixed_data_normalized),
                -torch.ones_like(c[...,3]))
            if bool(((c[...,3]-expected_data).abs()>2e-6).any()):
                raise ValueError('Replay fixed DATA action differs from real policy')
        return o,no,c,d,r,t

    @torch.no_grad()
    def _target_actions(self,no):
        mask=no[...,-D:]>.5
        out=[]
        for i,model in enumerate(self.target_actors):
            raw=model(no[:,i])
            policy_cont=torch.tanh(raw[:,:self.actor_policy_cont_dim])
            noise=(torch.randn_like(policy_cont)*self.target_noise).clamp(
                -self.target_noise_clip,self.target_noise_clip)
            c=self._policy_to_executed_cont((policy_cont+noise).clamp(-1.,1.))
            c=self._mask_inactive_cont(c,no[:,i,9]>.5)
            logits=self._logits(raw[:,self.actor_policy_cont_dim:],mask[:,i])
            idx=logits.argmax(-1)
            idx=torch.where(no[:,i,9]>.5,idx,torch.zeros_like(idx))
            one=F.one_hot(idx,D).float()
            out.append(torch.cat((c,one),dim=-1))
        return torch.stack(out,dim=1)

    def update(self,batch):
        o,no,c,d,r,t=self._validated(batch)
        joint=self._joint(o,c,d)
        with torch.no_grad():
            na=self._target_actions(no)
            fut=torch.cat((no,na),dim=-1).flatten(1)
            y=[r+self.gamma*(1.-t)*torch.minimum(q1(fut).flatten(),q2(fut).flatten())
               for q1,q2 in zip(self.target_critic1,self.target_critic2)]
        critic_loss_sum=0.
        for i in range(N):
            q1,q2=self.critic1[i],self.critic2[i]
            loss=F.mse_loss(q1(joint).flatten(),y[i])+F.mse_loss(q2(joint).flatten(),y[i])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite hybrid critic')
            opt=self.critic_opt[i]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(q1.parameters())+list(q2.parameters()),10.,error_if_nonfinite=True)
            opt.step()
            critic_loss_sum+=float(loss.detach())
        self.updates+=1
        result={'critic_loss':critic_loss_sum/N,'actor_loss':None,'updates':self.updates}
        if self.updates%self.policy_delay==0:
            actor_loss_sum=0.
            optimized_actors=0
            for i in range(N):
                actor=self.actors[i];q=self.critic1[i]
                # If every sampled state has this UAV exhausted, neither
                # its critic action nor its regularizer is trainable. Skip
                # Adam.step() entirely: zero gradients otherwise still move
                # weights through cached first/second moments.
                if not bool((o[:,i,9]>.5).any()):
                    self.actor_opt[i].zero_grad(set_to_none=True)
                    continue
                q.requires_grad_(False)
                try:
                    raw=actor(o[:,i])
                    cont=self._policy_to_executed_cont(
                        torch.tanh(raw[:,:self.actor_policy_cont_dim]))
                    cont=self._mask_inactive_cont(cont,o[:,i,9]>.5)
                    mask=o[:,i,-D:]>.5
                    # T2-13: add Gumbel BEFORE masking; a forbidden route
                    # never participates in logits, argmax or ST gradients.
                    raw_logits=raw[:,self.actor_policy_cont_dim:]
                    gumbel_u=torch.rand_like(raw_logits).clamp_(1.e-6,1.-1.e-6)
                    gumbel=-torch.log(-torch.log(gumbel_u))
                    safe_scores=((raw_logits+gumbel)/self.gumbel_tau).masked_fill(~mask,-1.e9)
                    probs=F.softmax(safe_scores,dim=-1)
                    idx=safe_scores.argmax(dim=-1)
                    hard=F.one_hot(idx,D).to(raw_logits.dtype)
                    one=hard-probs.detach()+probs
                    # Runtime act()/target_actions() force SILENT if SOC is
                    # depleted (local obs[9]==0). The differentiable actor
                    # path must match: do not train recipient logits on an
                    # impossible DATA TX while this UAV is inactive.
                    active=(o[:,i,9:10]>.5)
                    silent=F.one_hot(torch.zeros(o.shape[0],dtype=torch.long,device=o.device),D).to(one.dtype)
                    one=torch.where(active,one,silent)
                    # Only agent i changes action: remaining five replay agents
                    # are constants (MATD3 CTDE, not a joint-team gradient shortcut).
                    actions=torch.cat((c,d),dim=-1).detach().clone()
                    actions[:,i]=torch.cat((cont,one),dim=-1)
                    qinput=torch.cat((o,actions),dim=-1).flatten(1)
                    # Regularization must also be inactive-aware. Without
                    # this mask, an exhausted UAV receives a nonzero actor
                    # update even though every executed action is fixed.
                    active_weight=active.to(raw.dtype).squeeze(-1)
                    reg=(raw[:,:self.actor_policy_cont_dim].square().mean(dim=-1)*active_weight).sum()/active_weight.sum().clamp_min(1.)
                    policy_q=(q(qinput).flatten()*active_weight).sum()/active_weight.sum().clamp_min(1.)
                    loss=-policy_q+.001*reg
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite hybrid actor')
                    opt=self.actor_opt[i]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(),10.,error_if_nonfinite=True)
                    opt.step()
                    actor_loss_sum+=float(loss.detach())
                    optimized_actors+=1
                finally:
                    q.requires_grad_(True)
            result['actor_loss']=actor_loss_sum/max(1,optimized_actors)
            result['actor_optimized_agents']=optimized_actors
            with torch.no_grad():
                pred=torch.stack([
                    actor(o[:,i])[:,:self.actor_policy_cont_dim]
                    for i,actor in enumerate(self.actors)],dim=1)
                result['motion_tanh_saturation_fraction']=float((torch.tanh(pred[...,:2]).abs()>.99).float().mean())
                result['hello_power_tanh_saturation_fraction']=(
                    None if self.fixed_hello_normalized is not None
                    else float((torch.tanh(pred[...,2]).abs()>.99).float().mean()))
                # DATA is actor index 2 with fixed HELLO, index 3 otherwise.
                data_index=3 if self.learn_ack_power else self.actor_policy_cont_dim-1
                result['data_power_tanh_saturation_fraction']=(
                    None if self.fixed_data_normalized is not None
                    else float((torch.tanh(pred[...,data_index]).abs()>.99).float().mean()))
                result['data_power_pre_tanh_abs_mean']=(
                    None if self.fixed_data_normalized is not None
                    else float(pred[...,data_index].abs().mean()))
                if self.learn_ack_power:
                    result['ack_power_tanh_saturation_fraction']=float(
                        (torch.tanh(pred[...,4]).abs()>.99).float().mean())
                for src,dst in ((self.actors,self.target_actors),
                                (self.critic1,self.target_critic1),
                                (self.critic2,self.target_critic2)):
                    for p,q in zip(src.parameters(),dst.parameters()):
                        q.lerp_(p,self.tau)
        return result
