"""V282 hybrid MATD3: Zhang's local DS + XY, extended with a learned MAC decision.

This is NOT Zhang's DCDDPG and NOT vanilla MATD3. It keeps the frozen V280
world/DS/sensor/reward/PHY/shield, and adds a masked 3-class application
communication action.  Classes: 0 SILENT, 1 GCS, 2 PEER (route resolver chooses
the actual peer when legal). The TX power is still fixed at 0.1 W.

The joint centralized critics *must* see both actions to backpropagate
the communication decision and to preserve the proper Bellman state/action.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3, _plain_relu_mlp,
)
from uav_network.algorithms.core.action_types import Action


class Zhang55LearnedCommMATD3(CanonicalContinuousMATD3):
    algorithm = "matd3"
    checkpoint_format = "v282_zhang_local55_hybrid_matd3_comm3_fp32"
    baseline_mode = "zhang55_hybrid_learned_comm"

    def __init__(self, config, observation_dim: int, state_dim: int, device="cpu"):
        import torch
        from torch import nn
        if observation_dim not in (55,95,155) or state_dim != 6 * observation_dim:
            raise ValueError('V282/V285/V286 require 55D, 95D or 155D per UAV and matching joint observation')
        if int(config.world.num_uavs) != 6:
            raise ValueError("Zhang55 learned communication requires six UAV agents")
        # Base asserts canonical MATD3 hyperparameters, before replacing only
        # the action/critic ABI. A separate class prevents mislabelled vanilla.
        super().__init__(config, observation_dim, state_dim, device=device)
        hp = config.matd3
        self.comm_disc_dim = 3
        if observation_dim == 95:
            self.checkpoint_format = 'v286_zhang_eq26_nfz_center95_hybrid_matd3_comm3_fp32'
            self.baseline_mode = 'v286_zhang_eq26_nfz_center95'
        if observation_dim == 155:
            self.checkpoint_format = 'v285_zhang_building_fov_155_hybrid_matd3_comm3_fp32'
            self.baseline_mode = 'v285_zhang_building_fov'
        self.actors = nn.ModuleList(
            _plain_relu_mlp(observation_dim, hp.hidden_sizes, 5) for _ in range(6)
        ).to(self.device)  # [raw XY logits(2), SILENT/GCS/PEER logits(3)]
        q_in = state_dim + 6 * (2 + self.comm_disc_dim)
        self.critics_q1 = nn.ModuleList(
            _plain_relu_mlp(q_in, hp.hidden_sizes, 1) for _ in range(6)
        ).to(self.device)
        self.critics_q2 = nn.ModuleList(
            _plain_relu_mlp(q_in, hp.hidden_sizes, 1) for _ in range(6)
        ).to(self.device)
        self.target_actors = deepcopy(self.actors).requires_grad_(False)
        self.target_q1 = deepcopy(self.critics_q1).requires_grad_(False)
        self.target_q2 = deepcopy(self.critics_q2).requires_grad_(False)
        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=hp.learning_rate) for a in self.actors]
        self.critic_opts = [
            torch.optim.Adam(
                list(self.critics_q1[i].parameters()) + list(self.critics_q2[i].parameters()),
                lr=hp.learning_rate,
            ) for i in range(6)
        ]
        self.updates = 0

    @staticmethod
    def _legal_mask(obs):
        """Only last 3 LOCAL Actor bits. Never access the global network state."""
        import torch
        mask = obs[..., -3:] > 0.5
        if mask.shape[-1] != 3 or not bool(mask[..., 0].all()):
            raise ValueError("SILENT must be legal; expected [SILENT,GCS,PEER]")
        return mask

    @staticmethod
    def _sample_destination(logits, mask, deterministic: bool):
        import torch
        # Gumbel-Max samples the masked categorical policy; eval uses argmax.
        masked = logits.float().masked_fill(~mask, -1.0e9)
        if not deterministic:
            u = torch.rand_like(masked).clamp_(1.0e-6, 1 - 1.0e-6)
            masked = masked - torch.log(-torch.log(u))
        return masked.argmax(dim=-1)

    def act_batch(self, observations, deterministic=False, step=0, *, return_tensors=False):
        import torch
        with torch.no_grad():
            obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
            if obs.ndim != 3 or obs.shape[1:] != (6, self.obs_dim):
                raise ValueError(f"Expected (batch,6,{self.obs_dim}) Zhang-local observation")
            mask = self._legal_mask(obs)
            active = obs[...,9] > 0.5
            predictions = torch.stack([self.actors[i](obs[:,i]) for i in range(6)], dim=1)
            continuous = torch.tanh(predictions[...,:2])
            if not deterministic:
                continuous = (continuous + torch.randn_like(continuous) *
                              self.exploration_noise_std).clamp(-1.,1.)
            continuous = continuous * active.unsqueeze(-1)
            destinations = self._sample_destination(predictions[...,2:],mask,deterministic)
            destinations = torch.where(active,destinations,torch.zeros_like(destinations))
            if return_tensors:
                return Action(continuous.contiguous(),destinations.contiguous())
            return Action(continuous.cpu().numpy(),
                          destinations.cpu().numpy().astype(np.int64))

    def update(self, batch):
        import torch
        from torch import nn
        from torch.nn import functional as F
        from uav_network.algorithms.baselines.vanilla import masked_st_gumbel_softmax

        self.updates += 1
        obs = torch.as_tensor(batch["observation"],dtype=torch.float32,device=self.device)
        nextobs = torch.as_tensor(batch["next_observation"],dtype=torch.float32,device=self.device)
        state = torch.as_tensor(batch["state"],dtype=torch.float32,device=self.device)
        nextstate = torch.as_tensor(batch["next_state"],dtype=torch.float32,device=self.device)
        cont = torch.as_tensor(batch["continuous"],dtype=torch.float32,device=self.device)
        dest = torch.as_tensor(batch["destination"],dtype=torch.long,device=self.device)
        rew = torch.as_tensor(batch["reward"],dtype=torch.float32,device=self.device).reshape(-1)
        terminal = torch.as_tensor(batch["terminated"],dtype=torch.float32,device=self.device).reshape(-1)
        b = obs.shape[0]
        if obs.shape != (b,6,self.obs_dim) or nextobs.shape != obs.shape or state.shape != (b,self.state_dim):
            raise ValueError("V282/V285/V286 joint observation shape mismatch")
        if dest.shape != (b,6) or bool(((dest<0)|(dest>2)).any()):
            raise ValueError("Invalid stored communication destination")
        mask = self._legal_mask(obs)
        nmask = self._legal_mask(nextobs)
        if bool((~mask.gather(-1,dest.unsqueeze(-1))).any()):
            raise ValueError("Replay includes illegal communication action")
        real_disc = F.one_hot(dest,num_classes=3).to(dtype=cont.dtype)

        with torch.no_grad():
            target_cont = []
            target_disc = []
            for i in range(6):
                raw = self.target_actors[i](nextobs[:,i])
                xy = torch.tanh(raw[:,:2])
                noise = (torch.randn_like(xy)*self.target_noise_std).clamp(
                    -self.target_noise_clip,self.target_noise_clip)
                xy = (xy + noise).clamp(-1.,1.)
                alive = nextobs[:,i,9:10]>0.5
                target_cont.append(xy * alive)
                valid = nmask[:,i]
                choice = self._sample_destination(raw[:,2:],valid,deterministic=True)
                choice = torch.where(alive[:,0],choice,torch.zeros_like(choice))
                target_disc.append(F.one_hot(choice,num_classes=3).to(dtype=cont.dtype))
            target_actions = torch.cat([
                torch.stack(target_cont,dim=1).reshape(b,12),
                torch.stack(target_disc,dim=1).reshape(b,18)
            ],dim=-1)
            target_in=torch.cat([nextstate,target_actions],dim=-1)
        q_input = torch.cat([state,cont.reshape(b,12),real_disc.reshape(b,18)],dim=-1)

        critic_losses=[]
        for i in range(6):
            with torch.no_grad():
                y = rew + self.gamma*(1.-terminal)*torch.minimum(
                    self.target_q1[i](target_in),self.target_q2[i](target_in)).squeeze(-1)
            q1=self.critics_q1[i](q_input).squeeze(-1)
            q2=self.critics_q2[i](q_input).squeeze(-1)
            loss=F.mse_loss(q1,y)+F.mse_loss(q2,y)
            self.critic_opts[i].zero_grad(set_to_none=True)
            loss.backward()
            self.critic_opts[i].step()
            critic_losses.append(float(loss.detach().item()))

        metrics={"critic_loss":sum(critic_losses)/6}
        if self.updates%self.policy_delay==0:
            losses=[]
            discrete_grad_norms=[]
            for i in range(6):
                self.critics_q1[i].requires_grad_(False)
                pred=self.actors[i](obs[:,i])
                pi_cont=cont.clone()
                pi_disc=real_disc.clone()
                pi_cont[:,i]=torch.tanh(pred[:,:2]) * (obs[:,i,9:10]>0.5)
                # STRAIGHT THROUGH: physical forward choice is one-hot, but
                # gradient through categorical distribution is differentiable.
                pi_disc[:,i]=masked_st_gumbel_softmax(
                    pred[:,2:],mask[:,i],tau=1.0,add_gumbel_noise=True)
                pi_in = torch.cat([state,pi_cont.reshape(b,12),pi_disc.reshape(b,18)],dim=-1)
                actor_loss=-self.critics_q1[i](pi_in).mean()
                self.actor_opts[i].zero_grad(set_to_none=True)
                actor_loss.backward()
                last=self.actors[i][-1]
                discrete_grad_norms.append(float(torch.linalg.vector_norm(
                    last.weight.grad[2:]).detach().item()))
                self.actor_opts[i].step()
                self.critics_q1[i].requires_grad_(True)
                losses.append(float(actor_loss.detach().item()))
            metrics["actor_loss"] = sum(losses)/6
            metrics["comm_head_gradient_norm"]=sum(discrete_grad_norms)/6
            with torch.no_grad():
                z=torch.stack([self.actors[i](obs[:,i])[:,:2] for i in range(6)],dim=1)
                metrics["motion_saturation_fraction"]=float((torch.tanh(z).abs()>0.99).float().mean().item())
                metrics["motion_pre_tanh_abs_mean"]=float(z.abs().mean().item())
                metrics["legal_comm_fraction_GCS"]=float(mask[...,1].float().mean().item())
                metrics["legal_comm_fraction_PEER"]=float(mask[...,2].float().mean().item())
            with torch.no_grad():
                for source,target in ((self.actors,self.target_actors),
                                      (self.critics_q1,self.target_q1),
                                      (self.critics_q2,self.target_q2)):
                    for ps,pt in zip(source.parameters(),target.parameters()):
                        pt.mul_(1.0-self.tau).add_(ps,alpha=self.tau)
        return metrics


class ZhangV287FootprintLearnedCommMATD3(Zhang55LearnedCommMATD3):
    """V287: same 95D NN but new sensor; unique incompatible checkpoint ABI."""
    checkpoint_format = 'v287_zhang_eq26_footprint95_hybrid_matd3_comm3_fp32'
    baseline_mode = 'v287_zhang_eq26_footprint95'

    def __init__(self, config, observation_dim: int, state_dim: int, device='cpu'):
        if observation_dim != 95 or state_dim != 570:
            raise ValueError('V287 requires exactly six 95D local observations')
        super().__init__(config, observation_dim=observation_dim, state_dim=state_dim, device=device)
        self.checkpoint_format = type(self).checkpoint_format
        self.baseline_mode = type(self).baseline_mode


class ZhangV288AlignedRewardMATD3(ZhangV287FootprintLearnedCommMATD3):
    """Different reward MDP from V287; reject silent checkpoint interchange."""
    checkpoint_format='v288_zhang_u_delta_crossing_v284_penalty_footprint95_fp32'
    baseline_mode='v288_zhang_reward_analog'


# V289: BatchNorm is trained exclusively during the delayed actor-gradient
# forward. Rollout and target networks use persistent running statistics.
# BatchNorm is deliberately NOT placed on the 5 raw logits; only the two
# hidden blocks are Linear -> BatchNorm1d -> ReLU.
from torch import nn as _v289_nn


class _V289HiddenBNActor(_v289_nn.Sequential):
    def forward(self, inputs):
        import torch
        # Parent MATD3 computes diagnostics in a no_grad block, even while
        # actor modules are marked train() for a delayed update. Without this
        # guard those diagnostic forwards would also mutate BN running stats,
        # corrupting the action distribution used by rollout and target.
        training_forward = self.training and torch.is_grad_enabled()
        self[1].train(training_forward)
        self[4].train(training_forward)
        return super().forward(inputs)


class ZhangV289HiddenBNMATD3(ZhangV288AlignedRewardMATD3):
    """V288 reward + V287 95D footprint + hidden BatchNorm actor only.

    Two blocks: Linear(95,256) -> BN1d(256) -> ReLU -> Linear(256,256)
    -> BN1d(256) -> ReLU -> Linear(256,5) [raw XY2 + comm logits3].
    No output BN or critic BN. tanh only on XY in inherited act/update.
    """

    checkpoint_format = 'v289_zhang_eq26_reward_actor_linear_bn_relu_x2_fp32'
    baseline_mode = 'v289_zhang_reward_actor_hidden_bn'

    def __init__(self, config, observation_dim: int, state_dim: int, device='cpu'):
        import torch
        super().__init__(config, observation_dim=observation_dim, state_dim=state_dim, device=device)
        if tuple(config.matd3.hidden_sizes) != (256,256):
            raise ValueError('V289 requires exactly two 256-wide hidden layers')
        converted=[]
        for vanilla in self.actors:
            linear1,relu1,linear2,relu2,head=list(vanilla)
            if not (isinstance(linear1,_v289_nn.Linear) and isinstance(linear2,_v289_nn.Linear)
                    and isinstance(head,_v289_nn.Linear) and isinstance(relu1,_v289_nn.ReLU)
                    and isinstance(relu2,_v289_nn.ReLU)
                    and head.out_features==5):
                raise TypeError('Expected plain two-hidden-layer learned-communication Actor')
            converted.append(_V289HiddenBNActor(
                linear1,_v289_nn.BatchNorm1d(256),relu1,
                linear2,_v289_nn.BatchNorm1d(256),relu2,head,
            ))
        self.actors=_v289_nn.ModuleList(converted).to(self.device).eval()
        self.target_actors=deepcopy(self.actors).requires_grad_(False).eval()
        self.actor_opts=[torch.optim.Adam(a.parameters(),lr=config.matd3.learning_rate)
                         for a in self.actors]
        self.checkpoint_format=type(self).checkpoint_format
        self.baseline_mode=type(self).baseline_mode

    def act_batch(self, observations, deterministic=False, step=0, *, return_tensors=False):
        # Keep inference identical between online collection, heldout, and
        # one-row evaluation; BN batch statistics are never used for actions.
        self.actors.eval()
        return super().act_batch(observations,deterministic,step,return_tensors=return_tensors)

    def update(self, batch):
        import torch
        # BN on a single row is undefined in training mode, though rollout
        # with one vector environment is supported through running stats.
        if ((self.updates+1)%self.policy_delay==0
                and len(batch['observation'])<2):
            raise ValueError('V289 BatchNorm actor update requires batch_size >= 2')
        self.actors.train()
        self.target_actors.eval()
        try:
            metrics=super().update(batch)
        finally:
            self.actors.eval()
        # Inherited Polyak averaging iterates over parameters, not buffers.
        # Copy the BN running means, vars, and integer counters when an actor
        # update occurs so the target policy does NOT use stale zero/one stats.
        if 'actor_loss' in metrics:
            with torch.no_grad():
                for name, buf in self.actors.named_buffers():
                    self.target_actors.get_buffer(name).copy_(buf)
        return metrics


class ZhangV290Vmax50HiddenBNMATD3(ZhangV289HiddenBNMATD3):
    """V289 Actor and reward; 50m/s velocity bound changes the transition MDP.

    Distinct checkpoint identifier is mandatory even though actor input 95D
    and NN weight shapes are unchanged: velocity normalization also differs.
    """
    checkpoint_format='v290_zhang_vmax50_95d_hidden_bn_matd3_reward_fp32'
    baseline_mode='v290_zhang_vmax50_hidden_bn_matd3'


class ZhangV291ZhangConfirm95MATD3(ZhangV290Vmax50HiddenBNMATD3):
    """V291: Zhang m(F)>=.95 without uncertainty filter; isolated checkpoint."""
    checkpoint_format='v291_zhang_tau095_mF_only_vmax50_hidden_bn_matd3_fp32'
    baseline_mode='v291_zhang_confirm95_hidden_bn_matd3'


class ZhangV292Acceleration10MATD3(ZhangV291ZhangConfirm95MATD3):
    """Acceleration changes transition dynamics; keep checkpoints independent."""
    checkpoint_format='v292_zhang_tau095_vmax50_amax10_hidden_bn_matd3_fp32'
    baseline_mode='v292_zhang_amax10_hidden_bn_matd3'


class ZhangV293SmallerSceneMATD3(ZhangV292Acceleration10MATD3):
    """New mission geometry/target distribution: keep policy weights ABI isolated."""
    checkpoint_format='v293_zhang_tau095_vmax50_amax10_15t10b3bo_hidden_bn_matd3'
    baseline_mode='v293_zhang_t15_b10_blackout3_hidden_bn_matd3'


class ZhangV294DDPGSmallHeadMATD3(ZhangV293SmallerSceneMATD3):
    """TD3/MATD3 update equations unchanged; ablate Lillicrap DDPG head init.

    BenchMARL MADDPG uses TorchRL DDPGLoss/TanhDelta but does NOT enforce a
    (-3,+3) pre-tanh value limit or publish this small-head initializer.
    DDPG ICLR 2016 supplementary initializes output-layer weights/biases
    Uniform(-3e-3,+3e-3); use that on both XY Actor rows and Q1/Q2 heads.
    Do NOT reinit discrete communication logits, as that would conflate the
    action-head experiment with changes to learned communication selection.
    Target networks are hard-synced *after* initialization, before optimizer
    updates.  Keep policy_delay/min(Q1,Q2)/target smoothing unchanged.
    """
    checkpoint_format='v294_matd3_td3_ddpg_small_output_head_3e3_15t10b3bo_fp32'
    baseline_mode='v294_ddpg_small_head_matd3_learned_comm_bn'
    ddpg_small_head_init_range = 3e-3

    def __init__(self, config, observation_dim: int, state_dim: int, device='cpu'):
        import torch
        super().__init__(config, observation_dim=observation_dim,
                         state_dim=state_dim, device=device)
        if observation_dim != 95 or state_dim != 570:
            raise ValueError('V294 locks 6 UAVs × 95D and joint state 570D')
        r=float(self.ddpg_small_head_init_range)
        with torch.no_grad():
            for actor in self.actors:
                actor[-1].weight[:2].uniform_(-r,r)
                actor[-1].bias[:2].uniform_(-r,r)
            for critic in list(self.critics_q1)+list(self.critics_q2):
                critic[-1].weight.uniform_(-r,r)
                critic[-1].bias.uniform_(-r,r)
            self.target_actors.load_state_dict(self.actors.state_dict())
            self.target_q1.load_state_dict(self.critics_q1.state_dict())
            self.target_q2.load_state_dict(self.critics_q2.state_dict())
        self.checkpoint_format=type(self).checkpoint_format
        self.baseline_mode=type(self).baseline_mode
