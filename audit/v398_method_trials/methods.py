"""Isolated, opt-in saturation experiments. No production defaults are changed.

Only shared actor/critic trials are supported. Raw observations remain available
to the action adapter; offline normalizers are fitted chronologically by the
runner. Checkpoints are deliberately incompatible with production architecture.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
from types import MethodType
import torch
from torch import nn
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32, _foreach_polyak_update
from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2FP32
from baselines_clean.normalization_fp32 import EmpiricalObsNormalizerFP32, ReturnScaledRewardNormalizerFP32
from baselines_clean.zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32


@dataclass(frozen=True)
class TrialSpec:
    family: str = 'canonical'
    mapping: str = 'tanh'
    obs_norm: bool = False
    center_only: bool = False
    reward_norm: bool = False
    layer_norm: bool = False
    activation: str = 'relu'
    split_trunk: bool = False
    small_head: bool = False
    critic_warmup: int = 0
    actor_lr: float = 3e-4
    adam_eps: float = 1e-8
    l2_weight: float = 0.0
    deadzone_weight: float = 0.0
    head_decay: float = 0.0
    head_radius: float = 0.0
    head_bias_aware: bool = True


class InvertingGradientClamp(torch.autograd.Function):
    """Bounded forward + paper IG sign/ratio in backward (a surrogate).

The original SOP-IG critic sees unbounded raw p; our adapter keeps the critic's
and World's executed action equal. Its Q gradient is evaluated at clipped p.
No claim that this surrogate equals the derivative of clamp or exact SOP-IG.
"""
    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return z.clamp(-1., 1.)

    @staticmethod
    def backward(ctx, grad_loss):
        z, = ctx.saved_tensors
        # grad_loss < 0 means Q ascent wants a larger p.
        ratio = torch.where(grad_loss < 0., (1.-z)/2., (z+1.)/2.)
        return grad_loss * ratio


def map_continuous(z: torch.Tensor, mapping: str) -> torch.Tensor:
    if mapping == 'tanh':
        return z.tanh()
    if mapping == 'sop':
        return (z / z.abs().mean(dim=-1, keepdim=True).clamp_min(1.)).tanh()
    if mapping in ('soft25', 'soft30'):
        c = 2.5 if mapping == 'soft25' else 3.0
        return (c * (z/c).tanh()).tanh()
    if mapping == 'ig':
        return InvertingGradientClamp.apply(z)
    if mapping == 'radial':
        xy = z[..., :2]
        r2 = xy.square().sum(-1, keepdim=True)
        r = r2.clamp_min(1e-16).sqrt()
        # Analytic Taylor limit at zero; avoid 0/0 in even the unused branch.
        factor = torch.where(r2 < 1e-8, 1-r2/3+2*r2.square()/15, r.tanh()/r)
        return torch.cat([xy*factor, z[..., 2:].tanh()], dim=-1)
    raise ValueError(f'Unknown mapping: {mapping}')


class SplitMLP(nn.Module):
    """Clone initial trunk, retaining exact initial action/logit outputs."""
    def __init__(self, net: nn.Sequential, cont_dim: int):
        super().__init__()
        self.cont_net = copy.deepcopy(net)
        self.disc_net = copy.deepcopy(net)
        self.cont_dim = cont_dim

    def forward(self, x):
        return torch.cat([self.cont_net(x)[..., :self.cont_dim],
                          self.disc_net(x)[..., self.cont_dim:]], dim=-1)


def modify_mlp(mlp, spec):
    layers = []
    for i, layer in enumerate(mlp.net):
        if isinstance(layer, nn.ReLU):
            layer = {'relu': nn.ReLU, 'silu': nn.SiLU, 'elu': nn.ELU}[spec.activation]()
        layers.append(layer)
        if spec.layer_norm and isinstance(layer, nn.Linear) and i != len(mlp.net)-1:
            layers.append(nn.LayerNorm(layer.out_features, device=layer.weight.device))
    mlp.net = nn.Sequential(*layers)


class ActorTrialAdapter(nn.Module):
    def __init__(self, base, spec):
        super().__init__()
        self.base, self.spec = base, spec
        self.cont_dim, self.disc_dim = base.cont_dim, base.disc_dim
        self.capture = False
        self.last_raw = self.last_continuous = self.last_features = None
        # Callable assigned after deepcopy so actor/target read the same stats.
        self.preprocess = None

    @property
    def head(self):
        if self.spec.family == 'fast':
            return self.base.head
        if isinstance(self.base.mlp, SplitMLP):
            return self.base.mlp.cont_net[-1]
        return self.base.mlp.net[-1]

    @torch.no_grad()
    def cont_head_bound_norm(self):
        """V399 telemetry protocol; does not change the historical trial policy."""
        if self.spec.family == 'fast':
            return self.base.cont_head_bound_norm()
        w = self.head.weight[:self.cont_dim]
        b = self.head.bias[:self.cont_dim]
        return (torch.linalg.vector_norm(w, ord=2, dim=-1) + b.abs()).mean()

    def forward(self, obs, *, return_pre_tanh=False):
        if self.preprocess is not None:
            obs = self.preprocess(obs)
        bsz, nag, _ = obs.shape
        ids = self.base._agent_eye.unsqueeze(0).expand(bsz, -1, -1)
        x = torch.cat([obs, ids], -1).reshape(bsz*nag, -1)
        if self.spec.family == 'fast':
            h = self.base.embedder(x)
            for block in self.base.blocks:
                h = block(h)
            raw = self.base.head(h)
        elif isinstance(self.base.mlp, SplitMLP):
            h = self.base.mlp.cont_net[:-1](x)
            c_raw = self.base.mlp.cont_net[-1](h)[..., :self.cont_dim]
            d_raw = self.base.mlp.disc_net(x)[..., self.cont_dim:]
            raw = torch.cat([c_raw, d_raw], -1)
        else:
            h = self.base.mlp.net[:-1](x)
            raw = self.base.mlp.net[-1](h)
        raw = raw.reshape(bsz, nag, -1)
        z = raw[..., :self.cont_dim]
        cont = map_continuous(z, self.spec.mapping)
        logits = raw[..., self.cont_dim:] if self.disc_dim else None
        if self.capture:
            self.last_raw, self.last_continuous = raw, cont
            self.last_features = h.detach()
            if raw.requires_grad:
                raw.retain_grad()
            if cont.requires_grad:
                cont.retain_grad()
        if return_pre_tanh:
            # Existing production loss squares this value. This explicit audit
            # proxy implements deadzone^2 without changing production source.
            penalty_value = (z.abs()-2.).relu() if self.spec.deadzone_weight else z
            return cont, logits, penalty_value
        return cont, logits


@torch.no_grad()
def project_head_(head, cont_dim, radius, bias_aware, active):
    w = head.weight[:cont_dim]
    b = head.bias[:cont_dim]
    norm = w.norm(dim=-1)
    if bias_aware:
        norm = norm+b.abs()
    scale = (float(radius)/norm.clamp_min(1e-12)).clamp_max(1.)
    w.copy_(torch.where(active, w*scale.unsqueeze(-1), w))
    if bias_aware:
        b.copy_(torch.where(active, b*scale, b))


@torch.no_grad()
def masked_head_decay_(head, lr, decay, active):
    for p in head.parameters():
        p.copy_(torch.where(active, p*(1.-float(lr)*float(decay)), p))


def _reject_checkpoint(self, *args, **kwargs):
    raise RuntimeError('audit trial cannot save/load a production checkpoint')


def build_trial(spec: TrialSpec, *, num_agents=6, obs_dim=90, disc_dim=8,
                device='cpu', num_envs=8, small_test=False):
    if spec.family not in ('canonical','fast'):
        raise ValueError('Unsupported family')
    if spec.family == 'fast' and (spec.layer_norm or spec.split_trunk or spec.deadzone_weight or spec.l2_weight):
        raise ValueError('These overrides only apply to Canonical trials')
    if spec.l2_weight and spec.deadzone_weight:
        raise ValueError('Choose one penalty for an isolated trial')
    common = dict(num_agents=num_agents, obs_dim=obs_dim, cont_dim=4, disc_dim=disc_dim,
                  share_param=True, power_cap_w=.1, p_min_w=.025, p_max_w=.1,
                  actor_lr=spec.actor_lr, device=device)
    if spec.family == 'canonical':
        common['pre_tanh_l2_weight'] = spec.l2_weight or spec.deadzone_weight
        if small_test:
            common['hidden_dims'] = (16,16)
        agent = CanonicalMATD3FP32(**common)
        modify_mlp(agent.actor.mlp, spec)
        for q in (agent.critic.q1, agent.critic.q2):
            modify_mlp(q, spec)
        if spec.split_trunk:
            agent.actor.mlp = SplitMLP(agent.actor.mlp.net, agent.cont_dim)
        agent.obs_norm = EmpiricalObsNormalizerFP32(obs_dim,device=device)
        agent.rew_norm = ReturnScaledRewardNormalizerFP32(num_envs,gamma=agent.cfg.gamma,device=device)
    else:
        common['num_envs'] = num_envs
        if small_test:
            common.update(actor_hidden_dim=16,critic_hidden_dim=16,expansion=2,num_atoms=11)
        agent = FastMATD3SimbaV2FP32(**common)
    agent.actor = ActorTrialAdapter(agent.actor,spec)
    if spec.small_head:
        # Do not alter replay/target-noise RNG stream just to initialize a head.
        with torch.random.fork_rng(devices=[torch.device(device).index or 0] if torch.device(device).type=='cuda' else []):
            torch.manual_seed(2044)
            nn.init.uniform_(agent.actor.head.weight,-3e-3,3e-3)
            nn.init.zeros_(agent.actor.head.bias)
            if spec.split_trunk:
                agent.actor.base.mlp.disc_net[-1].load_state_dict(agent.actor.head.state_dict())
    if spec.head_radius:
        project_head_(agent.actor.head,4,spec.head_radius,spec.head_bias_aware,torch.tensor(True,device=device))
    agent.target_actor = copy.deepcopy(agent.actor).requires_grad_(False)
    agent.target_critic = copy.deepcopy(agent.critic).requires_grad_(False)
    if spec.family == 'canonical' and (spec.obs_norm or spec.center_only):
        preprocess = (lambda obs: obs-agent.obs_norm.mean) if spec.center_only else agent.obs_norm.normalize
        agent.actor.preprocess = preprocess
        agent.target_actor.preprocess = preprocess
        original_state = agent._build_state
        agent._build_state = lambda obs, priv=None: original_state(preprocess(obs),priv)
    agent.actor_opt = ZeroDriftMaskedAdamFP32(agent.actor.parameters(),lr=spec.actor_lr,eps=spec.adam_eps)
    agent.critic_opt = ZeroDriftMaskedAdamFP32(agent.critic.parameters(),lr=agent.cfg.critic_lr)
    agent._actor_params=tuple(agent.actor.parameters())
    agent._target_actor_params=tuple(agent.target_actor.parameters())
    agent._critic_params=tuple(agent.critic.parameters())
    agent._target_critic_params=tuple(agent.target_critic.parameters())
    agent.trial_spec=spec
    agent.actor_update_count=0
    original_step=agent.actor_opt.step
    def step(active):
        if spec.head_decay:
            masked_head_decay_(agent.actor.head,spec.actor_lr,spec.head_decay,active)
        original_step(active)
        if spec.head_radius:
            project_head_(agent.actor.head,4,spec.head_radius,spec.head_bias_aware,active)
        agent.actor_update_count+=1
    agent.actor_opt.step=step
    original_update=agent.update
    def update(batch):
        if spec.family=='canonical' and spec.reward_norm:
            batch={**batch,'reward':agent.rew_norm.scale(batch['reward'])}
        warm=agent.update_steps < spec.critic_warmup
        delay=agent.cfg.policy_delay
        if warm:
            agent.cfg.policy_delay=10**18
        try:
            result=original_update(batch)
        finally:
            agent.cfg.policy_delay=delay
        if warm and agent.update_steps % delay == 0:
            # V399 accumulates activity across the delayed interval. Consume it
            # here as the native delayed target step would, including old lanes.
            _foreach_polyak_update(agent._target_critic_params,agent._critic_params,agent.cfg.tau,agent._pending_critic_mask)
            agent._pending_critic_mask.zero_()
        return result
    agent.update=update
    agent.save=MethodType(_reject_checkpoint,agent)
    agent.load=MethodType(_reject_checkpoint,agent)
    return agent


def fit_offline_normalizers(agent, temporal_data):
    """Fit once in actual (time, environment) order, never shuffled minibatches."""
    spec=agent.trial_spec
    obs=temporal_data['obs']
    if spec.family=='fast' or spec.obs_norm or spec.center_only:
        alive=agent.adapter.get_alive_mask(obs,temporal_data.get('alive_mask'))
        if 'valid_mask' in temporal_data:
            alive=alive & temporal_data['valid_mask'].bool().unsqueeze(-1)
        agent.obs_norm.update(obs,mask=alive)
    if spec.family=='fast' or spec.reward_norm:
        if 'valid_mask' in temporal_data and not bool(temporal_data['valid_mask'].all()):
            raise ValueError('Return normalizer chronological fit requires all temporal rows valid')
        for t in range(obs.shape[0]):
            done=temporal_data['terminated'][t].bool()
            if 'truncated' in temporal_data:
                done=done | temporal_data['truncated'][t].bool()
            agent.rew_norm.update(temporal_data['reward'][t],done)


CASES = {
    'canonical_baseline':TrialSpec(),
    'canonical_l2_001':TrialSpec(l2_weight=.001),
    'canonical_deadzone_001':TrialSpec(deadzone_weight=.01),
    'canonical_center':TrialSpec(center_only=True),
    'canonical_obsnorm':TrialSpec(obs_norm=True),
    'canonical_returnnorm':TrialSpec(reward_norm=True),
    'canonical_obs_returnnorm':TrialSpec(obs_norm=True,reward_norm=True),
    'canonical_layernorm':TrialSpec(layer_norm=True),
    'canonical_silu':TrialSpec(activation='silu'),
    'canonical_elu':TrialSpec(activation='elu'),
    'canonical_ln_silu':TrialSpec(layer_norm=True,activation='silu'),
    'canonical_small_head':TrialSpec(small_head=True),
    'canonical_warmup200':TrialSpec(critic_warmup=200),
    'canonical_warmup500':TrialSpec(critic_warmup=500),
    'canonical_lr1e4':TrialSpec(actor_lr=1e-4),
    'canonical_eps1e4':TrialSpec(adam_eps=1e-4),
    'canonical_eps1e3':TrialSpec(adam_eps=1e-3),
    'canonical_split':TrialSpec(split_trunk=True),
    'canonical_sop':TrialSpec(mapping='sop'),
    'canonical_soft25':TrialSpec(mapping='soft25'),
    'canonical_soft30':TrialSpec(mapping='soft30'),
    'canonical_ig':TrialSpec(mapping='ig'),
    'canonical_radial':TrialSpec(mapping='radial'),
    'canonical_fix_c':TrialSpec(l2_weight=.001,obs_norm=True,layer_norm=True,small_head=True,critic_warmup=40),
    'canonical_tier1':TrialSpec(obs_norm=True,reward_norm=True,layer_norm=True,activation='silu',small_head=True,critic_warmup=200,actor_lr=1e-4,adam_eps=1e-4,split_trunk=True),
    'fast_baseline':TrialSpec(family='fast'),
    'fast_head_wd001':TrialSpec(family='fast',head_decay=.001),
    'fast_head_wd01':TrialSpec(family='fast',head_decay=.01),
    'fast_head_row25':TrialSpec(family='fast',head_radius=2.5,head_bias_aware=False),
    'fast_head_bound25':TrialSpec(family='fast',head_radius=2.5),
    'fast_warmup200':TrialSpec(family='fast',critic_warmup=200),
    'fast_warmup500':TrialSpec(family='fast',critic_warmup=500),
    'fast_small_head':TrialSpec(family='fast',small_head=True),
    'fast_bundle':TrialSpec(family='fast',head_radius=2.5,critic_warmup=200,small_head=True),
}
