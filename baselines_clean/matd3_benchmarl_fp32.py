"""Canonical strict FP32 MATD3; shared components extracted in V414."""
from baselines_clean.matd3_components_v414 import *
from baselines_clean.learner_diagnostics_v420 import critic_diagnostics,policy_diagnostics
from baselines_clean.pre_tanh_regularization_v420 import (
    validate_pre_tanh_reg,masked_pre_tanh_penalty,pre_tanh_xy_statistics)

@dataclass
class MATD3Config:
    """Configuration for ``CanonicalMATD3FP32``."""

    num_agents: int = 6
    obs_dim: int = 90
    cont_dim: int = 4
    disc_dim: int = 8
    privileged_dim: int = 0
    hidden_dims: Tuple[int, ...] = (256, 256)
    share_param: bool = True
    share_actor: Optional[bool] = None
    share_critic: Optional[bool] = None
    counterfactual_actor: bool = False
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    policy_delay: int = 2
    expl_noise: float = 0.1
    target_policy_noise: float = 0.2
    noise_clip: float = 0.5
    gumbel_tau: float = 1.0
    grad_clip_norm: float = 10.0
    pre_tanh_reg: float = 0.0
    reward_scale: float = 1.0
    motion_dim: int = 2
    alive_obs_idx: Optional[int] = 9
    project_xy: bool = False
    power_cap_w: float = 0.1
    p_min_w: float = 0.025
    p_max_w: float = 0.1
    silent_idx: int = 0
    fixed_rf_power_w: Optional[Tuple[Optional[float], ...]] = None
    xy_geometry: str = "box"


class CanonicalMATD3FP32(nn.Module):
    """Canonical strict-FP32, zero-sync MATD3 learner (BenchMARL + TD3 + FastTD3)."""

    def __init__(
        self,
        config: Optional[MATD3Config] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            config = MATD3Config(**kwargs)
        elif kwargs:
            merged = asdict(config)
            merged.update(kwargs)
            config = MATD3Config(**merged)

        validate_pre_tanh_reg(config.pre_tanh_reg)
        if isinstance(config.reward_scale, bool) or not math.isfinite(float(config.reward_scale)) or float(config.reward_scale) <= 0.0:
            raise ValueError(f"reward_scale must be finite and positive, got {config.reward_scale!r}")
        self.cfg = config
        if config.xy_geometry != "box":
            raise ValueError(f"Unsupported XY geometry (radial_tanh removed): {config.xy_geometry!r}")
        self.xy_geometry = str(config.xy_geometry)
        self.device = torch.device(device)
        self.num_agents = int(config.num_agents)
        self.obs_dim = int(config.obs_dim)
        self.cont_dim = int(config.cont_dim)
        self.disc_dim = int(config.disc_dim)
        self.privileged_dim = int(config.privileged_dim)
        self.share_actor = (
            bool(config.share_param)
            if config.share_actor is None
            else bool(config.share_actor)
        )
        self.share_critic = (
            bool(config.share_param)
            if config.share_critic is None
            else bool(config.share_critic)
        )

        self.adapter = Neighbor82ActionAdapter(
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            motion_dim=config.motion_dim,
            alive_obs_idx=config.alive_obs_idx,
            project_xy=config.project_xy,
            power_cap_w=config.power_cap_w,
            p_min_w=config.p_min_w,
            p_max_w=config.p_max_w,
            silent_idx=config.silent_idx,
            fixed_rf_power_w=config.fixed_rf_power_w,
        )

        self.register_buffer("_learned_cont_mask",torch.tensor(self.adapter.learned_cont_mask,
            dtype=torch.float32,device=self.device),persistent=False)
        self.act_dim_per_agent = self.cont_dim + self.disc_dim
        self.state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        self.q_in_dim = self.state_dim + self.num_agents * self.act_dim_per_agent

        self.actor = _MATD3Actor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dims=config.hidden_dims,
            share_actor=self.share_actor,
        )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_actor.requires_grad_(False)

        self.critic = _TwinCentralizedCritic(
            num_agents=self.num_agents,
            q_in_dim=self.q_in_dim,
            hidden_dims=config.hidden_dims,
            share_critic=self.share_critic,
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        self.to(device=self.device, dtype=torch.float32)

        # Track2: Adam with independent per-agent steps; a dead actor must not
        # drift via optimizer momentum after previously active batches.
        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self.actor.parameters(),lr=float(config.actor_lr),
            num_agents=(0 if self.share_actor else self.num_agents))
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self.critic.parameters(),lr=float(config.critic_lr),
            num_agents=(0 if self.share_critic else self.num_agents))

        # Cached parameter tuples for zero-overhead _foreach_* EMA
        self._actor_params = tuple(self.actor.parameters())
        self._target_actor_params = tuple(self.target_actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())

        self.register_buffer(
            "_agent_mask_eye",
            torch.eye(self.num_agents, dtype=torch.bool, device=self.device),
        )
        self.register_buffer(
            "_critic_polyak_dirty",
            torch.zeros(() if self.share_critic else (self.num_agents,), dtype=torch.bool, device=self.device),
            persistent=False,
        )
        self.update_steps: int = 0

    def _build_state(
        self, obs: torch.Tensor, privileged: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        flat_obs = obs.reshape(obs.shape[0], -1)
        if self.privileged_dim > 0:
            if privileged is None:
                raise ValueError("privileged tensor required when privileged_dim > 0.")
            return torch.cat([flat_obs, privileged], dim=-1)
        return flat_obs

    def _pack_joint_action(
        self, act_cont: torch.Tensor, act_disc_oh: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.disc_dim > 0:
            assert act_disc_oh is not None
            joint = torch.cat([act_cont, act_disc_oh], dim=-1)
        else:
            joint = act_cont
        return joint.reshape(act_cont.shape[0], -1)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = True,
        noise_scale: Optional[Union[float, torch.Tensor]] = None,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Select actions for a batch of environments ``(B, N, obs_dim)`` with zero syncs.

        Returns:
            ``(act_cont, act_disc_idx)`` where ``act_cont`` is ``(B, N, cont_dim)`` FP32
            and ``act_disc_idx`` is ``(B, N)`` ``uint8`` (or ``None`` if ``disc_dim == 0``).
        """
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
        cont_raw, disc_logits = self.actor(obs_f32)

        if explore:
            scale = self.cfg.expl_noise if noise_scale is None else noise_scale
            if isinstance(scale, torch.Tensor):
                scale_t = scale.to(device=self.device, dtype=torch.float32)
                while scale_t.ndim < cont_raw.ndim:
                    scale_t = scale_t.unsqueeze(-1)
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * scale_t).clamp(-1.0, 1.0)
            elif float(scale) > 0.0:
                cont_raw = (cont_raw + torch.randn_like(cont_raw) * float(scale)).clamp(-1.0, 1.0)

        act_cont = self.adapter.apply_continuous(cont_raw, alive)

        if self.disc_dim == 0:
            return act_cont, None

        assert disc_logits is not None
        valid_disc = self.adapter.get_valid_disc_mask(obs_f32, alive, valid_disc_mask)
        y_st, idx = masked_st_gumbel_softmax(
            disc_logits,
            valid_disc,
            tau=self.cfg.gumbel_tau,
            add_gumbel_noise=explore,
        )
        _, idx = self.adapter.apply_discrete_dead_mask(y_st, idx, alive)
        return act_cont, idx.to(dtype=torch.uint8)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Perform one strict-FP32, zero-sync MATD3 update step.

        Returns a dict of detached 0-D GPU scalar tensors (zero ``.item()`` syncs).
        """
        obs = batch["obs"].to(dtype=torch.float32)
        next_obs = batch["next_obs"].to(dtype=torch.float32)
        act_cont = batch["act_cont"].to(dtype=torch.float32)
        reward = batch["reward"].to(dtype=torch.float32) * float(self.cfg.reward_scale)
        terminated = batch["terminated"].to(dtype=torch.float32)
        valid_sample = batch.get("valid_mask", None)
        priv = batch.get("privileged", None)
        next_priv = batch.get("next_privileged", None)

        bsz = obs.shape[0]
        terminated = terminated.reshape(bsz)
        if valid_sample is not None:
            valid_sample = valid_sample.reshape(bsz)
        alive = self.adapter.get_alive_mask(obs, batch.get("alive_mask", None))
        next_alive = self.adapter.get_alive_mask(next_obs, batch.get("next_alive_mask", None))
        # A replay time-row may be valid while every UAV in it is retired.
        # Independent CTDE critics must freeze only their own dead slices.
        valid_agent = alive & (valid_sample.to(torch.bool).unsqueeze(-1)
                               if valid_sample is not None else torch.ones_like(alive))
        valid_world = valid_agent.any(dim=-1)
        critic_mask = valid_world.any() if self.share_critic else valid_agent.any(dim=0)


        if self.disc_dim > 0:
            act_disc_idx = batch["act_disc"].to(dtype=torch.int64)
            act_disc_oh = F.one_hot(act_disc_idx, self.disc_dim).to(dtype=torch.float32)
        else:
            act_disc_oh = None

        state = self._build_state(obs, priv)
        next_state = self._build_state(next_obs, next_priv)
        replay_joint_act = self._pack_joint_action(act_cont, act_disc_oh)

        # ---- 1. Critic Update (every step) ----
        with torch.no_grad():
            next_cont_raw, next_disc_logits = self.target_actor(next_obs)
            noise = (
                torch.randn_like(next_cont_raw) * float(self.cfg.target_policy_noise)
            ).clamp(-float(self.cfg.noise_clip), float(self.cfg.noise_clip))
            next_cont = self.adapter.apply_continuous(
                (next_cont_raw + noise).clamp(-1.0, 1.0), next_alive
            )

            if self.disc_dim > 0:
                assert next_disc_logits is not None
                next_valid_disc = self.adapter.get_valid_disc_mask(
                    next_obs, next_alive, batch.get("next_valid_disc_mask", None)
                )
                # Deterministic masked argmax (zero Gumbel noise in Bellman target)
                masked_next_logits = masked_logits_v418(next_disc_logits, next_valid_disc)
                next_idx = masked_next_logits.argmax(dim=-1)
                next_oh = F.one_hot(next_idx, self.disc_dim).to(dtype=torch.float32)
                next_oh, _ = self.adapter.apply_discrete_dead_mask(next_oh, next_idx, next_alive)
            else:
                next_oh = None

            next_joint_act = self._pack_joint_action(next_cont, next_oh)
            next_q_in = torch.cat([next_state, next_joint_act], dim=-1)
            tq1, tq2 = self.target_critic(next_q_in)
            target_q = torch.minimum(tq1, tq2)

            # Terminated ONLY (never truncated)
            not_term = 1.0 - terminated
            if not self.share_critic:
                if reward.ndim == 1:
                    rew_t = reward.unsqueeze(-1)
                else:
                    rew_t = reward
                not_term_t = not_term.unsqueeze(-1)
            else:
                rew_t = reward.mean(dim=-1) if reward.ndim == 2 else reward
                not_term_t = not_term

            y = rew_t + float(self.cfg.gamma) * not_term_t * target_q

        q_in = torch.cat([state, replay_joint_act], dim=-1)
        q1, q2 = self.critic(q_in)

        w = (valid_world if self.share_critic else valid_agent).to(torch.float32)
        if self.share_critic:
            denom = w.sum().clamp_min(1.0)
            loss_q1 = (w * (q1 - y).square()).sum() / denom
            loss_q2 = (w * (q2 - y).square()).sum() / denom
        else:
            denom = w.sum(dim=0).clamp_min(1.0)
            loss_q1 = ((w * (q1 - y).square()).sum(dim=0) / denom).sum()
            loss_q2 = ((w * (q2 - y).square()).sum(dim=0) / denom).sum()
        critic_loss = loss_q1 + loss_q2

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = _clip_grad_norm_batched_or_global(
            self._critic_params,
            self.cfg.grad_clip_norm,
            per_agent_dim0=not self.share_critic,
            num_agents=self.num_agents,
        )
        self.critic_opt.step(critic_mask)
        self._critic_polyak_dirty.bitwise_or_(critic_mask)

        self.update_steps += 1
        actor_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        diagnostics=critic_diagnostics(q1,q2,y,w,critic_norm)

        # ---- 2. Delayed Actor & Polyak Target Update ----
        if self.update_steps % int(self.cfg.policy_delay) == 0:
            self.critic.requires_grad_(False)
            try:
                pi_cont_raw, pi_disc_logits, pre_tanh = self.actor(obs,return_preactivation=True)
                pi_cont = self.adapter.apply_continuous(pi_cont_raw, alive)

                if self.disc_dim > 0:
                    assert pi_disc_logits is not None
                    valid_disc = self.adapter.get_valid_disc_mask(
                        obs, alive, batch.get("valid_disc_mask", None)
                    )
                    pi_oh, pi_idx = masked_st_gumbel_softmax(
                        pi_disc_logits,
                        valid_disc,
                        tau=self.cfg.gumbel_tau,
                        add_gumbel_noise=True,
                    )
                    pi_oh, _ = self.adapter.apply_discrete_dead_mask(pi_oh, pi_idx, alive)
                    pi_act_per_agent = torch.cat([pi_cont, pi_oh], dim=-1)  # (B, N, A)
                    replay_act_per_agent = torch.cat([act_cont, act_disc_oh], dim=-1)  # (B, N, A)
                else:
                    pi_act_per_agent = pi_cont
                    replay_act_per_agent = act_cont

                use_counterfactual = (
                    (not self.share_actor)
                    or (not self.share_critic)
                    or self.cfg.counterfactual_actor
                )

                if not use_counterfactual:
                    # Shared cooperative joint update (1 critic forward)
                    pi_joint = pi_act_per_agent.reshape(bsz, -1)
                    q1_pi = self.critic.q1_forward(torch.cat([state, pi_joint], dim=-1))
                    team_alive = alive.any(dim=-1).to(dtype=torch.float32)
                    if valid_sample is not None:
                        team_alive = team_alive * valid_sample.to(dtype=torch.float32)
                    actor_loss = -(q1_pi * team_alive).sum() / team_alive.sum().clamp_min(1.0)
                else:
                    # Batched counterfactual replacement: (N, B, N, A) with ZERO Python loop
                    # Agent i uses pi_act_per_agent[:, i]; teammates j != i use replay actions.
                    eye = self._agent_mask_eye.view(self.num_agents, 1, self.num_agents, 1)
                    cf_acts = torch.where(
                        eye,
                        pi_act_per_agent.unsqueeze(0),
                        replay_act_per_agent.unsqueeze(0).detach(),
                    ).reshape(self.num_agents, bsz, -1)  # (N, B, N*A)
                    cf_state = state.unsqueeze(0).expand(self.num_agents, -1, -1)
                    cf_q_in = torch.cat([cf_state, cf_acts], dim=-1)  # (N, B, q_in)

                    if self.share_critic:
                        q1_cf = self.critic.q1_forward(
                            cf_q_in.reshape(self.num_agents * bsz, -1)
                        ).reshape(self.num_agents, bsz).transpose(0, 1)  # (B, N)
                    else:
                        q1_cf = self.critic.q1_forward(cf_q_in)  # (B, N)

                    m = alive.to(dtype=torch.float32)
                    if valid_sample is not None:
                        m = m * valid_sample.to(dtype=torch.float32).unsqueeze(-1)
                    agent_counts = m.sum(dim=0)
                    per_agent_loss = -(q1_cf * m).sum(dim=0) / agent_counts.clamp_min(1.0)
                    actor_loss = (per_agent_loss.sum() / (agent_counts > 0).to(dtype=torch.float32).sum().clamp_min(1.0)) if self.share_actor else per_agent_loss.sum()

                actor_valid=alive
                if valid_sample is not None:
                    actor_valid=actor_valid & valid_sample.to(dtype=torch.bool).unsqueeze(-1)
                actor_rl_loss=actor_loss
                penalty=masked_pre_tanh_penalty(
                    pre_tanh if self.cfg.pre_tanh_reg>0 else pre_tanh.detach(),
                    actor_valid,self._learned_cont_mask,share_actor=self.share_actor)
                reducer=getattr(self,'_reduce_pre_tanh_penalty_v421',None)
                if reducer is not None:penalty=reducer(penalty,actor_valid)
                regularization=float(self.cfg.pre_tanh_reg)*penalty
                if self.cfg.pre_tanh_reg>0:actor_loss=actor_loss+regularization
                diagnostics.update(actor_rl_loss=actor_rl_loss.detach(),
                    actor_pre_tanh_penalty=penalty.detach(),
                    actor_pre_tanh_regularization=regularization.detach(),
                    **pre_tanh_xy_statistics(pre_tanh,pi_cont_raw,actor_valid))
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_norm = _clip_grad_norm_batched_or_global(
                    self._actor_params,
                    self.cfg.grad_clip_norm,
                    per_agent_dim0=not self.share_actor,
                    num_agents=self.num_agents,
                )
                actor_mask=(actor_valid.any(dim=0) if not self.share_actor
                            else actor_valid.any())
                self.actor_opt.step(actor_mask)
                diagnostics.update(policy_diagnostics(pi_cont_raw.detach(),pi_cont.detach(),
                    actor_valid,actor_norm,pi_idx if self.disc_dim>0 else None,
                    p_min_w=self.cfg.p_min_w,p_max_w=self.cfg.p_max_w))
            finally:
                self.critic.requires_grad_(True)

            _foreach_polyak_update(self._target_actor_params,self._actor_params,
                                    self.cfg.tau,active=actor_mask)
            critic_polyak_active = self._critic_polyak_dirty & critic_mask
            _foreach_polyak_update(self._target_critic_params,self._critic_params,
                                    self.cfg.tau,active=critic_polyak_active)
            self._critic_polyak_dirty.logical_and_(~critic_polyak_active)

        return {
            **diagnostics,
            "critic_loss": critic_loss.detach(),
            **({"actor_loss":actor_loss.detach()} if self.update_steps % int(self.cfg.policy_delay)==0 else {}),
        }

    def save(self, path: Union[str, Path]) -> None:
        """Save model, optimizers, config, and update counter."""
        ckpt = {
            "config": asdict(self.cfg),
            "model_state_dict": self.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "update_steps": self.update_steps,
        }
        from baselines_clean.unified_e2e_common_v414 import _atomic_torch_save
        _atomic_torch_save(ckpt, Path(path))

    def load(
        self, path: Union[str, Path], *, load_optimizers: bool = True
    ) -> Dict[str, object]:
        """Load checkpoint onto ``self.device``."""
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        if load_optimizers:
            saved_config=ckpt.get('config')
            if not isinstance(saved_config,dict):
                raise ValueError('Checkpoint pre_tanh_reg config missing')
            coefficient=validate_pre_tanh_reg(saved_config.get('pre_tanh_reg',0.))
            if coefficient!=float(self.cfg.pre_tanh_reg):
                raise ValueError('Checkpoint pre_tanh_reg mismatch; use explicit weights-only transfer')
            saved_scale=saved_config.get('reward_scale',1.0)
            if isinstance(saved_scale,bool) or not math.isfinite(float(saved_scale)) or float(saved_scale)<=0.0:
                raise ValueError(f'Checkpoint reward_scale invalid: {saved_scale!r}')
            if float(saved_scale)!=float(self.cfg.reward_scale):
                raise ValueError('Checkpoint reward_scale mismatch; use explicit weights-only transfer')
        self.load_state_dict(ckpt["model_state_dict"])
        if load_optimizers and "actor_opt" in ckpt and "critic_opt" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt"])
            self.critic_opt.load_state_dict(ckpt["critic_opt"])
            self.update_steps = int(ckpt.get("update_steps", 0))
        elif not load_optimizers:
            self.update_steps = 0
        self._critic_polyak_dirty.zero_()
        return ckpt
