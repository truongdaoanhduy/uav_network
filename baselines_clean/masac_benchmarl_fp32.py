"""Canonical strict FP32 MASAC; unchanged update extracted in V414."""
from baselines_clean.masac_components_v414 import *
from baselines_clean.categorical_mask_v418 import masked_logits_v418

class CanonicalMASACFP32(MASACUpdateMixinV414,nn.Module):
    """Canonical strict-FP32, zero-sync MASAC learner (BenchMARL + FlashSAC)."""

    def __init__(
        self,
        config: Optional[MASACConfig] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        if config is None:
            config = MASACConfig(**kwargs)
        elif kwargs:
            merged = asdict(config)
            merged.update(kwargs)
            config = MASACConfig(**merged)

        self.cfg = config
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
        if config.xy_geometry not in ("box", "radial_disk"):
            raise ValueError(
                f"xy_geometry must be 'box' or 'radial_disk', got {config.xy_geometry!r}"
            )
        if config.xy_geometry == "radial_disk" and self.cont_dim < 2:
            raise ValueError("xy_geometry='radial_disk' requires cont_dim >= 2")
        self.xy_geometry: str = str(config.xy_geometry)

        # MASAC keeps exact TanhNormal box density (project_xy=False to preserve Jacobian)
        self.adapter = Neighbor82ActionAdapter(
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            motion_dim=config.motion_dim,
            alive_obs_idx=config.alive_obs_idx,
            project_xy=False,
            power_cap_w=config.power_cap_w,
            p_min_w=config.p_min_w,
            p_max_w=config.p_max_w,
            silent_idx=config.silent_idx,
            fixed_rf_power_w=config.fixed_rf_power_w,
        )

        self.act_dim_per_agent = self.cont_dim + self.disc_dim
        self.state_dim = self.num_agents * self.obs_dim + self.privileged_dim
        self.q_in_dim = self.state_dim + self.num_agents * self.act_dim_per_agent
        self.target_entropy_c = (
            -float(sum(self.adapter.learned_cont_mask))
            if config.target_entropy_c is None
            else float(config.target_entropy_c)
        )
        self._rf_log_scale = (sum(self.adapter.learned_cont_mask[config.motion_dim:])
                              * math.log(float(self.adapter.power_scale))
                              if self.adapter.power_scale > 0 else 0.0)

        self.register_buffer('_learned_cont_mask',torch.tensor(
            self.adapter.learned_cont_mask,dtype=torch.float32,device=self.device),persistent=False)
        if self.xy_geometry == "radial_disk" and bool(self._learned_cont_mask[0]) != bool(self._learned_cont_mask[1]):
            raise ValueError("xy_geometry='radial_disk' requires XY learned_cont_mask[:2] to be both 1 or both 0")
        self.actor = _MASACActor(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            cont_dim=self.cont_dim,
            disc_dim=self.disc_dim,
            hidden_dims=config.hidden_dims,
            share_actor=self.share_actor,
        )
        self.critic = _TwinCentralizedCritic(
            num_agents=self.num_agents,
            q_in_dim=self.q_in_dim,
            hidden_dims=config.hidden_dims,
            share_critic=self.share_critic,
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        # Temperature parameters (shared scalar (1,) or per-agent (N,))
        alpha_shape = (1,) if self.share_actor else (self.num_agents,)
        init_log_ac = math.log(max(float(config.init_alpha_c), 1e-6))
        self.register_buffer(
            "log_alpha_c",
            torch.full(alpha_shape, init_log_ac, dtype=torch.float32),
        )
        self.alpha_c_opt = BranchlessMaskedAdamFP32(
            alpha_shape,
            lr=config.alpha_lr,
            min_val=config.log_alpha_min,
            max_val=config.log_alpha_max,
            device=self.device,
        )

        if self.disc_dim > 0:
            init_log_ad = math.log(max(float(config.init_alpha_d), 1e-6))
            self.register_buffer(
                "log_alpha_d",
                torch.full(alpha_shape, init_log_ad, dtype=torch.float32),
            )
            self.alpha_d_opt = BranchlessMaskedAdamFP32(
                alpha_shape,
                lr=config.alpha_lr,
                min_val=config.log_alpha_min,
                max_val=config.log_alpha_max,
                device=self.device,
            )
        else:
            self.register_buffer("log_alpha_d", None)
            self.alpha_d_opt = None

        self.to(device=self.device, dtype=torch.float32)

        is_cuda = self.device.type == "cuda"
        self.actor_opt = ZeroDriftMaskedAdamFP32(
            self.actor.parameters(),lr=float(config.actor_lr),
            num_agents=(0 if self.share_actor else self.num_agents))
        self.critic_opt = ZeroDriftMaskedAdamFP32(
            self.critic.parameters(),lr=float(config.critic_lr),
            num_agents=(0 if self.share_critic else self.num_agents))

        self._actor_params = tuple(self.actor.parameters())
        self._critic_params = tuple(self.critic.parameters())
        self._target_critic_params = tuple(self.target_critic.parameters())

        self.register_buffer(
            "_agent_mask_eye",
            torch.eye(self.num_agents, dtype=torch.bool, device=self.device),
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

    def _sample_policy(
        self,
        obs: torch.Tensor,
        alive: torch.Tensor,
        *,
        valid_disc_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Single actor forward pass returning sampled actions and exact masked log-probs.

        Returns:
            ``(act_cont, log_pi_c, disc_oh, disc_idx, log_pi_d, valid_disc)`` where
            ``log_pi_d = -H_d = sum_k valid_k * p_k * log(p_k)`` (exact Rao-Blackwellized
            discrete log-prob / negative Shannon entropy, zero on dead agents).
        """
        mean, log_std, disc_logits = self.actor(obs)
        std = torch.exp(log_std)

        epsilon = torch.zeros_like(mean) if deterministic else torch.randn_like(mean)
        u = mean if deterministic else mean + std * epsilon

        # Reuse the original standard-normal draw. Subtracting a large mean
        # from its rounded FP32 sample loses noise and perturbs d/d(log_std).
        log_prob_u = -0.5 * (epsilon.square() + 2.0 * log_std + _LOG_2PI)
        if self.xy_geometry == "radial_disk":
            a_xy, log_det_xy = radial_tanh_squash_and_log_det(u[..., :2])
            xy_active = self._learned_cont_mask[:2].all().to(dtype=log_det_xy.dtype)
            log_pi_xy = ((log_prob_u[..., :2] * self._learned_cont_mask[:2]).sum(dim=-1) - log_det_xy) * xy_active
            if self.cont_dim > 2:
                u_rest = u[..., 2:]
                a_rest = torch.tanh(u_rest)
                log_det_rest = 2.0 * (_LOG_2 - u_rest - F.softplus(-2.0 * u_rest))
                log_pi_rest = (
                    (log_prob_u[..., 2:] - log_det_rest) * self._learned_cont_mask[2:]
                ).sum(dim=-1)
                raw_cont = torch.cat([a_xy, a_rest], dim=-1)
                log_pi_c = log_pi_xy + log_pi_rest
            else:
                raw_cont = a_xy
                log_pi_c = log_pi_xy
        else:
            raw_cont = torch.tanh(u)
            # Exact numerically stable TanhNormal log-density (no disk-projection distortion)
            log_det = 2.0 * (_LOG_2 - u - F.softplus(-2.0 * u))
            log_pi_c = ((log_prob_u - log_det) * self._learned_cont_mask).sum(dim=-1)
        log_pi_c = torch.where(alive, log_pi_c - self._rf_log_scale, torch.zeros_like(log_pi_c))

        act_cont = self.adapter.apply_continuous(raw_cont, alive)
        self._last_raw_cont_diagnostic=raw_cont.detach()

        if self.disc_dim == 0:
            return act_cont, log_pi_c, None, None, None, None

        assert disc_logits is not None
        valid_disc = self.adapter.get_valid_disc_mask(obs, alive, valid_disc_mask)
        masked_logits = masked_logits_v418(disc_logits, valid_disc)
        # Zero invalid log probabilities before multiplication: 0 * -inf
        # creates NaN derivatives even behind a later torch.where.
        log_probs = F.log_softmax(masked_logits, dim=-1).masked_fill(~valid_disc, 0.0)
        probs = log_probs.exp().masked_fill(~valid_disc, 0.0)

        # Safe exact discrete log-prob (= -H_d) with zero gradient leak on masked slots
        log_pi_d = torch.where(valid_disc, probs * log_probs, torch.zeros_like(probs)).sum(dim=-1)
        log_pi_d = torch.where(alive, log_pi_d, torch.zeros_like(log_pi_d))

        disc_oh, disc_idx = masked_st_gumbel_softmax(
            disc_logits,
            valid_disc,
            tau=self.cfg.gumbel_tau,
            add_gumbel_noise=not deterministic,
        )
        disc_oh, disc_idx = self.adapter.apply_discrete_dead_mask(disc_oh, disc_idx, alive)
        return act_cont, log_pi_c, disc_oh, disc_idx, log_pi_d, valid_disc

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        *,
        explore: bool = True,
        alive_mask: Optional[torch.Tensor] = None,
        valid_disc_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Select actions for ``(B, N, obs_dim)`` with zero CPU-GPU syncs."""
        obs_f32 = obs.to(device=self.device, dtype=torch.float32)
        alive = self.adapter.get_alive_mask(obs_f32, alive_mask)
        act_cont, _, _, disc_idx, _, _ = self._sample_policy(
            obs_f32,
            alive,
            valid_disc_mask=valid_disc_mask,
            deterministic=not explore,
        )
        if disc_idx is None:
            return act_cont, None
        return act_cont, disc_idx.to(dtype=torch.uint8)

    def _alpha_c_broadcast(self) -> torch.Tensor:
        return torch.exp(self.log_alpha_c).view(1, -1)  # (1, 1) or (1, N)

    def _alpha_d_broadcast(self) -> torch.Tensor:
        assert self.log_alpha_d is not None
        return torch.exp(self.log_alpha_d).view(1, -1)  # (1, 1) or (1, N)


    def save(self, path: Union[str, Path]) -> None:
        """Save model, optimizers, masked Adam states, config, and update counter."""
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
        model_state = dict(ckpt["model_state_dict"])
        if not load_optimizers:
            model_state.update({k:v for k,v in self.state_dict().items()
                                if k.startswith(("alpha_c_opt.", "alpha_d_opt."))})
        self.load_state_dict(model_state)
        if load_optimizers and "actor_opt" in ckpt and "critic_opt" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt"])
            self.critic_opt.load_state_dict(ckpt["critic_opt"])
            self.update_steps = int(ckpt.get("update_steps", 0))
        elif not load_optimizers:
            self.update_steps = 0
        return ckpt
