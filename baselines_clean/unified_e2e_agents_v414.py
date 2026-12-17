"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *

def build_replay_buffer(
    num_envs: int,
    steps_per_env: int,
    num_agents: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    device: torch.device,
    boundary_capacity: int = 0,
) -> Any:
    from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32

    from baselines_clean.replay_capacity_v421 import resolve_boundary_capacity
    return GpuRingReplayFP32(
        num_envs=num_envs,
        time_capacity=steps_per_env,
        num_agents=num_agents,
        obs_dim=obs_dim,
        cont_dim=cont_dim,
        disc_dim=disc_dim,
        boundary_capacity=resolve_boundary_capacity(num_envs,steps_per_env,boundary_capacity),
        device=device,
    )


def build_agent(
    algo: str,
    share_param: bool,
    num_agents: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    device: torch.device,
    seed: int,
    *,
    num_envs: int = 1024,
    xy_geometry: str = "radial_disk",
    tau: float = 0.005,
    pre_tanh_reg: float = 0.0,
) -> Any:
    """Instantiate canonical MATD3/MASAC with isolated deterministic seeding."""
    if not math.isfinite(float(tau)) or not (0.0 < float(tau) <= 1.0):
        raise ValueError(f"Target-network Polyak tau must be finite and in (0, 1], got {tau!r}")
    from baselines_clean.pre_tanh_regularization_v420 import validate_pre_tanh_reg
    coefficient=validate_pre_tanh_reg(pre_tanh_reg)
    algo_l = algo.lower()
    if algo_l!="matd3" and coefficient>0:raise ValueError("pre_tanh_reg experiment requires MATD3")
    fork_devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed(int(seed))

        common = dict(
            num_agents=num_agents,
            obs_dim=obs_dim,
            cont_dim=cont_dim,
            disc_dim=disc_dim,
            share_param=share_param,
            device=device,
            tau=float(tau),
            p_min_w=P_MIN_W,
            p_max_w=P_MAX_W,
            power_cap_w=P_MAX_W,
        )

        if algo_l == "matd3":
            from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32

            return CanonicalMATD3FP32(xy_geometry=xy_geometry, pre_tanh_reg=coefficient, **common)
        if algo_l == "masac":
            from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32

            return CanonicalMASACFP32(xy_geometry=xy_geometry, **common)
        raise ValueError(f"Unsupported --algo {algo!r}; expected one of {ALL_ALGOS}")


@torch.no_grad()
def sample_uniform_warmup_actions(
    obs: torch.Tensor,
    adapter: Any,
    disc_dim: int,
    *,
    xy_geometry: str = "box",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-sync warmup with the same XY support as the selected policy.

    Uniform area in unit disk for radial mode; independent uniform [-1,1]
    for power heads, and uniform valid discrete action via masked Gumbel.
    """
    bsz, n_ag, _ = obs.shape
    device = obs.device
    alive = adapter.get_alive_mask(obs)

    raw_cont = torch.empty((bsz, n_ag, adapter.cont_dim), dtype=torch.float32, device=device).uniform_(-1.0, 1.0)
    if xy_geometry == "radial_disk" and adapter.cont_dim >= 2:
        shape = (bsz, n_ag, 1)
        r = torch.rand(shape, dtype=torch.float32, device=device).sqrt()
        theta = torch.rand(shape, dtype=torch.float32, device=device) * (2.0 * math.pi)
        raw_cont[..., :2] = torch.cat((r * torch.cos(theta), r * torch.sin(theta)), dim=-1)
    elif xy_geometry != "box":
        raise ValueError(f"Unsupported warmup XY geometry: {xy_geometry!r}")
    act_cont = adapter.apply_continuous(raw_cont, alive)

    if disc_dim <= 0:
        return act_cont, None

    valid_disc = adapter.get_valid_disc_mask(obs, alive)
    # Branchless uniform draw over valid slots via Gumbel-max on 0/-inf logits
    u = torch.rand((bsz, n_ag, disc_dim), dtype=torch.float32, device=device).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    scores = gumbel.masked_fill(~valid_disc, -1e9)
    disc_idx = scores.argmax(dim=-1)
    silent = torch.full_like(disc_idx, adapter.silent_idx)
    disc_idx = torch.where(alive, disc_idx, silent).to(dtype=torch.uint8)
    return act_cont, disc_idx


def agent_act(agent: Any, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-sync action call returning ``(cont_f32, disc_u8_or_None)``."""
    cont, disc = agent.act(obs, explore=not deterministic)
    return cont, (disc.to(torch.uint8) if disc is not None else None)


def extract_actor_weights_cpu(agent: Any) -> Dict[str, Any]:
    """Extract actor + obs_norm parameters to CPU for async GPU 1 eval."""
    if hasattr(agent, "actor_state_dict_cpu"):
        return agent.actor_state_dict_cpu()
    if hasattr(agent, "actor") and isinstance(agent.actor, nn.Module):
        return {k: v.detach().to("cpu", copy=True) for k, v in agent.actor.state_dict().items()}
    return {k: v.detach().to("cpu", copy=True) for k, v in agent.state_dict().items()}


def load_actor_weights(agent: Any, sd_cpu: Dict[str, Any], device: torch.device) -> None:
    """Load actor + obs_norm parameters onto target eval device."""
    if hasattr(agent, "load_actor_state_dict"):
        agent.load_actor_state_dict(sd_cpu)
        return
    sd_dev = {k: v.to(device=device, non_blocking=True) for k, v in sd_cpu.items()}
    if hasattr(agent, "actor") and isinstance(agent.actor, nn.Module):
        agent.actor.load_state_dict(sd_dev, strict=False)
    else:
        agent.load_state_dict(sd_dev, strict=False)
