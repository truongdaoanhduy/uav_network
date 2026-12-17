"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.checkpoint_runtime_v421 import runtime_versions_v421,validate_runtime_versions_v421
from baselines_clean.unified_e2e_agents_v414 import *
from baselines_clean.resume_outputs_v420 import prepare_resume_outputs_v420

def save_full_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    agent: Any,
    replay: Any,
    env: Any,
    obs: torch.Tensor,
    step: int,
    total_updates: int,
    seed: int,
    device: torch.device,
    last_eval: Optional[Dict[str, float]],
    best_eval_return: float,
    training_fig10_state: Optional[Dict[str, Any]] = None,
    training_top20_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically save complete resumable training session (agent, replay, env, obs, RNGs)."""
    rng_states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    agent_state = {
        "config": asdict(agent.cfg),
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()},
        "actor_opt": agent.actor_opt.state_dict(),
        "critic_opt": agent.critic_opt.state_dict(),
        "update_steps": int(agent.update_steps),
    }
    payload = {
        "schema": FULL_CKPT_SCHEMA,
        "experiment_contract": _checkpoint_config(args, seed),
        "baseline_source_sha256": _baseline_source_digest(),
        "runtime_versions_v421": runtime_versions_v421(env),
        "algo": args.algo,
        "seed": int(seed),
        "share_param": bool(args.share_param),
        "num_envs": int(args.num_envs),
        "replay_steps_per_env": int(args.replay_steps_per_env),
        "obs_dim": int(env.obs_dim),
        "cont_dim": int(args.cont_dim),
        "disc_dim": int(args.disc_dim),
        "step": int(step),
        "total_updates": int(total_updates),
        "last_eval": last_eval,
        "best_eval_return": float(best_eval_return),
        "training_fig10_state": training_fig10_state,
        "training_top20_state": training_top20_state,
        "training_diagnostics_state_v421": (env._training_diagnostic_hook_v421.state_dict()
            if hasattr(env,'_training_diagnostic_hook_v421') else None),
        "training_window_state_v421": (env._training_window_state_v421()
            if hasattr(env,'_training_window_state_v421') else None),
        "obs": obs.detach().cpu().clone(),
        "agent_state": agent_state,
        "replay_state": replay.state_dict(),
        "env_state": env.state_dict(),
        "rng_states": rng_states,
    }
    _atomic_torch_save(payload, path)


def load_full_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    agent: Any,
    replay: Any,
    env: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, int, int, Optional[Dict[str, float]], float]:
    """Restore complete training session (agent, replay, env, obs, RNGs) fail-closed."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if ckpt.get("schema") != FULL_CKPT_SCHEMA:
        raise ValueError(f"Unsupported resume checkpoint schema: {ckpt.get('schema')!r}")
    if ckpt.get("algo") != args.algo:
        raise ValueError(f"Resume algo mismatch: checkpoint={ckpt.get('algo')!r}, cli={args.algo!r}")
    expected = _checkpoint_config(args, int(args.seed))
    saved_contract = ckpt.get("experiment_contract")
    if saved_contract != expected:
        wrong = [k for k in _CHECKPOINT_CONFIG_KEYS
                 if not isinstance(saved_contract, dict)
                 or saved_contract.get(k) != expected[k]]
        raise ValueError(f"Resume experiment contract mismatch: {wrong}; refuse incompatible state")
    if ckpt.get("baseline_source_sha256") != _baseline_source_digest():
        raise ValueError("Resume baseline source SHA256 mismatch; cannot claim bit-exact code parity")
    if bool(args.training_fig10_metrics) != (ckpt.get('training_fig10_state') is not None):
        raise ValueError('Resume Fig10 metrics state mismatch: cannot silently lose episode history')
    if bool(getattr(args,'training_top20',False)) != (ckpt.get('training_top20_state') is not None):
        raise ValueError('Resume Top20 winner bank state mismatch: cannot silently lose Actor candidates')
    if int(ckpt.get('step',-1))>=int(args.outer_steps):
        raise ValueError('Resume requires --outer-steps greater than the checkpoint step')
    validate_runtime_versions_v421(ckpt.get('runtime_versions_v421'),env)

    from baselines_clean.checkpoint_preflight_v416 import preflight_full_checkpoint_v416
    preflight_full_checkpoint_v416(ckpt,agent,replay,env,device)

    ag_st = ckpt["agent_state"]
    sd = {k: v.to(device=device) for k, v in ag_st["model_state_dict"].items()}
    if hasattr(agent, "rew_norm") and "rew_norm.G_r" in sd and sd["rew_norm.G_r"].shape != agent.rew_norm.G_r.shape:
        agent.rew_norm.G_r = torch.zeros_like(sd["rew_norm.G_r"], device=device)
        agent.rew_norm.num_envs = int(sd["rew_norm.G_r"].shape[0])
    if hasattr(agent, "env_noise_scales") and "env_noise_scales" in sd and sd["env_noise_scales"].shape != agent.env_noise_scales.shape:
        agent.env_noise_scales = torch.zeros_like(sd["env_noise_scales"], device=device)
    agent.load_state_dict(sd)
    agent.actor_opt.load_state_dict(ag_st["actor_opt"])
    agent.critic_opt.load_state_dict(ag_st["critic_opt"])
    agent.update_steps = int(ag_st.get("update_steps", 0))

    replay.load_state_dict(ckpt["replay_state"])
    env.load_state_dict(ckpt["env_state"])

    obs = ckpt["obs"].to(device=device, dtype=torch.float32).contiguous()
    step = int(ckpt["step"])
    total_updates = int(ckpt["total_updates"])
    last_eval = ckpt.get("last_eval", None)
    best_eval_return = float(ckpt.get("best_eval_return", -float("inf")))

    rng = ckpt["rng_states"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    if device.type == "cuda" and rng.get("torch_cuda") is not None:
        torch.cuda.set_rng_state(rng["torch_cuda"], device=device)

    env._training_fig10_restored_state = ckpt.get('training_fig10_state')
    env._training_top20_restored_state = ckpt.get('training_top20_state')
    env._training_diagnostics_restored_v421=ckpt.get('training_diagnostics_state_v421')
    env._training_window_restored_v421=ckpt.get('training_window_state_v421')
    if device.type == 'cuda':
        # Restore makes large temporary CUDA copies. Return their unused cache
        # to the driver before Warp requests kernel launch/local-memory space.
        del sd, ag_st, ckpt
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return obs, step, total_updates, last_eval, best_eval_return
