"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.unified_e2e_synthetic_v414 import SyntheticNeighbor82Env
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
from baselines_clean.unified_e2e_agents_v414 import *

@torch.inference_mode()
def evaluate_vectorized(
    agent: Any,
    eval_env: Any,
    horizon: int,
    seed: int = 10_000,
    eval_tail_silent_steps: int = 0,
) -> Dict[str, float]:
    """Vectorized terminal evaluation with ZERO ``.item()`` inside the horizon loop.

    V418 runs the full policy episode and reports PDR at its actual cutoff.
    Unresolved cohorts remain censored; TTL maturity is never inferred by
    advancing a terminated episode. The old tail is synthetic-test-only.
    """
    horizon_i = int(horizon)
    env_horizon = getattr(eval_env, 'horizon', None)
    if env_horizon is not None and horizon_i < int(env_horizon):
        raise ValueError('evaluation horizon must be >= eval_env.horizon')
    if isinstance(eval_env, WarpOneHopZeroSyncAdapter) and int(eval_tail_silent_steps) != 0:
        raise ValueError('V418 full-policy Warp evaluation requires a zero silent tail')
    t0 = time.perf_counter()
    obs = eval_env.reset(seed=seed)
    device = obs.device
    num_envs = obs.shape[0]
    horizon_i = int(horizon)
    tail_steps = max(0, min(int(eval_tail_silent_steps), max(0, horizon_i - 1)))
    offer_cutoff = horizon_i - tail_steps

    # GPU-resident accumulators (0 host syncs inside horizon loop)
    active_ep = torch.ones((num_envs,), dtype=torch.bool, device=device)
    ep_return = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_length = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_alive_uavs = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_tx = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_terminated = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_energy = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_collisions = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_oob = torch.zeros_like(ep_collisions)
    ep_collision_uav_events=torch.zeros_like(ep_collisions)
    ep_oob_uav_events=torch.zeros_like(ep_collisions)
    ep_writeoff = torch.zeros_like(ep_collisions)
    ep_battery_delta = torch.zeros_like(ep_collisions)
    ep_aoi_sum = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_aoi_valid_steps = torch.zeros_like(ep_aoi_sum)
    ep_cov_final = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_offered_final = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    ep_gcs_received_final = torch.zeros((num_envs,), dtype=torch.float32, device=device)
    overflow_any = torch.zeros((), dtype=torch.float32, device=device)

    for t in range(horizon_i):
        cont, disc = agent_act(agent, obs, deterministic=True)
        # Freeze actions on already-finished envs & apply traffic-free TTL tail
        if disc is not None:
            if t >= offer_cutoff:
                disc = torch.zeros_like(disc)
            else:
                disc = torch.where(active_ep.unsqueeze(-1), disc, torch.zeros_like(disc))
        cont = torch.where(active_ep.view(num_envs, 1, 1), cont, torch.zeros_like(cont))

        _, reward, terminated, _truncated, done, info = eval_env.step(cont, disc, auto_reset=False)
        active_f = active_ep.to(torch.float32)
        # D5-09: preserve final PDR cohort maturation separately from task
        # metrics. A forced SILENT tail is not a rollout of the learned policy.
        metric_f = metric_active_v404(active_ep,t,offer_cutoff)

        ep_return.add_(reward * metric_f)
        ep_length.add_(metric_f)
        ep_alive_uavs.add_(info["alive_count"] * metric_f)
        ep_gcs_tx.add_(info["gcs_tx_count"] * metric_f)
        ep_terminated.add_(terminated.to(torch.float32) * metric_f)
        ep_energy.add_(info["energy_j"] * metric_f)
        ep_collisions.add_(info["collision"] * metric_f)
        ep_oob.add_(info.get("out_of_bounds", torch.zeros_like(active_f)) * metric_f)
        ep_collision_uav_events.add_(
            info.get("collision_uav_events",info["collision"])*metric_f)
        ep_oob_uav_events.add_(
            info.get("oob_uav_events",info.get("out_of_bounds",torch.zeros_like(active_f)))*metric_f)
        ep_writeoff.add_(info.get("retirement_writeoff_j", torch.zeros_like(active_f)) * metric_f)
        ep_battery_delta.add_(info.get("battery_delta_j", info["energy_j"]) * metric_f)
        aoi_ok=(info.get("aoi_valid_uavs", torch.ones_like(active_f))>0).to(torch.float32)
        ep_aoi_sum.add_(info["aoi"] * metric_f * aoi_ok)
        ep_aoi_valid_steps.add_(metric_f * aoi_ok)
        ep_cov_final = torch.where(metric_f>0., info["coverage"], ep_cov_final)
        ep_gcs_offered_final = torch.where(active_ep, info["gcs_offered"], ep_gcs_offered_final)
        ep_gcs_received_final = torch.where(active_ep, info["gcs_received"], ep_gcs_received_final)
        overflow_any = torch.maximum(overflow_any, (info["overflow"] != 0).any().to(torch.float32))

        active_ep = active_ep & (~done.bool())
        obs = info["reset_obs"]

    # SINGLE batched GPU->CPU sync for all scalar eval metrics
    total_offered = ep_gcs_offered_final.sum()
    total_received = ep_gcs_received_final.sum()
    synth_pdr_pct = torch.where(
        total_offered > 0.0,
        100.0 * total_received / total_offered.clamp_min(1.0),
        torch.zeros_like(total_offered),
    )

    summary_gpu = torch.stack(
        [
            ep_return.mean(),
            ep_return.std(unbiased=False),
            ep_length.mean(),
            (ep_alive_uavs / ep_length.clamp_min(1.0)).mean(),
            ep_gcs_tx.mean(),
            ep_terminated.mean(),
            (ep_aoi_sum / ep_aoi_valid_steps.clamp_min(1.0)).sum() /
            (ep_aoi_valid_steps>0).to(torch.float32).sum().clamp_min(1.0),
            ep_cov_final.mean(),
            ep_energy.mean(),
            (ep_collisions > 0.0).to(torch.float32).mean(),
            synth_pdr_pct,
            total_offered,
            total_received,
            overflow_any,
            (ep_oob > 0.0).to(torch.float32).mean(),
            ep_oob.mean(),
            ep_collisions.mean(),
            ep_writeoff.mean(),
            ep_battery_delta.mean(),
            (ep_aoi_valid_steps>0).to(torch.float32).sum(),
            ep_collision_uav_events.mean(),
            ep_oob_uav_events.mean(),
        ]
    )
    metric_count = summary_gpu.numel()
    summary_gpu = torch.cat((summary_gpu, (~active_ep).to(torch.float32)))
    vals = summary_gpu.cpu().tolist()
    elapsed_s = max(time.perf_counter() - t0, 1e-9)

    result: Dict[str, float] = {
        "eval_return_mean": float(vals[0]),
        "eval_return_std": float(vals[1]),
        "eval_ep_len_mean": float(vals[2]),
        "eval_alive_uavs_mean": float(vals[3]),
        "eval_gcs_tx_mean": float(vals[4]),
        "eval_term_rate": float(vals[5]),
        "eval_aoi_mean": float(vals[6]) if float(vals[19])>0 else None,
        "eval_aoi_valid_episodes": float(vals[19]),
        "eval_collision_uav_events_mean":float(vals[20]),
        "eval_oob_uav_events_mean":float(vals[21]),
        "eval_policy_steps": float(offer_cutoff),
        "eval_drain_steps": float(tail_steps),
        "eval_coverage_mean": float(vals[7]),
        "eval_energy_mean": float(vals[8]),
        "eval_collision_rate": float(vals[9]),
        "eval_matured_pdr_pct": float(vals[10]),
        "eval_gcs_offered": float(vals[11]),
        "eval_gcs_received": float(vals[12]),
        "eval_overflow": float(vals[13]),
        "eval_oob_rate": float(vals[14]),
        "eval_oob_steps_mean": float(vals[15]),
        "eval_collision_steps_mean": float(vals[16]),
        "eval_retirement_writeoff_j_mean": float(vals[17]),
        "eval_battery_delta_j_mean": float(vals[18]),
        "eval_envs": float(num_envs),
        "eval_wall_s": float(elapsed_s),
        "eval_sps": float(num_envs * horizon_i / elapsed_s),
        "eval_aoi_scope": "alive_uav_mean_blackout_age_steps_before_PDR_drain_not_GCS_AoI" if isinstance(eval_env, WarpOneHopZeroSyncAdapter) else "synthetic_aoi_model_before_PDR_drain",
        "eval_coverage_scope": "GCS_true_target_coverage" if isinstance(eval_env, WarpOneHopZeroSyncAdapter) else "synthetic_coverage_model",
        "eval_energy_scope": "flight_plus_radio_excluding_retirement_writeoff_j_before_PDR_drain" if isinstance(eval_env, WarpOneHopZeroSyncAdapter) else "synthetic_energy_j_before_PDR_drain",
        "eval_collision_scope": "unsafe_geometry_risk_flag_not_physical_impact" if isinstance(eval_env, WarpOneHopZeroSyncAdapter) else "synthetic_collision_model",
        "eval_alive_scope":"post_step_alive_over_policy_steps_pre_PDR_tail",
        "eval_gcs_tx_scope":"pre_step_alive_actor_GCS_actions_over_policy_steps_pre_PDR_tail",
        "eval_safety_multiplicity_scope":"within_step_per_UAV_violation_counts_not_binary_environment_step",
        "eval_pdr_scope": "synthetic_delivery_queue_at_cutoff_not_UavNetSim_TTL_cohort" if not isinstance(eval_env, WarpOneHopZeroSyncAdapter) else "pending_aggregate_read",
    }

    # The real PDR definition is only valid for completed, TTL-matured,
    # non-invalid cohorts. A zero/partial at cutoff is NOT a matured-PDR.
    # Errors propagate rather than silently accepting a synthetic fallback.
    if isinstance(eval_env, WarpOneHopZeroSyncAdapter):
        from scripts.gpu.one_hop_metrics_v387 import (
            accumulate_neighbor82_completed_v387,
        )
        done_np = np.asarray(vals[metric_count:], dtype=np.bool_)
        # Terminal D2H/Warp metric reads must follow the same non-default
        # Torch CUDA stream as the final environment step.
        with eval_env._warp_scope():
            score = accumulate_neighbor82_completed_v387(eval_env.world.network, done_np)
        matured = score.get("matured_valid_pdr_percent_v393")
        result["eval_matured_pdr_pct"] = float(matured) if matured is not None else None
        result["eval_gcs_offered"] = float(score["generated_to_gcs"])
        result["eval_gcs_received"] = float(score["delivered_to_gcs"])
        result["eval_matured_valid_episodes"] = float(score["matured_valid_completed_episodes_v393"])
        result["eval_matured_valid_offered"] = float(score["matured_valid_offered_v393"])
        result["eval_matured_valid_received"] = float(score["matured_valid_received_v393"])
        result["eval_invalid_cohort_episodes"] = float(score["invalid_episodes"])
        result["eval_unmatured_cohort_episodes"] = float(score["unmatured_episodes"])
        pending_count=score.get("unmatured_packets_at_cutoff_v418")
        result["eval_unmatured_packets_at_cutoff"] = float(pending_count) if pending_count is not None else None
        result["eval_aoi_scope"] = "alive_uav_mean_blackout_age_steps_full_policy_episode_not_GCS_AoI"
        result["eval_energy_scope"] = "flight_plus_radio_excluding_retirement_writeoff_j_full_policy_episode"
        result["eval_alive_scope"] = "post_step_alive_over_full_policy_episode"
        result["eval_gcs_tx_scope"] = "pre_step_alive_actor_GCS_actions_over_full_policy_episode"
        result["eval_pdr_scope"] = "completed_valid_TTL_matured_cohorts_only"
        result["eval_gcs_cutoff_pdr_pct"] = (
            float(score["completed_pdr_percent"])
            if score["completed_pdr_percent"] is not None else None
        )

    return result


def _make_env(
    *,
    use_warp: bool,
    num_envs: int,
    obs_dim: int,
    cont_dim: int,
    disc_dim: int,
    horizon: int,
    device: torch.device,
    seed: int,
    reward_mode: str = "auto",
    strict_host_checks: bool = False,
) -> Any:
    if use_warp:
        if type(cont_dim) is not int or cont_dim not in (4,5) or type(disc_dim) is not int or disc_dim != 8:
            raise ValueError('Warp ABI requires legacy cont4 or production cont5 with disc8')
        # Explicitly support CLI-advertised legacy fixed-ACK obs90/cont4.
        # 92D remains a versioned 3RF-only schema.
        obs_allowed=(90,) if cont_dim==4 else (91,92)
        if type(obs_dim) is not int or obs_dim not in obs_allowed:
            raise ValueError('Warp observation/action dimensionality mismatch')
        result = WarpOneHopZeroSyncAdapter(
            num_envs=num_envs,
            device=device,
            seed=seed,
            horizon=horizon,
            learned_ack_power_v392=(cont_dim==5),
            strict_host_checks=strict_host_checks,
            reward_mode=reward_mode,
            obs_schema_v404=("v404_92d_xue_zhang" if obs_dim==92 else "v395_91d"),
        )
        if result.obs_dim != obs_dim or result.disc_dim != disc_dim or result.cont_dim != cont_dim:
            raise ValueError('V399 Warp adapter runtime dimension mismatch')
        return result
    return SyntheticNeighbor82Env(
        num_envs=num_envs,
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=cont_dim,
        disc_dim=disc_dim,
        horizon=horizon,
        device=device,
        seed=seed,
    )


def _async_eval_worker(
    args_dict: Dict[str, Any],
    eval_device_str: str,
    weight_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    """Dedicated OS process on GPU 1 running non-blocking vectorized eval."""
    configure_strict_fp32()
    device = resolve_device(eval_device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if bool(args_dict["use_warp_world"]):
        # D5-01: a fresh spawned evaluator must not depend on an incidental
        # module import to initialize Warp before stream_from_torch().
        import warp as wp
        wp.init()

    eval_env = _make_env(
        use_warp=bool(args_dict["use_warp_world"]),
        num_envs=int(args_dict["eval_envs"]),
        obs_dim=int(args_dict["obs_dim"]),
        cont_dim=int(args_dict["cont_dim"]),
        disc_dim=int(args_dict["disc_dim"]),
        horizon=int(args_dict["eval_horizon"]),
        device=device,
        seed=int(args_dict["seed"]) + 10_000,
        reward_mode=str(args_dict.get("reward_mode", "auto")),
        strict_host_checks=False,
    )
    eval_agent = build_agent(
        algo=args_dict["algo"],
        share_param=bool(args_dict["share_param"]),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=eval_env.obs_dim,
        cont_dim=int(args_dict["cont_dim"]),
        disc_dim=int(args_dict["disc_dim"]),
        device=device,
        seed=int(args_dict["seed"]) + 10_000,
        num_envs=int(args_dict["eval_envs"]),
        xy_geometry=str(args_dict.get("xy_geometry", "radial_disk")),
    )

    while True:
        item = weight_queue.get()
        if item is None:
            break
        while True:
            try:
                nxt = weight_queue.get_nowait()
                if nxt is None:
                    item = None
                    break
                item = nxt
            except queue.Empty:
                break
        if item is None:
            break

        step_idx, actor_sd = item
        load_actor_weights(eval_agent, actor_sd, device)
        metrics = evaluate_vectorized(
            eval_agent,
            eval_env,
            horizon=int(args_dict["eval_horizon"]),
            seed=int(args_dict["seed"]) + 10_000,
            eval_tail_silent_steps=int(args_dict.get("eval_tail_silent_steps", 0)),
        )
        metrics["train_outer_step"] = float(step_idx)
        result_queue.put(metrics)
