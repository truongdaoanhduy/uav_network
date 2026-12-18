"""V414 extracted unified runner component; original numerical semantics retained."""
from __future__ import annotations
from baselines_clean.unified_e2e_common_v414 import *
from baselines_clean.unified_e2e_agents_v414 import *
from baselines_clean.unified_e2e_checkpoint_v414 import *
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized, _async_eval_worker
from baselines_clean.runtime_guards_v421 import make_env_v421 as _make_env
from baselines_clean.transition_validation_v415 import validate_training_transition
from baselines_clean.replay_capacity_v421 import resolve_boundary_capacity
from baselines_clean.async_best_policy_v420 import async_eval_worker_v420
@dataclass
class RunSummary:
    algo: str
    mode: str
    device: str
    seed: int
    share_param: bool
    num_envs: int
    outer_steps: int
    total_env_steps: int
    total_updates: int
    wall_s: float
    env_sps: float
    last_eval: Optional[Dict[str, float]]

def _fmt_eval_optional_v405(value: object, digits: int = 2) -> str:
    """Undefined all-dead AoI is reported as N/A instead of crashing."""
    if value is None:
        return "N/A"
    number = float(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "N/A"


def run_training_process(
    args: argparse.Namespace,
    train_device_str: str,
    seed: int,
    async_eval_device_str: Optional[str] = None,
) -> RunSummary:
    configure_strict_fp32()
    device = resolve_device(train_device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    if device.type == "cuda" and bool(args.use_warp_world):
        try:
            from audit.track3.t4_fp32_memory_preflight_v395 import (
                estimate_track3_fp32,
                require_free_vram,
            )

            estimate = estimate_track3_fp32(
                envs=args.num_envs,
                T=args.replay_steps_per_env,
                batch=args.batch_size,
                obs_dim=args.obs_dim,
                cont_dim=args.cont_dim,
                q_cap=200,
                boundary_cap=resolve_boundary_capacity(
                    int(args.num_envs),int(args.replay_steps_per_env),int(args.boundary_capacity)),
            )
            preflight = require_free_vram(estimate, str(device))
            print("[VRAM preflight]", preflight, flush=True)
        except ImportError:
            pass

    env = _make_env(
        use_warp=bool(args.use_warp_world),
        num_envs=int(args.num_envs),
        obs_dim=int(args.obs_dim),
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        horizon=int(args.horizon),
        device=device,
        seed=int(seed),
        reward_mode=str(args.reward_mode),
        strict_host_checks=bool(args.strict_host_checks),
    )
    obs_dim = int(env.obs_dim)
    fig10_enabled = bool(getattr(args, 'training_fig10_metrics', False))
    if fig10_enabled and not bool(args.use_warp_world):
        raise ValueError('Fig10 training-only metrics require a real Warp world')

    replay = build_replay_buffer(
        num_envs=int(args.num_envs),
        steps_per_env=int(args.replay_steps_per_env),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        device=device,
        boundary_capacity=int(args.boundary_capacity),
    )
    agent = build_agent(
        algo=args.algo,
        share_param=bool(args.share_param),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        device=device,
        seed=int(seed),
        num_envs=int(args.num_envs),
        xy_geometry=str(args.xy_geometry),
        tau=float(args.tau),
        pre_tanh_reg=float(getattr(args,"pre_tanh_reg",0.)),
    )

    # Restore exact full training state when --resume-from is supplied
    start_step = 0
    total_updates = 0
    last_eval: Optional[Dict[str, float]] = None
    best_eval_return = -float("inf")

    if args.resume_from is not None:
        obs, start_step, total_updates, last_eval, best_eval_return = load_full_checkpoint(
            Path(args.resume_from),
            args=args,
            agent=agent,
            replay=replay,
            env=env,
            device=device,
        )
        prepare_resume_outputs_v420(args,Path(args.resume_from),start_step)
        print(
            f"[RESUME] Restored {args.algo} session from {args.resume_from} "
            f"(step={start_step}, updates={total_updates})",
            flush=True,
        )
    else:
        obs = env.reset(seed=int(seed))

    fig10 = None
    fig10_capture = None
    if fig10_enabled:
        from baselines_clean.v419_fig10_capture import Fig10PreResetCapture
        from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
        fig10 = TrainingFig10Metrics(
            envs=int(args.num_envs), device=device,
            log_interval=int(args.log_interval), output_dir=Path(args.checkpoint_dir),
            seed=int(seed), start_step=int(start_step),
            restored_state=getattr(env, '_training_fig10_restored_state', None),
        )
        fig10_capture = Fig10PreResetCapture(env)
    from baselines_clean.v419_deferred_policy_tracking import V419TrainingPolicyBanks
    policy_banks = V419TrainingPolicyBanks(
        args=args, agent=agent, obs_dim=obs_dim, seed=seed, start_step=start_step,
        restored_top20=getattr(env,'_training_top20_restored_state',None),
    )

    def _raw_update_step() -> Dict[str, torch.Tensor]:
        batch = replay.sample(int(args.batch_size))
        return agent.update(batch)

    use_compile = bool(args.compile) and device.type == "cuda"
    if use_compile:
        compiled_update = torch.compile(_raw_update_step, mode="reduce-overhead")

        def update_step() -> Dict[str, torch.Tensor]:
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            return compiled_update()
    else:
        update_step = _raw_update_step

    eval_env = None
    weight_q: Optional[mp.Queue] = None
    result_q: Optional[mp.Queue] = None
    eval_proc: Optional[mp.Process] = None

    if async_eval_device_str is not None:
        ctx = mp.get_context("spawn")
        weight_q = ctx.Queue(maxsize=4)
        result_q = ctx.Queue(maxsize=32)
        args_dict = vars(args).copy()
        args_dict["obs_dim"] = obs_dim
        args_dict["seed"] = int(seed)
        args_dict["_resume_best_eval_return"] = best_eval_return
        eval_proc = ctx.Process(
            target=async_eval_worker_v420,
            args=(args_dict, async_eval_device_str, weight_q, result_q),
            daemon=True,
        )
        eval_proc.start()
    elif int(args.eval_interval) > 0 and int(args.eval_envs) > 0:
        eval_env = _make_env(
            use_warp=bool(args.use_warp_world),
            num_envs=int(args.eval_envs),
            obs_dim=obs_dim,
            cont_dim=int(args.cont_dim),
            disc_dim=int(args.disc_dim),
            horizon=int(args.eval_horizon),
            device=device,
            seed=int(seed) + 10_000,
            reward_mode=str(args.reward_mode),
            strict_host_checks=False,
        )

    from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
    wandb_hook=V419WandbTrainingHook(args,seed=seed,start_step=start_step,device=device)
    wandb_hook.attach(env,replay,agent)
    outer_steps = int(args.outer_steps)
    warmup_outer = int(args.warmup_outer_steps)
    utd = int(args.utd)
    log_interval = max(1, int(args.log_interval))
    ckpt_interval = int(args.checkpoint_interval)

    acc_reward = torch.zeros((), dtype=torch.float32, device=device)
    acc_invalid = torch.zeros((), dtype=torch.bool, device=device)
    acc_steps_in_window = 0
    acc_updates = 0
    has_norm_hook = hasattr(agent, "update_normalizers")
    has_noise_reset = hasattr(agent, "reset_exploration_noise")

    t_start = time.perf_counter()
    t_log = t_start
    saved_window=getattr(env,'_training_window_restored_v421',None)
    if saved_window is not None:
        acc_reward.copy_(saved_window['reward'].to(device));acc_invalid.copy_(saved_window['invalid'].to(device))
        acc_steps_in_window=saved_window['steps'];acc_updates=saved_window['updates']
        t_log-=saved_window['elapsed_s']
    env._training_window_state_v421=lambda:dict(schema='V421_TRAIN_WINDOW_STATE_1',
        reward=acc_reward.detach().cpu().clone(),invalid=acc_invalid.detach().cpu().clone(),
        steps=acc_steps_in_window,updates=acc_updates,
        elapsed_s=max(0.,time.perf_counter()-t_log) if acc_steps_in_window else 0.)
    completed_step = start_step

    try:
        for step in range(start_step + 1, outer_steps + 1):
            # Uniform random warmup before learning_starts (T3 runner fix)
            if step <= warmup_outer:
                geom = getattr(agent, "xy_geometry", getattr(agent.cfg, "xy_geometry", "box"))
                cont, disc = sample_uniform_warmup_actions(
                    obs, agent.adapter, int(args.disc_dim), xy_geometry=str(geom)
                )
            else:
                cont, disc = agent_act(agent, obs, deterministic=False)

            next_obs, reward, terminated, truncated, done, info = env.step(cont, disc, auto_reset=True)
            validate_training_transition(obs, cont, next_obs, reward, info)
            wandb_hook.observe(info)
            if fig10 is not None:
                assert fig10_capture is not None
                gcs_targets, gcs_uncertainty = fig10_capture.snapshot_tensors()
                fig10.observe(step, reward, done, info, gcs_targets, gcs_uncertainty,
                              fig10_capture.network_snapshot_tensor())

            # Update GPU obs & return-scaled reward normalizers (done = terminated | truncated)
            if has_norm_hook:
                agent.update_normalizers(obs, reward, done)
            if has_noise_reset:
                agent.reset_exploration_noise(done)

            replay.add_step(
                obs=obs,
                act_cont=cont,
                reward=reward,
                next_obs=next_obs,
                terminated=terminated,
                truncated=truncated,
                act_disc=disc,
            )

            acc_invalid |= (info["overflow"] != 0).any() | (~torch.isfinite(reward)).any()
            obs = info["reset_obs"]
            acc_reward.add_(reward.mean())
            acc_steps_in_window += 1
            completed_step = step

            if step > warmup_outer and len(replay) >= int(args.batch_size):
                for _ in range(utd):
                    metrics = update_step()
                    total_updates += 1
                    acc_updates += 1
                    if isinstance(metrics, dict):
                        wandb_hook.update(metrics)

            # Periodic single-point telemetry sync
            if step % log_interval == 0 or step == outer_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-9)
                steps_win = max(1, acc_steps_in_window)
                vals = torch.stack([
                    acc_reward / float(steps_win),
                    acc_invalid.to(torch.float32),
                ]+wandb_hook.extra_tensors()).cpu().tolist()
                diag_values=wandb_hook.finish_window(vals[2:])
                critic=diag_values.get("critic_loss");actor=diag_values.get("actor_loss")
                if vals[1] != 0.0:
                    raise RuntimeError(
                        "Invalid GPU episode detected: MAC overflow or non-finite reward."
                    )
                acc_invalid.zero_()
                acc_reward.zero_()
                acc_steps_in_window = 0
                acc_updates = 0
                sps = (steps_win * int(args.num_envs)) / dt
                print(
                    f"[{args.algo.upper()} | {device} | seed={seed}] "
                    f"step={step}/{outer_steps} env_steps={step * args.num_envs:,} "
                    f"updates={total_updates:,} sps={sps:,.0f} "
                    f"rew={vals[0]:.4f} q_loss={_fmt_eval_optional_v405(critic,4)} "
                    f"pi_loss={_fmt_eval_optional_v405(actor,4)}",
                    flush=True,
                )
                if fig10 is not None:
                    fig = fig10.flush(step)
                    if policy_banks.consider_window(agent,step=step,
                                                    updates=total_updates,window=fig):
                        print(f"  [TRAIN TOP20] accepted step={step} "
                              f"bank_size={len(policy_banks.top20_bank.manifest['candidates'])}/20",
                              flush=True)
                    def _fmt_fig10(v):
                        return 'N/A' if v is None else f'{v:.3f}'
                    print(f"  [TRAIN FIG10 | completed={fig['cumulative_completed_episodes']}] "
                          f"window_n={fig['completed_episodes']} "
                          f"return={_fmt_fig10(fig['mean_episode_return'])} "
                          f"gcs_targets={_fmt_fig10(fig['mean_gcs_true_targets'])}/15 "
                          f"gcs_U_sum={_fmt_fig10(fig['mean_gcs_uncertainty_sum'])}/400 "
                          f"unsafe_events={_fmt_fig10(fig['mean_safety_uav_step_events'])} "
                          f"matured_PDR={_fmt_fig10(fig['mean_gcs_matured_pdr_pct'])}% "
                          f"GCS_E2E={_fmt_fig10(fig['mean_gcs_e2e_delay_ms'])}ms "
                          f"pending={fig['pending_packets_at_cutoff']} "
                          f"matured_cohorts={fig['matured_valid_episodes']}",
                          flush=True)
                wandb_hook.publish_training(fig if fig10 is not None else {},
                    step=step,critic=critic,actor=actor,reward=vals[0],sps=sps,
                    updates=total_updates,diagnostics=diag_values)
                t_log = now
            # Evaluation hook
            if int(args.eval_interval) > 0 and step % int(args.eval_interval) == 0:
                if weight_q is not None:
                    try:
                        weight_q.put_nowait((step, extract_actor_weights_cpu(agent)))
                    except queue.Full:
                        pass
                elif eval_env is not None:
                    last_eval = evaluate_vectorized(
                        agent,
                        eval_env,
                        horizon=int(args.eval_horizon),
                        seed=int(seed) + 10_000,
                        eval_tail_silent_steps=int(args.eval_tail_silent_steps),
                    )
                    print(
                        f"  [EVAL inline step={step}] ret={last_eval['eval_return_mean']:.3f} "
                        f"pdr_cutoff={_fmt_eval_optional_v405(last_eval.get('eval_gcs_cutoff_pdr_pct',last_eval.get('eval_matured_pdr_pct')))}% "
                        f"pending_ttl={_fmt_eval_optional_v405(last_eval.get('eval_unmatured_packets_at_cutoff'))} "
                        f"aoi={_fmt_eval_optional_v405(last_eval['eval_aoi_mean'])} "
                        f"cov={last_eval['eval_coverage_mean']:.3f} "
                        f"E={last_eval['eval_energy_mean']:.3f} "
                        f"coll={last_eval['eval_collision_rate']:.3f} "
                        f"sps={last_eval['eval_sps']:,.0f}",
                        flush=True,
                    )
                    if args.checkpoint_dir is not None and last_eval["eval_return_mean"] > best_eval_return:
                        best_eval_return = last_eval["eval_return_mean"]
                        out = Path(args.checkpoint_dir)
                        out.mkdir(parents=True, exist_ok=True)
                        agent.save(out / f"{args.algo}_seed{seed}_best_policy.pt")

            # Drain async eval results
            if result_q is not None:
                while True:
                    try:
                        last_eval = result_q.get_nowait()
                        best_eval_return = max(best_eval_return,float(last_eval['eval_return_mean']))
                        from baselines_clean.async_best_policy_v420 import print_async_eval
                        print_async_eval(last_eval)
                    except queue.Empty:
                        break

            if policy_banks.actor_bank is not None and step % int(args.actor_snapshot_every) == 0:
                completed_for_snapshot = (fig10.total_episodes +
                    int(fig10.stage[:fig10.stage_filled,:,0].sum().item())
                    if fig10 is not None else 0)
                policy_banks.capture_periodic(agent,step=step,updates=total_updates,
                                             completed_episodes=completed_for_snapshot)

            # Periodic rolling full-session checkpoint (atomic overwrite)
            if (
                args.checkpoint_dir is not None
                and ckpt_interval > 0
                and step % ckpt_interval == 0
                and step < outer_steps
            ):
                out = Path(args.checkpoint_dir)
                rolling = out / f"{args.algo}_seed{seed}_latest_full_session.pt"
                save_full_checkpoint(
                    rolling,
                    args=args,
                    agent=agent,
                    replay=replay,
                    env=env,
                    obs=obs,
                    step=completed_step,
                    total_updates=total_updates,
                    seed=seed,
                    device=device,
                    last_eval=last_eval,
                    best_eval_return=best_eval_return,
                    training_fig10_state=fig10.state_dict() if fig10 is not None else None,
                    training_top20_state=policy_banks.full_checkpoint_state(),
                )
        final_top20_state=policy_banks.full_checkpoint_state() if args.save_full_checkpoint else None
        policy_banks.finalize(agent,step=completed_step,updates=total_updates,
                              completed_episodes=fig10.total_episodes if fig10 is not None else 0)
    finally:
        try:
            wandb_hook.close()
            if fig10_capture is not None:fig10_capture.uninstall()
        finally:
            if weight_q is not None and eval_proc is not None:
                from baselines_clean.async_shutdown_v421 import shutdown_async_evaluator_v421
                stopped=shutdown_async_evaluator_v421(weight_q,result_q,eval_proc)
                for last_eval in stopped.pop('results'):
                    best_eval_return=max(best_eval_return,float(last_eval['eval_return_mean']))
                print('[EVAL shutdown] '+json.dumps(stopped),flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t_start, 1e-9)
    ran_steps = max(0, completed_step - start_step)
    total_env_steps = completed_step * int(args.num_envs)

    if args.checkpoint_dir is not None:
        out = Path(args.checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)
        tag = f"{args.algo}_seed{seed}_E{args.num_envs}_T{args.replay_steps_per_env}_{device.type}"
        policy_file = out / f"{tag}_policy_optimizer.pt"
        agent.save(policy_file)

        full_saved = False
        full_file = out / f"{tag}_full_session.pt"
        if bool(args.save_full_checkpoint):
            save_full_checkpoint(
                full_file,
                args=args,
                agent=agent,
                replay=replay,
                env=env,
                obs=obs,
                step=completed_step,
                total_updates=total_updates,
                seed=seed,
                device=device,
                last_eval=last_eval,
                best_eval_return=best_eval_return,
                training_fig10_state=fig10.state_dict() if fig10 is not None else None,
                training_top20_state=final_top20_state,
            )
            full_saved = True

        meta = {
            "schema": "V395_UNIFIED_E2E_MANIFEST",
            "algo": args.algo,
            "seed": int(seed),
            "device": str(device),
            "exact_resume_supported": full_saved,
            "full_session_path": str(full_file) if full_saved else None,
            "policy_path": str(policy_file),
            "envs": int(args.num_envs),
            "replay_T": int(args.replay_steps_per_env),
            "batch": int(args.batch_size),
            "completed_outer_steps": int(completed_step),
            "completed_updates": int(total_updates),
            "source_mode": "real_neighbor82" if args.use_warp_world else "synthetic_self_test",
            "last_eval": last_eval,
            "training_fig10_metrics": fig10 is not None,
            "training_fig10_completed_episodes": fig10.total_episodes if fig10 is not None else None,
            "training_fig10_episode_jsonl": str(fig10.episodes_path) if fig10 is not None else None,
            "training_fig10_windows_jsonl": str(fig10.windows_path) if fig10 is not None else None,
            "actor_bank_dir": str(policy_banks.actor_bank.root) if policy_banks.actor_bank is not None else None,
            "actor_snapshot_count": len(policy_banks.actor_bank.manifest['snapshots']) if policy_banks.actor_bank is not None else 0,
            "top20_bank_dir": str(policy_banks.top20_bank.root) if policy_banks.top20_bank is not None else None,
            "top20_training_candidate_count": len(policy_banks.top20_bank.manifest['candidates']) if policy_banks.top20_bank is not None else 0,
            "actor_snapshot_stride_vector_steps": int(getattr(args,'actor_snapshot_every',0)),
        }
        (out / f"{tag}_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")

    return RunSummary(
        algo=args.algo,
        mode=args.mode,
        device=str(device),
        seed=int(seed),
        share_param=bool(args.share_param),
        num_envs=int(args.num_envs),
        outer_steps=int(completed_step),
        total_env_steps=int(total_env_steps),
        total_updates=int(total_updates),
        wall_s=float(wall_s),
        env_sps=float((ran_steps * int(args.num_envs)) / wall_s),
        last_eval=last_eval,
    )
