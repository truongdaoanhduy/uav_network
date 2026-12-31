"""Native V424 BN/no-route training using the existing lossless replay and telemetry."""
from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from baselines_clean.runtime_v424 import make_world_v424, close_world_v424
from baselines_clean.models_v424 import build_model_v424
from baselines_clean.provenance_v424 import world_contract_v424
from baselines_clean.health_diagnostics_v424 import HealthDiagnosticsV424
from baselines_clean.unified_e2e_agents_v414 import sample_uniform_warmup_actions
from baselines_clean.mappo_training_v426 import build_training_buffer_v426, mappo_record_and_maybe_update_v426
from baselines_clean.unified_e2e_common_v414 import resolve_device, _baseline_source_digest, _atomic_torch_save
from baselines_clean.unified_e2e_checkpoint_v414 import save_full_checkpoint
from baselines_clean.session_resume_v424 import load_full_checkpoint_v424
from baselines_clean.transition_validation_v415 import transition_invalid_tensor
from baselines_clean.v419_actor_bank import _atomic_json
from baselines_clean.async_eval_v425 import AsyncVal100DispatcherV425, resolve_async_eval_device
from baselines_clean.stagger_reset_v425 import (
    apply_stagger_reset_v425,
    resolve_stagger_phases,
    stagger_active_diag_mask,
    stagger_reset_mask,
)


def effective_args(cli, config):
    from baselines_clean.unified_e2e_cli_v414 import build_parser
    args = build_parser().parse_args([])
    args.__dict__.update(vars(cli))
    args.__dict__.update(num_envs=config.train_envs, batch_size=config.batch_size,
        replay_capacity=config.replay_capacity, boundary_capacity=config.boundary_capacity,
        utd=config.utd, tau=config.tau, horizon=config.horizon,
        seed=(int(cli.seed) if getattr(cli, 'seed', None) is not None else config.train_seed),
        obs_dim=91, cont_dim=5, disc_dim=8, share_param=True, use_warp_world=True,
        contact_rule=config.contact_rule, reward_mode=config.reward_mode, compile=False,
        eval_envs=0, eval_interval=0, eval_horizon=config.horizon,
        actor_snapshot_every=config.actor_snapshot_stride, training_fig10_metrics=True,
        training_top20=True,
        xy_geometry='box',
        pre_tanh_reg=(float(config.pre_tanh_reg) if cli.algo in ('matd3', 'maddpg', 'facmac') else 0.),
        reward_scale=float(config.reward_scale),
        warmup_outer_steps=(0 if cli.algo == 'mappo' else 4))
    if cli.profile == 'smoke':
        args.__dict__.update(num_envs=2, batch_size=8, replay_capacity=64,
            horizon=8, eval_horizon=8, actor_snapshot_every=4, log_interval=4,
            top20_min_episodes=1)
    args.replay_steps_per_env = max(2, (args.replay_capacity + args.num_envs - 1)//args.num_envs)
    return args


def run(cli, config):
    from baselines_clean.training_runtime_v421 import preflight_training_v421
    from baselines_clean.v419_fig10_capture import Fig10PreResetCapture
    from baselines_clean.v419_fig10_metrics import TrainingFig10Metrics
    from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
    from baselines_clean.v419_deferred_policy_tracking import V419TrainingPolicyBanks
    args = effective_args(cli, config)
    root = Path(args.checkpoint_dir).resolve()
    from baselines_clean.hf_artifact_sync_v425 import logical_run_name_v425
    logical_run = logical_run_name_v425(root)
    hf_stage_dir: Path | None = None
    if getattr(args, 'resume_from_hf', None) and args.resume_from is None:
        from baselines_clean.hf_artifact_sync_v425 import download_resume_bundle_v425
        hf_stage_dir = root.parent / (root.name + '_hf_resume_stage')
        try:
            args.resume_from = download_resume_bundle_v425(
                args.resume_from_hf, local_dir=hf_stage_dir,
                prefix=getattr(args, 'hf_run_prefix', None), run_name=logical_run)
        except BaseException:
            import shutil as _shutil
            _shutil.rmtree(hf_stage_dir, ignore_errors=True)
            raise
    if args.resume_from is None and root.exists() and any(root.iterdir()):
        raise FileExistsError('Choose a new run directory or an explicit full-session resume')
    root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    preflight_training_v421(args, device)
    if getattr(args, 'hf_log_repo', None) and cli.profile != 'smoke':
        from baselines_clean.hf_artifact_sync_v425 import preflight_hf_sync_v425
        hf_info = preflight_hf_sync_v425(args.hf_log_repo, visibility=args.hf_log_visibility)
        print(json.dumps(dict(phase='hf_preflight_ok', **hf_info)), flush=True)
    env = make_world_v424(num_envs=args.num_envs, horizon=args.horizon,
                         device=device, seed=args.seed, e_max_j=config.e_max_j,
                         battery_drain_enabled=config.battery_drain_enabled,
                         continuous_aoi_penalty_w=config.continuous_aoi_penalty_w,
                         lambda_b=config.lambda_b, w_aoi=config.w_aoi)
    env.strict_host_checks = bool(args.strict_host_checks)
    try:
        if args.algo in ('matd3', 'maddpg', 'facmac'):
            model_extra = dict(pre_tanh_reg=float(config.pre_tanh_reg),
                               reward_scale=float(config.reward_scale))
        elif args.algo == 'mappo':
            model_extra = dict(
                reward_scale=float(config.reward_scale),
                rollout_steps=(4 if cli.profile == 'smoke' else 128),
                ppo_epochs=(2 if cli.profile == 'smoke' else 8),
                num_minibatches=(2 if cli.profile == 'smoke' else 64),
            )
        else:
            model_extra = dict(reward_scale=float(config.reward_scale))
        model = build_model_v424(args.algo, device=device, num_agents=6,
            obs_dim=91, cont_dim=5, disc_dim=8,
            hidden_norm=('layernorm' if args.algo == 'mappo' else config.hidden_norm),
            tau=float(config.tau),
            xy_mapping=(cli.xy_mapping or config.matd3_xy_mapping),
            **model_extra)
        replay = build_training_buffer_v426(args, model, device)
        health = HealthDiagnosticsV424(device)
        start = updates = completed = 0
        hook = capture = banks = async_eval = blackout_capture = None
        w_aoi_v426 = float(getattr(args, 'w_aoi_v426', 0.0) or 0.0)
        llm_reward_path = getattr(args, 'llm_reward_fn', None)
        llm_reward_fn = None
        if llm_reward_path is not None:
            from baselines_clean.reward_shaping_v426 import load_llm_reward_fn
            llm_reward_fn = load_llm_reward_fn(Path(llm_reward_path))
        shaping_active_v426 = (w_aoi_v426 > 0.0) or (llm_reward_fn is not None)
        stopped = [False]
        previous_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: stopped.__setitem__(0, True))
    except BaseException:
        close_world_v424(env)
        if hf_stage_dir is not None and hf_stage_dir.exists():
            import shutil as _shutil
            _shutil.rmtree(hf_stage_dir, ignore_errors=True)
        raise
    try:
        if args.resume_from is not None:
            obs, start, updates, _, _ = load_full_checkpoint_v424(args.resume_from,
                args=args, agent=model, replay=replay, env=env, device=device)
            # The output helper may fork a finalized run. Resolve the source
            # identity before that fork, and route every writer to its result.
            source_arch = Path(args.resume_from).resolve().parent/'actor_bank/architecture_v424.json'
            resume_initial = json.loads(source_arch.read_text())['initial_state']
            from baselines_clean.resume_outputs_v420 import prepare_resume_outputs_v420
            import shutil
            resume_source_dir = Path(args.resume_from).resolve().parent
            prepare_resume_outputs_v420(args, Path(args.resume_from), start)
            root = Path(args.checkpoint_dir).resolve()
            if resume_source_dir != root:
                for wb_file in ('wandb_three_sections_run.json', 'wandb_pending_scalars.jsonl'):
                    src_wb = resume_source_dir / wb_file
                    if src_wb.is_file() and not (root / wb_file).exists():
                        shutil.copyfile(src_wb, root / wb_file)
                src_pre = resume_source_dir / 'precomputed_val_v425'
                if src_pre.is_dir():
                    dst_pre = root / 'precomputed_val_v425'
                    dst_pre.mkdir(parents=True, exist_ok=True)
                    for vf in src_pre.glob('validation_step*.json'):
                        if not (dst_pre / vf.name).exists():
                            shutil.copyfile(vf, dst_pre / vf.name)
                if resume_source_dir.name.endswith('_hf_resume_stage'):
                    shutil.rmtree(resume_source_dir, ignore_errors=True)
        else:
            obs = env.reset(seed=args.seed)
        from baselines_clean.network_metrics_v425 import resolve_total_targets
        _num_cells = int(getattr(getattr(env.world, 'params', None), 'num_cells', 400))
        fig = TrainingFig10Metrics(envs=args.num_envs, device=device,
            log_interval=args.log_interval, output_dir=root, seed=args.seed,
            start_step=start, restored_state=getattr(env, '_training_fig10_restored_state', None),
            target_count=int(round(resolve_total_targets(world=env.world))), num_cells=_num_cells)
        completed = fig.total_episodes
        capture = Fig10PreResetCapture(env)
        if shaping_active_v426:
            from baselines_clean.cclr_env_context_v426 import PreResetBlackoutCaptureV426
            blackout_capture = PreResetBlackoutCaptureV426(env, num_agents=6)
        delivery_args = copy.copy(args)
        delivery_args.wandb_online = delivery_args.compress_logs = False
        delivery_args.hf_log_repo = None
        hook = V419WandbTrainingHook(delivery_args, seed=args.seed, start_step=start, device=device)
        hook.attach(env, replay, model)
        from baselines_clean.telemetry_v424 import reporter, archiver
        if args.wandb_online:
            from baselines_clean.v419_wandb_three_sections import count_trainable_params
            hook.reporter = reporter(args, root, algo=args.algo, seed=args.seed,
                train_envs=args.num_envs, resume_step=start)
            n_params = count_trainable_params(model)
            if n_params > 0:
                hook.reporter.set_num_param(n_params)
        if args.compress_logs or args.hf_log_repo:
            hook.archiver = archiver(args, root)
        banks = V419TrainingPolicyBanks(args=args, agent=model, obs_dim=91,
            seed=args.seed, start_step=start,
            restored_top20=getattr(env, '_training_top20_restored_state', None))
        arch_path = root/'actor_bank/architecture_v424.json'
        if args.resume_from is not None:
            initial = resume_initial
        else:
            digest = hashlib.sha256()
            for key, value in model.actor.state_dict().items():
                digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
            initial = dict(actor_parameters_and_bn_sha256=digest.hexdigest(),
                observation_sha256=hashlib.sha256(obs.detach().cpu().numpy().tobytes()).hexdigest())
        architecture = dict(schema='V424_ARCHITECTURE_1', algo=args.algo, initial_state=initial,
            model_config=asdict(model.cfg), scenario_contract=env._scenario_rule_v424.contract,
            world_contract=world_contract_v424(env.world),
            source_digest=_baseline_source_digest(), reduced_smoke=cli.profile == 'smoke')
        architecture = json.loads(json.dumps(architecture))
        if arch_path.exists() and json.loads(arch_path.read_text()) != architecture:
            raise ValueError('V424 actor-bank architecture/scenario mismatch')
        _atomic_json(arch_path, architecture)
        _atomic_json(root/'v424_runtime_contract.json', architecture)
        async_eval_dev = resolve_async_eval_device(
            getattr(args, 'async_eval_device', 'auto'),
            train_device=str(device), profile=cli.profile,
        )
        if async_eval_dev is not None and banks.actor_bank is not None:
            from scripts.v419_deferred_val100_test1000 import VAL_SEED
            smoke_flag = cli.profile == 'smoke'
            val_eps = 4 if smoke_flag else config.validation_episodes
            batch_sz = 2 if smoke_flag else min(10, max(1, 4000 // val_eps))

            def _emit_async_eval_wandb(rows):
                if hook is not None and hook.reporter is not None:
                    from baselines_clean.network_metrics_v425 import (
                        resolve_initial_uncertainty, resolve_packet_ttl_ms, resolve_total_targets,
                    )
                    from baselines_clean.v419_wandb_three_sections import evaluation_points
                    hook.reporter.emit_evaluation(evaluation_points(
                        rows,
                        total_targets=resolve_total_targets(world=env.world),
                        packet_ttl_ms=resolve_packet_ttl_ms(world=env.world),
                        initial_uncertainty=resolve_initial_uncertainty(world=env.world),
                        horizon=args.horizon,
                    ))

            async_eval = AsyncVal100DispatcherV425(
                run_root=root, bank_dir=root / 'actor_bank',
                architecture=architecture, device=async_eval_dev,
                episodes=val_eps, seed=VAL_SEED, smoke=smoke_flag,
                e_max_j=config.e_max_j, battery_drain_enabled=config.battery_drain_enabled,
                continuous_aoi_penalty_w=config.continuous_aoi_penalty_w,
                lambda_b=config.lambda_b, w_aoi=config.w_aoi,
                batch_size=batch_sz, on_results=_emit_async_eval_wandb,
            )
            print(json.dumps(dict(phase='async_val_enabled', train_device=str(device),
                eval_device=async_eval_dev, batch_size=batch_sz, episodes=val_eps)), flush=True)
        last = {}; last_step = start; tick = time.monotonic()
        reward_sum = torch.zeros((), device=device); window_steps = 0
        stagger_phases = resolve_stagger_phases(
            config, num_envs=args.num_envs, horizon=args.horizon, profile=cli.profile,
        )
        max_outer = int(args.outer_steps) if args.outer_steps is not None else None
        target_eps = int(args.target_episodes) if getattr(args, 'target_episodes', None) is not None else None
        step = start
        reached_target = False
        invalid_transition_acc = torch.zeros((), dtype=torch.bool, device=device)
        invalid_learner_acc = torch.zeros((), dtype=torch.bool, device=device)
        completed_delta = torch.zeros((), dtype=torch.int64, device=device)
        actor_stride = int(getattr(args, 'actor_snapshot_every', 0) or 0)
        ckpt_every = int(getattr(args, 'session_checkpoint_every', 0) or 0)
        while True:
            if (max_outer is not None and step >= max_outer) or (target_eps is not None and completed >= target_eps) or stopped[0]:
                break
            step += 1
            if args.algo == 'mappo':
                cont, disc, u_cont, old_lp, val_step = model.act_with_info(obs, explore=True)
            elif step <= args.warmup_outer_steps:
                cont, disc = sample_uniform_warmup_actions(obs, model.adapter, 8, xy_geometry=model.xy_geometry)
            else:
                cont, disc = model.act(obs, explore=True)
            nxt, reward, term, trunc, done, info = env.step(cont, disc, auto_reset=True)
            invalid_transition_acc = invalid_transition_acc | transition_invalid_tensor(obs, cont, nxt, reward, info)
            if shaping_active_v426:
                from baselines_clean.cclr_env_context_v426 import build_env_reward_context
                from baselines_clean.reward_shaping_v426 import apply_reward_shaping_v426
                _wp_params = getattr(env.world, 'params', None)
                _ctx_v426 = build_env_reward_context(
                    reward, info, step_idx=step, horizon=args.horizon, num_agents=6,
                    theta_f_s=float(getattr(_wp_params, 'blackout_theta_f_s', 30.0)),
                    dt_s=float(getattr(_wp_params, 'dt_s', 1.0)),
                    capture=blackout_capture,
                )
                reward, _ = apply_reward_shaping_v426(
                    _ctx_v426, w_aoi=w_aoi_v426, llm_reward_fn=llm_reward_fn,
                )
                invalid_transition_acc = invalid_transition_acc | (~torch.isfinite(reward).all())
            if bool(getattr(args, 'strict_host_checks', False)) and bool(invalid_transition_acc.item()):
                raise RuntimeError('Invalid training transition: MAC overflow or '
                    'non-finite observation/action/reward; stopped before replay and learning.')
            diag_mask = stagger_active_diag_mask(
                step, num_envs=args.num_envs, horizon=args.horizon,
                phases=stagger_phases, device=done.device,
            )
            hook.observe(info, env_mask=diag_mask)
            health.observe(model.adapter.get_alive_mask(obs), hook.rollout.values)
            tp, unc = capture.snapshot_tensors()
            fig.observe(step, reward, done, info, tp, unc, capture.network_snapshot_tensor(),
                        step_diag=hook.rollout.step_values(info))
            stagger_mask = stagger_reset_mask(
                step, num_envs=args.num_envs, horizon=args.horizon,
                phases=stagger_phases, done=done,
            )
            replay_trunc = (
                (trunc.to(torch.bool) | stagger_mask).to(trunc.dtype)
                if stagger_mask is not None else trunc
            )
            if args.algo == 'mappo':
                last_ppo, ppo_inc = mappo_record_and_maybe_update_v426(
                    model, replay, obs=obs, u_cont=u_cont, cont=cont, disc=disc,
                    old_log_prob=old_lp, values=val_step, nxt=nxt, reward=reward,
                    terminated=term, truncated=replay_trunc,
                )
            else:
                replay.add_step(obs=obs, act_cont=cont, act_disc=disc, reward=reward,
                                next_obs=nxt, terminated=term, truncated=replay_trunc)
            obs = info['reset_obs']; completed_delta.add_(done.sum(dtype=torch.int64))
            if stagger_mask is not None:
                obs = apply_stagger_reset_v425(env, obs, stagger_mask, fig=fig, rollout=hook.rollout)
            reward_sum += reward.mean(); window_steps += 1
            if args.algo == 'mappo':
                if last_ppo is not None:
                    last = last_ppo
                    invalid_learner_acc = invalid_learner_acc | (~torch.stack(list(last.values())).isfinite().all())
                    hook.update(last); updates += ppo_inc
            elif step > args.warmup_outer_steps and len(replay) >= args.batch_size:
                for _ in range(args.utd):
                    last = model.update(replay.sample(args.batch_size))
                    invalid_learner_acc = invalid_learner_acc | (~torch.stack(list(last.values())).isfinite().all())
                    hook.update(last); updates += 1
            stop_now = bool(stopped[0])
            sync_now = (
                (step % args.log_interval == 0)
                or (max_outer is not None and step >= max_outer)
                or (actor_stride > 0 and step % actor_stride == 0)
                or (ckpt_every > 0 and step % ckpt_every == 0)
                or stop_now
            )
            if sync_now:
                tr_bad, lr_bad, ep_inc = torch.stack([
                    invalid_transition_acc.to(torch.int64),
                    invalid_learner_acc.to(torch.int64),
                    completed_delta,
                ]).tolist()
                completed += int(ep_inc)
                completed_delta.zero_()
                if tr_bad:
                    raise RuntimeError('Invalid training transition: MAC overflow or '
                        'non-finite observation/action/reward; stopped before replay and learning.')
                if lr_bad:
                    raise RuntimeError('Nonfinite V424 learner metrics')
            captured = banks.capture_periodic(model, step=step, updates=updates, completed_episodes=completed)
            if captured and async_eval is not None and not stopped[0]:
                async_eval.maybe_poll_and_dispatch(banks.actor_bank.manifest)
            last_step = step
            reached_target = (
                (max_outer is not None and step >= max_outer)
                or (target_eps is not None and completed >= target_eps)
            )
            if step % args.log_interval == 0 or reached_target or stop_now:
                if async_eval is not None:
                    async_eval.poll()
                window = fig.flush(step)
                banks.consider_window(model, step=step, updates=updates, window=window)
                hook.update(health.snapshot(model, obs))
                diagnostics = hook.finish_window(torch.stack(hook.extra_tensors()).detach().cpu().tolist())
                elapsed = max(1.e-9, time.monotonic() - tick)
                hook.publish_training(window, step=step,
                    critic=diagnostics.get('critic_loss'), actor=diagnostics.get('actor_loss'),
                    reward=float(reward_sum)/window_steps, sps=window_steps*args.num_envs/elapsed,
                    updates=updates, diagnostics=diagnostics)
                reward_sum.zero_(); window_steps=0; tick=time.monotonic()
                print(json.dumps(dict(step=step, updates=updates,
                    completed_episodes=completed, target_episodes=target_eps,
                    reduced_smoke=cli.profile == 'smoke')), flush=True)
            if ckpt_every > 0 and step % ckpt_every == 0 and not reached_target and not stop_now:
                save_full_checkpoint(root/'session.pt', args=args, agent=model, replay=replay,
                    env=env, obs=obs, step=step, total_updates=updates, seed=args.seed,
                    device=device, last_eval=None, best_eval_return=-float('inf'),
                    training_fig10_state=fig.state_dict(), training_top20_state=banks.full_checkpoint_state())
                model.save(root/'learner.pt')
                if getattr(args, 'hf_log_repo', None) and getattr(args, 'hf_sync_artifacts', False):
                    if async_eval is not None:
                        async_eval.poll()
                    if hook.archiver is not None:
                        hook.archiver.process(force=True)
                    from baselines_clean.hf_artifact_sync_v425 import upload_run_artifacts_v425
                    upload_run_artifacts_v425(root, repo_id=args.hf_log_repo,
                        prefix=getattr(args, 'hf_run_prefix', None),
                        visibility=args.hf_log_visibility, include_session=True, step=step, run_name=logical_run)
            if stop_now or reached_target:
                break
        ep_rem = int(completed_delta.item())
        if ep_rem:
            completed += ep_rem
            completed_delta.zero_()
        interrupted = bool(stopped[0]) and not reached_target
        if not interrupted:
            banks.finalize(model, step=last_step, updates=updates, completed_episodes=completed)
            if async_eval is not None:
                async_eval.maybe_poll_and_dispatch(banks.actor_bank.manifest, flush=True)
        if async_eval is not None:
            async_eval.finish(wait=not interrupted)
        if args.save_full_checkpoint or interrupted:
            save_full_checkpoint(root/'session.pt', args=args, agent=model, replay=replay,
                env=env, obs=obs, step=last_step, total_updates=updates, seed=args.seed,
                device=device, last_eval=None, best_eval_return=-float('inf'),
                training_fig10_state=fig.state_dict(), training_top20_state=banks.full_checkpoint_state())
        model.save(root/'learner.pt')
        report = dict(schema='V424_TRAIN_RESULT_1', total_updates=updates,
            vector_step=last_step, completed_episodes=completed, interrupted=interrupted,
            reduced_smoke=cli.profile == 'smoke', boundary_mode='hard', ds_fusion_mode='zhang_max',
            training_stagger_phases=stagger_phases,
            w_aoi_v426=w_aoi_v426,
            llm_reward_fn=(str(llm_reward_path) if llm_reward_path is not None else None),
            requested_replay_capacity=args.replay_capacity,
            allocated_replay_capacity=args.num_envs*args.replay_steps_per_env,
            evaluation_performed=False, test_performed=False)
        _atomic_json(root/('interrupted_v424.json' if interrupted else 'complete_v424.json'), report)
        if getattr(args, 'hf_log_repo', None) and getattr(args, 'hf_sync_artifacts', False):
            if hook.reporter is not None:
                hook.reporter.close()
            if hook.archiver is not None:
                hook.archiver.process(force=True)
            from baselines_clean.hf_artifact_sync_v425 import (
                upload_run_artifacts_v425, cleanup_synced_local_artifacts_v425,
            )
            upload_run_artifacts_v425(root, repo_id=args.hf_log_repo,
                prefix=getattr(args, 'hf_run_prefix', None),
                visibility=args.hf_log_visibility,
                include_session=bool(args.save_full_checkpoint or interrupted),
                step=last_step, run_name=logical_run)
            if getattr(args, 'cleanup_after_hf_sync', False):
                cleanup_synced_local_artifacts_v425(root, keep_session=False)
        return report
    finally:
        if hf_stage_dir is not None and hf_stage_dir.exists():
            import shutil as _shutil
            _shutil.rmtree(hf_stage_dir, ignore_errors=True)
        try:
            if async_eval is not None:
                async_eval.close()
        finally:
            try:
                signal.signal(signal.SIGTERM, previous_handler)
            finally:
                try:
                    if hook is not None:
                        try:
                            hook.close()
                        finally:
                            if getattr(env, '_training_diagnostic_hook_v421', None) is hook:
                                del env._training_diagnostic_hook_v421
                finally:
                    try:
                        if blackout_capture is not None:
                            blackout_capture.uninstall()
                        if capture is not None:
                            capture.uninstall()
                    finally:
                        close_world_v424(env)
