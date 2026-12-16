"""Compatibility FP32 training runner; components extracted in V414."""
from baselines_clean.fast_train_components_v414 import *
from baselines_clean.transition_validation_v415 import validate_training_transition
from baselines_clean.unified_e2e_agents_v414 import sample_uniform_warmup_actions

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
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    if device.type=='cuda' and bool(args.use_warp_world):
        from audit.track3.t4_fp32_memory_preflight_v395 import (
            estimate_track3_fp32,require_free_vram)
        if (args.disc_dim!=8 or args.cont_dim not in (4,5) or
                args.obs_dim not in ((90,) if args.cont_dim==4 else (91,92))):
            raise ValueError('Production Neighbor82 expects obs90/cont4 or obs91/92/cont5 with disc8')
        estimate=estimate_track3_fp32(envs=args.num_envs,T=args.replay_steps_per_env,
            batch=args.batch_size,obs_dim=args.obs_dim,cont_dim=args.cont_dim,q_cap=200)
        preflight=require_free_vram(estimate,str(device))
        print('[VRAM preflight, NECESSARY not proof of fit]',preflight,flush=True)
    env = _make_env(
        use_warp=bool(args.use_warp_world),
        num_envs=int(args.num_envs),
        obs_dim=int(args.obs_dim),
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        horizon=int(args.horizon),
        device=device,
        seed=int(seed),
    )
    obs_dim = int(env.obs_dim)

    replay = build_replay_buffer(
        num_envs=int(args.num_envs),
        steps_per_env=int(args.replay_steps_per_env),
        num_agents=NUM_AGENTS_DEFAULT,
        obs_dim=obs_dim,
        cont_dim=int(args.cont_dim),
        disc_dim=int(args.disc_dim),
        device=device,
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
    )

    # Optional torch.compile(mode="reduce-overhead") + CUDA Graph step marker.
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

    # Optional async eval worker on GPU 1 (Mode B) or inline eval env on GPU 0.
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
        eval_proc = ctx.Process(
            target=_async_eval_worker,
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
        )

    # Warmup + main zero-sync training loop.
    obs = env.reset(seed=int(seed))
    outer_steps = int(args.outer_steps)
    warmup_outer = int(args.warmup_outer_steps)
    utd = int(args.utd)
    log_interval = max(1, int(args.log_interval))

    # GPU-resident telemetry accumulators (zero per-step .item() calls).
    acc_reward = torch.zeros((), dtype=torch.float32, device=device)
    acc_critic_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_actor_loss = torch.zeros((), dtype=torch.float32, device=device)
    acc_invalid = torch.zeros((),dtype=torch.bool,device=device)
    acc_updates = 0
    total_updates = 0
    last_eval: Optional[Dict[str, float]] = None

    t_start = time.perf_counter()
    t_log = t_start

    try:
        for step in range(1, outer_steps + 1):
            if step <= warmup_outer:
                cont, disc = sample_uniform_warmup_actions(obs,agent.adapter,int(args.disc_dim),
                    xy_geometry=agent.xy_geometry)
            else:
                cont, disc = agent_act(agent, obs, deterministic=False)
            next_obs, reward, terminated, truncated, done, info = env.step(cont, disc)
            validate_training_transition(obs, cont, next_obs, reward, info)
            replay_add_batch(replay, obs, next_obs, cont, disc, reward, terminated, truncated, done)
            # Device-only health flag; GPU host inspection once at log boundary.
            acc_invalid |= ((info['overflow']!=0).any() | (~torch.isfinite(reward)).any())
            obs = info["reset_obs"]
            acc_reward.add_(reward.mean())

            if step >= warmup_outer and len(replay) >= int(args.batch_size):
                for _ in range(utd):
                    metrics = update_step()
                    total_updates += 1
                    acc_updates += 1
                    if isinstance(metrics, dict):
                        c_l = metrics.get("critic_loss")
                        a_l = metrics.get("actor_loss")
                        if isinstance(c_l, torch.Tensor):
                            acc_critic_loss.add_(c_l.detach())
                        if isinstance(a_l, torch.Tensor):
                            acc_actor_loss.add_(a_l.detach())

            # Periodic single-point telemetry sync.
            if step % log_interval == 0 or step == outer_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-9)
                denom_u = float(max(1, acc_updates))
                vals = torch.stack(
                    [
                        acc_reward / float(log_interval if step % log_interval == 0 else (step % log_interval)),
                        acc_critic_loss / denom_u,
                        acc_actor_loss / denom_u,
                        acc_invalid.to(torch.float32),
                    ]
                ).cpu().tolist()
                if vals[3]!=0.0:
                    raise RuntimeError('Invalid GPU Warp episode: MAC overflow or nonfinite reward; refuse training result')
                acc_invalid.zero_()
                acc_reward.zero_()
                acc_critic_loss.zero_()
                acc_actor_loss.zero_()
                acc_updates = 0
                window_steps = log_interval if step % log_interval == 0 else step % log_interval
                sps = (window_steps * int(args.num_envs)) / dt
                print(
                    f"[{args.algo.upper()} | {device} | seed={seed}] "
                    f"step={step}/{outer_steps} env_steps={step * args.num_envs:,} "
                    f"updates={total_updates:,} sps={sps:,.0f} "
                    f"rew={vals[0]:.4f} q_loss={vals[1]:.4f} pi_loss={vals[2]:.4f}",
                    flush=True,
                )
                t_log = now

            # Evaluation hook (inline or non-blocking async push to GPU 1).
            if int(args.eval_interval) > 0 and step % int(args.eval_interval) == 0:
                if weight_q is not None:
                    try:
                        weight_q.put_nowait((step, extract_actor_weights_cpu(agent)))
                    except queue.Full:
                        pass
                elif eval_env is not None:
                    last_eval = evaluate_vectorized(
                        agent, eval_env, horizon=int(args.eval_horizon), seed=int(seed) + 10_000
                    )
                    print(
                        f"  [EVAL inline step={step}] ret={last_eval['eval_return_mean']:.3f} "
                        f"+/-{last_eval['eval_return_std']:.3f} len={last_eval['eval_ep_len_mean']:.1f} "
                        f"sps={last_eval['eval_sps']:,.0f} ({last_eval['eval_wall_s']:.2f}s)",
                        flush=True,
                    )

            # Drain any completed async eval results from GPU 1 without blocking.
            if result_q is not None:
                while True:
                    try:
                        last_eval = result_q.get_nowait()
                        print(
                            f"  [EVAL async@{int(last_eval['train_outer_step'])}] "
                            f"ret={last_eval['eval_return_mean']:.3f} "
                            f"+/-{last_eval['eval_return_std']:.3f} "
                            f"sps={last_eval['eval_sps']:,.0f} ({last_eval['eval_wall_s']:.2f}s)",
                            flush=True,
                        )
                    except queue.Empty:
                        break
    finally:
        if weight_q is not None and eval_proc is not None:
            weight_q.put(None)
            eval_proc.join(timeout=60)
            if result_q is not None:
                while True:
                    try:
                        last_eval = result_q.get_nowait()
                    except queue.Empty:
                        break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = max(time.perf_counter() - t_start, 1e-9)
    total_env_steps = outer_steps * int(args.num_envs)
    if args.checkpoint_dir is not None:
        out=Path(args.checkpoint_dir)
        out.mkdir(parents=True,exist_ok=True)
        tag=f'{args.algo}_seed{seed}_E{args.num_envs}_T{args.replay_steps_per_env}_{device.type}'
        model_file=out/f'{tag}_policy_optimizer.pt'
        if model_file.exists():raise FileExistsError(f'Refuse overwrite: {model_file}')
        agent.save(model_file)
        meta=dict(schema='V394_TRACK3_POLICY_ONLY',algo=args.algo,seed=seed,
                  device=str(device),replay_not_saved=True,world_not_saved=True,
                  exact_resume_supported=False,experimental_gpu_unverified=(device.type=='cuda'),
                  envs=args.num_envs,replay_T=args.replay_steps_per_env,batch=args.batch_size,
                  completed_outer_steps=outer_steps,completed_updates=total_updates,
                  source_mode=('real_neighbor82' if args.use_warp_world else 'synthetic_self_test'))
        (out/f'{tag}_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    return RunSummary(
        algo=args.algo,
        mode=args.mode,
        device=str(device),
        seed=int(seed),
        share_param=bool(args.share_param),
        num_envs=int(args.num_envs),
        outer_steps=outer_steps,
        total_env_steps=total_env_steps,
        total_updates=total_updates,
        wall_s=wall_s,
        env_sps=total_env_steps / wall_s,
        last_eval=last_eval,
    )


# ---------------------------------------------------------------------------
# Mode A Launcher: 2 Independent OS Processes Pinned to cuda:0 and cuda:1
# ---------------------------------------------------------------------------
def launch_dual_seed_mode(args: argparse.Namespace) -> int:
    """Spawn 2 isolated OS processes (CUDA_VISIBLE_DEVICES=0 and 1, 0 PCIe sync)."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"--mode dual_seed requires >=2 CUDA GPUs, found {torch.cuda.device_count() if torch.cuda.is_available() else 0}."
        )

    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--algo",
        args.algo,
        "--share-param" if args.share_param else "--independent-param",
        "--num-envs",
        str(args.num_envs),
        "--replay-steps-per-env",
        str(args.replay_steps_per_env),
        "--batch-size",
        str(args.batch_size),
        "--utd",
        str(args.utd),
        "--outer-steps",
        str(args.outer_steps),
        "--warmup-outer-steps",
        str(args.warmup_outer_steps),
        "--horizon",
        str(args.horizon),
        "--obs-dim",
        str(args.obs_dim),
        "--cont-dim",
        str(args.cont_dim),
        "--disc-dim",
        str(args.disc_dim),
        "--eval-envs",
        str(args.eval_envs),
        "--eval-interval",
        str(args.eval_interval),
        "--eval-horizon",
        str(args.eval_horizon),
        "--log-interval",
        str(args.log_interval),
        "--mode",
        "single_gpu",
        "--device",
        "cuda:0",
    ]
    if args.compile:
        base_cmd.append("--compile")
    if args.checkpoint_dir is not None:
        base_cmd.extend(['--checkpoint-dir',str(args.checkpoint_dir)])
    if args.use_warp_world:
        base_cmd.append("--use-warp-world")

    seeds = [int(args.seed), int(args.seed2)]
    procs = []
    for gpu_idx, seed in enumerate(seeds):
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        cmd = base_cmd + ["--seed", str(seed)]
        print(f"[Mode A dual_seed] Launching GPU {gpu_idx} (seed={seed})", flush=True)
        procs.append(subprocess.Popen(cmd, env=env_vars))

    rcs = [p.wait() for p in procs]
    return 0 if all(rc == 0 for rc in rcs) else 1


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kaggle 2xT4 FP32 Neighbor82 training (CUDA parity/profiling pending)"
    )
    p.add_argument("--algo", choices=("matd3", "masac"), default="matd3")
    param_grp = p.add_mutually_exclusive_group()
    param_grp.add_argument("--share-param", dest="share_param", action="store_true", default=True)
    param_grp.add_argument("--independent-param", dest="share_param", action="store_false")

    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--replay-steps-per-env", type=int, default=977)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--utd", type=int, default=2)
    p.add_argument("--outer-steps", type=int, default=200)
    p.add_argument("--warmup-outer-steps", type=int, default=4)
    p.add_argument("--horizon", type=int, default=1000)
    p.add_argument("--obs-dim", type=int, default=91)
    p.add_argument("--cont-dim", type=int, default=5)
    p.add_argument("--disc-dim", type=int, default=8)

    p.add_argument("--eval-envs", type=int, default=256)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--eval-horizon", type=int, default=200)
    p.add_argument("--log-interval", type=int, default=25)

    p.add_argument(
        "--mode",
        choices=("dual_seed", "train_plus_async_eval", "single_gpu"),
        default="dual_seed",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-device", type=str, default="cuda:1")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--seed2", type=int, default=45)
    p.add_argument("--compile", action="store_true", help="Experimental torch.compile; CUDA graph not tested on T4.")
    p.add_argument('--checkpoint-dir',type=Path,default=None,
        help='Write model + optimizer only at successful end (no replay/world exact resume).')
    world_group=p.add_mutually_exclusive_group()
    world_group.add_argument("--use-warp-world",dest="use_warp_world",action="store_true",default=True,
        help="Use real V394 Neighbor82 Warp simulator (production default).")
    world_group.add_argument("--synthetic-self-test",dest="use_warp_world",action="store_false",
        help="Synthetic environment for correctness smoke ONLY; never research training.")
    p.add_argument("--self-test", action="store_true", help="Run fast smoke benchmark using SyntheticNeighbor82Env.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        args.use_warp_world = False
        if not torch.cuda.is_available():
            args.mode = "single_gpu"
            args.device = "cpu"
            args.num_envs = min(args.num_envs, 64)
            args.replay_steps_per_env = min(args.replay_steps_per_env, 32)
            args.batch_size = min(args.batch_size, 128)
            args.eval_envs = min(args.eval_envs, 32)
        args.outer_steps = min(args.outer_steps, 12)
        args.warmup_outer_steps = min(args.warmup_outer_steps, 2)
        args.eval_interval = min(args.eval_interval, 6)
        args.eval_horizon = min(args.eval_horizon, 24)
        args.horizon = min(args.horizon, 40)
        args.log_interval = min(args.log_interval, 4)

    if not args.use_warp_world and not args.self_test:
        parser.error('Synthetic environment requires --self-test; cannot report research training results')
    if args.mode == "dual_seed":
        return launch_dual_seed_mode(args)

    async_dev = args.eval_device if args.mode == "train_plus_async_eval" else None
    if async_dev is not None and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
        raise RuntimeError("--mode train_plus_async_eval requires >=2 CUDA GPUs.")

    summary = run_training_process(args, train_device_str=args.device, seed=args.seed, async_eval_device_str=async_dev)
    print(json.dumps(summary.__dict__, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
