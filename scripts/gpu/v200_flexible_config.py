"""V200 optional *experimental* budget sweep; V199 strict profile is untouched.

Only operational parameters change, not V157 physics or canonical loss.
R is rows of joint six-UAV transitions, NOT a guaranteed episode-history length.
"""
from __future__ import annotations

ALLOWED_ENVS=(256,512,1024,2048)
ALLOWED_BATCH=(1024,2048,4096)
ALLOWED_UPDATES=(1,2,4,8)
ALLOWED_REPLAY=(262144,524288,655360,1024000)
ALLOWED_SNAPSHOT_STRIDE=(100,250,500,1000,2000,4000,8000)


def validate_budget(*,envs:int,batch_size:int,updates_per_step:int,
                    episodes:int,replay_capacity:int,learning_starts:int,
                    snapshot_stride:int):
    if (envs not in ALLOWED_ENVS or batch_size not in ALLOWED_BATCH
        or updates_per_step not in ALLOWED_UPDATES or episodes not in (11000,20000)
        or replay_capacity not in ALLOWED_REPLAY
        or snapshot_stride not in ALLOWED_SNAPSHOT_STRIDE):
        raise ValueError('V200 pilot sweep allows E=256/512/1024/2048 B=1024/2048/4096 U=1/2/4/8 '
                         'episodes=11000/20000 R=262144/524288/655360/1024000 bank stride=100/250/500/1000/2000/4000/8000')
    if replay_capacity%envs or replay_capacity<2*envs:
        raise ValueError('GPU replay capacity must align with the number of vector environments')
    if learning_starts < max(batch_size,envs) or learning_starts>replay_capacity:
        raise ValueError('Learning starts must be between max(B,E) and R')
    return dict(envs=envs,batch_size=batch_size,updates_per_step=updates_per_step,
                episodes=episodes,replay_capacity=replay_capacity,
                learning_starts=learning_starts,snapshot_stride=snapshot_stride,
                replay_vector_steps=replay_capacity//envs,
                replay_horizon_fraction=round(replay_capacity/envs/1000,4),
                updates_per_transition=updates_per_step/envs,
                samples_per_transition=updates_per_step*batch_size/envs)


def actor_snapshot_count_bound(vector_steps:int,stride:int)->int:
    """Step0 + grid snapshots + final if off-grid, conservative count."""
    if vector_steps<1 or stride<1:
        raise ValueError('Positive vector steps/stride required')
    return vector_steps//stride+3


def validate_launcher(*,args,f,parser):
    try:
        validate_budget(envs=args.envs,batch_size=args.batch_size,
            updates_per_step=f.v200_updates_per_step,episodes=args.episodes,
            replay_capacity=f.v200_replay_capacity or (524288 if f.v197_vast_1gpu else 1024000),
            learning_starts=131072,snapshot_stride=f.v200_snapshot_stride)
    except ValueError as exc:parser.error(str(exc))
    if (args.eval_episodes!=1000 or args.validation_episodes!=f.v205_validation_episodes
        or args.log_interval!=100 or args.seed>2**31-1-200000
        or args.resume_state or args.checkpoint_interval
        or f.replay_backend not in ('cuda_compact_fp16','cuda_compact_fp32') or args.world_device!='cuda:0'
        or args.learner_device not in ('cuda:0','cuda:1')
        or f.v196_fused_adam or f.v196_amp_fp16 or f.v197_amp_bf16
        or f.fp32_matmul_precision!='highest'):
        parser.error('V200 pilot preserves explicitly selected paired Val50/Val100 and Test1000, CUDA routing and fresh actor-only run')
    args.replay_capacity=f.v200_replay_capacity or (524288 if f.v197_vast_1gpu else 1024000)
    args.updates_per_step=f.v200_updates_per_step


def actor_plan_metadata(args):
    """Move release metadata out of the 500-line launcher; no change to content."""
    return dict(
        actor_snapshot_every_vector_steps=int(getattr(args,"v200_snapshot_stride",100)),
        actor_snapshot_initial_step=0,
        actor_snapshot_last_step="actual_last_vector_step_even_if_off_grid",
        actor_snapshot_keep_all=True,
        actor_snapshot_kind="actor_only_not_resume",
        training_log_interval_vector_steps=100,
        actor_parameter_sharing="actor_all_6" if getattr(args,"parameter_sharing",False) else "independent_6",
        shared_parameter_optimizer_steps_per_update=1 if getattr(args,"parameter_sharing",False) else 6,
        raw_first_observability=bool(getattr(args,"episode_observability",False)),
        raw_first_streams=["episodes","reward","optimizer","progress","validation","test"],
        raw_first_rebuild_script="scripts/gpu/v191_rebuild_all_plots.py",
        raw_first_policy="HF original JSONL ZIPs are primary; W&B and window views are derived",
        post_training=dict(validation_episodes_per_checkpoint=int(args.validation_episodes),
            validation_seed=args.seed+100000,comparison_paired=True,
            model_selection="highest_canonical_validation_rank_only",
            test_episodes_best_only=1000,test_seed=args.seed+200000,
            test_never_used_for_checkpoint_selection=True),
    )


def ensure_launcher_gpu_devices(flags,remain,canonical,parser):
    """Dry-plan dual cuda:1 without probing absent Kaggle card on 1GPU Vast.

    Physical dual-card verification remains in execute preflight.
    """
    if not flags.v196_fast_t4_profile:return remain,None
    if flags.gpu_mode=='dual':
        selected={'gpu_mode':'dual','learner_device':'cuda:1','world_device':'cuda:0'}
    else:
        from scripts.gpu.v197_device_topology import resolve_gpu_topology
        selected=resolve_gpu_topology(flags.gpu_mode)
    given=next((i for i,x in enumerate(remain) if x=='--learner-device'),None)
    supplied=(canonical.parse_args(remain).learner_device
              if given is not None or any(x.startswith('--learner-device=') for x in remain)
              else None)
    if supplied is not None and supplied!=selected['learner_device']:
        parser.error('Explicit --learner-device conflicts with --gpu-mode')
    if supplied is None:
        remain=['--learner-device',selected['learner_device'],*remain]
    return remain,selected
