"""V196 opt-in replay/optimizer plumbing, extracted to preserve 500-line frozen runner."""
from __future__ import annotations


def replay_budget(args,capacity:int,obs_dim:int):
    if not getattr(args,'fast_t4_profile',False):
        from scripts.gpu.v183_disk_mmap_replay import replay_budget_for_backend
        return replay_budget_for_backend(args,capacity,obs_dim)
    import torch
    from scripts.gpu.v196_cuda_compact_replay import compact_bytes
    dtype='fp32' if args.replay_backend=='cuda_compact_fp32' else 'fp16'
    required=compact_bytes(capacity,args.envs,obs_dim,obs_storage_dtype=dtype)
    free,total=torch.cuda.mem_get_info(torch.device(args.learner_device))
    reserve=int((5.5 if str(args.learner_device)=="cuda:0" else 4.0)*1024**3)
    if free<required+reserve:
        raise MemoryError(f'V197 {args.learner_device} replay needs {required/2**30:.2f} GiB + {reserve/2**30:.1f} GiB reserve; free {free/2**30:.2f} GiB')
    return dict(backend=args.replay_backend,capacity=capacity,allocated_bytes=required,
                gpu_free_before_bytes=free,gpu_total_bytes=total,reserved_bytes=reserve,
                storage_quantization=('none_full_FP32' if dtype=='fp32' else 'FP16_observations; FP32_actions_rewards'),
                terminal_next_obs='sparse_exact_'+dtype+'_pre_reset')


def select_shared_actor(args):
    if getattr(args,'v200_flex_baseline',False) and getattr(args,'batched_critics',False):
        from scripts.gpu.v200_shared_bmm_vanilla import SharedActorBMMVanillaMATD3,SharedActorBMMVanillaMASAC
        return SharedActorBMMVanillaMATD3 if args.algorithm=='matd3' else SharedActorBMMVanillaMASAC
    if getattr(args,'batched_critics',False):
        from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC
        return SharedActorBatchedCriticMATD3 if args.algorithm=='matd3' else SharedActorBatchedCriticMASAC
    from scripts.gpu.v192_shared_actor import SharedActorMATD3,SharedActorMASAC
    return SharedActorMATD3 if args.algorithm=='matd3' else SharedActorMASAC


def source_for_shared_actor(args):
    if getattr(args,'v200_flex_baseline',False) and getattr(args,'batched_critics',False):
        return 'scripts/gpu/v200_shared_bmm_vanilla.py'
    return 'scripts/gpu/v196_batched_critics.py' if getattr(args,'batched_critics',False) else 'scripts/gpu/v192_shared_actor.py'


def create_replay(args,capacity:int,obs_dim:int,state_dim:int,learner):
    import torch
    if getattr(args,'fast_t4_profile',False):
        from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
        dtype='fp32' if args.replay_backend=='cuda_compact_fp32' else 'fp16'
        replay=CudaCompactReplay(capacity,(6,obs_dim),state_dim,
                                 seed=args.seed,device=args.learner_device,envs=args.envs,
                                 obs_storage_dtype=dtype)
        if replay.capacity!=capacity or any(v.device!=torch.device(args.learner_device) for v in replay.data.values()):
            raise RuntimeError('V197 replay not entirely resident on learner device')
        info={'v141_replay_location':str(args.learner_device),
              'v196_fast_t4_profile':True,
              'v196_replay_dtype':('FP32 observation / FP32 sampled tensor'
                                   if dtype=='fp32' else 'FP16 observation / FP32 sampled tensor')}
    else:
        from scripts.gpu.v183_disk_mmap_replay import make_replay_for_backend
        replay=make_replay_for_backend(args,capacity,obs_dim,state_dim)
        if replay.capacity!=500000 or any(v.device.type!='cpu' for v in replay.data.values()):
            raise RuntimeError('V141 CPU-only replay storage invariant failed')
        info={'v141_replay_location': 'cpu' if args.replay_backend=='cpu_ram' else 'cpu_disk_mmap'}
    if getattr(args,'fused_adam',False):
        from scripts.gpu.v196_fused_optimizer import enable_fused_adam
        info['v196_fused_adam_optimizers']=enable_fused_adam(learner)
    if getattr(args,'amp_fp16',False):
        info['v196_amp_fp16_enabled']=learner.enable_amp_fp16()
        learner._v198_forensics_prior_scale=float(learner._v196_grad_scaler.get_scale())
    if getattr(args,'amp_bf16',False):
        info['v197_amp_bf16_enabled']=learner.enable_amp_bf16()
    return replay,info


def select_canonical_independent(args):
    from uav_network.algorithms.baselines.canonical_continuous import (
        CanonicalContinuousMATD3, CanonicalContinuousMASAC)
    if getattr(args,"v213_matd3_pre_tanh_reg",False):
        from scripts.gpu.v213_ackermann_preg_ablation import AckermannPRegMATD3
        return AckermannPRegMATD3
    if getattr(args,'independent_bmm',False):
        from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3, IndependentBMMMASAC
        return IndependentBMMMATD3 if args.algorithm=='matd3' else IndependentBMMMASAC
    return CanonicalContinuousMATD3 if args.algorithm=='matd3' else CanonicalContinuousMASAC
