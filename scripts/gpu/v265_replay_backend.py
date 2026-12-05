"""Optional exact-FP32 compact replay for the V255/V254 Kaggle T4x2 launcher."""
from __future__ import annotations


def validate_compact_backend(args, parser) -> None:
    if args.replay_backend != "cuda_compact_fp32":
        return
    if args.baseline_mode != "canonical_continuous" or args.replay_action_mode != "raw":
        parser.error("cuda_compact_fp32 requires canonical_continuous and raw replay only")
    if args.resume or args.checkpoint_interval or args.state_checkpoint:
        parser.error("cuda_compact_fp32 full-state checkpoint/resume not supported by this runner")
    if args.envs < 1 or args.replay_capacity % args.envs or args.replay_capacity < 2 * args.envs:
        parser.error("cuda_compact_fp32 replay capacity must be divisible by envs and >= 2*envs")
    if args.compact_final_capacity < args.envs:
        parser.error("compact-final-capacity must be at least envs")


def make_replay(args, hp, observation_dim: int, state_dim: int):
    from uav_network.algorithms.core.replay import TensorReplayBuffer

    if args.replay_backend == "tensor":
        return TensorReplayBuffer(
            hp.replay_capacity, (6, observation_dim), state_dim,
            device=args.learner_device, continuous_dim=2, seed=args.seed,
        )

    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay, compact_bytes
    import torch

    bytes_required = compact_bytes(
        hp.replay_capacity, args.envs, observation_dim,
        final_capacity=args.compact_final_capacity, obs_storage_dtype="fp32",
    )
    device = torch.device(args.learner_device)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        reserve = 4 * (1024**3)
        if bytes_required + reserve > free:
            raise MemoryError(
                f"Compact FP32 replay needs {bytes_required/2**30:.3f} GiB plus "
                f"4 GiB learner safety reserve on {device}; "
                f"free {free/2**30:.3f} GiB. GPUs cannot pool VRAM."
            )
    replay = CudaCompactReplay(
        hp.replay_capacity, (6, observation_dim), state_dim,
        envs=args.envs, final_capacity=args.compact_final_capacity,
        seed=args.seed, device=args.learner_device, continuous_dim=2,
        obs_storage_dtype="fp32",
    )
    if replay.allocated_bytes != bytes_required or replay.data["observation"].dtype != torch.float32:
        raise RuntimeError("Compact replay allocation/dtype contract violated")
    return replay
