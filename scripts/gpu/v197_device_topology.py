"""V197 opt-in device selection: preserve V196 two-GPU default."""
from __future__ import annotations


def resolve_gpu_topology(mode: str="auto", *, gpu_count: int | None=None) -> dict:
    if mode not in ("auto", "single", "dual"):
        raise ValueError(f"Unknown GPU mode: {mode}")
    if gpu_count is None:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required")
        gpu_count=torch.cuda.device_count()
    if gpu_count<1:
        raise RuntimeError("CUDA GPU required")
    selected=("dual" if gpu_count>=2 else "single") if mode=="auto" else mode
    if selected=="dual" and gpu_count<2:
        raise RuntimeError("Dual-GPU requested but only one device exists")
    return dict(gpu_mode=selected,world_device="cuda:0",learner_device=("cuda:1" if selected=="dual" else "cuda:0"),replay_device=("cuda:1" if selected=="dual" else "cuda:0"))
