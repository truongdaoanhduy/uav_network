"""V141 CPU-only FP32 replay for V140 MATD3/MASAC.

The entire persistent replay storage lives in host CPU RAM. GPU receives only
sampled minibatches. No fp16/bf16 quantization; terminal next observations are
always retained exactly, rather than reconstructed from a neighboring step.
"""
from __future__ import annotations

from scripts.gpu.v140_training_recipe import DerivedStateTensorReplay


class CPUOnlyReplay(DerivedStateTensorReplay):
    """Exact CPU-resident replay with explicit sampled-batch transfer to learner."""

    def __init__(self, capacity, observation_shape, state_dim, seed=44,
                 device="cpu", continuous_dim=2):
        if str(device) != "cpu":
            raise ValueError("V141 replay storage is CPU-only; CUDA replay is forbidden")
        super().__init__(capacity, observation_shape, state_dim,
                         seed=seed, device="cpu", continuous_dim=continuous_dim)
        self.storage_location = "cpu"
        if any(t.device.type != "cpu" for t in self.data.values()):
            raise RuntimeError("V141 non-CPU replay tensor unexpectedly allocated")

    def sample(self, batch_size, target_device="cpu"):
        import torch
        batch = super().sample(batch_size)
        dev = torch.device(target_device)
        if dev.type == "cpu":
            return batch
        if dev.type != "cuda":
            raise ValueError("V141 learner device must be cpu or cuda")
        if not torch.cuda.is_available():
            raise RuntimeError("V141 CUDA learner requested but CUDA is unavailable")

        # Pin only the selected minibatch, never the whole 1M-transition replay.
        # Do NOT transmit duplicated state or next_state; derive them on GPU.
        copied = {}
        for key in ("observation", "next_observation", "continuous",
                    "destination", "reward", "terminated"):
            pinned = batch[key].pin_memory()
            copied[key] = pinned.to(device=dev, non_blocking=True)
        copied["state"] = copied["observation"].reshape(batch_size, -1)
        copied["next_state"] = copied["next_observation"].reshape(batch_size, -1)
        return copied
