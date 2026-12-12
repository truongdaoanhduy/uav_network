"""Clean, canonical, strict-FP32, zero-sync MARL baselines, SOTA variants, and GPU ring replay."""

from .fast_matd3_simbav2_fp32 import (
    FastMATD3SimbaV2Config,
    FastMATD3SimbaV2FP32,
    c51_categorical_projection,
)
from .flash_masac_dist_fp32 import (
    FlashMASACDistConfig,
    FlashMASACDistFP32,
    c51_soft_bellman_projection,
    hl_gauss_target_probs,
    radial_tanh_xy,
)
from .gpu_ring_replay_1m_fp32 import GpuRingReplayFP32, estimate_vram_bytes
from .masac_benchmarl_fp32 import (
    BranchlessMaskedAdamFP32,
    CanonicalMASACFP32,
    MASACConfig,
    radial_tanh_squash_and_log_det,
)
from .matd3_benchmarl_fp32 import (
    CanonicalMATD3FP32,
    MATD3Config,
    Neighbor82ActionAdapter,
    masked_st_gumbel_softmax,
)
from .normalization_fp32 import (
    EmpiricalObsNormalizerFP32,
    ReturnScaledRewardNormalizerFP32,
)
from .zero_drift_adam_fp32 import ZeroDriftMaskedAdamFP32

__all__ = [
    "GpuRingReplayFP32",
    "estimate_vram_bytes",
    "CanonicalMATD3FP32",
    "MATD3Config",
    "Neighbor82ActionAdapter",
    "masked_st_gumbel_softmax",
    "CanonicalMASACFP32",
    "MASACConfig",
    "BranchlessMaskedAdamFP32",
    "radial_tanh_squash_and_log_det",
    "ZeroDriftMaskedAdamFP32",
    "EmpiricalObsNormalizerFP32",
    "ReturnScaledRewardNormalizerFP32",
    "FastMATD3SimbaV2FP32",
    "FastMATD3SimbaV2Config",
    "c51_categorical_projection",
    "FlashMASACDistFP32",
    "FlashMASACDistConfig",
    "radial_tanh_xy",
    "c51_soft_bellman_projection",
    "hl_gauss_target_probs",
]
