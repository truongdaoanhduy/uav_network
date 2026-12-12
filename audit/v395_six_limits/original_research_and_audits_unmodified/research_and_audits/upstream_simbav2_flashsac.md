# Verified Upstream Code Patterns: FastTD3 SimbaV2 & FlashSAC

## 1. FastTD3 + SimbaV2 (`younggyoseo/FastTD3/fast_td3/fast_td3_simbav2.py`)
- **Hyperspherical L2 Normalization (`l2normalize`)**: keeps activations on the unit hypersphere (`x / (||x||_2 + 1e-8)`), eliminating feature rank collapse and Q-value explosion in off-policy RL.
- **`HyperEmbedder`**: appends `c_shift=3.0` constant axis, L2-normalizes, orthogonal bias-free linear (`HyperDense`), learnable `Scaler`, L2-normalizes.
- **`HyperLERPBlock`**: residual linear interpolation `x = l2normalize(residual + alpha_scaler(HyperMLP(x) - residual))` with `expansion=4`.
- **Distributional C51 Critic (`HyperCategoricalValue` + `projection`)**: predicts categorical distribution over `num_atoms=101` atoms `[v_min, v_max]` with cross-entropy TD loss (far smoother gradients & much lower variance than MSE on noisy/sparse UAV rewards!).
- **Empirical Observation Normalization (`EmpiricalNormalization`)**: running Welford/Chan mean & std on GPU, `eps=1e-2`, zero host syncs.
- **Return-Scaled Reward Normalization (`RewardNormalizer`)**: tracks discounted return $G_t = \gamma(1-d)G_{t-1} + r_t$, scales rewards by `1 / max(std(G) + eps, max(|G|) / g_max)` so Q-values stay inside `[-g_max, g_max]`.
- **Per-env Mixed Exploration Noise Scales**: `[std_min=0.05, std_max=0.8]` per parallel env, resampled only on `done` via `torch.where`.

## 2. FlashSAC (`Holiday-Robot/FlashSAC/flash_rl/agents/flashSAC/network.py` & `reward_normalization.py`)
- **`FlashSACActor` / `FlashSACDoubleCritic`**: `FlashSACEmbedder` -> `FlashSACBlock` residual blocks -> `UnitRMSNorm` -> `NormalTanhPolicy` / `EnsembleCategoricalValue` (batched `(num_qs, B, dim)` twin critics!).
- **Weight Normalization** (`actor.normalize_parameters()`, `critic.normalize_parameters()`) after each optimizer step prevents weight norm explosion at high batch/UTD.
- **Compiled `RewardNormalizer`**: `@torch.compile` on `_update_reward_stats`, `_scale_reward`, `_update_mean_var_count_from_moments` using `terminated | truncated` for return reset, while critic TD target uses `terminated` ONLY!
- **Fused Adam (`fused=True` on CUDA)** + `critic.requires_grad_(False)` during actor backward + `torch._foreach_*` EMA.
