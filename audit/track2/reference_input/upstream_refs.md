# Verified Upstream Reference Patterns (BenchMARL, FastTD3, FlashSAC)

## 1. BenchMARL (`https://github.com/facebookresearch/BenchMARL`)
- **Algorithms**: `Maddpg` (`benchmarl/algorithms/maddpg.py`) and `Masac` (`benchmarl/algorithms/masac.py`) exist; **no native `MATD3`** in BenchMARL.
- **MADDPG**:
  - Decentralized actor (`centralised=False`): per-group MLP with `TanhDelta` (continuous) + `AdditiveGaussianModule` exploration noise.
  - Centralized critic (`centralised=True`): takes global state (or concatenated agent obs) + flattened joint actions `global_action`. Supports `share_param_critic=True/False`.
  - Loss: `DDPGLoss` (TD0 target with `gamma`, `SoftUpdate(tau)` or `HardUpdate`).
- **MASAC**:
  - Decentralized stochastic actor (`NormalParamExtractor` + `TanhNormal` for continuous; `Categorical`/`MaskedCategorical` for discrete).
  - Centralized twin Q-critic (`num_qvalue_nets=2`, `share_param_critic`), global state + flattened joint actions for continuous.
  - Loss: `SACLoss` with auto-tuned `log_alpha` (`target_entropy="auto"`, clamped `[min_alpha, max_alpha]`), `SoftUpdate(tau)`.
- **Canonical MATD3 = TD3 (Fujimoto et al., 2018) applied to BenchMARL MADDPG**:
  1. Twin centralized critics $Q_{\phi_1}(s, \mathbf{a}), Q_{\phi_2}(s, \mathbf{a})$ with clipped double-Q target:
     $y_i = r_i + \gamma (1 - d_{\text{term}}) \min_{j=1,2} Q_{\phi'_j}(s', \tilde{\mathbf{a}}')$.
  2. Target policy smoothing: $\tilde{a}'_k = \text{clip}(\mu_{\theta'_k}(o'_k) + \text{clip}(\epsilon, -c, c), a_{\min}, a_{\max})$, $\epsilon \sim \mathcal{N}(0, \sigma_{\text{policy}})$.
  3. Delayed actor & target updates (`policy_delay = 2`).
  4. Actor loss for agent $i$: $-\mathbb{E}[Q_{\phi_1}(s, (a_1, \dots, \mu_{\theta_i}(o_i), \dots, a_N))]$ (using current policy actions for agent $i$ — or all agents jointly in shared-parameter cooperative CTDE — while freezing critic gradients `requires_grad_(False)`).

## 2. FastTD3 (`https://github.com/younggyoseo/FastTD3`, arXiv:2505.22642)
- **GPU Replay (`SimpleReplayBuffer`)**:
  - Shape `(n_env, buffer_size_per_env, dim)` on CUDA. For `num_envs=1024`, `buffer_size_per_env=977` gives `1,000,448` transitions.
  - **`playground_mode` memory optimization**: when `critic_obs = [obs, privileged_obs]`, store ONLY `privileged_obs` (avoiding duplicating `obs` in VRAM!).
  - **Ring-buffer `next_obs` deduplication (bonus)**: when transitions are stored sequentially per env `(n_env, T, ...)`, `next_obs[e, t]` equals `obs[e, t+1]` except on reset steps!
- **Zero-Sync Optimizations**:
  - `soft_update`: `torch._foreach_mul_(tgt_ps, 1.0 - tau)` + `torch._foreach_add_(tgt_ps, src_ps, alpha=tau)`.
  - `optimizer.zero_grad(set_to_none=True)`.
  - Per-env exploration noise scales `[std_min, std_max]` updated via `torch.where(dones_view, new_scales, self.noise_scales)` with zero host sync.
  - `torch.compile(update_fn, mode="reduce-overhead")` + `torch.compiler.cudagraph_mark_step_begin()`.
  - Vectorized GPU `evaluate()`: runs `num_eval_envs` in parallel in 1 episode loop, zero `.item()` inside loop.
  - Multi-GPU (`train_multigpu.py`): independent parallel processes or DDP; on Kaggle 2×T4 (PCIe Gen3, no NVLink), independent parallel seeds or GPU0=train + GPU1=async eval avoids PCIe AllReduce overhead.

## 3. FlashSAC (`https://github.com/Holiday-Robot/FlashSAC`, arXiv:2604.04539)
- **GPU Replay (`TorchUniformBuffer`)**:
  - Pre-allocated flat CUDA tensors `(max_length, dim)` with contiguous slice writes `buf[idx:end_idx] = batch` (avoids scatter overhead).
  - Enforces `torch.float32` (`float64 -> float32`).
- **Fused & Low-Overhead Updates**:
  - `optim.Adam(..., fused=True)` on CUDA.
  - `critic.requires_grad_(False)` during actor update, then `requires_grad_(True)` (saves backward work & CUDA-graph safe).
  - Separates `terminated` (true terminal, masks bootstrap `1 - terminated`) from `truncated` (time-limit, still bootstraps!).
  - Batched `torch.cat([obs, next_obs], dim=0)` when applicable.
  - High throughput with `num_envs=1024`, `batch_size=2048`, `buffer_device='cuda:0'`.
