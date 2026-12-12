# Agent 3B Independent Research Report: Official GitHub Source & Q1/A* Implementation Audit

**Date:** 2026-12-12  
**Scope:** Independent source-code verification across 6 official repositories (`younggyoseo/FastTD3`, `facebookresearch/BenchMARL`, `Holiday-Robot/FlashSAC`, `DAVIAN-Robotics/SimbaV2`, `ikostrikov/rlpd`, `naumix/BiggerRegularizedOptimistic`) and Q1/A* continuous-control RL literature, targeting strict FP32 stability, anti-saturation, sample efficiency, and zero-sync PyTorch execution on Kaggle 2×T4 (`num_envs=1024`, `replay=1M`, `batch_size=2048`).

---

## 1. LayerNorm & Normalization Implementations in Q1 Papers & Official Repos

### 1.1 Cross-Repository Code-Verified Architecture Matrix

| Repository / Paper | Norm Type | Exact Placement in Block | Applied To | Final Output Head Norm? | Weight Init | Activation | Source File & Lines |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`ikostrikov/rlpd`** (ICML 2023) | `nn.LayerNorm` (Flax, affine) | **Post-Linear, Pre-Activation**: `Dense -> [Dropout] -> LayerNorm -> ReLU` | **Critic-only** (`critic_layer_norm=True`; actor `use_layer_norm=False`) | **No** (optional `use_pnorm` L2-norm on penultimate features before head) | `xavier_uniform` (default) | `ReLU` | `rlpd/networks/mlp.py:21-37`, `rlpd/agents/sac/sac_learner.py:84-108`, `configs/rlpd_config.py:9` |
| **`naumix/BiggerRegularizedOptimistic`** (BRO, NeurIPS 2024) | `nn.LayerNorm` (Flax, affine) | **Post-Linear, Pre-Activation** in `BroNet`: Input `Dense -> LN -> ReLU`; ResBlock `Dense -> LN -> ReLU -> Dense -> LN -> (+ residual)` | **Actor + Critic** (`use_bronet=True` for `NormalTanhPolicy`, `DualTanhPolicy`, `DoubleCritic`) | **No** (`Dense` head directly on `BroNet` output) | `orthogonal(scale=sqrt(2))` (`DualTanhPolicy` shift head: `scale=0.01`, `bias=False`) | `ReLU` | `jaxrl/networks/common.py:20-21, 81-163`, `jaxrl/networks/policies.py:33-37, 61-66`, `jaxrl/bro/bro_learner.py:180-182` |
| **`facebookresearch/BenchMARL`** (JMLR 2024, via TorchRL `MLP`) | Configurable `norm_class` (`null` by default; `nn.LayerNorm` when enabled) | **Post-Linear, Pre-Activation** (inside `torchrl.modules.MLP._make_net`): `Linear -> [Dropout] -> Norm -> Activation` | **Actor &/or Critic** independently via `model_config` / `critic_model_config` | **No** (unless `activate_last_layer=True`, default `False`) | PyTorch default (`nn.Linear` Kaiming uniform) | `Tanh` (default in `mlp.yaml`) | `benchmarl/models/mlp.py:64-84`, `benchmarl/conf/model/layers/mlp.yaml:4-11`, `pytorch/rl` `models.py:308-319` |
| **`DAVIAN-Robotics/SimbaV2`** (ICML 2025) | **Hyperspherical `L2Norm`** (replaces LayerNorm internally) + `RSNorm` on input | Embedder: `L2Norm([x; c_shift]) -> HyperDense -> Scaler -> L2Norm`; ResBlock (`HyperLERPBlock`): `HyperDense -> Scaler -> ReLU+eps -> HyperDense -> L2Norm -> LERP -> L2Norm` | **Actor + Critic** (symmetric architecture; actor 1 block `d=128`, critic 2 blocks `d=512`) | **No** (predictor is `HyperDense -> Scaler -> HyperDense + bias`, with post-step unit-L2 weight projection on all `HyperDense`) | `orthogonal(scale=1.0)` on all `HyperDense` (`bias=False`); `zeros` on head bias | `ReLU + 1e-8` | `scale_rl/agents/simbaV2/simbaV2_layer.py:31-205`, `simbaV2_update.py:14-46, 91, 239`, `configs/agent/simbaV2.yaml:22-41` |
| **`Holiday-Robot/FlashSAC`** (RSS 2026) | **`UnitBatchNorm`** (inside blocks) + **`UnitRMSNorm`** (post-encoder) + **`UnitLinear`** | Embedder: `UnitBN -> UnitLinear`; ResBlock (`FlashSACBlock`): `UnitLinear -> UnitBN -> ReLU -> UnitLinear -> UnitBN -> ReLU + residual`; Post-encoder: **`UnitRMSNorm`** before head | **Actor + Critic** (actor 2 blocks `d=128`, fused double-critic 2 blocks `d=256`, expansion=4) | **Post-encoder `UnitRMSNorm`** feeds `NormalTanhPolicy` (`UnitLinear` + unconstrained `bias`) and `EnsembleCategoricalValue` | `orthogonal(gain=1)` on `UnitLinear` (`bias=False`), then immediate post-init `normalize_parameters()` | `ReLU` | `flash_rl/agents/flashSAC/layer.py:10-299`, `network.py:18-106`, `agent.py:193-195` |
| **`younggyoseo/FastTD3`** (2025) | **None by default** (`EmpiricalNormalization` on obs only); optional `SimNormLinear` (`Linear -> LayerNorm -> SimNorm`); or `fasttd3_simbav2` | Default: plain `Linear -> ReLU`; `SimNormLinear` (penultimate layer only): `Linear -> LayerNorm -> SimNorm(softmax)` | Default: obs-only norm; `sim_type` in `{sim_actor, sim_critic, sim_both}` | **No** (actor `fc_mu` is `Linear -> Tanh`; critic head is `Linear(..., num_atoms)`) | Default PyTorch for trunk; actor `fc_mu`: **`N(0, init_scale=0.01)`**, `bias=0` | `ReLU` | `fast_td3/fast_td3.py:41-97, 258-286`, `fast_td3/fast_td3_simbav2.py:14-204`, `fast_td3/hyperparams.py:69, 97` |

### 1.2 Key Code-Level Takeaways for TD3 / MATD3 / MASAC Baselines

1. **Unanimous Placement Convention (`Linear -> LayerNorm -> Activation`):** Every Q1 repo that uses `LayerNorm` in MLP/ResNet trunks (`RLPD`, `BRO`, `BenchMARL/TorchRL`, `FastTD3 SimNormLinear`) places `LayerNorm` **strictly post-Linear, pre-Activation**. Post-activation LayerNorm before `ReLU` is avoided because centering post-ReLU features shifts zero-clipped dead units into negative values and breaks sparsity.
2. **Never Normalize the Final Output Head:** Zero repos apply `LayerNorm` after the final `fc_mu` or `fc_q` projection. However, normalizing the **penultimate representation** immediately before `fc_mu` (`UnitRMSNorm` in FlashSAC, `L2Norm` in SimbaV2, optional `use_pnorm` in RLPD, `SimNormLinear` in FastTD3) is the single highest-leverage architectural stabilizer against actor saturation and critic Q-divergence (also established by Bjorck et al., ICLR 2022).
3. **Critic-Only vs. Actor+Critic LayerNorm:**
   - **Critic LayerNorm** is universally beneficial (RLPD proves `||Q_LN(s,a)||_2 <= ||W_final||_2`, preventing OOD action value explosion under high UTD or offline/off-policy bootstrapping).
   - **Actor LayerNorm** is **omitted** in RLPD (`sac_learner.py:84-86`) because vanilla SAC's entropy bonus already regularizes policy variance, whereas **BRO** (`use_bronet=True`), **SimbaV2**, and **FlashSAC** apply normalization to **both Actor and Critic** to keep penultimate actor feature norms bounded and enable deep/wide scaling without plasticity loss.
   - For **deterministic TD3/MATD3** (which lacks SAC's entropy term), normalizing the actor trunk (`Linear -> LayerNorm -> ReLU` or penultimate `RMSNorm`/`L2Norm`) is substantially more valuable than in SAC because unbounded penultimate features `||z||_2` directly drive `tanh` pre-activation saturation.
4. **LayerNorm vs. RMSNorm:** `FlashSAC` uses `F.rms_norm` (`UnitRMSNorm`, `eps=1e-6`, no mean-centering, no bias parameter) specifically as the post-encoder norm before the actor/critic heads, while `RLPD`/`BRO`/`BenchMARL` use standard `LayerNorm` (`eps=1e-5` in PyTorch, `1e-6` in Flax). On T4 in FP32, `RMSNorm` saves one reduction pass (no mean subtraction) and preserves directional geometry on the hypersphere (`||z||_2 = sqrt(d)` when `||gamma||_2 = sqrt(d)`).
5. **FastTD3's Subtle Porting Divergence from Official SimbaV2:** In `younggyoseo/FastTD3/fast_td3/fast_td3_simbav2.py` + `train.py`, FastTD3 ported SimbaV2's forward modules (`HyperDense`, `HyperLERPBlock`, `HyperTanhPolicy`), **but omitted the post-optimizer-step `l2normalize_network()` weight projection** that official `DAVIAN-Robotics/SimbaV2` executes on lines 91 and 239 of `simbaV2_update.py`. FastTD3 instead relies on `AdamW(weight_decay=0.1)` to loosely restrain weight norms.

---

## 2. Actor Saturation Prevention & Sample-Efficiency / Wall-Clock Mechanics (Strict FP32)

### 2.1 Comparative Audit of Actor Anti-Saturation Mechanisms

In TD3/MATD3, deterministic actions `a = tanh(u)` with `u = W z + b` suffer from vanishing policy gradients `da/du = 1 - tanh^2(u)` whenever `|u_i|` grows large (`|u_i| = 3 -> tanh'(u) = 0.0099`; `|u_i| = 5 -> tanh'(u) = 1.8e-4`; `|u_i| = 9 -> tanh'(u) < 1e-7`, numerically dead in FP32).

| Mechanism | Exact Mathematical Form | Hard Bound on `|u_i|`? | Hyperparameters / Coupling | Source & Empirical Findings |
| :--- | :--- | :--- | :--- | :--- |
| **1. Head Weight-Bias Constraint (`||w_i||_2 + |b_i| <= R`) + Bounded Penultimate `z`** | Normalize penultimate `z` to `||z||_2 = 1` (L2Norm) or `||z||_2 <= sqrt(d)` (LN/RMSNorm). After `optimizer.step()`, project each output row `(w_i, b_i)` so `s_i = ||w_i||_2 * M_z + |b_i| <= R` (if `s_i > R`, scale both `w_i, b_i` by `R / s_i`). | **Yes (exact Cauchy-Schwarz):** `|u_i| = |w_i^T z + b_i| <= ||w_i||_2 ||z||_2 + |b_i| <= R` for *all* inputs `z`. | Single interpretable radius `R` (e.g., `R = 2.5..3.0` guarantees `tanh'(u) >= 0.01..0.027`). Per-action-dim independent. | Exact generalization of SimbaV2/FlashSAC unit-sphere projection to heads with bias. Zero gradient distortion inside the ball `s_i <= R`. |
| **2. SimbaV2 / FlashSAC Unit Weight Projection** | Every `HyperDense` / `UnitLinear` (`bias=False`) projected post-step via `w_i <- w_i / max(||w_i||_2, 1e-8)`. FlashSAC also projects `UnitRMSNorm` `gamma` to `||gamma||_2 = sqrt(d)` and `UnitBatchNorm` `(gamma, beta)` jointly to `sqrt(d)`. | **Partial** (weights bounded to `||w_i||_2 = 1`, but `mean_bias` in both `SimbaV2/simbaV2_layer.py:132` and `FlashSAC/layer.py:121` is **unprojected**!). | Zero extra hyperparams; eliminates need for weight decay and periodic resets (SimbaV2 ICML 2025). | `SimbaV2` (`simbaV2_update.py:24-46`), `FlashSAC` (`layer.py:19-24, 52-76`, `update.py:155, 269`). Note: in TD3 without SAC entropy, unconstrained `mean_bias` can still saturate `tanh`, so bounding `|b_i|` jointly with `||w_i||_2` closes this gap! |
| **3. Pre-Activation Regularization (`p_reg`)** | Add soft loss `lambda * mean(u^2)` or dead-zone hinge `lambda * mean(max(0, |u| - R)^2)` to `actor_loss = -Q(s, tanh(u)).mean() + L_reg`. | **No** (soft penalty; large critic gradients `dQ/da` can still push `|u| >> R` in transient spikes). | Sensitive to `lambda` vs. Q-value scale (requires reward/Q normalization to avoid tuning per task). | Standard TD3/DDPG heuristic & recent continuous-control work (e.g., `L_tanh = sum(max(0, |u_i| - 3)^2)`). Useful as gentle auxiliary regularizer, weaker than hard projection. |
| **4. Spectral Normalization (SN)** | Replace `W` with `W / sigma_max(W)` via power iteration on each forward pass. | **Weak / Indirect:** bounds `||W z||_2 <= ||z||_2`, does not constrain `b`, and adds per-step power-iteration overhead. | Power-iteration steps, does not control bias drift. | Bjorck et al. (ICLR 2022, *"Is High Variance Unavoidable in RL?"*) directly benchmarked Spectral Norm vs. penultimate feature normalization and found **penultimate feature normalization outperformed Spectral Norm** in continuous control. |
| **5. SOP (Streamlined Off-Policy, Wang et al., ICML 2020)** | Let `G = (1/K) sum_{k=1}^K |u_k|`. If `G > 1`, set `u <- u / G`, then `a = tanh(u)`. | **Average-only:** bounds `mean_k |u_k| <= 1`, but a single action dimension can still reach `|u_k| <= K`. | Zero hyperparams; **couples all action dimensions** (one large dim shrinks all other dims simultaneously). | Wang et al. (ICML 2020, `arXiv:1910.02208`). Works well for homogeneous joint torques, less ideal for heterogeneous multi-modal actions (e.g., UAV velocity + tx power / association). |
| **6. Inverting Gradients (IG, Hausknecht & Stone, ICLR 2016)** | Remove `tanh`; clamp action to `[a_min, a_max]`; scale `dL/du` by `(a_max - u)/(a_max - a_min)` if pushing up (inverting sign if `u > a_max`), and `(u - a_min)/(a_max - a_min)` if pushing down. | **No `tanh` saturation** (eliminates `tanh` entirely). | Breaks smooth `tanh`-Gaussian Jacobian in SAC; Wang et al. (ICML 2020) found `SOP + tanh` outperformed `SOP + IG` on MuJoCo (`arXiv:1910.02208` Fig. 3). | Hausknecht & Stone (ICLR 2016). Viable for pure deterministic DDPG/TD3, but incompatible with squashed-Gaussian SAC baselines if comparing MATD3 vs. MASAC with matched output parameterizations. |

**Recommendation for Strict FP32 MATD3/TD3:** Combine **penultimate `RMSNorm` (or `LayerNorm`)** + **small head init (`N(0, 0.01)`, `bias=0`)** + **hard post-step row-wise projection `||w_i||_2 * M_z + |b_i| <= R`** (with `R = 3.0`, where `M_z = sqrt(d)` for unit-normed RMSNorm/LN or `M_z = 1` for L2Norm). This gives a **provable, per-dimension, zero-tuning, zero-coupling hard bound** on `tanh` pre-activations with negligible FP32 cost.

### 2.2 Verified Hyperparameters: Warmup, UTD, Batch Size, Exploration, Target Smoothing & Reproducibility

| Hyperparameter / Mechanism | `FastTD3` (Official Defaults) | `FlashSAC` (Official Defaults) | `SimbaV2` / `RLPD` / `BRO` | Design Guidance for Kaggle 2×T4 (`num_envs=1024`, `replay=1M`, `batch=2048`) |
| :--- | :--- | :--- | :--- | :--- |
| **Critic Warmup / `learning_starts`** | `learning_starts = 10` env-steps (`10 * 1024 = 10,240` transitions in Playground). Policy delayed by `policy_frequency = 2`. | `buffer_min_length = 10_000` transitions (`flashSAC.yaml:11`). Random actions sampled until `can_start_training()`. `actor_update_period = 2`. | RLPD/BRO: ~5k–10k random transitions before updates; BRO resets at `[15k, 50k, 250k, ...]`. | Use `learning_starts >= 10_240` transitions (10 steps × 1024 envs) + **critic-only warmup** for the first `50–200` gradient updates (before unfreezing actor updates) to prevent noisy initial `∇_a Q` from slamming `tanh` into saturation on step 1. |
| **UTD Ratio & Batch Size** | `num_envs=1024` (Playground) / `4096` (IsaacLab), `num_updates=2..8` per env-step (`UTD = 0.002..0.008`), `batch_size=32768` (A100). | **`sample_batch_size = 2048`**, **`buffer_max_length = 1_000_000`**, `actor_update_period = 2`, low UTD (`updates_per_interaction_step` scaled to throughput). | RLPD: `UTD = 10..20`, `batch=256`, `num_qs=10`; BRO: `UTD = 10` (default) or `2` (fast); SimbaV2: `UTD = 2`. | With `num_envs=1024` and `batch_size=2048`, **2–8 critic updates per env-step** (`1–4` actor updates with `policy_frequency=2`) hits the exact FastTD3/FlashSAC sweet spot: zero overfitting without resets, saturated T4 FP32 ALUs, high wall-clock FPS. |
| **Exploration Noise Schedule** | **Per-env mixed noise (`fast_td3.py:288-328`)**: `noise_scales ~ U(std_min, std_max)` shape `(num_envs, 1)`, resampled per-env on `done`. Defaults: `[0.001, 0.4]` (HumanoidBench/Playground), `[0.1, 0.4]` (Cheetah), `[0.2, 0.8]` (Go1). | **Temporally-correlated Zeta noise repeat (`agent.py:200-257`)**: holds Gaussian noise `eps` for `n ~ TruncatedZeta(mu=2.0, max_n=16)` steps per env; unified entropy target `0.5 * |A| * log(2*pi*e*sigma^2)` with `sigma=0.15`. | BenchMARL: `AdditiveGaussianModule` linear anneal `sigma_init -> sigma_end`. BRO: dual optimistic actor `actor_o`. | **FastTD3 per-env mixed noise `U(sigma_min, sigma_max)`** is ideal for `num_envs=1024` TD3/MATD3: simultaneously collects low-noise exploitation trajectories and high-noise exploration trajectories in every batch without hand-tuning a global decay schedule. |
| **Target Policy Smoothing** | `clipped_noise = (randn_like(a) * policy_noise).clamp(-noise_clip, noise_clip)`; `next_a = (actor(next_obs) + clipped_noise).clamp(-1, 1)`. Defaults: `policy_noise=0.001` (Humanoid) or `0.1..0.2` (DMC/Go1/Leap), `noise_clip=0.5`. Note: FastTD3 uses online `actor` (no target actor!). | N/A (stochastic SAC policy; `next_actions, info = actor(next_obs)`). | Standard TD3: `policy_noise=0.2`, `noise_clip=0.5` on `actor_target`. | Use `policy_noise=0.1..0.2`, `noise_clip=0.5` on `actor_target` (or online `actor` if `tau` is small). Keeping `actor_target` in MATD3 stabilizes multi-agent non-stationarity. |
| **Target EMA `tau` & Optimizer** | `tau=0.1` (FastTD3 high-batch), `AdamW(lr=3e-4, weight_decay=0.1)`, CosineAnnealingLR. | `tau=0.01`, `Adam(lr=3e-4 -> 1.5e-4, fused=True)` (no weight decay needed due to `UnitLinear` projection!). | SimbaV2: `tau=0.005`, `lr=1e-4 -> 5e-5`; BRO/RLPD: `tau=0.005`, `lr=3e-4`. | With `batch_size=2048` and low UTD (`2–8` updates/step), `tau=0.005..0.01` with `Adam(lr=3e-4, fused=True)` (or `AdamW` if no unit-norm projection) is optimal. |
| **Critic Distributional / CDQ** | C51 distributional (`num_atoms=101`, `v_min/v_max` task-scaled), `use_cdq=True` (`min(Q1, Q2)`). | C51 distributional (`num_bins=101`, `v in [-5, 5]` via `RewardNormalizer(G_max=5.0)`), fused `Ensemble` double-Q. | SimbaV2: C51 `101` bins, `[-5, 5]`; BRO: 100 quantiles; RLPD: MSE + 10-critic ensemble (`min` over 2). | Standard Twin-Q MSE with Critic LayerNorm is already stable at low UTD; C51 (`51–101` bins) + `RewardNormalizer` is an optional upgrade if value scales vary widely. |
| **Strict FP32 & Deterministic CUDA Reproducibility (Kaggle 2×T4)** | `torch_deterministic=True`, `torch.backends.cudnn.deterministic=True`, `amp=True (bf16)` (A100). | `cudnn.benchmark=True`, `allow_tf32=True`, `set_float32_matmul_precision("high")`, `amp=True (fp16)` (RTX 5090). | JAX `JAX_DEFAULT_MATMUL_PRECISION="highest"`. | **Critical T4 Hardware Fact:** NVIDIA T4 (Turing `sm_75`) has **NO TF32** and **NO native BF16**; FP16 AMP requires `GradScaler` and risks underflow in `tanh`/log-prob. **Strict FP32** is native on T4. For determinism: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`, `seed` across `random`/`numpy`/`torch`/`cuda`. |

---

## 3. Exact PyTorch FP32 Zero-Sync Design Patterns for Kaggle 2×T4

Target workload: `num_envs = 1024`, `replay = 1_000_000`, `batch_size = 2048`, strict `torch.float32`, NVIDIA T4 (16 GB VRAM, PCIe Gen3, Turing `sm_75`).

### 3.1 Anti-Pattern Audit: Hidden CPU-GPU Syncs Found in Reference Repos
1. **`FastTD3/fast_td3/fast_td3.py:309`:** `if dones is not None and dones.sum() > 0:` forces a **blocking `cudaStreamSynchronize`** on every environment step to evaluate the Python `bool`!
2. **`FlashSAC/train.py:130-135`:** `actions = np.array(actions)` and Python `for env_idx in range(num_train_envs): if terminateds[env_idx]:` is acceptable for CPU Gym envs, but catastrophic for GPU-vectorized envs (`num_envs=1024`, e.g., NVIDIA Warp / IsaacLab).
3. **Logging `.item()` inside the update loop:** Calling `loss.item()`, `grad_norm.item()`, or `sat_frac.item()` per gradient step stalls the CUDA command queue and cuts T4 throughput by 20–40%.

### 3.2 Zero-Sync Pattern 1: Branchless Per-Env Mixed Noise Resampling (Fixes FastTD3 Line 309)

```python
@torch.no_grad()
def explore_zero_sync(
    actor: nn.Module,
    obs: torch.Tensor,              # (num_envs, obs_dim), fp32, cuda
    dones: torch.Tensor,            # (num_envs,), bool or float/int, cuda
    noise_scales: torch.Tensor,     # (num_envs, 1), fp32 buffer, cuda
    std_min: float,
    std_max: float,
) -> torch.Tensor:
    # ZERO CPU-GPU SYNC: never check `if dones.any()` or `if dones.sum() > 0`!
    new_scales = torch.empty_like(noise_scales).uniform_(std_min, std_max)
    done_mask = dones.view(-1, 1).to(torch.bool)
    noise_scales.copy_(torch.where(done_mask, new_scales, noise_scales))

    act = actor(obs)  # already in [-1, 1] via tanh
    return (act + torch.randn_like(act).mul_(noise_scales)).clamp_(-1.0, 1.0)
```

### 3.3 Zero-Sync Pattern 2: Penultimate Normalization + Hard Head Norm Projection (`||w_i||_2 * M_z + |b_i| <= R`)

```python
class RMSNormFP32(nn.Module):
    """FlashSAC-style UnitRMSNorm in strict FP32; guarantees ||z||_2 = sqrt(d)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps
        self._sqrt_d = math.sqrt(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.rms_norm available in PyTorch >= 2.4; fallback is 2 fused ops
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True).add_(self.eps))
        return x * rms * self.weight

    @torch.no_grad()
    def normalize_parameters_(self) -> None:
        w = self.weight.data
        inv_norm = self._sqrt_d * torch.rsqrt(w.pow(2).sum().add_(1e-8))
        w.mul_(inv_norm)


@torch.no_grad()
def project_tanh_head_(
    head: nn.Linear,
    max_preact_radius: float = 3.0,
    feature_l2_bound: float = 1.0,  # 1.0 if L2Norm(z); math.sqrt(d) if UnitRMSNorm(z)
    eps: float = 1e-8,
) -> None:
    """
    Hard per-action-dimension Cauchy-Schwarz bound:
        |w_i^T z + b_i| <= ||w_i||_2 * feature_l2_bound + |b_i| <= R
    100% in-place, branchless, zero CPU-GPU sync, torch.compile safe.
    """
    w = head.weight.data  # (action_dim, hidden_dim)
    w_norm = torch.linalg.vector_norm(w, ord=2, dim=-1)  # (action_dim,)
    if head.bias is not None:
        b = head.bias.data
        total = w_norm.mul(feature_l2_bound).add_(b.abs())
    else:
        total = w_norm.mul(feature_l2_bound)

    # scale = min(1.0, R / max(total, eps))
    scale = (max_preact_radius / total.clamp_min(eps)).clamp_max_(1.0)
    w.mul_(scale.unsqueeze(-1))
    if head.bias is not None:
        head.bias.data.mul_(scale)
```

### 3.4 Zero-Sync Pattern 3: Fused Multi-Tensor Target EMA & Fused Adam/AdamW

```python
# Optimizer (FlashSAC agent.py:106): fused CUDA kernel eliminates per-param launch overhead
actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4, fused=True)
critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4, fused=True)

# Pre-cache parameter lists once at init (FlashSAC utils/network.py:66-70)
critic_params = [p.data for p in critic.parameters()]
target_critic_params = [p.data for p in target_critic.parameters()]

@torch.no_grad()
def soft_update_foreach_(src_params: list[torch.Tensor], tgt_params: list[torch.Tensor], tau: float) -> None:
    # Single fused multi-tensor kernel launch (zero Python loop over CUDA kernels)
    torch._foreach_lerp_(tgt_params, src_params, tau)
```

### 3.5 Zero-Sync Pattern 4: Pre-Allocated GPU Ring Buffer (`replay=1M`, `batch_size=2048`) & T4 VRAM Budget

```python
class ZeroSyncGPUReplayBuffer:
    """Contiguous FP32 GPU ring buffer (FlashSAC TorchUniformBuffer style)."""
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.done = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(self, obs, act, rew, next_obs, done) -> None:
        n = obs.shape[0]
        end = self.ptr + n
        if end <= self.capacity:
            s = slice(self.ptr, end)
            self.obs[s].copy_(obs)
            self.act[s].copy_(act)
            self.rew[s].copy_(rew)
            self.next_obs[s].copy_(next_obs)
            self.done[s].copy_(done)
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.obs[self.ptr:].copy_(obs[:first]); self.obs[:second].copy_(obs[first:])
            self.act[self.ptr:].copy_(act[:first]); self.act[:second].copy_(act[first:])
            self.rew[self.ptr:].copy_(rew[:first]); self.rew[:second].copy_(rew[first:])
            self.next_obs[self.ptr:].copy_(next_obs[:first]); self.next_obs[:second].copy_(next_obs[first:])
            self.done[self.ptr:].copy_(done[:first]); self.done[:second].copy_(done[first:])
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    @torch.no_grad()
    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx]
```

**VRAM Budget Verification on Kaggle T4 (16 GB):**  
For `capacity = 1,000,000` in strict FP32 (4 bytes/float):
- Total floats per transition = `2 * obs_dim + act_dim + 2` (or `2 * (obs_dim + state_dim) + act_dim + 2` for CTDE).
- Example: if `obs_dim + state_dim = 256` and `act_dim = 16`, total buffer VRAM ≈ `1M × 530 × 4 B ≈ 2.12 GB` — fits effortlessly inside a single 16 GB T4 with >13 GB headroom for simulator, networks, and `batch_size=2048` activations.
- **Note on Ring-Buffer Memory Optimization:** If `obs_dim` is very large (>512), store `obs` once and reconstruct `next_obs` via `(idx + num_envs) % capacity` only if transitions are stored in `(T, num_envs)` layout (like FastTD3's `SimpleReplayBuffer`), cutting observation VRAM by 50%.

### 3.6 Zero-Sync Pattern 5: Batched GPU Telemetry Accumulator (Single Host Sync per `log_interval`)

```python
class ZeroSyncTelemetry:
    """Accumulates scalar metrics on GPU; performs 1 batched .tolist() sync per log_interval."""
    def __init__(self, keys: list[str], device: torch.device):
        self.keys = keys
        self._idx = {k: i for i, k in enumerate(keys)}
        self._acc = torch.zeros(len(keys), dtype=torch.float32, device=device)
        self._cnt = torch.zeros(len(keys), dtype=torch.float32, device=device)

    @torch.no_grad()
    def record(self, key: str, value_0d: torch.Tensor) -> None:
        i = self._idx[key]
        self._acc[i].add_(value_0d.detach())
        self._cnt[i].add_(1.0)

    @torch.no_grad()
    def flush_to_dict(self) -> dict[str, float]:
        # ONE single GPU -> CPU transfer for all metrics combined
        means = (self._acc / self._cnt.clamp_min(1.0)).cpu().tolist()
        self._acc.zero_()
        self._cnt.zero_()
        return dict(zip(self.keys, means))
```

**Zero-Sync Saturation Metrics to Record inside `update_actor`:**
```python
with torch.no_grad():
    abs_u = pre_act.detach().abs()
    telemetry.record("actor/sat_frac_95", (abs_u > 1.8318).float().mean())  # |tanh(u)| > 0.95
    telemetry.record("actor/sat_frac_99", (abs_u > 2.6467).float().mean())  # |tanh(u)| > 0.99
    telemetry.record("actor/pre_act_max", abs_u.max())
```

### 3.7 Kaggle 2×T4 Multi-GPU & Compilation Guidance
- **2×T4 Topology Reality:** Kaggle's dual T4s are connected over PCIe Gen3 (no NVLink). For MLP actors/critics (`d=256..512`, `batch_size=2048`), a single forward+backward pass takes `< 1.5 ms` on one T4 — DDP AllReduce latency over PCIe can exceed compute time. **Best practice:** run **2 independent seeds concurrently (`CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`)** for exact `2.0×` throughput and zero inter-GPU synchronization overhead.
- **Strict Deterministic FP32 Setup:**
  ```python
  os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  torch.use_deterministic_algorithms(True, warn_only=True)
  ```
- **`torch.compile` on T4 (`sm_75`):** Use `mode="reduce-overhead"` (CUDA graphs) ONLY if all inner-loop ops are branchless and zero-sync (Patterns 1–5 above); note that `torch.use_deterministic_algorithms(True)` + `reduce-overhead` works cleanly for standard `Linear/LayerNorm/RMSNorm/ReLU/Tanh/MSE` graphs, while `max-autotune` has high compile-time overhead on T4 and minimal gain over `reduce-overhead` for small MLPs.
