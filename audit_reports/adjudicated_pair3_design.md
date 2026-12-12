# Adjudicated Pair 3 Design Blueprint (Spec 3): Q1/A* Literature Lock & Strict-FP32 PyTorch Implementation Spec

**Adjudicator:** Arbiter 3 (Independent Adjudicator for Pair 3)  
**Inputs Audited:** `pair3_papers_A.md` (Agent 3A), `pair3_papers_B.md` (Agent 3B), live primary citation verification, and direct code inspection of `work_v398/baselines_clean/` (`matd3_benchmarl_fp32.py`, `masac_benchmarl_fp32.py`, `fast_matd3_simbav2_fp32.py`, `flash_masac_dist_fp32.py`).  
**Target:** Phase 3 Coding Team (V399 strict-FP32, zero-host-sync, 100% checkpoint-serializable PyTorch implementation on Kaggle 2×T4, `num_envs=1024`, `replay=1M`, `batch_size=2048`).

---

## 1. Two-Agent Consensus & Third-Agent Verification Summary

| Topic | Agent 3A & 3B Consensus | Arbiter 3 Verification & Adjudication |
| :--- | :--- | :--- |
| **Q1 Legitimacy of LayerNorm Baselines** | **Unanimous.** Modern Q1/A* TD3/SAC/MATD3/MASAC baselines legitimately use LayerNorm, ObsNorm, and small head init; reporting both `vanilla` (historical 2018 MLP) and `q1_layernorm` (stabilized canonical) defeats strawman-baseline reviewer objections. | **LOCKED.** Maintain `preset="vanilla"` bit-for-bit unchanged and add `preset="q1_layernorm"` to `CanonicalMATD3FP32` and `CanonicalMASACFP32`. |
| **Exact LayerNorm Placement** | **Unanimous.** `Linear -> LayerNorm -> Activation` (strictly post-Linear, pre-Activation); **never** normalize the final output head (`fc_mu` / `fc_q`). | **LOCKED.** Confirmed across `ikostrikov/rlpd`, `naumix/BRO`, `BenchMARL/TorchRL`, and `FastTD3 SimNormLinear`. |
| **Hard Pre-Tanh Bound on Hyperspherical Trunk** | **Unanimous.** On a unit-norm trunk ($\|h\|_2 \le 1$), post-step joint weight-and-bias projection $\|w_i\|_2 + |b_i| \le R$ strictly enforces $|z_i| \le R$ and $\operatorname{sech}^2(z_i) \ge \operatorname{sech}^2(R) > 0$ via Cauchy–Schwarz; weight-only projection fails under bias drift. | **LOCKED at $R = 2.5$ default** (resolving 3A's $R=2.5$ vs. 3B's $R=3.0$): $R = 2.5$ guarantees $|a_i| \le \tanh(2.5) = 0.986614 < 0.99 \implies \texttt{sat99} = 0\%$ identically and $\operatorname{sech}^2(2.5) = 0.02659$, matching V398 10k-step CUDA verification. |
| **Critic-Only Warmup** | **Unanimous.** Freeze actor updates for initial $T_{\text{warmup}}$ gradient steps (e.g., `50–200`) so random initial $\nabla_a Q$ cannot slam actor logits into saturation. | **LOCKED.** Add `critic_warmup_updates: int = 0` (default `0` for backward compatibility; `100` in `q1_layernorm` and V399 `FastMATD3SimbaV2FP32` presets). |
| **Codebase Audit Finding (`FastMATD3SimbaV2FP32`)** | 3A & 3B noted joint head projection and zero-sync telemetry are needed. | **VERIFIED IN V398 CODE:** `fast_matd3_simbav2_fp32.py:991` calls `normalize_active_hyperdense_weights_(self.actor, actor_active)` which skips `self.actor.head`, has no `critic_warmup_updates`, and omits saturation telemetry. Also caught **transposed weight layout** between shared `nn.Linear` `(out, in)` and independent `_BatchedOutputLinear` `(K, in, out)`. |
| **Codebase Audit Finding (`FlashMASACDistFP32`)** | 3A noted `FlashMASACDistFP32` is already well-stabilized via `UnitRMSNorm` + distributional critic + Radial-Tanh exact log-det. | **VERIFIED IN V398 CODE:** No algorithmic overhaul required. Only add optional `critic_warmup_updates: int = 0` and zero-sync GPU saturation telemetry parity. |
| **Citation Audit Flags** | 3A & 3B cited ~18 papers; 3rd-agent primary check run on every venue/year/DOI. | **4 Corrections/Flags Locked:** (1) `Lyle et al. (2407.01800)` upgraded from "arXiv 2024" to **NeurIPS 2024**; (2) `Lyle et al. (2402.18762)` is **CoLLAS 2024** (not Q1/A*); (3) `FastTD3 (2505.22642)` flagged as **arXiv preprint 2025** (not yet peer-reviewed); (4) IEEE TWC 2023/2024 DOIs are real (and 2023 is **Yunhui Qin et al.**), but LayerNorm usage inside those two TWC papers is **unverified**—restrict them to UAV domain context only, never as LayerNorm justification. |

---

## 2. Locked Q1/A* Paper Justification Table (Verified)

Use **only** the `VERIFIED Q1/A*` rows below to justify LayerNorm, ObsNorm, small head initialization, distributional critics, and hyperspherical normalization in the paper.

| Status | Method / Study | Verified Authors | Verified Venue & Year | Exact Mechanism Verified |
| :--- | :--- | :--- | :--- | :--- |
| **VERIFIED Q1/A*** | **DDPG** | Timothy P. Lillicrap et al. | **ICLR 2016** (`arXiv:1509.02971`) | Final actor/critic linear weights initialized in $\mathcal{U}(-3\times 10^{-3}, 3\times 10^{-3})$ (§7) specifically to prevent initial `tanh` saturation. |
| **VERIFIED Q1/A*** | **C51** | Marc G. Bellemare, Will Dabney, Rémi Munos | **ICML 2017** (PMLR 70) | Categorical distributional critic over fixed support $[v_{\min}, v_{\max}]$ with linear Bellman projection and cross-entropy loss. |
| **VERIFIED Q1/A*** | **MADDPG** | Ryan Lowe, Yi Wu, Aviv Tamar, Jean Harb, Pieter Abbeel, Igor Mordatch | **NeurIPS 2017** (`arXiv:1706.02275`) | CTDE actor-critic for multi-agent control with Gumbel-Softmax discrete actions. |
| **VERIFIED Q1/A*** | **TD3** | Scott Fujimoto, Herke van Hoof, David Meger | **ICML 2018** (PMLR 80) | Clipped Double-Q, delayed policy updates ($d=2$), target policy smoothing ($\sigma=0.2, c=0.5$). |
| **VERIFIED Q1/A*** | **SAC** | Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, Sergey Levine | **ICML 2018** (PMLR 80) | Squashed Gaussian policy with exact `tanh` Jacobian log-determinant providing intrinsic inward restoring gradient $-2\alpha\tanh(z)$. |
| **VERIFIED Q1/A*** | **SOP** | Che Wang, Yanqiu Wu, Quan Vuong, Keith Ross | **ICML 2020** (PMLR 119, `arXiv:1910.02208`) | Pre-activation output normalization $z / \max(1, \frac{1}{d}\sum_k |z_k|)$ before `tanh` in TD3/DDPG (bounds *mean* magnitude, not per-dim `sat99`). |
| **VERIFIED Q1/A*** | **What Matters in RL** | Marcin Andrychowicz et al. | **ICLR 2021** (`arXiv:2006.05990`) | Large-scale empirical study showing **ObsNorm** and **$0.01\times$ final-layer policy initialization** are top-impact architectural choices. |
| **VERIFIED Q1/A*** | **High Variance in RL** | Johan Bjorck, Carla P. Gomes, Kilian Q. Weinberger | **ICLR 2022** (`arXiv:2110.11222`) | Proves early RL variance stems from numerical instability & saturating nonlinearities; **penultimate feature normalization** fixes instability and outperforms Spectral Norm. |
| **VERIFIED Q1/A*** | **RLPD** | Philip J. Ball, Laura Smith, Ilya Kostrikov, Sergey Levine | **ICML 2023** (PMLR 202, `arXiv:2302.02948`) | Adds **LayerNorm** (`Dense -> LN -> ReLU`) to SAC critics; proves bounded intermediate representations prevent OOD Q-extrapolation. |
| **VERIFIED Q1/A*** | **Plasticity in RL** | Clare Lyle, Zeyu Zheng, Evgenii Nikishin, Bernardo Ávila Pires, Razvan Pascanu, Will Dabney | **ICML 2023** (PMLR 202) | Demonstrates LayerNorm preserves network plasticity, reduces dormant neurons, and improves loss-landscape conditioning in RL. |
| **VERIFIED Q1/A*** | **CrossQ** | Aditya Bhatt et al. | **ICLR 2024 (Spotlight)** | Applies BatchNorm/BatchRenorm inside SAC and TD3 critics with joint `(s,a)` / `(s', \pi(s'))` forward passes to stabilize UTD=1 training. |
| **VERIFIED Q1/A*** | **Bitter Lesson of Actor-Critic** | Michal Nauman, Michał Bortkiewicz, Mateusz Ostaszewski, Piotr Miłoś, Tomasz Trzciński, Marek Cygan | **ICML 2024** (`arXiv:2403.00514`) | 60+ agent factorial study: identifies **LayerNorm** as the single most effective regularizer for controlling gradient norms and overestimation in actor-critic RL. |
| **VERIFIED Q1/A*** | **Stop Regressing (HL-Gauss)** | Jesse Farebrother et al. | **ICML 2024** (PMLR 235, `arXiv:2403.03950`) | Replaces MSE TD regression with Gaussian-smoothed Histogram Loss (HL-Gauss, $\sigma_{\text{ratio}}=0.75$) cross-entropy for better gradient stability. |
| **VERIFIED Q1/A*** | **BRO** | Michal Nauman, Mateusz Ostaszewski, Krzysztof Jankowski, Piotr Miłoś, Marek Cygan | **NeurIPS 2024 (Spotlight)** (`arXiv:2405.16158`) | Introduces `BroNet` (`Dense -> LayerNorm -> ReLU` in both **Actor & Critic**), distributional critic, and `scale=0.01` shift head init. |
| **VERIFIED Q1/A*** | **NaP (ELR & Norm)** | Clare Lyle, Zeyu Zheng, Khimya Khetarpal, James Martens, Hado van Hasselt, Razvan Pascanu, Will Dabney | **NeurIPS 2024** (Main Track, `arXiv:2407.01800`) | Proves LayerNorm alone lets weight norms grow and decay Effective Learning Rate (ELR); **Normalize-and-Project (NaP)** couples normalization with post-step weight projection. *(Upgraded from 3A's "arXiv 2024".)* |
| **VERIFIED Q1/A*** | **BenchMARL** | Matteo Bettini, Amanda Prorok, Vincent Moens | **JMLR 2024** (25(217):1–10) | Standardized MARL library for MASAC/MADDPG/MAPPO with configurable `Linear -> LayerNorm -> Activation` via TorchRL `MLP`. |
| **VERIFIED Q1/A*** | **HARL** | Yifan Zhong, Jakub Grudzien Kuba, Xidong Feng, Siyi Hu, Jiaming Ji, Yaodong Yang | **JMLR 2024** (25(32):1–67, `arXiv:2304.09870`) | Official cooperative MARL benchmark (MATD3/HATD3/HASAC) standardizing feature normalization (`LayerNorm`) and small-gain final-layer init. |
| **VERIFIED Q1/A*** | **SimBa** | Hojoon Lee et al. | **ICLR 2025 (Spotlight)** (`arXiv:2410.09754`) | Standardizes **(i) RSNorm/ObsNorm**, **(ii) pre-LN residual blocks**, and **(iii) post-trunk LayerNorm** for SAC/TD3/PPO. |
| **VERIFIED Q1/A*** | **SimbaV2** | Hojoon Lee, Youngdo Lee, Takuma Seno, Donghu Kim, Peter Stone, Jaegul Choo | **ICML 2025 (Spotlight)** (PMLR 267, `arXiv:2502.15280`) | Hyperspherical normalization ($\|h\|_2 = 1$, per-step unit-sphere weight projection on `HyperDense`, LERP blocks) + C51 distributional critic + return-scaled reward norm. |
| **VERIFIED Q1/A*** | **FlashSAC** | Donghu Kim, Youngdo Lee, Minho Park, Kinam Kim, I Made Aswin Nahendra, Takuma Seno, Sehee Min, Daniel Palenicek, Florian Vogt, Danica Kragic, Jan Peters, Jaegul Choo, Hojoon Lee | **RSS 2026** (`arXiv:2604.04539`) | Inverted residual blocks, `UnitRMSNorm` before heads, unit-sphere weight projection, C51 distributional critic + adaptive return-scaled reward norm, unified entropy target. |

### Flagged / Non-Q1 / Restricted Citations (Do Not Misclassify in Paper)
1. **`FastTD3` (Seo et al., `arXiv:2505.22642`, 2025):** Real UC Berkeley technical report / arXiv preprint (not yet peer-reviewed ICML/NeurIPS/ICLR/RSS/JMLR). Cite accurately as a 2025 technical report / open-source high-throughput TD3 reference.
2. **`MATD3` (Ackermann et al., `arXiv:1910.01465`, 2019):** NeurIPS 2019 Deep RL **Workshop** (cite accurately as workshop/arXiv, alongside peer-reviewed TD3 ICML 2018 & MADDPG NeurIPS 2017).
3. **`Lyle et al. (2024)` (`arXiv:2402.18762`):** Published at **CoLLAS 2024** (not ICML/NeurIPS/ICLR); cite `Lyle et al., ICML 2023` and `Lyle et al., NeurIPS 2024 (arXiv:2407.01800)` as the Q1/A* anchors.
4. **IEEE TWC 2023 (`10.1109/TWC.2023.3260304`, Yunhui Qin et al.) & IEEE TWC 2024 (`10.1109/TWC.2024.3400523`, Xiaoya Zheng et al.):** Real IEEE TWC UAV papers, but Agent 3A's claim that they "explicitly incorporate LayerNorm" was **not verified** in primary text (and 2023 author was omitted). Cite strictly for UAV wireless/ISAC MARL domain context, never to justify LayerNorm.

---

## 3. Spec 3: Exact Mathematical & PyTorch FP32 Implementation Blueprint (Phase 3)

All implementations below MUST obey four **non-negotiable V399 invariants**:
1. **Strict FP32 everywhere:** No AMP (`fp16`/`bf16`), no `GradScaler`, no TF32 (T4 `sm_75` is native FP32).
2. **Zero host-GPU sync in `act()` and `update()`:** Zero `.item()`, `.cpu()`, `.tolist()`, or Python `if tensor.any()` / `if tensor.sum() > 0` inside hot loops. Return 0-D detached GPU FP32 tensors in metrics dicts.
3. **Zero inactive-agent drift:** Every optimizer step, weight projection, and Polyak EMA must respect `actor_active` / `critic_active` masks via `ZeroDriftMaskedAdamFP32` and masked in-place ops.
4. **100% checkpoint-serializable:** Every normalizer (`obs_norm`, `rew_norm`), LayerNorm affine parameter, optimizer state, `env_noise_scales`, `log_alpha_*`, and `update_steps` must be persisted in `save()` and restored identically in `load()`.

---

### 3.1 Canonical Q1 Baseline Preset (`preset="q1_layernorm"`) for `CanonicalMATD3FP32` & `CanonicalMASACFP32`

Keep default `preset: str = "vanilla"` **100% bit-for-bit backward-compatible** with existing V398 tests (`test_v85`, `test_v86`, `test_v118`, `test_v383`). Add `preset: str = "vanilla"` (`"vanilla"` or `"q1_layernorm"`) plus explicit granular config fields to `MATD3Config` (`matd3_benchmarl_fp32.py`) and `MASACConfig` (`masac_benchmarl_fp32.py`):

#### Exact Config Fields & `q1_layernorm` Preset Values

| Config Field | `"vanilla"` Default | `"q1_layernorm"` Preset | Applies To | Justification |
| :--- | :--- | :--- | :--- | :--- |
| `use_layer_norm: bool` | `False` | `True` | Actor & Critic trunks | RLPD (ICML 2023), BRO (NeurIPS 2024), Nauman et al. (ICML 2024), HARL/BenchMARL (JMLR 2024) |
| `activation: str` | `"relu"` | `"relu"` (also support `"silu"`) | Actor & Critic trunks | Unanimous across RLPD/BRO/FlashSAC; `"silu"` optional smooth variant |
| `head_init_mode: str` | `"default"` | `"ddpg_small"` (`U(-3e-3, 3e-3)`, `bias=0`) or `"orth_001"` (`orthogonal(gain=0.01)`, `bias=0`) | Actor output head (`cont` + `disc` or `mean`/`log_std`) | DDPG (ICLR 2016 §7), Andrychowicz et al. (ICLR 2021), BRO (NeurIPS 2024) |
| `use_obs_norm: bool` | `False` | `True` (`EmpiricalObsNormalizerFP32`, `eps=1e-2`, `clip=10.0`) | Actor obs & Critic state | SimBa (ICLR 2025), Andrychowicz et al. (ICLR 2021) |
| `use_reward_norm: bool` | `False` | `False` default (`True` optional via `ReturnScaledRewardNormalizerFP32`, `g_max=10.0`) | Critic TD target | Optional for wide reward ranges (`[-200, +1312]`); off by default in scalar-Q canonical unless explicitly enabled |
| `critic_warmup_updates: int` | `0` | `100` | `update()` actor gate | Prevents random initial $\nabla_a Q$ from saturating `tanh` |
| `pre_tanh_reg_mode: str` | `"l2"` (weight `0.0`) | `"deadzone"` (with `pre_tanh_l2_weight=1e-3`, `pre_tanh_deadzone_r=2.5`) or `"none"` / `"sop"` | `CanonicalMATD3FP32` only | Optional soft guard; `"deadzone"` applies zero penalty inside $[-R, R]$ |

#### Exact Trunk Block & Placement (`Linear -> LayerNorm -> Activation`)
- **Shared MLP (`_SharedMLP`):** For each hidden layer $\ell$:
  $$\text{Linear}(d_{\ell-1}, d_\ell) \longrightarrow \text{LayerNorm}(d_\ell, \varepsilon=10^{-5}, \text{elementwise\_affine}=\text{True}) \longrightarrow \phi(\cdot)$$
  Final output layer is a plain `nn.Linear(d_L, out_dim)` with **no LayerNorm after it**.
- **Independent Batched MLP (`_BatchedEnsembleMLP`):** Since `nn.LayerNorm` operates on the last dimension `(-1,)` with shared affine params across agents if used naively, **DO NOT share `nn.LayerNorm` affine parameters across independent agents** (`share_actor=False` or `share_critic=False`)! Implement `_BatchedLayerNormFP32(num_nets, dim, eps=1e-5)`:
  ```python
  class _BatchedLayerNormFP32(nn.Module):
      """Per-network independent LayerNorm over last dim for batched (K, B, D) tensors."""
      def __init__(self, num_nets: int, dim: int, eps: float = 1e-5) -> None:
          super().__init__()
          self.eps = float(eps)
          self.weight = nn.Parameter(torch.ones((num_nets, 1, dim), dtype=torch.float32))
          self.bias = nn.Parameter(torch.zeros((num_nets, 1, dim), dtype=torch.float32))

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          # x: (K, B, D)
          mean = x.mean(dim=-1, keepdim=True)
          var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
          return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias
  ```
  *Critical Zero-Drift Property:* Because `weight` and `bias` have shape `(K, 1, D)` (dim 0 = `num_nets`), `ZeroDriftMaskedAdamFP32` automatically masks inactive agent `k` with **exact zero parameter/momentum drift**!

#### Exact Optional Pre-Tanh Guards (`CanonicalMATD3FP32`)
1. **Deadzone L2 Penalty (`pre_tanh_reg_mode="deadzone"`):**
   $$\mathcal{L}_{\text{reg}} = \lambda \cdot \frac{\sum_{b,n} m_{b,n} \cdot \frac{1}{d_c}\sum_{i=1}^{d_c} \max(0, |z_{b,n,i}| - R)^2}{\max(1, \sum_{b,n} m_{b,n})}, \quad R = 2.5.$$
   Zero gradient distortion inside $|z_i| \le R$; smooth quadratic restoring pull outside.
2. **Classic L2 (`pre_tanh_reg_mode="l2"`):** Existing V398 formula $\lambda \cdot \text{mean}(z^2)$ (exact backward compatibility).
3. **Optional SOP (`pre_tanh_reg_mode="sop"`, Wang et al., ICML 2020):**
   $$G = \frac{1}{d_c}\sum_{i=1}^{d_c} |z_i|, \qquad \tilde{z} = \frac{z}{\max(1, G)}, \qquad a = \tanh(\tilde{z}).$$
   *(Provided strictly as an optional ablation; not default in `q1_layernorm` because it couples heterogeneous UAV motion and power channels.)*

#### Checkpoint Serialization & Normalizer Wiring
- Register `self.obs_norm = EmpiricalObsNormalizerFP32(...)` and `self.rew_norm = ReturnScaledRewardNormalizerFP32(...)` as `nn.Module` attributes on `CanonicalMATD3FP32` / `CanonicalMASACFP32` when enabled, and expose `update_normalizers(obs, reward, done, alive)` with the exact same signature as `FastMATD3SimbaV2FP32` / `FlashMASACDistFP32`.
- Keep raw unnormalized `obs` and `reward` in `GpuRingReplayFP32`; normalize on-the-fly in `act()` and `update()`.
- Ensure `save()` / `load()` persist `self.state_dict()` (which includes `obs_norm`, `rew_norm`, `_BatchedLayerNormFP32`, `actor`, `critic`, targets, `log_alpha_*`, `alpha_*_opt`), `actor_opt.state_dict()`, `critic_opt.state_dict()`, `config`, and `update_steps`, with dynamic `rew_norm.G_r` resize on `load()` if `num_envs` changes.

---

### 3.2 High-Convergence `FastMATD3SimbaV2FP32` V399 Upgrade (`fast_matd3_simbav2_fp32.py`)

#### Architectural Invariant & Exact Cauchy–Schwarz Continuous Head Bound
In `SimbaV2Actor`, the output of the final `HyperLERPBlock` (or `HyperEmbedder` if `num_blocks == 0`) is strictly L2-normalized onto the unit hypersphere:
$$\|h\|_2 = 1 \quad \text{identically for every input } s.$$
For each continuous action channel $i \in \{0, \dots, d_c - 1\}$, $z_i = w_i^\top h + b_i$. Applying the **joint weight-and-bias ball projection** after every actor optimizer step:
$$s_i = \|w_i\|_2 + |b_i|, \qquad \gamma_i = \min\!\left(1.0,\; \frac{R}{\max(s_i, \varepsilon)}\right), \qquad (w_i, b_i) \leftarrow (\gamma_i w_i,\; \gamma_i b_i)$$
with **default $R = 2.5$** (`cont_head_bound_r: float = 2.5`, set `<= 0.0` to disable for ablations) yields:
- **Exact hard bound:** $|z_i| \le \|w_i\|_2 \|h\|_2 + |b_i| = \|w_i\|_2 + |b_i| \le 2.5$ for **all** states $s$ and all updates;
- **Strict zero `sat99`:** $|a_i| = |\tanh(z_i)| \le \tanh(2.5) \approx 0.986614 < 0.99 \implies \texttt{sat99} \equiv 0.0\%$;
- **Strict Jacobian floor:** $\operatorname{sech}^2(z_i) = 1 - \tanh^2(z_i) \ge \operatorname{sech}^2(2.5) \approx 0.026592 > 0$.

#### Exact PyTorch Implementation (Handling Both `share_actor=True` and `share_actor=False` + Zero-Drift Mask)
Notice the exact V398 tensor shapes in `SimbaV2Actor`:
- When `share_actor=True`: `self.head` is `nn.Linear(H, cont_dim + disc_dim)` $\implies$ `weight` has shape `(out_dim, H)`, `bias` has shape `(out_dim,)`.
- When `share_actor=False`: `self.head` is `_BatchedOutputLinear(K, H, cont_dim + disc_dim)` $\implies$ `weight` has shape `(K, H, out_dim)`, `bias` has shape `(K, 1, out_dim)`.

```python
@torch.no_grad()
def project_active_cont_head_(
    actor: SimbaV2Actor,
    actor_active: torch.Tensor,  # (1,) bool if share_actor else (K,) bool
    radius: float = 2.5,
    eps: float = 1e-8,
) -> None:
    """Branchless, zero-sync, zero-drift joint Cauchy-Schwarz bound on continuous head rows only."""
    if radius <= 0.0:
        return
    c = actor.cont_dim
    if c <= 0:
        return
    if actor.share_actor:
        # head: nn.Linear -> weight (out, H), bias (out,)
        w = actor.head.weight.data[:c, :]           # (c, H)
        b = actor.head.bias.data[:c]                # (c,)
        w_norm = torch.linalg.vector_norm(w, ord=2, dim=-1)
        total = w_norm + b.abs()
        scale = (radius / total.clamp_min(eps)).clamp_max(1.0)
        # Gate by actor_active[0] without host sync
        active = actor_active.view(1).to(dtype=torch.float32)
        eff_scale = torch.where(active > 0.5, scale, torch.ones_like(scale))
        w.mul_(eff_scale.unsqueeze(-1))
        b.mul_(eff_scale)
    else:
        # head: _BatchedOutputLinear -> weight (K, H, out), bias (K, 1, out)
        w = actor.head.weight.data[:, :, :c]        # (K, H, c)
        b = actor.head.bias.data[:, :, :c]          # (K, 1, c)
        w_norm = torch.linalg.vector_norm(w, ord=2, dim=1)       # (K, c)
        total = w_norm + b.squeeze(1).abs()                       # (K, c)
        scale = (radius / total.clamp_min(eps)).clamp_max(1.0)    # (K, c)
        active = actor_active.view(-1, 1).to(dtype=torch.bool)    # (K, 1)
        eff_scale = torch.where(active, scale, torch.ones_like(scale))
        w.mul_(eff_scale.unsqueeze(1))                            # (K, 1, c)
        b.mul_(eff_scale.unsqueeze(1))                            # (K, 1, c)
```
*Discrete logits `[c:]` are strictly untouched.*

#### Additional Locked V399 Upgrades for `FastMATD3SimbaV2FP32`
1. **Small Continuous Head Init:** Initialize continuous head slice (`[:c]`) to `U(-3e-3, 3e-3)` and `bias=0` (configurable via `cont_head_init_scale: float = 3e-3`), then call `project_active_cont_head_` at init so `||w_i||_2 + |b_i| <= R` holds from step 0.
2. **Critic Warmup Gate:** Add `critic_warmup_updates: int = 100` to `FastMATD3SimbaV2Config`. In `update()`, increment `self.update_steps += 1` (or gate cleanly): run the actor update + Polyak EMA **only when** `self.update_steps > int(self.cfg.critic_warmup_updates) and (self.update_steps % int(self.cfg.policy_delay) == 0)`. During warmup, still update `target_critic` via `polyak_active_distributional_` every `policy_delay` steps (or every step) so bootstrapped C51 targets track the warming critic!
3. **Post-Step Projection Call Order in `update()`:**
   ```python
   self.actor_opt.step(actor_active)
   normalize_active_hyperdense_weights_(self.actor, actor_active)
   project_active_cont_head_(self.actor, actor_active, radius=self.cfg.cont_head_bound_r)
   ```
4. **Zero-Sync GPU Saturation Telemetry:** Add `return_pre_tanh: bool = False` to `SimbaV2Actor.forward()`. Inside `update()` (when actor updates run; otherwise return cached/zero 0-D GPU tensors), compute branchlessly on GPU with zero host sync:
   - `actor_sat95`: `(pi_pre_tanh.detach().abs() > 1.8317808).to(torch.float32)` masked-mean over `alive` (and `valid_sample`)
   - `actor_sat99`: `(pi_pre_tanh.detach().abs() > 2.6466524).to(torch.float32)` masked-mean over `alive` (and `valid_sample`)
   - `actor_tanh_grad_mean`: `(1.0 - pi_cont_raw.detach().pow(2))` masked-mean over `alive` (exact $\operatorname{sech}^2(z)$)
   - `actor_cont_head_norm`: mean of `||w_i||_2 + |b_i|` across continuous head rows (0-D FP32 GPU tensor)
5. **Checkpoint Save/Load:** `FastMATD3SimbaV2FP32.save()` and `load()` already persist `model_state_dict`, `actor_opt`, `critic_opt`, `config`, and `update_steps` (including dynamic resize of `rew_norm.G_r` and `env_noise_scales`). Verify new config fields (`cont_head_bound_r`, `critic_warmup_updates`, `cont_head_init_scale`) serialize via `asdict(self.cfg)` and round-trip cleanly.

---

### 3.3 High-Convergence `FlashMASACDistFP32` V399 Stability & Determinism Check (`flash_masac_dist_fp32.py`)

**Audit Verdict:** `FlashMASACDistFP32` is **already architecturally sound and V398-hardened**. No structural redesign is needed. Specifically, V398 already locks:
- `FlashSACEmbedder` + `FlashSACBlock` + `UnitRMSNorm` + post-step `normalize_active_hyperdense_weights_`
- `EmpiricalObsNormalizerFP32` + `ReturnScaledRewardNormalizerFP32`
- `EnsembleFlashSACCritic` supporting both `"c51"` and `"hl_gauss"` ($\sigma_{\text{ratio}}=0.75$)
- Exact **Radial-Tanh** unit-disk diffeomorphism (`xy_geometry="radial_disk"`) with exact $\log|\det J_f(z)|$ and `project_xy=False`
- `BranchlessMaskedAdamFP32` for dual auto-$\alpha$ (`alpha_c_opt`, `alpha_d_opt`) + `ZeroDriftMaskedAdamFP32` for `actor_opt`, `critic_opt`
- Full `save()` / `load()` with `rew_norm.G_r` dynamic resize.

**Minimal V399 Parity Additions (Low-Risk, Backward-Compatible):**
1. Add `critic_warmup_updates: int = 0` to `FlashMASACDistConfig` (default `0` preserves exact V398 behavior; when `> 0`, skip actor + alpha updates while `self.update_steps < critic_warmup_updates`, continuing critic + target_critic EMA).
2. Add zero-sync GPU saturation telemetry (`actor_sat95`, `actor_sat99`, `actor_tanh_grad_mean`, `actor_cont_head_norm`) to `FlashMASACDistFP32.update()` return dict (measured on `mean` / sampled pre-tanh `z`) for direct 4-way diagnostic parity across all four learners.
3. **Do NOT enable a hard `R=2.5` head bound by default on `FlashMASACDistFP32`:** (a) SAC's exact `tanh` / Radial-Tanh entropy force already prevents deterministic logit runaway; (b) `UnitRMSNorm` outputs $\|h\|_2 = \sqrt{d}$ (not $1$), so any optional bound would require $M_h = \sqrt{d}$ in the Cauchy–Schwarz denominator; (c) clamping Gaussian `mean` too tightly can distort SAC's entropy equilibrium.

---

### 3.4 Kaggle 2×T4 Strict-FP32, Zero-Sync & Determinism Contracts

1. **Deterministic Strict-FP32 Runtime Header:**
   ```python
   os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
   torch.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False
   torch.use_deterministic_algorithms(True, warn_only=True)
   ```
2. **Branchless Exploration Noise Resampling:** Never write `if dones.sum() > 0:` (FastTD3 line 309 anti-pattern); always resample via `torch.where(done_mask, new_scales, noise_scales)`.
3. **Batched GPU Telemetry Flush:** Accumulate 0-D GPU tensors in `ZeroSyncTelemetry` and execute **one** `.cpu().tolist()` sync per `log_interval` (never per gradient step).
4. **2×T4 Parallel Topology:** Run 2 independent seeds concurrently (`CUDA_VISIBLE_DEVICES=0` and `1`) rather than DDP over PCIe Gen3, for exact `2.0×` seed throughput.

---

### 3.5 Phase 3 Verification & Unit-Test Checklist

Before signing off V399, Phase 3 Coding Team must verify in `test_baselines_and_replay.py`:
1. **Vanilla Backward Compatibility:** `CanonicalMATD3FP32(preset="vanilla")` and `CanonicalMASACFP32(preset="vanilla")` match V398 parameter counts, forward outputs, and `state_dict` keys identically.
2. **Q1 LayerNorm Placement & Zero-Drift:** In `preset="q1_layernorm"` with `share_actor=False` / `share_critic=False`, verify `_BatchedLayerNormFP32` has exact zero parameter & optimizer-state drift on masked-out agents, and no LayerNorm follows the final output head.
3. **Exact Cauchy–Schwarz Hard Bound:** In `FastMATD3SimbaV2FP32` (`share_actor=True` and `share_actor=False`, `cont_head_bound_r=2.5`), verify after adversarial large gradients that:
   - $\max_i (\|w_i\|_2 + |b_i|) \le 2.5 + 10^{-6}$,
   - $\max |z_i| \le 2.5 + 10^{-5}$ and `actor_sat99 == 0.0` identically,
   - discrete logits `[cont_dim:]` are unaffected by projection,
   - inactive agents (`actor_active[k] == False`) experience **exact zero** weight/bias change.
4. **Critic Warmup Gate:** Verify actor parameters remain bitwise identical for `update_steps <= critic_warmup_updates` while critic & target critic update normally.
5. **Checkpoint Round-Trip:** Save and reload all 4 learners (`vanilla`, `q1_layernorm`, `FastMATD3SimbaV2FP32`, `FlashMASACDistFP32`) including `obs_norm`, `rew_norm`, optimizers, and `update_steps`; verify identical next-step `act()` and `update()` outputs under deterministic FP32.
