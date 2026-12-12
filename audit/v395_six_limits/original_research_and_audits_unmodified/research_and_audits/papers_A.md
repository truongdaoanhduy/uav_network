# Group 1A Research Report: Q1/A* Off-Policy CTDE MARL Convergence, Stability, and Speed

**Target Regime**: Off-policy CTDE MARL (`MATD3` & `MASAC`) on massively parallel GPU simulators (`num_envs = 1024`, `batch_size = 2048`, strict FP32, no AMP), controlling hybrid continuous+discrete multi-UAV actions (2D horizontal flight velocity on the unit disk $\mathbb{B}_2(0, 1)$ + continuous transmit power + discrete routing/relay peer selection) under sparse/delayed Age-of-Information (AoI) and Packet Delivery Ratio (PDR) rewards.

**Evidence Base**: Peer-reviewed Q1/A* papers (ICML, ICLR, NeurIPS, AAAI, CoRL, RSS, JMLR, IEEE TWC) cross-referenced with verified upstream code patterns in `audit_v3/github_scout/upstream_simbav2_flashsac.md` and Track 3 limitation record `T3-LIMIT-07`.

---

## Executive Synthesis: Why Vanilla Off-Policy CTDE Fails at `num_envs=1024, batch_size=2048`

In GPU-parallel multi-UAV simulation, vanilla `MATD3` and `MASAC` suffer from four coupled failure modes:
1. **Critic Divergence & Plasticity Loss**: Centralized critics take concatenated joint states and joint actions $(s, a_1, \dots, a_N)$, amplifying extrapolation error and feature/weight norm growth under non-stationary multi-agent bootstrapping.
2. **Reward & Observation Scale Drift**: Multi-component AoI/PDR/energy/collision rewards span orders of magnitude across training phases; MSE Bellman regression produces exploding or vanishing gradients as return variance shifts.
3. **Action-Geometry Support Mismatch (`T3-LIMIT-07`)**: Component-wise $\tanh$ maps $\mathbb{R}^2 \to (-1, 1)^2$ (unit square), whereas UAV horizontal kinematics enforce $\|v_{xy}\|_2 \le v_{\max}$ (unit disk $\mathbb{B}_2(0, 1)$). Setting `project_xy=True` breaks the TanhNormal bijection and biases MASAC entropy; setting `project_xy=False` causes behavior-policy vs. physics support mismatch.
4. **Delayed Credit Assignment & Hybrid Exploration Collapse**: 1-step TD propagates delayed AoI/delivery rewards slowly across multi-hop UAV trajectories, while unannealed Gumbel-Softmax and homogeneous exploration noise stall joint flight–routing discovery.

| Bottleneck | Authoritative Q1/A* Solutions | Recommended Adoption for V394 MATD3/MASAC (Strict FP32) |
| :--- | :--- | :--- |
| **1. Critic Stability & Plasticity** | RLPD (Ball et al., ICML 2023); CrossQ (Bhatt et al., ICLR 2024); SimBa (Lee et al., ICLR 2025); SimbaV2 (Lee et al., ICML 2025); C51 (Bellemare et al., ICML 2017); HL-Gauss (Farebrother et al., ICML 2024) | **P0**: LayerNorm/RMSNorm or SimbaV2 hyperspherical `HyperLERPBlock` + post-step weight normalization; **P0/P1**: Distributional categorical critic (C51 `num_atoms=101` or HL-Gauss with $\sigma/\Delta z = 0.75$) replacing scalar MSE. |
| **2. Obs & Reward Scaling** | Running Empirical ObsNorm (SimBa/FastTD3); Return-Scaled RewardNorm (FastTD3, arXiv:2505.22642; FlashSAC, RSS 2026); PopArt (van Hasselt et al., NeurIPS 2016; Hessel et al., AAAI 2019) | **P0**: GPU Welford/Chan `EmpiricalNormalization` (`eps=1e-2`, zero host sync); **P0**: Return-scaled `RewardNormalizer` with `terminated \| truncated` return reset and `terminated`-only TD masking. |
| **3. MASAC Unit-Disk Geometry (`T3-LIMIT-07`)** | Exact radial-tanh diffeomorphism $a_{xy} = \tanh(\|u\|_2)\frac{u}{\|u\|_2}$ ($\mathbb{R}^2 \to \mathbb{B}_2(0,1)$) | **P0**: Replace component-wise $\tanh$ on $(v_x, v_y)$ with exact bijective radial-tanh + FP32 overflow/underflow-free closed-form $\log|\det J(u)|$ (verified symbolically via SymPy & numerically in FP32 PyTorch). |
| **4. Hybrid Actions & Delayed AoI Credit** | PQL (Li et al., ICML 2023); FastTD3 (Seo et al., 2025); D4PG (Barth-Maron et al., ICLR 2018); Fedus et al. (ICML 2020); Gumbel-Softmax (Jang et al., ICLR 2017); MADDPG (Lowe et al., NeurIPS 2017); HASAC (Liu et al., ICLR 2024) | **P0**: Truncation-safe $n$-step returns ($n \in \{1, 3\}$); **P1**: Per-env mixed exploration noise $[\sigma_{\min}, \sigma_{\max}] = [0.05, 0.4\text{--}0.8]$ resampled on `done`; **P1**: Gumbel-Softmax temperature annealing ($\tau: 1.0 \to 0.2\text{--}0.5$) + separate continuous/discrete entropy targets in MASAC. |

---

## 1. Critic Stability, Plasticity & Distributional Value Learning

### 1.1 LayerNorm & BatchNorm in Off-Policy Critics: RLPD & CrossQ

* **RLPD**: Philip J. Ball, Laura Smith, Ilya Kostrikov, and Sergey Levine, *"Efficient Online Reinforcement Learning with Offline Data"*, **ICML 2023** (PMLR 202; arXiv:2302.02948).
  * **Core Mechanism**: Demonstrates that inserting **LayerNorm** into critic MLPs (between linear layers and activations) bounds the intermediate feature representation $\psi_\theta(s, a)$ onto a fixed-radius sphere, directly preventing catastrophic Q-value extrapolation on out-of-distribution (OOD) actions without requiring explicit behavior constraints.
  * **Key Result**: For a critic $Q_{\theta, w}(s, a) = w^\top \mathrm{LN}(\psi_\theta(s, a)) + b$, the magnitude of $Q$ is strictly bounded by $\|w\|_2 \cdot \|\mathrm{LN}(\psi_\theta)\|_2 + |b|$, eliminating unbounded divergence under high update-to-data (UTD) ratios or off-policy replay drift.
  * **Relevance to CTDE MARL**: In centralized critics $Q_i(s, a_1, \dots, a_N)$, joint action combinations are overwhelmingly OOD during early training; LayerNorm is a zero-hyperparameter, batch-size-invariant stabilizer that works identically in strict FP32.

* **CrossQ**: Aditya Bhatt, Daniel Palenicek, Boris Belousov, Max Argus, Artemij Amiranashvili, Thomas Brox, and Jan Peters, *"CrossQ: Batch Normalization in Deep Reinforcement Learning for Greater Sample Efficiency and Simplicity"*, **ICLR 2024**.
  * **Core Mechanism**: Replaces target networks with **joined forward passes through Batch Normalization (or Batch Renormalization)** inside wider critic networks. Current state-action pairs $(s_t, a_t)$ from replay and next state-action pairs $(s_{t+1}, \tilde{a}_{t+1})$ sampled from the current policy are concatenated into a single batch of size $2B$ before passing through the critic:
    $$\mathcal{L}_\theta = \mathbb{E}\left[\left(Q_\theta(s_t, a_t) - \left(r_t + \gamma\,\mathrm{sg}\bigl(Q_\theta(s_{t+1}, \tilde{a}_{t+1})\bigr)\right)\right)^2\right]$$
    so BatchNorm moments reflect a 50/50 mixture of the behavior and target policy distributions.
  * **Caution for CTDE MARL at `num_envs=1024`**: While CrossQ removes target networks and cuts UTD to 1 on single-agent MuJoCo, BatchNorm introduces cross-sample coupling across agents/environments and requires careful eval-mode running-stat tracking. In multi-agent CTDE with non-stationary teammate policies, **LayerNorm / RMSNorm / Hyperspherical L2Norm** (RLPD, SimBa, SimbaV2, FlashSAC) is strictly safer and cleaner than BatchNorm because it is sample-independent and avoids train/eval moment mismatch.

### 1.2 Simplicity Bias & Hyperspherical Normalization: SimBa, SimbaV2 & FlashSAC

* **SimBa**: Hojoon Lee, Dongyoon Hwang, Donghu Kim, Hyunseung Kim, Jun Jet Tai, Kaushik Subramanian, Peter R. Wurman, Jaegul Choo, Peter Stone, and Takuma Seno, *"SimBa: Simplicity Bias for Scaling Up Parameters in Deep Reinforcement Learning"*, **ICLR 2025 (Spotlight)** (arXiv:2410.09754).
  * **Core Mechanism**: Injects simplicity bias into RL networks via three components: (i) running-statistics observation normalization (`RSNorm`), (ii) pre-norm residual feedforward blocks providing a direct linear pathway from input to output, and (iii) LayerNorm controlling feature magnitudes.

* **SimbaV2**: Hojoon Lee, Youngdo Lee, Takuma Seno, Donghu Kim, Peter Stone, and Jaegul Choo, *"Hyperspherical Normalization for Scalable Deep Reinforcement Learning"*, **ICML 2025 (Spotlight)** (arXiv:2502.15280).
  * **Core Mechanism**: Identifies that standard RL networks suffer from simultaneous **feature norm growth**, **parameter (weight) norm growth** (which shrinks the effective learning rate $\eta_{\text{eff}} \propto \eta / \|W\|_2^2$, causing plasticity loss), and **gradient norm variance**. SimbaV2 constrains all three:
    1. **Hyperspherical Feature Normalization (`l2normalize`)**: Projects activations onto the unit hypersphere $\tilde{x} = \frac{x}{\|x\|_2 + \epsilon}$ ($\epsilon = 10^{-8}$).
    2. **HyperEmbedder**: Appends a constant shift axis $c_{\text{shift}} = 3.0$ before L2 normalization (preventing radial information collapse near the origin), followed by bias-free orthogonal `HyperDense`, a learnable per-channel `Scaler`, and L2 normalization.
    3. **HyperLERPBlock**: Replaces additive residuals (which grow norm linearly with depth) with hyperspherical linear interpolation (`expansion = 4`):
       $$x_{\ell+1} = \mathrm{L2Norm}\!\Bigl(x_\ell + \alpha_\ell \odot \bigl(\mathrm{HyperMLP}(x_\ell) - x_\ell\bigr)\Bigr)$$
    4. **Weight Projection**: After every optimizer step, normalizes rows/columns of weight matrices onto the unit hypersphere (`normalize_parameters()`), keeping the effective learning rate constant throughout training and preventing dormant neurons.

* **FlashSAC**: Donghu Kim, Youngdo Lee, Minho Park, Kinam Kim, I Made Aswin Nahendra, Takuma Seno, Sehee Min, Daniel Palenicek, Florian Vogt, Danica Kragic, Jan Peters, Jaegul Choo, and Hojoon Lee, *"FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control"*, **RSS 2026** (arXiv:2604.04539).
  * **Core Mechanism**: Scales SimbaV2-style SAC directly to our exact GPU-parallel regime: `num_envs = 1024`, `batch_size = 2048`, large replay buffer (up to 10M transitions), low UTD (`2 / 1024` gradient steps per env transition), and explicit bounding of weight, feature, and gradient norms (`FlashSACEmbedder` $\to$ `FlashSACBlock` $\to$ `UnitRMSNorm` $\to$ batched `EnsembleCategoricalValue` `(num_qs, B, num_atoms)`).
  * **Upstream Code Pattern (`upstream_simbav2_flashsac.md`)**: Calls `actor.normalize_parameters()` and `critic.normalize_parameters()` post-step; disables `critic.requires_grad_(False)` during actor backward; uses fused CUDA Adam (`fused=True`) and `torch._foreach_*` EMA updates.

### 1.3 Distributional Categorical Critics: C51 & HL-Gauss ("Stop Regressing")

* **C51 (Categorical Distributional RL)**: Marc G. Bellemare, Will Dabney, and Rémi Munos, *"A Distributional Perspective on Reinforcement Learning"*, **ICML 2017** (PMLR 70; arXiv:1707.06887).
  * **Core Mechanism**: Models the full return distribution $Z(s, a)$ over $M$ fixed uniformly spaced atoms $z_k = v_{\min} + k \Delta z$ ($k = 0, \dots, M-1$, $\Delta z = \frac{v_{\max} - v_{\min}}{M - 1}$; typically $M = 51$ or $101$ in FastTD3/SimbaV2/FlashSAC).
  * **Cramér-Projected Distributional Bellman Update**: For each atom $z_j$ of the target network distribution $p_{\theta'}(s', a')$, the Bellman-shifted support is clamped to $[v_{\min}, v_{\max}]$:
    $$\hat{\mathcal{T}} z_j = \mathrm{clip}\!\bigl(r + \gamma (1 - d_{\text{term}}) z_j,\; v_{\min},\; v_{\max}\bigr)$$
    and projected linearly onto adjacent bins $l = \lfloor b_j \rfloor$, $u = \lceil b_j \rceil$ where $b_j = (\hat{\mathcal{T}} z_j - v_{\min}) / \Delta z$, minimizing cross-entropy $\mathcal{L}_{\text{CE}}(\theta) = -\sum_{k=0}^{M-1} m_k \log p_{\theta, k}(s, a)$. The scalar Q-value for actor gradients is $Q_\theta(s, a) = \sum_{k=0}^{M-1} z_k p_{\theta, k}(s, a)$.

* **HL-Gauss ("Stop Regressing")**: Jesse Farebrother, Jordi Orbay, Quan Vuong, Adrien Ali Taïga, Yevgen Chebotar, Ted Xiao, Alex Irpan, Sergey Levine, Pablo Samuel Castro, Aleksandra Faust, Aviral Kumar, and Rishabh Agarwal, *"Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"*, **ICML 2024** (PMLR 235; arXiv:2403.03950).
  * **Core Mechanism**: Replaces MSE Bellman regression with **Histogram Loss with Gaussian label smoothing (HL-Gauss)** over $M$ bin edges $[e_0, e_1, \dots, e_M]$ covering $[v_{\min}, v_{\max}]$. Given scalar TD target $y = r + \gamma(1 - d_{\text{term}}) Q_{\theta'}(s', a')$ (with optional $-\alpha \log \pi(a'|s')$ in MASAC), the target categorical probabilities are integrated from $\mathcal{N}(y, \sigma^2)$ via the error function $\mathrm{erf}$:
    $$p_k(y) = \Phi\!\left(\frac{e_{k+1} - y}{\sigma}\right) - \Phi\!\left(\frac{e_k - y}{\sigma}\right) = \frac{1}{2}\left[\mathrm{erf}\!\left(\frac{e_{k+1} - y}{\sqrt{2}\sigma}\right) - \mathrm{erf}\!\left(\frac{e_k - y}{\sqrt{2}\sigma}\right)\right]$$
    normalized over $[v_{\min}, v_{\max}]$, with recommended smoothing ratio **$\sigma / \Delta z = 0.75$** (Farebrother et al., 2024, §3.1 & Appendix C.3).
  * **Why Categorical Cross-Entropy Beats MSE for Multi-UAV AoI/PDR**:
    * Bounded gradients ($\nabla_{\text{logits}} \mathcal{L}_{\text{CE}} = p_\theta - p_{\text{target}} \in [-1, 1]^M$), immune to outlier TD spikes from sudden UAV collisions or packet drops.
    * Preserves representation rank and prevents value-function degradation over long training horizons.
    * **C51 vs. HL-Gauss Choice**: C51 (used in FastTD3, SimbaV2, FlashSAC) tracks full multi-modal return uncertainty (ideal when CSMA/CA channel contention creates bimodal delivery/drop returns); HL-Gauss is even simpler to drop into existing twin-critic MATD3/MASAC because it projects the *already-computed* scalar min-critic target $y = r + \gamma(\min_{j=1,2} Q_j' - \alpha \log \pi')$ directly to a smoothed categorical distribution with zero change to the double-Q target formula.

---

## 2. Observation & Reward Scaling

### 2.1 Running Empirical Observation Normalization (`EmpiricalNormalization`)

* **Sources**: SimBa (Lee et al., ICLR 2025), SimbaV2 (Lee et al., ICML 2025), FastTD3 (Seo et al., arXiv:2505.22642, 2025), FlashSAC (Kim et al., RSS 2026, arXiv:2604.04539).
* **Algorithm**: Maintains GPU-resident running statistics $(\mu_t, \sigma_t^2, n_t)$ updated via parallel Chan/Welford batch moment merging with zero CPU–GPU host synchronization:
  $$\hat{o} = \frac{o - \mu_t}{\sqrt{\sigma_t^2} + \epsilon}, \qquad \epsilon = 10^{-2}$$
* **Critical CTDE Implementation Rule**:
  * Store **raw (unnormalized)** observations in the replay buffer and normalize on-the-fly during sampling (and during actor rollout with `update=False` at eval). Storing pre-normalized observations causes stale-statistic drift across a 1M–10M replay buffer.
  * For heterogeneous multi-UAV observation vectors (coordinates in $[0, 1000]\text{ m}$, AoI counters in $[0, 200]$, queue lengths, binary link masks), `EmpiricalNormalization` with $\epsilon = 10^{-2}$ prevents near-constant features from blowing up while equalizing gradient conditioning across all input modalities.

### 2.2 Return-Scaled Reward Normalization vs. PopArt

* **FastTD3**: Younggyo Seo, Carmelo Sferrazza, Haoran Geng, Michal Nauman, Zhao-Heng Yin, and Pieter Abbeel, *"FastTD3: Simple, Fast, and Capable Reinforcement Learning for Humanoid Control"*, **arXiv:2505.22642** (May–Jun 2025).
* **FlashSAC**: Donghu Kim et al., **RSS 2026** (arXiv:2604.04539) & `upstream_simbav2_flashsac.md`.
* **Return-Scaled Reward Normalization (`RewardNormalizer`)**:
  * Tracks per-environment discounted returns online on GPU:
    $$G_t = \gamma (1 - d_{\text{reset}, t}) G_{t-1} + r_t, \qquad d_{\text{reset}, t} = \mathrm{terminated}_t \lor \mathrm{truncated}_t$$
  * Scales rewards by a bounded return-dispersion factor so that discounted Q-values remain strictly inside the fixed categorical support $[-g_{\max}, g_{\max}]$ (e.g., $g_{\max} = 10$ or matching `[v_min, v_max]`):
    $$\tilde{r}_t = \frac{r_t}{\max\!\bigl(\mathrm{std}(G) + \epsilon,\; \max(|G|) / g_{\max}\bigr)}$$
  * **CRITICAL Termination vs. Truncation Invariant (FlashSAC)**:
    * `RewardNormalizer` **MUST** reset $G_t$ on `terminated | truncated` so episode boundaries do not corrupt return variance across time-limit resets.
    * The Bellman TD target **MUST** mask bootstrapping on `terminated` **ONLY** (`1 - terminated`, NOT `1 - truncated`), preserving infinite-horizon value continuity at fixed-horizon UAV episode limits!

* **PopArt**:
  * Hado van Hasselt, Arthur Guez, Matteo Hessel, Volodymyr Mnih, and David Silver, *"Learning values across many orders of magnitude"*, **NeurIPS 2016** (arXiv:1602.07714).
  * Matteo Hessel, Hubert Soyer, Lasse Espeholt, Wojciech Czarnecki, Simon Schmitt, and Hado van Hasselt, *"Multi-Task Deep Reinforcement Learning with PopArt"*, **AAAI 2019** (Vol. 33, pp. 3796–3803).
  * **Core Mechanism**: Parameterizes the unnormalized value as $Q_{\mu,\sigma,\theta}(s, a) = \sigma \cdot (w^\top h_\theta(s, a) + b) + \mu$. Whenever running target statistics $(\mu, \sigma) \to (\mu_{\text{new}}, \sigma_{\text{new}})$ update, PopArt applies the **Preserving Outputs Precisely (POP)** linear-layer correction:
    $$w_{\text{new}} = \frac{\sigma}{\sigma_{\text{new}}} w, \qquad b_{\text{new}} = \frac{\sigma b + \mu - \mu_{\text{new}}}{\sigma_{\text{new}}}$$
    so $Q_{\mu_{\text{new}}, \sigma_{\text{new}}, \theta_{\text{new}}}(s, a) \equiv Q_{\mu, \sigma, \theta}(s, a)$ identically before the next gradient step.
  * **Comparison & Recommendation**:
    * If using a **scalar MSE critic**, PopArt is superior to raw reward scaling because it avoids non-stationarity in target values stored across replay.
    * If using a **distributional categorical critic (C51 / HL-Gauss)** with fixed support $[v_{\min}, v_{\max}]$, **return-scaled `RewardNormalizer` (FastTD3 / SimbaV2 / FlashSAC)** is strictly preferred: it keeps returns cleanly mapped onto $[v_{\min}, v_{\max}]$ without distorting atom spacing or requiring PopArt weight rescaling on categorical logits.

---

## 3. Exact Unit-Disk Continuous Action Geometry for MASAC (`T3-LIMIT-07`)

### 3.1 Root Cause of `T3-LIMIT-07`

In `TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json`, `T3-LIMIT-07` documents that baseline MASAC intentionally set `project_xy=False` to preserve the standard TanhNormal log-Jacobian, leaving a mismatch whenever the UAV physics engine projects $(v_x, v_y)$ onto the circular speed disk $\|v_{xy}\|_2 \le v_{\max}$:
* Standard SAC squashes each coordinate independently: $a_x = \tanh(u_x)$, $a_y = \tanh(u_y) \in (-1, 1)^2$, placing $\left(1 - \frac{\pi}{4}\right) \approx 21.5\%$ of the square's area outside the unit disk $\mathbb{B}_2(0, 1)$.
* Applying post-hoc radial clipping $a \mapsto a / \max(1, \|a\|_2)$ is **non-injective** (many-to-one on the corners), creating a singular probability mass on the boundary circle $\partial\mathbb{B}_2(0, 1)$ where no smooth Jacobian exists.

### 3.2 Exact Bijective Radial-Tanh Diffeomorphism & 2D Jacobian Proof

Define the radial-tanh squashing map $f : \mathbb{R}^2 \to \mathbb{B}_2(0, 1) = \{a \in \mathbb{R}^2 : \|a\|_2 < 1\}$ by:
$$a_{xy} = f(u) = \begin{cases} \dfrac{\tanh(r)}{r}\, u, & r = \|u\|_2 > 0, \\[6pt] 0, & u = 0. \end{cases}$$

**Properties**:
1. **$C^\infty$ Bijection (Diffeomorphism)**: Since $g(r) = \tanh(r)$ is strictly increasing from $[0, \infty)$ onto $[0, 1)$ with odd Taylor series $\tanh(r)/r = 1 - \frac{1}{3}r^2 + \frac{2}{15}r^4 - \cdots$ (a smooth function of $r^2 = u_1^2 + u_2^2$), $f$ is $C^\infty$ everywhere including $u = 0$. Its exact closed-form inverse $f^{-1} : \mathbb{B}_2(0, 1) \to \mathbb{R}^2$ is:
   $$u = f^{-1}(a_{xy}) = \frac{\mathrm{atanh}(\|a_{xy}\|_2)}{\|a_{xy}\|_2}\, a_{xy}, \qquad \lim_{\|a_{xy}\|_2 \to 0} \frac{\mathrm{atanh}(\|a_{xy}\|_2)}{\|a_{xy}\|_2} = 1.$$

2. **Exact $2 \times 2$ Jacobian Matrix**: Differentiating $f_i(u) = \frac{\tanh(r)}{r} u_i$ with $\frac{\partial r}{\partial u_j} = \frac{u_j}{r}$ and $\frac{d}{dr}\!\left(\frac{\tanh r}{r}\right) = \frac{r\,\mathrm{sech}^2(r) - \tanh(r)}{r^2}$:
   $$J_f(u) = \frac{\tanh(r)}{r}\, I_2 + \frac{\mathrm{sech}^2(r) - \frac{\tanh(r)}{r}}{r^2}\, u u^\top = \mathrm{sech}^2(r)\, \hat{u}\hat{u}^\top + \frac{\tanh(r)}{r}\,\bigl(I_2 - \hat{u}\hat{u}^\top\bigr)$$
   where $\hat{u} = u / r$.

3. **Exact Eigenvalues & Closed-Form Determinant**:
   * Along the radial unit vector $\hat{u}$: eigenvalue $\lambda_1 = \mathrm{sech}^2(r) = 1 - \tanh^2(r) > 0$.
   * Along the orthogonal tangential unit vector $\hat{u}^\perp$: eigenvalue $\lambda_2 = \frac{\tanh(r)}{r} > 0$.
   * Therefore, for all $u \in \mathbb{R}^2$ (and in general $d$ dimensions, $\det J_f(u) = \left(\frac{\tanh r}{r}\right)^{d-1}(1 - \tanh^2 r)$):
     $$\det J_f(u) = \lambda_1 \lambda_2 = \frac{\tanh(r)}{r}\bigl(1 - \tanh^2(r)\bigr) > 0, \qquad \lim_{r \to 0^+} \det J_f(u) = 1$$
     $$\log |\det J_f(u)| = \log\!\left(\frac{\tanh(r)}{r}\right) + \log\!\bigl(1 - \tanh^2(r)\bigr).$$

4. **Change-of-Variables Policy Log-Density for MASAC**:
   For a diagonal (or full-covariance) Gaussian pre-squash policy $u \sim \mathcal{N}(\mu_\phi(o), \Sigma_\phi(o))$:
   $$\log \pi_\phi(a_{xy} \mid o) = \log \mathcal{N}\!\bigl(u;\, \mu_\phi(o), \Sigma_\phi(o)\bigr) - \log|\det J_f(u)|.$$
   For the full hybrid UAV action $a = (a_{xy}, a_{\text{pwr}}, a_{\text{route}})$ with independent heads conditioned on $o$:
   $$\log \pi_\phi(a \mid o) = \underbrace{\log \mathcal{N}(u_{xy}) - \log|\det J_{\text{disk}}(u_{xy})|}_{\text{2D unit-disk flight}} + \underbrace{\log \mathcal{N}(u_{\text{pwr}}) - \log(1 - \tanh^2(u_{\text{pwr}}))}_{\text{1D scalar transmit power}} + \underbrace{\log \mathrm{Cat}(a_{\text{route}} \mid o)}_{\text{discrete routing}}.$$

### 3.3 Symbolic & Strict FP32 Numerical Verification

Verified directly in Python via **SymPy** and **64-bit central finite differences** + **strict FP32 PyTorch autograd**:
* **SymPy exact check**: `simplify(J.det() - (tanh(r)/r)*(1 - tanh(r)**2)) == 0`.
* **64-bit finite-difference agreement**: Absolute error $< 1.6 \times 10^{-9}$ for $r \in [10^{-6}, 2.0]$ and $< 5.2 \times 10^{-7}$ at $r = 5.0$.
* **Why Naive FP32 Implementation Fails**:
  * At $r = 0$: `tanh(0)/0` yields `NaN`, and `d/du ||u||_2` yields `0/0 = NaN` in autograd.
  * At $r \ge 9.5$ in FP32: `tanh(r)` rounds to `1.0f`, so `1.0f - tanh(r)^2 == 0.0f` and `log(0.0f) == -inf` (producing `NaN` actor gradients!).
* **Exact Overflow/Underflow-Free FP32 Algebraic Identity**:
  * For $r < 10^{-3}$ ($r^2 < 10^{-6}$), use the even-power Taylor series (depends **only** on $r^2$, never $\sqrt{r^2}$, so autograd at $u = 0$ is exact with zero `NaN`s):
    $$\frac{\tanh(r)}{r} = 1 - \frac{1}{3} r^2 + \frac{2}{15} r^4, \qquad \log|\det J_f(u)| = -\frac{4}{3} r^2 + \frac{37}{90} r^4.$$
  * For $r \ge 10^{-3}$, rewrite using $\tanh(r) = \frac{1 - e^{-2r}}{1 + e^{-2r}}$ and $\mathrm{sech}^2(r) = \frac{4 e^{-2r}}{(1 + e^{-2r})^2}$:
    $$\log|\det J_f(u)| = \log\!\bigl(-\mathrm{expm1}(-2r)\bigr) - 3\log\!\bigl(1 + e^{-2r}\bigr) + 2\log 2 - 2r - \log r.$$
  * **FP32 Stress Test Results** (PyTorch `torch.float32`, forward + `.backward()`):
    * $u = (0, 0)$: $\|a_{xy}\|_2 = 0.0$, $\log|\det J| = 0.0$, $\nabla_u(a_x + a_y + \log|\det J|) = (1.0, 1.0)$ (exact, zero NaN).
    * $u = (10, 0)$: naive FP32 gives `-inf`; stable FP32 gives `-20.916290` vs. FP64 exact `-20.916291`.
    * $u = (50, 0)$: naive FP32 gives `-inf`; stable FP32 gives `-102.525734` vs. FP64 exact `-102.525729`, $\nabla_u = (-2.02, 0.02)$ (exact, zero NaN/Inf).

```python
import math
import torch

def radial_tanh_squash_and_log_det(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact C^inf bijective map R^2 -> B_2(0, 1) and log|det J(u)| in strict FP32."""
    r2 = (u * u).sum(dim=-1, keepdim=True)
    small = r2 < 1e-6  # r < 1e-3
    # Mask before sqrt so backward() never evaluates d/dx sqrt(x) at x = 0
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))

    scale_small = 1.0 - r2 * (1.0 / 3.0) + (r2 * r2) * (2.0 / 15.0)
    scale_large = torch.tanh(r_safe) / r_safe
    a_xy = u * torch.where(small, scale_small, scale_large)

    ld_small = -(4.0 / 3.0) * r2 + (37.0 / 90.0) * (r2 * r2)
    neg_2r = -2.0 * r_safe
    e_neg_2r = torch.exp(neg_2r)
    ld_large = (
        torch.log((-torch.expm1(neg_2r)).clamp_min(1e-38))
        - 3.0 * torch.log1p(e_neg_2r)
        + 2.0 * math.log(2.0)
        - 2.0 * r_safe
        - torch.log(r_safe)
    )
    log_det = torch.where(small, ld_small, ld_large).squeeze(-1)
    return a_xy, log_det
```

> **Note on MATD3**: MATD3's deterministic actor can also adopt $a_{xy} = \tanh(\|u\|_2)\frac{u}{\|u\|_2}$ (without needing the Jacobian term) so that MATD3 and MASAC share **identical** unit-disk action geometry and `project_xy` parity with MAPPO.

---

## 4. Hybrid Continuous–Discrete Actions & Multi-Agent Credit Assignment

### 4.1 $n$-Step Returns ($n \in \{1, 3\}$) for Delayed AoI/PDR Rewards

* **D4PG**: Gabriel Barth-Maron, Matthew W. Hoffman, David Budden, Will Dabney, Dan Horgan, Dhruva TB, Alistair Muldal, Nicolas Heess, and Timothy Lillicrap, *"Distributed Distributional Deterministic Policy Gradients"*, **ICLR 2018** (arXiv:1804.08617).
* **Experience Replay Scaling**: William Fedus, Prajit Ramachandran, Rishabh Agarwal, Yoshua Bengio, Hugo Larochelle, Mark Rowland, and Will Dabney, *"Revisiting Fundamentals of Experience Replay"*, **ICML 2020** (PMLR 119; arXiv:2007.06700).
* **FastTD3**: Younggyo Seo et al., **arXiv:2505.22642** (2025) — explicitly highlights $n$-step return stabilization on parallel GPU buffers (with boundary fix for `n_steps > 1`).
* **Equation & Truncation-Safe Rule**:
  $$R_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k \left(\prod_{j=0}^{k-1} (1 - d_{\text{reset}, t+j})\right) r_{t+k}, \qquad y_t^{(n)} = R_t^{(n)} + \gamma^{n_{\text{eff}}} (1 - d_{\text{term}, t+n_{\text{eff}}-1})\, Q_{\theta'}(s_{t+n_{\text{eff}}}, a')$$
  where the rollout window stops early at any `terminated | truncated` boundary ($n_{\text{eff}} \le n$), and bootstrapping is masked only if the final step in the window was `terminated`.
* **Why $n = 3$ (vs. $n = 1$) for UAV AoI/PDR**:
  * Fedus et al. (ICML 2020) show that uncorrected $n$-step returns ($n \approx 3$) are uniquely synergistic with large replay buffers (1M–10M transitions), accelerating value propagation across delayed rewards while incurring negligible off-policy bias when `num_envs = 1024` keeps replay data fresh.
  * For multi-UAV relay routing, a packet forwarded at step $t$ may require 2–3 CSMA/CA slots to reach the BS and reduce AoI; $n = 3$ directly bridges multi-hop credit assignment without the variance explosion of $n \ge 5$ in multi-agent non-stationary environments. Run an explicit $n \in \{1, 3\}$ ablation.

### 4.2 Hybrid Action Spaces, Gumbel-Softmax Annealing & Multi-Agent Coordination

* **Foundational CTDE Off-Policy Baselines**:
  * **MADDPG**: Ryan Lowe, Yi Wu, Aviv Tamar, Jean Harb, Pieter Abbeel, and Igor Mordatch, *"Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"*, **NeurIPS 2017** (p. 6379–6390) — introduced CTDE with centralized critics and **Gumbel-Softmax** for differentiable discrete communication/routing actions.
  * **TD3**: Scott Fujimoto, Herke van Hoof, and David Meger, *"Addressing Function Approximation Error in Actor-Critic Methods"*, **ICML 2018** (PMLR 80; arXiv:1802.09477) — clipped double Q-learning, delayed policy updates, and target policy smoothing.
  * **MATD3**: Johannes Ackermann, Volker Gabler, Takayuki Osa, and Masashi Sugiyama, *"Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics"*, **NeurIPS 2019 Deep RL Workshop** (arXiv:1910.01465) — extends TD3's clipped double critics to centralized multi-agent critics.
  * **HASAC**: Jiarong Liu, Yifan Zhong, Siyi Hu, Haobo Fu, Qiang Fu, Xiaojun Chang, and Yaodong Yang, *"Maximum Entropy Heterogeneous-Agent Reinforcement Learning"*, **ICLR 2024 (Spotlight)** (arXiv:2306.10715) — proves monotonic improvement and convergence to Quantal Response Equilibrium (QRE) for cooperative MaxEnt MARL, preventing premature collapse to suboptimal Nash equilibria.
  * **Hybrid Control**: Michael Neunert, Abbas Abdolmaleki, Markus Wulfmeier, Thomas Lampe, Jost Tobias Springenberg, Roland Hafner, Francesco Romano, Jonas Buchli, Nicolas Heess, and Martin Riedmiller, *"Continuous-Discrete Reinforcement Learning for Hybrid Control in Robotics"*, **CoRL 2019** (arXiv:2001.00449) — demonstrates that factorized native hybrid policies with **separate entropy/KL constraints** for continuous vs. discrete heads outperform continuous-relaxation approximations.

* **Gumbel-Softmax Temperature Annealing**:
  * Eric Jang, Shixiang Gu, and Ben Poole, *"Categorical Reparameterization with Gumbel-Softmax"*, **ICLR 2017** (arXiv:1611.01144).
  * For discrete routing/peer selection logits $\ell \in \mathbb{R}^K$ (with invalid-peer action masking $\ell_j = -\infty$ for unreachable peers):
    $$y_k = \frac{\exp\!\bigl((\ell_k + g_k)/\tau\bigr)}{\sum_{j=1}^K \exp\!\bigl((\ell_j + g_j)/\tau\bigr)}, \qquad g_k \sim \mathrm{Gumbel}(0, 1)$$
    using the Straight-Through (ST) estimator $y_{\text{ST}} = \mathrm{one\_hot}(\arg\max_k y_k) + (y - \mathrm{sg}(y))$ so the simulator receives valid discrete peer IDs while gradients flow smoothly to the actor.
  * **Temperature Schedule**: Exponential/cosine annealing $\tau(t) = \max\bigl(\tau_{\min},\; \tau_0 \exp(-c t)\bigr)$ from $\tau_0 = 1.0$ down to $\tau_{\min} = 0.2\text{--}0.5$ (never $\tau < 0.1$, which causes exploding gradient variance in FP32).
  * **MASAC Hybrid Entropy Separation**: In MASAC, **do not** lump continuous differential entropy and discrete Shannon entropy under a single temperature $\alpha$! Maintain **two separate auto-tuned temperatures** $(\alpha_{\text{cont}}, \alpha_{\text{disc}})$ with distinct targets:
    * Continuous head (3D: 2D unit disk + 1D power): $\mathcal{H}_{\text{target, cont}} = -d_{\text{cont}} = -3.0$ (or FlashSAC's unified entropy target).
    * Discrete routing head ($K_{\text{valid}}$ reachable peers): $\mathcal{H}_{\text{target, disc}} = \beta \log(K_{\text{eff}})$ with $\beta \in [0.3, 0.6]$, or exact discrete Q-expectation where tractable.

### 4.3 Per-Environment Mixed Exploration Noise Diversity (PQL & FastTD3)

* **PQL**: Zechu Li, Tao Chen, Zhang-Wei Hong, Anurag Ajay, and Pulkit Agrawal, *"Parallel Q-Learning: Scaling Off-policy Reinforcement Learning under Massively Parallel Simulation"*, **ICML 2023** (PMLR 202; arXiv:2307.12983).
* **FastTD3**: Younggyo Seo et al., **arXiv:2505.22642** (2025) & `upstream_simbav2_flashsac.md`.
* **Core Mechanism**: In massively parallel GPU simulation (`num_envs = 1024`), assigning a single scalar exploration noise $\sigma = 0.1$ to all 1024 environments causes redundant trajectories and poor state-action coverage. Instead, sample a **per-environment noise scale** $\sigma_e \sim \mathcal{U}[\sigma_{\min}, \sigma_{\max}]$ (e.g., `[0.05, 0.4]` in FastTD3 / `[0.05, 0.8]` in `fast_td3_simbav2.py`), held constant over each episode for temporally coherent exploration and resampled **only on `done`** via `torch.where(done, new_noise, cur_noise)`.
* **Impact on MATD3**: Low-$\sigma_e$ environments collect near-greedy high-return trajectories for accurate Q-bootstrapping, while high-$\sigma_e$ environments discover distant UAV relay topologies and escape local hovering optima.

---

## 5. Concrete Prioritized Implementation Blueprint (Strict FP32, `num_envs=1024, batch_size=2048`)

### P0 — Mandatory Structural Fixes (Convergence & Mathematical Soundness)
1. **Exact Radial-Tanh Unit-Disk Head for MASAC (`T3-LIMIT-07`)**:
   * Replace component-wise $\tanh$ on $(v_x, v_y)$ with `radial_tanh_squash_and_log_det(u_xy)` (Section 3.3) so $a_{xy} \in \mathbb{B}_2(0, 1)$ bijectively with exact FP32-safe $\log|\det J(u)|$.
   * Apply the same radial-tanh squash (without Jacobian) to MATD3's $(v_x, v_y)$ head to guarantee exact action-space parity across MAPPO, MATD3, and MASAC.
2. **Critic Normalization & Weight Control**:
   * Add `LayerNorm` (RLPD) or `SimbaV2` hyperspherical `HyperLERPBlock` + post-step `normalize_parameters()` to centralized critics in both MATD3 and MASAC.
3. **GPU-Resident `EmpiricalNormalization` + Return-Scaled `RewardNormalizer`**:
   * Normalize raw observations on-the-fly (`eps=1e-2`, zero host syncs).
   * Scale rewards via discounted return statistics (`terminated | truncated` resets return accumulator; `terminated` ONLY masks TD bootstrap).
4. **Distributional Categorical Critic (C51 `num_atoms=101` or HL-Gauss $\sigma/\Delta z = 0.75$)**:
   * Replace scalar MSE critic loss with categorical cross-entropy over `[-v_max, v_max]` aligned with `RewardNormalizer`'s `g_max`.

### P1 — High-Leverage Speed & Hybrid-Action Gains
5. **Truncation-Safe $n$-Step Replay ($n \in \{1, 3\}$)**: Add ring-buffer $n$-step accumulation on GPU with strict episode-boundary termination/truncation handling.
6. **Per-Env Mixed Exploration Noise for MATD3**: $\sigma_e \sim \mathcal{U}[0.05, 0.4]$ (ablate up to `0.8`), resampled on `done` via `torch.where`.
7. **Hybrid MASAC Decoupled Entropy + Gumbel-Softmax Annealing**: Separate $(\alpha_{\text{cont}}, \alpha_{\text{disc}})$ dual auto-tuning; anneal Gumbel-Softmax $\tau: 1.0 \to 0.3$ for MATD3 discrete routing head.
8. **GPU Throughput Hygiene (Strict FP32)**: Use `fused=True` Adam on CUDA, `critic.requires_grad_(False)` during actor backward, batched twin-critic weights `(2, B, dim)` (FlashSAC pattern), `torch._foreach_*` EMA updates, and low UTD (`2`–`4` gradient steps per 1024-env rollout step with `batch_size = 2048`).

---

## 6. Authoritative Reference List

1. **Ackermann, J., Gabler, V., Osa, T., & Sugiyama, M.** (2019). *Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics*. NeurIPS 2019 Deep RL Workshop. arXiv:1910.01465.
2. **Ball, P. J., Smith, L., Kostrikov, I., & Levine, S.** (2023). *Efficient Online Reinforcement Learning with Offline Data* (RLPD). ICML 2023, PMLR 202. arXiv:2302.02948.
3. **Barth-Maron, G., Hoffman, M. W., Budden, D., Dabney, W., Horgan, D., TB, D., Muldal, A., Heess, N., & Lillicrap, T.** (2018). *Distributed Distributional Deterministic Policy Gradients* (D4PG). ICLR 2018. arXiv:1804.08617.
4. **Bellemare, M. G., Dabney, W., & Munos, R.** (2017). *A Distributional Perspective on Reinforcement Learning* (C51). ICML 2017, PMLR 70. arXiv:1707.06887.
5. **Bhatt, A., Palenicek, D., Belousov, B., Argus, M., Amiranashvili, A., Brox, T., & Peters, J.** (2024). *CrossQ: Batch Normalization in Deep Reinforcement Learning for Greater Sample Efficiency and Simplicity*. ICLR 2024.
6. **Farebrother, J., Orbay, J., Vuong, Q., Taïga, A. A., Chebotar, Y., Xiao, T., Irpan, A., Levine, S., Castro, P. S., Faust, A., Kumar, A., & Agarwal, R.** (2024). *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL* (HL-Gauss). ICML 2024, PMLR 235. arXiv:2403.03950.
7. **Fedus, W., Ramachandran, P., Agarwal, R., Bengio, Y., Larochelle, H., Rowland, M., & Dabney, W.** (2020). *Revisiting Fundamentals of Experience Replay*. ICML 2020, PMLR 119. arXiv:2007.06700.
8. **Fujimoto, S., van Hoof, H., & Meger, D.** (2018). *Addressing Function Approximation Error in Actor-Critic Methods* (TD3). ICML 2018, PMLR 80. arXiv:1802.09477.
9. **Hessel, M., Soyer, H., Espeholt, L., Czarnecki, W., Schmitt, S., & van Hasselt, H.** (2019). *Multi-Task Deep Reinforcement Learning with PopArt*. AAAI 2019, 33(01), 3796–3803.
10. **Jang, E., Gu, S., & Poole, B.** (2017). *Categorical Reparameterization with Gumbel-Softmax*. ICLR 2017. arXiv:1611.01144.
11. **Kim, D., Lee, Y., Park, M., Kim, K., Nahendra, I. M. A., Seno, T., Min, S., Palenicek, D., Vogt, F., Kragic, D., Peters, J., Choo, J., & Lee, H.** (2026). *FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control*. RSS 2026. arXiv:2604.04539.
12. **Lee, H., Hwang, D., Kim, D., Kim, H., Tai, J. J., Subramanian, K., Wurman, P. R., Choo, J., Stone, P., & Seno, T.** (2025). *SimBa: Simplicity Bias for Scaling Up Parameters in Deep Reinforcement Learning*. ICLR 2025 (Spotlight). arXiv:2410.09754.
13. **Lee, H., Lee, Y., Seno, T., Kim, D., Stone, P., & Choo, J.** (2025). *Hyperspherical Normalization for Scalable Deep Reinforcement Learning* (SimbaV2). ICML 2025 (Spotlight). arXiv:2502.15280.
14. **Li, Z., Chen, T., Hong, Z.-W., Ajay, A., & Agrawal, P.** (2023). *Parallel Q-Learning: Scaling Off-policy Reinforcement Learning under Massively Parallel Simulation* (PQL). ICML 2023, PMLR 202, 19440–19459. arXiv:2307.12983.
15. **Liu, J., Zhong, Y., Hu, S., Fu, H., Fu, Q., Chang, X., & Yang, Y.** (2024). *Maximum Entropy Heterogeneous-Agent Reinforcement Learning* (HASAC). ICLR 2024 (Spotlight). arXiv:2306.10715.
16. **Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I.** (2017). *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments* (MADDPG). NeurIPS 2017.
17. **Neunert, M., Abdolmaleki, A., Wulfmeier, M., Lampe, T., Springenberg, J. T., Hafner, R., Romano, F., Buchli, J., Heess, N., & Riedmiller, M.** (2020). *Continuous-Discrete Reinforcement Learning for Hybrid Control in Robotics*. CoRL 2019. arXiv:2001.00449.
18. **Seo, Y., Sferrazza, C., Geng, H., Nauman, M., Yin, Z.-H., & Abbeel, P.** (2025). *FastTD3: Simple, Fast, and Capable Reinforcement Learning for Humanoid Control*. arXiv:2505.22642.
19. **van Hasselt, H., Guez, A., Hessel, M., Mnih, V., & Silver, D.** (2016). *Learning values across many orders of magnitude* (PopArt). NeurIPS 2016. arXiv:1602.07714.
