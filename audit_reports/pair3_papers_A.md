# Agent 3A Report — Q1/A* Literature Review: Anti-Saturation & Modern Stabilized MATD3/MASAC Baselines

**Date:** 2026-12-12  
**Role:** Agent 3A (Q1/A* Literature Researcher: Anti-Saturation & Modern Q1 MATD3/MASAC Baselines)  
**Scope:** (1) Verified Q1/A* evidence that modern TD3/SAC/MATD3/MASAC baselines legitimately incorporate LayerNorm, ObsNorm, small head initialization, and bounded pre-activations; (2) Mathematical derivations and exact equations for five anti-saturation and online-convergence mechanisms in deterministic and stochastic hybrid-action MARL; (3) Clean architectural and experimental trade-off matrix for `CanonicalMATD3FP32`, `CanonicalMASACFP32`, `FastMATD3SimbaV2FP32`, and `FlashMASACDistFP32`.

---

## 1. Q1/A* Evidence: Modern Stabilized TD3/SAC/MATD3/MASAC Baselines vs. Raw 2018 Unnormalized MLPs

A persistent misconception in MARL benchmarking is that a "canonical" TD3, SAC, MATD3, or MASAC baseline must replicate raw 2018 unnormalized 2-layer ReLU MLPs without observation normalization, feature normalization, or output-head guards. Across top-tier venues (ICML, NeurIPS, ICLR, RSS, JMLR, and IEEE TWC/JSAC), the 2023–2026 literature explicitly establishes that **unnormalized actor-critic MLPs suffer from feature/weight norm explosion, dormant neurons, plasticity loss, Q-value extrapolation, and `tanh` pre-activation saturation**, and that **LayerNorm / RMSNorm, running observation normalization (RSNorm/ObsNorm), small final-layer initialization, and distributional critics are now standard, reviewer-expected baseline components**—provided they are disclosed transparently and ablated cleanly against unnormalized defaults.

### 1.1 Verified Q1/A* Reference Catalog

| Method / Study | Authors | Venue & Year | Verified URL | Exact Architectural / Stabilization Detail |
| :--- | :--- | :--- | :--- | :--- |
| **RLPD** | Philip J. Ball, Laura Smith, Ilya Kostrikov, Sergey Levine | **ICML 2023** (PMLR 202) | [PMLR](https://proceedings.mlr.press/v202/ball23a/ball23a.pdf) · [arXiv](https://arxiv.org/html/2302.02948v4) | Adds **LayerNorm** to off-policy SAC critics/networks (Algorithm 1, §5.1). Proves LayerNorm bounds intermediate representations, improves gradient conditioning, and empirically prevents catastrophic Q-value extrapolation without extra algorithmic complexity. |
| **Plasticity & LayerNorm** | Clare Lyle, Zeyu Zheng, Evgenii Nikishin, Bernardo Ávila Pires, Razvan Pascanu, Will Dabney (2023); Lyle et al. (2024) | **ICML 2023** (PMLR 202) & **arXiv 2024** | [arXiv:2402.18762](https://arxiv.org/abs/2402.18762) · [arXiv:2407.01800](https://arxiv.org/abs/2407.01800) | Demonstrates that LayerNorm preserves plasticity (trainability), mitigates dormant neurons, and improves loss-landscape conditioning in non-stationary RL; identifies weight-norm growth shrinking the **effective learning rate (ELR)** as the mechanism behind LayerNorm saturation if weights remain unbounded. |
| **CrossQ** | Aditya Bhatt, Daniel Palenicek, Boris Belousov, Max Argus, Artemij Amiranashvili, Thomas Brox, Jan Peters | **ICLR 2024 (Spotlight)** | [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/file/f381114cf5aba4e45552869863deaaa7-Paper-Conference.pdf) · [OpenReview](https://openreview.net/forum?id=PczQtTsTIX) | Applies **BatchNorm / BatchRenorm** inside SAC and **CrossQ (TD3)** critics with a single concatenated forward pass of `(s, a)` and `(s', \pi(s'))` to eliminate target-network distribution mismatch; achieves 4× faster wall-clock and 20× fewer gradient steps than REDQ/DroQ at UTD = 1. |
| **Bitter Lesson of Actor-Critic** | Michal Nauman, Michał Bortkiewicz, Mateusz Ostaszewski, Piotr Miłoś, Tomasz Trzciński, Marek Cygan | **ICML 2024** | [arXiv:2403.00514](https://arxiv.org/html/2403.00514v2) | Large-scale factorial study of SAC regularization (CDQ, LayerNorm, Spectral Norm, Weight Decay, Resets). Finds **LayerNorm** is the single most effective network regularizer for controlling gradient norms, preventing overestimation, and enabling SAC to solve high-dimensional Dog/Humanoid tasks. |
| **BRO** | Michal Nauman, Mateusz Ostaszewski, Krzysztof Jankowski, Piotr Miłoś, Marek Cygan | **NeurIPS 2024 (Spotlight)** | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/file/cd3b5d2ed967e906af24b33d6a356cac-Paper-Conference.pdf) · [arXiv](https://arxiv.org/pdf/2405.16158) | Introduces **BroNet** (residual MLP blocks where **every fully connected layer is augmented with LayerNorm**), distributional critic, and optimistic exploration; explicitly states LayerNorm is essential to unlocking critic scaling and suppressing overestimation without pessimistic CDQ. |
| **Stop Regressing (HL-Gauss)** | Jesse Farebrother, Jordi Orbay, Quan Vuong, Adrien Ali Taïga, Yevgen Chebotar, Ted Xiao, Alex Irpan, Sergey Levine, Pablo Samuel Castro, Aleksandra Faust, Aviral Kumar, Rishabh Agarwal | **ICML 2024** (PMLR 235) | [arXiv:2403.03950](https://arxiv.org/abs/2403.03950) · [PMLR](https://raw.githubusercontent.com/mlresearch/v235/main/assets/farebrother24a/farebrother24a.pdf) | Replaces MSE TD regression with categorical cross-entropy using **Histogram Loss with Gaussian smoothing (HL-Gauss)**. Consistently improves scalability and gradient stability across ResNets, Transformers, and robotic control by mitigating noisy bootstrapped targets. |
| **SimBa** | Hojoon Lee, Dongyoon Hwang, Donghu Kim, Hyunseung Kim, Jun Jet Tai, Kaushik Subramanian, Peter R. Wurman, Jaegul Choo, Peter Stone, Takuma Seno | **ICLR 2025 (Spotlight)** | [arXiv:2410.09754](https://arxiv.org/abs/2410.09754) | Integrates three baseline-compatible components into SAC/TD3/PPO: **(i) Running Statistics Observation Normalization (RSNorm/ObsNorm)**, **(ii) pre-LN residual feedforward blocks**, and **(iii) post-trunk LayerNorm** to control feature magnitudes and inject simplicity bias. |
| **SimbaV2** | Hojoon Lee et al. (KAIST / Sony AI) | **ICML 2025 (Spotlight)** (PMLR 267) | [arXiv:2502.15280](https://arxiv.org/abs/2502.15280) · [PMLR](https://raw.githubusercontent.com/mlresearch/v267/main/assets/lee25u/lee25u.pdf) | Extends SimBa with **Hyperspherical Normalization**: RSNorm + shift-and-$\ell_2$-projection onto the unit hypersphere $\mathbb{S}^{d-1}$, LERP residual blocks, per-step $\ell_2$ weight projection onto the unit sphere, and a **distributional critic with return-scaled reward normalization** to keep feature, weight, and gradient norms and ELR bounded. |
| **FastTD3** | Younggyo Seo, Carmelo Sferrazza, Haoran Geng, Michal Nauman, Zhao-Heng Yin, Pieter Abbeel | **arXiv 2025** (UC Berkeley) | [arXiv:2505.22642](https://arxiv.org/abs/2505.22642) · [Project](https://younggyo.me/fast_td3/) | High-throughput off-policy TD3 combining **parallel simulation**, **large-batch updates**, **observation normalization**, **C51 distributional twin critics**, low UTD ratio, and optional SimbaV2 trunk (`fast_td3_simbav2.py`). Note: in massively parallel regimes (128–4096 envs), vanilla FastTD3 reports LayerNorm/SimBa residual paths were not always required for raw wall-clock speed, whereas SimbaV2 remains advantageous in lower-diversity or tighter-norm regimes. |
| **FlashSAC** | Donghu Kim, Youngdo Lee, Minho Park, Kinam Kim, I Made Aswin Nahendra, Takuma Seno, Sehee Min, Daniel Palenicek, Florian Vogt, Danica Kragic, Jan Peters, Jaegul Choo, Hojoon Lee | **RSS 2026** | [RSS 2026](https://www.roboticsproceedings.org/rss22/p099.pdf) · [arXiv:2604.04539](https://arxiv.org/abs/2604.04539) · [Project](https://holiday-robot.github.io/FlashSAC/) | Scales SAC with **inverted residual blocks**, **pre-activation BatchNorm + Cross-Batch Value Prediction**, **post-RMSNorm** before value/policy heads, **unit-sphere weight normalization**, **categorical distributional critic with adaptive return-scaled reward normalization**, and a **unified entropy target** ($\bar{\mathcal{H}} = \frac{1}{2}|\mathcal{A}|\log(2\pi e \sigma_{\text{tgt}}^2)$). Markedly more stable than FastTD3 on high-dimensional control. |
| **BenchMARL** | Matteo Bettini, Amanda Prorok, Vincent Moens | **JMLR 2024** (25(217):1–10) | [JMLR](https://www.jmlr.org/papers/v25/23-1612.html) · [PDF](https://www.jmlr.org/papers/volume25/23-1612/23-1612.pdf) | Standardized MARL library (TorchRL backend) for **MASAC, MADDPG, MAPPO** with decoupled YAML configs for `MlpConfig` (supporting configurable `norm_class=LayerNorm`, activation, and depth) across shared hyperparameters for reproducible baseline comparisons. |
| **HARL** | Yifan Zhong, Jakub Grudzien Kuba, Xidong Feng, Siyi Hu, Jiaming Ji, Yaodong Yang | **JMLR 2024** (25(32):1–67) | [JMLR](https://jmlr.org/papers/v25/23-0488.html) · [arXiv:2304.09870](https://arxiv.org/abs/2304.09870) | Official JMLR benchmark for cooperative MARL (**HATD3, HADDPG, HASAC, MATD3, MADDPG**). Standardizes feature/observation normalization (`use_feature_normalization` / LayerNorm) and orthogonal / small-gain final-layer initialization across all off-policy and on-policy MARL baselines. |
| **SOP (Output Normalization)** | Che Wang, Yanqiu Wu, Quan Vuong, Keith Ross | **ICML 2020** (PMLR 119:10070–10080) | [ICML Poster](https://icml.cc/virtual/2020/poster/5994) · [PMLR](https://proceedings.mlr.press/v119/wang20x.html) | Proposes actor pre-activation normalization $z / \max(1, \frac{1}{d}\sum_k |z_k|)$ before `tanh` in TD3/DDPG to curb simultaneous logit growth (note: bounds *mean* magnitude, not per-dimension `sat99`, and introduces a radial null-space when $G > 1$). |
| **Foundational Init & ObsNorm** | T. P. Lillicrap et al. (**DDPG**, ICLR 2016); M. Andrychowicz et al. (**ICLR 2021**); S. Fujimoto et al. (**TD3**, ICML 2018); T. Haarnoja et al. (**SAC**, ICML 2018); R. Lowe et al. (**MADDPG**, NeurIPS 2017); J. Ackermann et al. (**MATD3**, NeurIPS DRLW 2019); S. Iqbal & F. Sha (**MAAC**, ICML 2019) | **ICLR / ICML / NeurIPS 2016–2021** | [DDPG](https://arxiv.org/abs/1509.02971) · [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) · [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html) · [MADDPG](https://arxiv.org/abs/1706.02275) · [MATD3](https://arxiv.org/abs/1910.01465) · [MAAC](https://arxiv.org/abs/1810.02912) · [Andrychowicz](https://arxiv.org/abs/2006.05990) | DDPG (§7) explicitly initializes final actor/critic weights uniformly in **$[-3\times 10^{-3}, 3\times 10^{-3}]$** to prevent initial `tanh` saturation; Andrychowicz et al. (ICLR 2021) empirically show **observation normalization** and **0.01 final-layer policy scaling** are among the highest-impact design choices across >250k RL runs. |
| **IEEE TWC UAV MARL** | Xiaoya Zheng et al. (**IEEE TWC 2024**); Multi-UAV ISAC MASAC (**IEEE TWC 2023**) | **IEEE TWC 2023–2024** | [TWC 2024](https://doi.org/10.1109/TWC.2024.3400523) · [TWC 2023](https://doi.org/10.1109/TWC.2023.3260304) | Wireless UAV trajectory + power/beamforming papers in IEEE TWC explicitly incorporate **LayerNorm** inside SAC/actor-critic encoders to stabilize multi-scale radio/kinematic observations (path-loss, SINR, AoI, position) and benchmark decentralized **MASAC** / **MATD3** baselines. |

### 1.2 Why Q1 Reviewers Accept (and Expect) Stabilized Baselines
1. **Fairness against strawman baselines:** Comparing a modern proposed method (e.g., SimbaV2 or FlashSAC) only against an unnormalized 2018 MLP that saturates `tanh` at update 100 invites immediate reviewer rejection for beating a broken strawman. Following **RLPD (ICML 2023)**, **BRO (NeurIPS 2024)**, **SimBa (ICLR 2025)**, **BenchMARL (JMLR 2024)**, and **HARL (JMLR 2024)**, the Q1 standard is to report:
   - **Vanilla Canonical Baseline** (raw unnormalized MLP, `pre_tanh_l2_weight=0`, `actor_feature_norm=False`) for exact historical comparability, **and**
   - **Q1-Stabilized Canonical Baseline** (adding LayerNorm + ObsNorm + small head init / bounded pre-act guard) so any remaining gain of the proposed method is cleanly attributable to its core algorithmic contributions (hyperspherical scaling, distributional critic, radial action geometry) rather than trivial normalization fixes.

---

## 2. Q1/A* Solutions for Both `tanh` Saturation AND Online Convergence

In deterministic (MATD3/FastTD3) and stochastic (MASAC/FlashSAC) continuous+discrete MARL, `tanh` saturation ($|a_i| \ge 0.99 \iff |z_i| \ge \operatorname{arctanh}(0.99) \approx 2.6467$) kills policy-gradient flow because:
$$\frac{\partial \tanh(z_i)}{\partial z_i} = \operatorname{sech}^2(z_i) = 1 - \tanh^2(z_i) \le 0.0199 \quad \text{for } |z_i| \ge 2.6467.$$
In MATD3, unlike SAC/MASAC (where the Jacobian log-determinant term $\alpha \sum_i \log(1 - \tanh^2(z_i))$ contributes an inward restoring gradient $-2\alpha \tanh(z_i)$ on the actor loss $\alpha \log\pi - Q$, per Haarnoja et al., ICML 2018 Appendix C), a deterministic actor has **no intrinsic inward regularizer**—any noisy or monotonic critic gradient $\nabla_a Q$ pushes $z_i$ outward until $\operatorname{sech}^2(z_i) \to 0$. Below are the five mathematically grounded Q1/A* mechanisms that jointly solve saturation and online convergence, together with their exact proofs and formal limitations.

---

### 2.1 Hyperspherical Trunk + Jointly Bounded Output Head ($\|w_i\|_2 + |b_i| \le R$)

**References:** SimbaV2 (Lee et al., ICML 2025), FlashSAC (Kim et al., RSS 2026).

#### Exact Architecture & Equations
Let $h \in \mathbb{R}^d$ be the penultimate trunk feature vector. In a hyperspherical trunk (SimbaV2 `HyperEmbedder` + `HyperLERPBlock` or FlashSAC `UnitRMSNorm` scaled by $1/\sqrt{d}$):
$$h = \frac{\tilde{h}}{\|\tilde{h}\|_2 + \varepsilon}, \quad \text{so strictly } \|h\|_2 \le 1 \quad (\text{and } \|h\|_2 = 1 \text{ when } \tilde{h} \neq 0, \varepsilon \to 0).$$
For each continuous action channel $i \in \{1,\dots,d_c\}$, the linear output head computes the pre-activation logit:
$$z_i = w_i^\top h + b_i, \quad w_i \in \mathbb{R}^d,\; b_i \in \mathbb{R}.$$
After each optimizer step, enforce the **joint weight-and-bias ball projection** on every continuous output row $i$ (leaving discrete logits and inactive-agent rows untouched):
$$\gamma_i = \min\!\left(1,\; \frac{R}{\|w_i\|_2 + |b_i| + \varepsilon}\right), \qquad (w_i, b_i) \leftarrow (\gamma_i w_i,\; \gamma_i b_i).$$

#### Theorem & Proof (Strict Pre-Tanh Bound and Jacobian Floor)
**Proposition 1.** *If $\|h\|_2 \le 1$ and $\|w_i\|_2 + |b_i| \le R$ for a fixed radius $R > 0$, then for every input state $s$:*
1. $|z_i| \le R$ strictly;
2. $|a_i| = |\tanh(z_i)| \le \tanh(R) < 1$;
3. $\dfrac{\partial a_i}{\partial z_i} = \operatorname{sech}^2(z_i) \ge \operatorname{sech}^2(R) > 0$.

**Proof.** By the triangle inequality and the **Cauchy–Schwarz inequality**:
$$|z_i| = |w_i^\top h + b_i| \le |w_i^\top h| + |b_i| \le \|w_i\|_2 \|h\|_2 + |b_i|.$$
Since $\|h\|_2 \le 1$, $\|w_i\|_2 \|h\|_2 \le \|w_i\|_2$, yielding:
$$|z_i| \le \|w_i\|_2 + |b_i| \le R.$$
Because $\tanh(\cdot)$ is odd and strictly increasing and $\operatorname{sech}^2(\cdot)$ is even and strictly decreasing on $[0,\infty)$, it follows immediately that $|a_i| \le \tanh(R)$ and:
$$\frac{\partial a_i}{\partial z_i} = 1 - \tanh^2(z_i) = \operatorname{sech}^2(z_i) \ge \operatorname{sech}^2(R) > 0. \qquad \square$$

#### Concrete Numerical Values & Crucial Caveats
- At $R = 2.5$: $|a_i| \le \tanh(2.5) \approx 0.986614 < 0.99$ (guaranteeing **`sat99 = 0%`** identically across all states and updates) and $\operatorname{sech}^2(2.5) \approx 0.026592$.
- **Why weight-only clipping fails:** Constraining only $\|w_i\|_2 \le R$ leaves $b_i$ unbounded, so $|z_i|$ can still exceed $R$ via bias drift (confirmed empirically in V398 stress runs where weight-only clamping still leaked `sat99 > 0`, whereas joint $\|w_i\|_2 + |b_i| \le 2.5$ held `sat99 = 0%`).
- **Why unit-norm features are necessary:** On an unnormalized MLP (`CanonicalMATD3FP32` without feature normalization), $\|h\|_2$ is unbounded and grows with training; therefore $\|w_i\|_2 + |b_i| \le R$ does **not** bound $|z_i|$ unless $h$ is first projected to $\|h\|_2 \le 1$ (e.g., $\ell_2$-normalization or $\text{RMSNorm}(h)/\sqrt{d}$).
- **What this does NOT guarantee alone:** $\operatorname{sech}^2(R) > 0$ only lower-bounds the local `tanh` derivative $\partial a_i / \partial z_i$. Full policy-gradient health still depends on $\nabla_a Q \neq 0$, non-degenerate downstream action projection, and the optimizer not pinning $(w_i, b_i)$ permanently on the boundary sphere $\|w_i\|_2 + |b_i| = R$.
- **Comparison to nested `tanh` ($a = \tanh(c \tanh(z/c))$):** Nested `tanh` caps $|a| \le \tanh(c)$, making `sat99 = 0` by construction, **but** its true end-to-end Jacobian is $\frac{da}{dz} = \operatorname{sech}^2(c \tanh(z/c)) \operatorname{sech}^2(z/c) \to 0$ as $|z| \to \infty$—it hides saturation rather than preventing vanishing gradients. Joint head projection on a unit-norm trunk avoids this pathology.

---

### 2.2 LayerNorm + Smooth Activations (SiLU/ELU) + Small Final-Layer Initialization

**References:** DDPG (Lillicrap et al., ICLR 2016), Andrychowicz et al. (ICLR 2021), RLPD (Ball et al., ICML 2023), Lyle et al. (ICML 2023; 2024), BRO (Nauman et al., NeurIPS 2024), SimBa (Lee et al., ICLR 2025).

#### Exact Equations
1. **Running Observation Normalization (RSNorm / ObsNorm):**
   $$\bar{o}_t = \operatorname{clip}\!\left(\frac{o_t - \mu_t}{\sqrt{\sigma_t^2 + \varepsilon_{\text{obs}}}},\; -c_{\text{clip}},\; c_{\text{clip}}\right), \qquad \varepsilon_{\text{obs}} \in [10^{-4}, 10^{-2}],\; c_{\text{clip}} = 10.$$
   Standardizes heterogeneous multi-UAV observations (coordinates, velocities, SINR/path-loss, constant padding/alive flags) before the first linear layer.
2. **LayerNorm + Smooth Activation (SiLU / ELU):**
   $$h^{(\ell)} = \phi\!\left(\operatorname{LN}(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)})\right), \qquad \operatorname{LN}(u) = \gamma \odot \frac{u - \bar{u}}{\sqrt{\operatorname{Var}(u) + \varepsilon}} + \beta,$$
   where $\phi(x) = x \sigma(x)$ (SiLU) or $\operatorname{ELU}(x)$ avoids dead ReLU neurons (Sokar et al., ICML 2023) while LayerNorm enforces $\| \operatorname{LN}(u) \|_2 = \sqrt{d}$ when $\gamma = \mathbf{1}, \beta = \mathbf{0}$.
3. **Small Final-Layer Initialization:**
   $$W_{\text{out}} \sim \mathcal{U}(-u_0, u_0),\; b_{\text{out}} = 0, \quad u_0 = 3 \times 10^{-3} \text{ (DDPG)} \quad \text{or} \quad W_{\text{out}} \leftarrow 0.01 \cdot W_{\text{orth}} \text{ (Andrychowicz et al., ICLR 2021)}.$$
   At initialization, $\operatorname{Var}(z_i) = \operatorname{Var}(w_i^\top h) \le d \cdot \frac{u_0^2}{3} \cdot \operatorname{Var}(h) \ll 1$, placing initial actions near $a_i \approx 0$ where $\operatorname{sech}^2(z_i) \approx 1$, preventing early-step `tanh` lock-in before the critic has learned meaningful Q-gradients.

#### Caveat (Why LayerNorm Alone Is Necessary but Not Always Sufficient)
Under LayerNorm with learnable affine gain $\gamma$ or unbounded $W_{\text{out}}$, the output logit $z_i = w_i^\top h + b_i$ can still grow over thousands of updates because $\|h\|_2$ scales with $\|\gamma\|_2$ and $\|w_i\|_2$ grows without weight projection or weight decay (Lyle et al., 2024). Thus, in deterministic MATD3, LayerNorm + ObsNorm + small head init should be paired with either a bounded head (or mild pre-tanh penalty / unit-norm projection) for long-horizon anti-saturation guarantees.

---

### 2.3 Distributional Critics (C51 / HL-Gauss) + Return-Scaled Reward Normalization

**References:** C51 (Bellemare et al., ICML 2017), HL-Gauss (Farebrother et al., ICML 2024), SimbaV2 (Lee et al., ICML 2025), FastTD3 (Seo et al., 2025), FlashSAC (Kim et al., RSS 2026).

#### Exact Equations
Let fixed categorical support atoms be $v_k = v_{\min} + k \Delta v$ for $k \in \{0,\dots,K-1\}$ with $\Delta v = \frac{v_{\max} - v_{\min}}{K-1}$ (e.g., $K = 101$, $[v_{\min}, v_{\max}] = [-10, 10]$). The critic outputs logits $\ell_\theta(s, a) \in \mathbb{R}^K$, probabilities $p_\theta(s,a) = \operatorname{softmax}(\ell_\theta(s,a))$, and scalar value:
$$Q_\theta(s, a) = \sum_{k=0}^{K-1} v_k \, p_{\theta,k}(s, a) \in [v_{\min}, v_{\max}].$$

1. **C51 Categorical Bellman Projection (Bellemare et al., ICML 2017; FastTD3; SimbaV2):**
   Given target atom values $\hat{\mathcal{T}} v_j = \operatorname{clip}(r_t + \gamma (1-d_t) v_j, v_{\min}, v_{\max})$ and target distribution $p_{\bar{\theta}}(s', a')$, project linearly onto neighboring bins $l = \lfloor b_j \rfloor, u = \lceil b_j \rceil$ where $b_j = (\hat{\mathcal{T}} v_j - v_{\min}) / \Delta v$:
   $$m_l \mathrel{+}= p_{\bar{\theta},j}(u - b_j), \qquad m_u \mathrel{+}= p_{\bar{\theta},j}(b_j - l), \qquad \mathcal{L}_{\text{C51}}(\theta) = -\sum_{k=0}^{K-1} m_k \log p_{\theta,k}(s, a).$$

2. **HL-Gauss Cross-Entropy Target (Farebrother et al., ICML 2024):**
   For a scalar bootstrapped target $y = \operatorname{clip}(r_t + \gamma (1-d_t) Q_{\bar{\theta}}(s', a'), v_{\min}, v_{\max})$ and bin edges $[e_k, e_{k+1}]$, smooth $y$ with Gaussian width $\sigma = \sigma_{\text{ratio}} \Delta v$ (typically $\sigma_{\text{ratio}} = 0.75$):
   $$q_k(y) = \Phi\!\left(\frac{e_{k+1} - y}{\sigma}\right) - \Phi\!\left(\frac{e_k - y}{\sigma}\right) = \frac{1}{2}\!\left[\operatorname{erf}\!\left(\frac{e_{k+1} - y}{\sqrt{2}\sigma}\right) - \operatorname{erf}\!\left(\frac{e_k - y}{\sqrt{2}\sigma}\right)\right],$$
   normalized over $[v_{\min}, v_{\max}]$, with loss $\mathcal{L}_{\text{HL}}(\theta) = -\sum_{k=0}^{K-1} q_k(y) \log p_{\theta,k}(s, a)$.

3. **Adaptive Return-Scaled Reward Normalization (SimbaV2, ICML 2025; FlashSAC, RSS 2026):**
   To keep undiscounted/discounted returns strictly inside the fixed support $[v_{\min}, v_{\max}]$ without clipping reward signal:
   $$\bar{r}_t = \frac{r_t}{\max\!\left(\sqrt{\sigma_{t,G}^2 + \varepsilon},\; G_{t,\max} / G_{\max}\right)},$$
   where $\sigma_{t,G}^2$ is the running variance of discounted returns $G_t$, $G_{t,\max}$ is the running maximum absolute return, and $G_{\max} = v_{\max}$ (e.g., $10.0$).

#### Theoretical Precision & Caveat
- **What C51/HL-Gauss genuinely improves:** Cross-entropy over a fixed support eliminates unbounded MSE quadratic-loss explosions under reward outliers (e.g., UAV rewards spanning $[-200, +1312]$), bounds $Q_\theta(s,a) \in [v_{\min}, v_{\max}]$, and provides well-conditioned classification gradients $\nabla_{\ell} \mathcal{L} = p_\theta - m$ whose $\ell_1$-norm is bounded by $2$.
- **Exact mathematical caveat:** Bounded support $[v_{\min}, v_{\max}]$ **does NOT automatically hard-bound $\|\nabla_a Q_\theta(s,a)\|$**. For example, even with two atoms at $\{-10, +10\}$ and logits $[-1000 a, +1000 a]$, $Q \in [-10, 10]$ holds, yet $\partial Q / \partial a = 10{,}000$ at $a=0$. Action-gradient smoothness therefore still requires critic network normalization (LayerNorm / hyperspherical weights) and gradient clipping.

---

### 2.4 Critic-Only Warmup + Asymmetric Actor/Critic LR + Delayed Policy Updates

**References:** TD3 (Fujimoto et al., ICML 2018), MATD3 (Ackermann et al., 2019), CrossQ (Bhatt et al., ICLR 2024), FastTD3 (Seo et al., 2025).

#### Exact Mechanics & Equations
1. **Critic-Only Warmup ($t < T_{\text{warmup}}$):**
   For the first $T_{\text{warmup}}$ gradient steps (after initial random exploration fills the replay buffer), update **only** the twin critics $\theta_1, \theta_2$ and target critics $\bar{\theta}_1, \bar{\theta}_2$, keeping actor parameters $\phi$ frozen ($\Delta \phi = 0$).
   - **Why it prevents early `tanh` saturation:** As demonstrated by V397/V398 backward-gradient diagnostics, a randomly initialized critic produces high-magnitude, arbitrary-sign $\nabla_a Q_\theta(s, a)$ vectors that immediately drive unguarded actor logits to $|z_i| \gg 3$ within the first 50–100 updates—before $Q_\theta$ reflects true environment rewards. Warming up $Q_\theta$ ensures the first actor gradients point toward valid reward-increasing directions.
2. **Delayed Policy Updates ($d \ge 2$, Fujimoto et al., ICML 2018):**
   Update actor $\phi$ and target networks only every $d$ critic steps ($t \equiv 0 \pmod d$). In multi-agent CTDE (MATD3), non-stationarity from $N$ co-adapting actors amplifies critic TD error; $d \in \{2, 4\}$ reduces actor variance caused by immature centralized critics.
3. **Asymmetric Actor/Critic Learning Rates ($\eta_\phi < \eta_\theta$):**
   Following two-timescale stochastic approximation (Borkar, 1997; standard in modern TD3/SAC/MARL tuning), setting $\eta_\phi \le \frac{1}{2}\eta_\theta$ (e.g., $\eta_\theta = 3\times 10^{-4}$, $\eta_\phi = 1\times 10^{-4}$ or $1.5\times 10^{-4}$) lets the critic track the moving joint policy $\boldsymbol{\pi}_{\boldsymbol{\phi}}$ more tightly, reducing premature logit drift into saturation.

---

### 2.5 Decoupling Continuous vs. Discrete (Gumbel-Softmax) Heads & Radial-Tanh Unit-Disk Action Geometry

**References:** Gumbel-Softmax (Jang et al., ICLR 2017; Maddison et al., ICLR 2017), MADDPG (Lowe et al., NeurIPS 2017), Haarnoja et al. (ICML 2018).

#### A. Decoupling Continuous and Discrete Action Heads
In hybrid multi-UAV control (continuous motion $(v_x, v_y) \in \mathbb{R}^2$ + RF power allocation $p \in \mathbb{R}^{d_p}$, plus discrete channel/user/silent mode $k \in \{0,\dots,K_d-1\}$):
1. **Separate output heads & regularizers:** Keep continuous pre-activations $z_c \in \mathbb{R}^{d_c}$ strictly decoupled from discrete logits $z_d \in \mathbb{R}^{K_d}$. Apply bounded-head projection ($\|w_i\|_2 + |b_i| \le R$) **only** to continuous rows—never to discrete logits—so categorical confidence is not artificially throttled.
2. **Straight-Through Gumbel-Softmax (Jang et al., ICLR 2017):**
   $$y_k = \frac{\exp\!\left((z_{d,k} + g_k)/\tau_g\right)}{\sum_{j=1}^{K_d} \exp\!\left((z_{d,j} + g_j)/\tau_g\right)}, \qquad g_k \sim \operatorname{Gumbel}(0, 1), \qquad y_{\text{ST}} = \operatorname{one\_hot}(\arg\max_k y_k) + y - \operatorname{sg}(y),$$
   with temperature annealing $\tau_g: 1.0 \to 0.3$ (as in `FastMATD3SimbaV2FP32`) to transition smoothly from high-entropy exploration to sharp discrete decisions.
3. **Decoupled Entropy Targets in Stochastic Hybrid MARL (MASAC / FlashSAC):**
   Maintain separate temperatures $\alpha_c, \alpha_d$ with separate target entropies:
   $$\mathcal{L}_\pi = \mathbb{E}\!\left[\alpha_c \log \pi_c(a_c|s) + \alpha_d \log \pi_d(a_d|s) - \min_{j} Q_j(s, a_c, a_d)\right],$$
   preventing discrete entropy collapse from starving continuous exploration (or vice versa).

#### B. Radial-Tanh Unit-Disk Action Geometry vs. Box-Tanh + Disk Projection
For 2D UAV velocity/displacement commands constrained to the unit disk $\mathbb{D}^2 = \{a \in \mathbb{R}^2 : \|a\|_2 \le 1\}$:
- **Standard Box-Tanh + Disk Projection:** Computes $u = (\tanh z_x, \tanh z_y) \in (-1,1)^2$, then projects $a = u / \max(1, \|u\|_2)$. Outside the unit circle ($\|u\|_2 > 1$), the projection Jacobian is $J_{\text{proj}}(u) = \frac{1}{\|u\|_2}\!\left(I - \frac{u u^\top}{\|u\|_2^2}\right)$, which **preserves the tangential (rotational) component** (scaled by $1/\|u\|_2$) while setting the **radial eigenvalue identically to $0$**; moreover, in stochastic SAC, the many-to-one projection breaks the exact change-of-variables log-density formula unless handled carefully.
- **Radial-Tanh Bijection ($\mathbb{R}^2 \to \mathbb{D}^2$, used in `FlashMASACDistFP32`):**
  Let $z \in \mathbb{R}^2$, $r = \|z\|_2$, and $\hat{z} = z / (r + \varepsilon)$. Define:
  $$a = f(z) = \tanh(r) \frac{z}{r} \in \mathbb{D}^2.$$
  Its exact $2 \times 2$ Jacobian is:
  $$J_f(z) = \frac{\partial a}{\partial z} = \operatorname{sech}^2(r)\,\hat{z}\hat{z}^\top + \frac{\tanh(r)}{r}\!\left(I - \hat{z}\hat{z}^\top\right).$$
  - **Eigenvalues:** $\lambda_{\text{rad}}(r) = \operatorname{sech}^2(r) > 0$ along $\hat{z}$, and $\lambda_{\text{tan}}(r) = \frac{\tanh(r)}{r} > 0$ orthogonal to $\hat{z}$.
  - **Exact SAC Log-Determinant (Diffeomorphism onto $\mathbb{D}^2$):**
    $$\log |\det J_f(z)| = \log \operatorname{sech}^2(r) + \log\!\left(\frac{\tanh(r)}{r}\right) = \log(1 - \tanh^2(r)) + \log\!\left(\frac{\tanh(r)}{r}\right),$$
    making $\log \pi(a|s) = \log p(z|s) - \log|\det J_f(z)|$ **mathematically exact** on the unit disk without boundary-clipping density distortion!
  - **Exact Caveat:** Radial-Tanh is **not** immune to saturation at large $r$: $\lambda_{\text{rad}}(r) = \operatorname{sech}^2(r) \to 0$ exponentially and $\lambda_{\text{tan}}(r) \approx 1/r \to 0$ as $r \to \infty$. Pairing Radial-Tanh with a bounded pre-activation radius $r \le R$ (via unit-norm trunk + bounded head) or SAC's exact Jacobian entropy force keeps both eigenvalues strictly bounded away from zero.

---

## 3. Clean Trade-Off Comparison: Canonical Q1 Baselines vs. High-Convergence Proposed Methods

The table below compares the four architectures in `baselines_clean/` alongside the optional Q1-stabilized baseline upgrades.

| Dimension | `CanonicalMATD3FP32` (Vanilla / Q1-Stabilized) | `CanonicalMASACFP32` (Vanilla / Q1-Stabilized) | `FastMATD3SimbaV2FP32` (Proposed Deterministic) | `FlashMASACDistFP32` (Proposed Stochastic) |
| :--- | :--- | :--- | :--- | :--- |
| **Literature Lineage** | TD3 (ICML 2018) + MATD3 (2019) + BenchMARL (JMLR 2024); Q1-stabilized adds RLPD/SimBa LayerNorm + ObsNorm | SAC (ICML 2018) + BenchMARL (JMLR 2024); Q1-stabilized adds RLPD/SimBa LayerNorm + ObsNorm | FastTD3 (2025) + SimbaV2 (ICML 2025) + C51 (ICML 2017) | FlashSAC (RSS 2026) + HL-Gauss/C51 (ICML 2024/2017) + Radial-Tanh |
| **Backbone & Feature Norm** | 2-layer MLP `(256, 256)`, `actor_feature_norm=False` by default (optional LayerNorm + ObsNorm for Q1 baseline) | 2-layer MLP `(256, 256)`, unnormalized by default (optional LayerNorm + ObsNorm for Q1 baseline) | `HyperEmbedder` ($c_{\text{shift}}=3.0$) + `HyperLERPBlock` + `HyperDense` (unit-sphere weights & features) + RSNorm (`use_obs_norm=True`) | `FlashSACEmbedder` + `FlashSACBlock` (inverted residual) + `UnitRMSNorm` + RSNorm (`use_obs_norm=True`) |
| **Critic Formulation** | Twin scalar MSE critics ($\min(Q_1, Q_2)$) | Twin scalar MSE critics ($\min(Q_1, Q_2)$) | Twin **C51** distributional critics ($K=101$, $[-10, 10]$) + adaptive return-scaled reward norm | Ensemble **C51 or HL-Gauss** ($\sigma_{\text{ratio}}=0.75$) distributional critics ($K=101$, $[-10, 10]$) + adaptive reward norm |
| **Anti-Saturation Mechanism** | **Vanilla:** None (`pre_tanh_l2_weight=0.0`) $\rightarrow$ high `sat99` risk under noisy Q-gradients. **Q1-Stabilized:** LayerNorm + ObsNorm + small head init / mild `pre_tanh_l2` or $\ell_2$ trunk + head bound. | **Intrinsic:** SAC `tanh` Jacobian entropy term adds inward force $-2\alpha\tanh(u)$ (regularization, not hard bound). **Q1-Stabilized:** + LayerNorm + ObsNorm. | Hyperspherical trunk ($\|h\|_2=1$) enables **exact hard bound** $\|w_i\|_2 + |b_i| \le R \implies |z_i| \le R$, `sat99=0%` strictly (needs joint $w,b$ projection on `_BatchedOutputLinear`). | `UnitRMSNorm` + SAC exact entropy restoring force + optional head radius guard; naturally avoids deterministic logit runaway. |
| **Hybrid Action & XY Geometry** | Continuous `tanh` + `project_xy=True` (disk projection) + Gumbel-Softmax ($\tau=1.0$); single noise scale `expl_noise=0.1` | Squashed Gaussian (`xy_geometry="box"` default) + decoupled Gumbel-Softmax + dual auto-$\alpha$ ($\alpha_c, \alpha_d$) | Continuous `tanh` + `project_xy=True` + mixed Gaussian noise ($\sigma \in [0.05, 0.5]$) + annealed Gumbel-Softmax ($\tau: 1.0 \to 0.3$) | **Radial-Tanh** (`xy_geometry="radial_disk"`, exact diffeomorphism & log-det on $\mathbb{D}^2$) + decoupled Gumbel-Softmax + dual auto-$\alpha$ |
| **Wall-Clock / Compute Overhead** | **Lowest** (small 2-layer MLP, scalar critic) | **Low** (slightly above MATD3 due to log-prob & dual $\alpha$) | **Moderate** (~1.5–2× MLP due to $4\times$ expansion LERP blocks & 101-atom C51 projection) | **Moderate-High** (inverted residual blocks + distributional ensemble + Radial-Tanh log-det) |
| **Online Convergence & Stability Risk** | High sensitivity to reward scale ($[-200, 1312]$), early random-critic saturation, and unnormalized obs | More stable than vanilla MATD3 due to entropy regularization, but still vulnerable to scalar MSE Q-explosion under wide reward ranges | Strongest deterministic stability when paired with joint head bound + critic warmup; lacks intrinsic entropy so still sensitive to exploration schedule & reward shaping | Strongest overall stability on high-dimensional hybrid spaces (bounded norms + distributional critic + exact disk entropy), at the cost of higher tuning complexity ($\alpha_c, \alpha_d$, HL-Gauss $\sigma$) |
| **Role in Q1/A* Paper** | **Primary Historical + Q1-Stabilized Baseline** (report both raw and +LN/ObsNorm) | **Primary Stochastic Baseline** (report both raw and +LN/ObsNorm) | **Proposed High-Convergence Deterministic Method** | **Proposed High-Convergence Stochastic Method** |

---

## 4. Actionable Recommendations for Experimental Design & Paper Defense

1. **Report a Two-Tier Baseline Protocol:** Keep vanilla `CanonicalMATD3FP32` and `CanonicalMASACFP32` unchanged as historical anchors, and include a clearly labeled **Q1-Stabilized Canonical** variant (`+LayerNorm +ObsNorm +small head init`, citing RLPD ICML 2023, BRO NeurIPS 2024, SimBa ICLR 2025, HARL JMLR 2024) so reviewers cannot critique the comparison as a strawman.
2. **Enforce Joint Weight-and-Bias Head Projection on Hyperspherical Trunks Only:** Apply $\|w_i\|_2 + |b_i| \le R$ (e.g., $R = 2.5$) on `FastMATD3SimbaV2FP32` continuous heads where $\|h\|_2 = 1$ is architecturally invariant; never claim the same bound holds on an unnormalized MLP without first normalizing $h$.
3. **Pair Distributional Critics with Critic-Only Warmup:** Use C51 or HL-Gauss ($\sigma_{\text{ratio}}=0.75$) with adaptive return-scaled reward normalization to tame the $[-200, +1312]$ UAV reward span, and freeze actor updates during initial critic warmup so early actor steps receive calibrated $\nabla_a Q$ signals.
4. **Keep Claims Strictly Within Proven Scope:** State explicitly that `sat99 = 0%` guarantees a positive local `tanh` derivative $\operatorname{sech}^2(R)$, **not** automatic multi-seed task convergence—which must be established empirically with multi-seed online evaluation across independent training runs.
