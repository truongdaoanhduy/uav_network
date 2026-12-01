# V211 — MATD3/MASAC vanilla: fixed-observation preprocessing audit

**Result, 2 Dec 2026:** Mapping all 500 map features by `2*x-1` does **not** solve MATD3 saturation; it raises t=0 input norm and worsens the observed gradient. Fixed `m_U-1, AoI-1` reference centering makes input much smaller, but the best pure-vanilla configuration `actor_lr=1e-4, critic_lr=3e-4, policy_delay=4` only postpones collapse, not cures it. Keep **raw V208** as original comparison and label **V211** as an *observation-preprocessing ablation*.

## Inputs and traceability

Real Warp V157, seed44, 64×6 initial observations, 553 features = 14 telemetry + 500 spatial (100 each target/empty/unknown/AoI/own location) + 35 HELLO + 4 action mask. At t=0: 100 unknown=1, 100 AoI=1, one own-location=1; target and empty maps all zero. `map_affine` transforms 299 zeros to -1; reference centering subtracts 1 only on positions 214:414. Both transforms are fixed, invertible, and preserve masks 549:553 and all world dynamics. Full initial-GPU statistics are in `INITIAL_OBSERVATION_WARP_RTX3060_64W_SEED44.json`.

| Initial mode | Map mean | Map L2 | Obs L2 | Squared norm of mean obs |
|---|---:|---:|---:|---:|
| raw | 0.402 | 14.177 | 14.605 | 211.834 |
| 2*x-1 | -0.196 | 22.361 | 22.634 | 508.334 |
| reference_center | 0.002 | 1.000 | 3.646 | 11.834 |

CAUTION: `||E[x]||²` concerns the **uncentered** second moment `E[xxᵀ]=Cov(x)+E[x]E[x]ᵀ`, not a large eigenvalue of the centered covariance. Low norm at t=0 does **not** guarantee improved Return. The prior claim "uniform TD3 warmup was disabled" was also wrong: the actual V208 MATD3 launcher already specified **131072 uniform exploration transitions**.

## Results on REAL RTX3060

All smoke tests E1024/B2048/U4/R262144 FP32, seed44. Each checkpoint evaluated with complete deterministic Val100 seed144044 and full V157 horizon1000. Actor saturation is `fraction(|tanh(z)|>0.99)` on fixed seed44 first observations. Metrics and SHA256 for each optimizer JSONL and Val100 JSON are in `RESULTS_PAIRED_VAL100_GPU_T200_T1000.json`.

| Independent branch | Step | Pretanh mean(abs) | Saturated | Actor grad L2 last step | Val100 Return | Delivery % |
|---|---:|---:|---:|---:|---:|---:|
| MATD3 raw | 200 | 7.034 | 100% | 2.05e-5 | -159.74 | 32.73 |
| MATD3 2*x-1 | 200 | 7.400 | 100% | 6.71e-6 | -168.11 | 31.13 |
| MATD3 reference LR3e-4 delay2 | 200 | 4.602 | 100% | 6.23e-5 | -150.72 | 33.07 |
| MATD3 reference LR1e-4 delay2 | 200 | 2.765 | 75% | 0.00298 | -150.51 | 33.27 |
| MATD3 reference LR1e-4 delay4 | 200 | 0.999 | 0% | 0.03188 | -146.34 | 34.07 |
| MATD3 raw | 1000 | 9.059 | 100% | 5.14e-8 | -159.82 | 32.73 |
| MATD3 reference LR1e-4 delay4 | 1000 | 2.802 | 66.80% | 4.85e-5 | -170.65 | 30.47 |
| MASAC raw | 200 | 0.072 | 0% | 0.0455 | +54.54 | 18.87 |
| MASAC 2*x-1 | 200 | 0.045 | 0% | 0.0573 | +94.45 | 20.40 |
| MASAC reference | 200 | 0.158 | 0% | 0.0541 | +90.50 | 21.27 |

All Val100 `full15_success=0/100`. No completed 11k/20k training or held-out Test1000. **DO NOT** claim convergence or a Q1/A* causal proof. At step1000 reference-centered MATD3 remains better conditioned but its delivery and Return are worse than RAW.

## Code and audit

`v211_observation_preprocess.py` applies one chosen fixed map transform to the encoded actor observation; centralized critic state and replay derive from that same observation. `v176_actor_bank.py` writes the transform into each checkpoint, while `v176_deferred_eval.py` and `v206_actor_saturation_probe.py` read it automatically. Missing metadata means raw V208. Action masks and all 2XY action/reward/safety code remain unchanged. Frozen canonical MATD3/MASAC and frozen scenario source remain byte-identical. Original baseline is the raw variant, not the wrapper.

RTX3060 full regression: **1491 passed, 9 skipped, 207 subtests passed**. After refactoring, final-source MATD3/MASAC repeat-smoke values for pretanh, saturation and actor-grad matched the original V211 results exactly (delta=0). Current source manifests and policy check must be rerun when files change.

## Scientific interpretation and references

`d tanh(z)/dz = 1-tanh²(z)` explains the local gradient bottleneck, but `critic_grad_norm_l2` is a parameter gradient and **not** `||dQ/da||`. The positive input alone cannot explain the recurrent saturation after reference centering. Next measurements should log `dQ1/da`, `dQ2/da`, raw/executed shield action mismatch and Q-value extrapolation, followed by multiple training seeds and completed episodic budgets.

- LeCun et al., *Efficient BackProp* (1998), https://leon.bottou.com/papers/lecun-98x
- Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods*, ICML 2018, https://proceedings.mlr.press/v80/fujimoto18a.html; reference code https://github.com/sfujim/TD3
- Lowe et al., *Multi-Agent Actor-Critic*, NeurIPS 2017, https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html; https://github.com/openai/maddpg
- Henderson et al., *Deep RL that Matters*, AAAI 2018, https://arxiv.org/abs/1709.06560
- OpenAI TD3/SAC docs, https://spinningup.openai.com/en/latest/algorithms/td3.html ; https://spinningup.openai.com/en/latest/algorithms/sac.html
- SB3 normalized observation tips, https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html

ICML and NeurIPS are prestigious **conferences**, not Q1 journals. `pre_tanh_reg`, BatchNorm or different reward/shield penalties modify the method/setting and must be reported as **non-vanilla ablations**.

## Commands (dry-run by default)

```bash
cd /workspace/v211-pure-vanilla-fixed-observation-centering-20261202
PYTHONPATH=$PWD:$PWD/research/zhang_xue/src python scripts/gpu/v211_initial_observation_audit.py
python scripts/gpu/v211_gpu_preprocessing_probe.py --algorithm matd3 --mode reference_center --actor-lr 0.0001 --policy-delay 4 --output-dir /workspace/releases/V211_NEW_MATD3 --execute
python scripts/gpu/v211_gpu_preprocessing_probe.py --algorithm masac --mode reference_center --output-dir /workspace/releases/V211_NEW_MASAC --execute
```
