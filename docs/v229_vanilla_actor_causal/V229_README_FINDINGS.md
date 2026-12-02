# V229 — MATD3/MASAC pure-vanilla tanh-saturation root cause, measured on Vast RTX3060Ti

**Frozen original learner:** b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135
**Frozen V157 scenario:** 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

> All 240-step pilots intentionally stop before full training; status FAIL is a bounded exit, not a CUDA test failure. 1000-step pilots are 256 completed training episodes, NOT 20k or held-out eval.

## Numerical actor anatomy

Forward: x(553) → Linear1(256) → ReLU → Linear2(256) → ReLU → Linear3(2) → tanh → XY action. Tanh causes OUTPUT saturation for |z|>atanh(0.99)≈2.64665. Weight changes across Linear layers are induced by backward Adam updates.

Backward: dL/dz = (dL/da)*(1-tanh(z)^2). Adam update = -lr*mhat/(sqrt(vhat)+eps). Critic Q1 outward gradients and repeated actor steps can grow z even as gradient through tanh shrinks. ReLU has derivative 0/1, not clipping to [-1,1].

## Strict vanilla hyperparameter screening (T240)

| Run | LR actor | U | Delay | Update 64 sat | Update 96 sat | Update 448 sat | Mean abs raw z at 448 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V228_original_raw_T240 | 0.0003 | 4 | 2 | 0.8633 | 1.0 | 1.0 | 7.6163 |
| matd3_adam1e4_U4_T240 | 0.0001 | 4 | 2 | 0.0 | 0.1315 | 1.0 | 5.385 |
| matd3_adam3e4_U1_T240 | 0.0003 | 1 | 2 | 0.75 | 0.8333 | -- | -- |
| matd3_adam3e4_U4_LAYER_GRAD_T240 | 0.0003 | 4 | 2 | 0.8633 | 1.0 | 1.0 | 7.6163 |
| matd3_adam3e4_delay4_U4_T240 | 0.0003 | 4 | 4 | 0.0 | 0.75 | 1.0 | 6.9162 |
| matd3_adam5e5_U4_T240 | 5e-05 | 4 | 2 | 0.0 | 0.0 | 1.0 | 4.2646 |
| matd3_adam_eps1e2_fixed_T240 | 0.0003 eps=0.01 | 4 | 2 | 0.0 | 0.0 | 0.0846 | 1.5451 |
| matd3_adam_eps1e3_fixed_T240 | 0.0003 eps=0.001 | 4 | 2 | 0.0 | 0.0 | 1.0 | 3.8793 |

## 1000-step training episodes (E256, no heldout)

| Run | n | Return | Discovery % | Delivery % | Coverage % | Success15 | Safety fail |
|---|---:|---:|---:|---:|---:|---:|---:|
| V228_original_raw_T1000 | 256 | -72.283 | 40.234 | 40.312 | 41.233 | 0.0 | 0.0 |
| masac_adam3e4_U4_T1000 | 256 | 451.51 | 75.182 | 75.156 | 74.179 | 0.023 | 0.0 |
| matd3_adam5e5_U1_T1000 | 256 | 43.943 | 53.229 | 53.229 | 54.628 | 0.0 | 0.0 |
| matd3_adam_eps1e2_T1000 | 256 | 14.744 | 50.052 | 50.052 | 50.624 | 0.0 | 0.0 |

## Causal forward/backward proof

Six actors, 32 sampled true replay rows, post-optimizer, read-only autograd.grad on frozen input; does not change optimizer state or RNG. Numeric gradient-chain verified.

| Update | Mean abs dL/da | Mean abs dL/dz | Linear1 leave-old effect | Linear2 leave-old effect | Linear3 leave-old effect |
|---|---:|---:|---:|---:|---:|
| 1 | 3.033e-05 | 3.0162e-05 | 0 | 0 | 0 |
| 2 | 3.2787e-05 | 3.2369e-05 | 0.053567 | 0.023288 | 0.0045286 |
| 8 | 3.3912e-05 | 2.9078e-05 | 0.039889 | 0.02022 | 0.0044398 |
| 16 | 4.7192e-05 | 2.8778e-05 | 0.057717 | 0.03193 | 0.0076542 |
| 32 | 6.5421e-05 | 1.2949e-05 | 0.079828 | 0.052669 | 0.016033 |
| 64 | 0.00027311 | 2.5972e-06 | 0.051154 | 0.0413 | 0.016571 |
| 96 | 0.0011281 | 4.6126e-07 | 0.036524 | 0.033476 | 0.015399 |
| 128 | 0.0017288 | 4.7282e-08 | 0.015066 | 0.016085 | 0.0079135 |
| 192 | 0.0017383 | 1.2278e-08 | 0.0030236 | 0.0057797 | 0.0026353 |
| 448 | 0.0016828 | 1.7105e-09 | 0.00093284 | 0.0023856 | 0.0014666 |

**Counterfactual layer effects are not additive** because networks contain ReLU interactions. Actor-code BMM vs six independent nn.Sequential passes FP32 output/gradient equivalence (see unit parity JSON).

## Baseline and ablation separation

- Keep frozen canonical MATD3/SAC CTDE: 6 independent actors, 6 twin centralized critics, 2D XY, FP32, no LayerNorm/Huber/grad clip/regularizer; default Adam eps1e-8.
- LR, U, replay capacity, uniform warmup, actor delay and Adam eps are hyperparameters/protocol variants, not changes of loss; record any value deviating from fixed default.
- Critic frozen, reward zero, actor frozen are CAUSAL CONTROLS ONLY, never baselines.
- SOP output norm, pre-tanh L2, SGD actor, LayerNorm change policy/loss/optimizer and are NOT the requested strict vanilla baseline.

## Causal interventions (NOT vanilla baselines)

These four isolated controls alter the objective or disable optimizer steps, and must NEVER be included in MATD3/MASAC baseline comparisons. Measurements use the same fixed seed44, E256/B2048/U4, 240 vector steps; 452 learner updates.

| Intervention | Update448 saturation | Mean abs pre-tanh z |
|---|---:|---:|
| critic_frozen | 1.0000 | 5.5705 |
| reward_zero | 1.0000 | 4.3330 |
| critic_frozen_reward_zero | 1.0000 | 5.5705 |
| actor_frozen | 0.0000 | 0.0610 |

A frozen, randomly initialized critic retains nonzero action gradient; this is sufficient to push the actor to saturation in this experiment even when the learner receives a zero reward. Freezing the actor optimizer suppresses saturation while preserving the original initial forward signal. This supports actor-optimizer feedback, not an inference that critic training or reward are always irrelevant.

## Scope limits

- E256/U4/B2048 implies 32 samples per new transition; E1024/U4/B2048 implies 8. E256/U1 matches only this ratio, not the full E1024 training behavior.
- MASAC current recipe warmup differs from MATD3; do not interpret training-only scores as a statistically fair cross-algorithm ranking.
- The small 8GB Vast GPU cannot validate the full user-target E1024/B2048/FP32 replay capacity from this dataset. Need 24GB or different allowed memory routing for exact recipe.
- Neither algorithm is guaranteed to avoid actions close to [-1,1] even if implemented correctly; an optimal bounded policy can legitimately favor extremes. Problematic pattern is state-independent 100% saturation with Q-gradient collapse and repeated shield intervention.
- Reported world bootstrap intervals are descriptive across 256 simultaneously trained worlds; they are NOT intervals across independent training seeds.

## Primary sources

- Fujimoto, van Hoof, Meger, TD3, ICML2018: https://proceedings.mlr.press/v80/fujimoto18a.html
- Haarnoja et al., SAC, ICML2018: https://proceedings.mlr.press/v80/haarnoja18b.html
- Wang et al., squashing exploration problem, ICML2020: https://proceedings.mlr.press/v119/wang20x.html
- Nikishin et al., primacy bias, ICML2022: https://proceedings.mlr.press/v162/nikishin22a.html
- Ackermann et al., MATD3 arXiv2019 and code: https://github.com/JohannesAck/MATD3implementation
- Official TD3 implementation: https://github.com/sfujim/TD3

Raw logs, true episode JSONLs, critic/shield probes, actor forward/backward, exact commands and scripts are bundled; actor-only .pt checkpoints remain on Vast and hashes listed separately.
