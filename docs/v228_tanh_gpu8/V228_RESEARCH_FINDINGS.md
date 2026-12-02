# V228 — Live RTX3060Ti actor tanh saturation forensics (2026-12-03)

Commit `63974146f48babbe51e8fc06786344e76066d056`; frozen learner and scenario hashes verified.

**Study type:** Real GPU bounded pilots; no 20,000 completed episodes or held-out Val100/Test1000. E256/B2048/U4/R65536 CUDA FP32 with fixed seed44. No changes to baseline learner or V157 YAML.

| Run | Vector steps | Completed episodes | Update 64 saturation | Update 96 saturation | Update 448 saturation | Update 448 mean raw-logit abs |
|---|---:|---:|---:|---:|---:|---:|
| raw_t240 | 240 | 0 | 0.8633 | 1.0000 | 1.0000 | 7.6163 |
| center_t240 | 240 | 0 | 0.0013 | 0.5846 | 1.0000 | 6.3433 |
| sop_t240 | 240 | 0 | 0.0000 | 0.0000 | 0.0000 | 3.6758 |
| preg_t240 | 240 | 0 | 0.0000 | 0.0000 | 0.1523 | 2.4576 |
| sgd_t240 | 240 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0655 |
| raw_t1000 | 1000 | 256 | 0.8633 | 1.0000 | 1.0000 | 7.6163 |
| sop_t1000 | 1000 | 256 | 0.0000 | 0.0000 | 0.0000 | 3.6758 |
| preg_t1000 | 1000 | 256 | 0.0000 | 0.0000 | 0.1523 | 2.4576 |

## Mechanisms verified

Raw actor logit growth starts in the first ReLU layer, amplifies in second, with actor/critic feedback making tanh saturate. Raw actor saturation is 100% by update96 in E256 pilot. Input magnitude is constant for the fixed replay minibatch across model updates.
Reference-centering of DS unknown block delays but fails to prevent saturation by update160.
Output normalization z_eff=z/max(1,mean(abs(z),action_dim)) from Wang et al ICML2020 (TD3+) bounds actual tanh action to tanh(2) for XY, so the 0% saturation here is structural, not proof of useful policy.
Pre-tanh L2 from Ackermann MATD3 code reduces saturation but does not eliminate it.
Actor SGD replacing Adam at the same LR can arrest the numerical drift but also may prevent useful policy improvement.

## Critical eval integration defect

The stock actor-only checkpoint stores unnormalized actors and its evaluation function directly applies tanh(actor(obs)). Therefore, using the stock eval pipeline on SOP-trained checkpoints is WRONG. Explicit SOP-aware evaluator is in v228_eval64_checkpoint_policy_aware.py. Do not count Vanilla Val100 for SOP until patched in a separated experimental eval pipeline and backed by actual complete trajectories.

## Papers / primary sources

- Wang, Wu, Vuong, Ross, ICML2020: https://proceedings.mlr.press/v119/wang20x.html
- Fujimoto et al., ICML2018 TD3: https://proceedings.mlr.press/v80/fujimoto18a.html
- Official TD3 actor: https://github.com/sfujim/TD3/blob/master/TD3.py
- Original MATD3 research source: https://github.com/JohannesAck/MATD3implementation

## Replication

Source Python scripts stored in diagnostic_source/ of the evidence archive, not substituted for the locked repository. Tensor checkpoints remain on Vast machine in individual run actor directories (hashes in JSON report).
All text JSONL probes, optimizer, reward logs, command manifests, safety logs and raw summaries preserved in evidence archive.

**Caveat:** Checkpoint-only SAT0, especially with SOP or SGD, is insufficient to establish Discovery/Delivery/Coverage/Return or Q1 paper quality. Need 5–10 seeds and paired held-out evaluation.

## Three-method 256 completed episode training comparison (not held-out)

| Metric (mean) | Raw | SOP TD3+ | Ackermann pre-tanh L2 |
|---|---:|---:|---:|
| return | -72.2826 | -44.5024 | -35.8157 |
| gcs_delivery_pct | 40.3125 | 44.0625 | 44.4792 |
| team_coverage_pct | 41.2334 | 45.2061 | 47.3037 |
| local_target_discovery_pct | 40.2344 | 44.0365 | 44.4271 |
| battery_pct | 2.0744 | 2.1599 | 1.4473 |

All 256 episodes per method completed 1000-step horizon; full15 success=0/256; safety failure=0/256. Purely descriptive single seed.

### Final T1000 GPU first-world checkpoint probe

- raw_t1000: raw saturation 100.00%, actual-policy saturation 100.00%, mean pre-tanh raw 9.2427.
- sop_td3_plus_t1000: raw saturation 50.00%, actual-policy saturation 0.00%, mean pre-tanh raw 2.7991.
- preg_t1000: raw saturation 0.00%, actual-policy saturation 0.00%, mean pre-tanh raw 2.2795.

### Gradient chain evidence

At Raw update448: critic Q1 outward action derivative fraction 1.0, mean |dQ1/da|=0.0548774, mean tanh Jacobian=1.82896e-6, and mean |dQ1/dz|=5.53198e-8. Input stays fixed in layer probes while actor parameters update.

### Source caveats

ICML 2020 and ICML 2018 are confirmed proceedings. Ackermann MATD3 original paper is arXiv 2019, original code reproducibly contains a pre-tanh p_reg*1e-3 term; do NOT label this paper Q1 or A* without an accepted venue. NeurIPS 2024 normalization paper provides broader optimization context, NOT a direct tested remedy here.
