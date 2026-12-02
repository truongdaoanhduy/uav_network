# V213 — Peer-reviewed paper and GitHub provenance

Research date: 2026-12-02. Q1 is a journal quartile, not a synonym for an ICML / NeurIPS / AAAI conference, and arXiv alone is not peer review.

## Checked primary paper / original source implementations

| Research | Status | Verified original GitHub source | What it supports |
|---|---|---|---|
| Fujimoto et al. (2018), TD3 | ICML premier conference | https://github.com/sfujim/TD3 (clone 34770cc) | policy delay 2, twin critics, smoothed target; no pre-tanh L2 in original TD3 |
| Haarnoja et al. (2018), SAC | ICML premier conference | https://github.com/rail-berkeley/softlearning | stochastic tanh-normal maximum entropy, not deterministic MATD3 |
| Wang et al. (2020), Striving for Simplicity and Performance in Off-Policy DRL | ICML premier conference | https://github.com/AutumnWu/Streamlined-Off-Policy-Learning (clone e2df8d8), spinup/algos/sop_pytorch/SOP_core_auto.py | SOP output normalize logit by G=mean(abs(mu)) per state, mu/max(1,G), tanh; or inverted gradients |
| Ackermann et al. (2019), MATD3 | 2019 arXiv preprint; do not falsely label Q1 | https://github.com/JohannesAck/MATD3implementation (clone fd6c7d0), matd3/matd3/trainer/matd3.py | exact original actor p_reg = mean(act_pd.flatparam() squared); actor objective -mean(Q) + 1e-3 * p_reg |
| Lowe et al. (2017), MADDPG | NeurIPS premier conference | https://github.com/openai/maddpg (clone 3ceefa0), maddpg/trainer/maddpg.py | same 1e-3 distribution-logit actor L2 concept |
| Markgraf et al. (2026), Safe Reinforcement Learning Using Action Projection: Safeguard the Policy or the Environment? | TMLR peer-reviewed journal; quartile not asserted | https://mlanthology.org/tmlr/2026/markgraf2026tmlr-safe/ | aliasing in SE-RL critic and rank-deficient safeguard Jacobian in SP-RL; does NOT prove raw proposed action replay invalid |
| Li et al. (2023), Parallel Q-Learning | ICML premier conference | https://proceedings.mlr.press/v202/li23f.html | large batch can matter in other environments; does NOT guarantee MATD3 tanh fix |
| Matheron et al. (2020), DDPG deadlock and sparse rewards | ICANN peer-reviewed conference | https://arxiv.org/abs/1911.11679 | spontaneous actor drift and deadlock possible; NOT unique mechanism demonstrated on UAV |
| Seo et al. (2025), FastTD3 | paper on arXiv and Github; no invented journal rank | https://github.com/younggyoseo/FastTD3 | large parallel batch + distributional critic alter algorithm; cannot equate to vanilla MATD3 |

Primary papers:
https://proceedings.mlr.press/v119/wang20x.html
https://proceedings.mlr.press/v80/fujimoto18a.html
https://proceedings.mlr.press/v80/haarnoja18b.html
https://proceedings.mlr.press/v202/li23f.html
https://mlanthology.org/tmlr/2026/markgraf2026tmlr-safe/

## Decision criteria for actual experiments

Compare MATD3 on same V157 scenario, RTX3060 full FP32, seed44, E1024, B2048, U4, replay262144, actor/critic LR3e-4, TD3 policy delay2, learning starts131072 and 131072 uniformly random action warmup. Rate of tanh saturation is measured on 64 identical initial worlds x6 UAV x2XY coordinates. Also inspect actual safety shield cost, reward and heldout Val100. A single seed and a 240-step smoke are NOT proof of improved return or stable 20k-episode training. Never auto-promote an experimental method into vanilla source.

### Critical implementation findings

- The original V212 canonical continuous MATD3 source SHA256 is b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.
- The original V157 scenario SHA256 is 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530.
- V213 original default learner is untouched. Ackermann actor L2 requires explicit opt-in --v213-matd3-pre-tanh-reg; it is NOT a pure vanilla baseline.
- V213 SOP output-normalization diagnostic is read-only and NEVER applied to trained policy. With just two action coordinates, G=max(1,mean(abs(z))) implies abs(z/G)<=2 and abs(tanh(z/G))<.965, guaranteeing an artificially unsaturated OUTPUT but not proving recovered behavior or return; actor gradients and actions are changed.
- V212 replay-action-mode raw stores proposed action as input to a shielded environment transition (a coherent Safe Environment RL formulation). Mode executed in replay_v84.py maps safe physical velocity divided by vmax into a policy action that is nominally acceleration/direction; this is an unverified action-space equivalence. Do NOT apply until physical/action inversion formalized and tested.
- FP32 was already active, with no FP16, and warmup was already present. No simplistic explanation that FP16 or missing warmup is the upstream root cause.
- V200 CLI only admits B1024, B2048, B4096; an attempted B8192 launch fails before training, so do not claim OOM or efficacy.
- Lowering U changes number of actor updates before the same checkpoint; an early reduction of saturation can represent a delay, not a cure.

## Scientific uncertainty

Direct local tanh derivative collapse and temporal onset after optimizer starts are proven. Quantitative upstream attribution to dQ1/da, actor-critic extrapolation, sparse reward plateau, shield mismatch and sample phase diversity remains unresolved. Existing critic parameter gradient L2 is NOT dQ/da. More read-only causal measurements are needed.

