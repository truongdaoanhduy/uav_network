# V215 — Real GPU root-cause tests: square→disk, acceleration cap, SE-RL penalty

**Date:** 2026-12-02. **Repo:** truongdaoanhduy/uav_network, branch `experiment/v215-environment-action-mapping-serl-audit-20261202`. **Parent verified V214**: `e655a621583e161a3eadf0c9c018886ebec366ba`.

**START HERE:** `docs/v215_action_aliasing/REAL_GPU_RESULT_TABLE.json` (generated from real GPU outputs, no fabricated values). The raw GPU JSONL/console and paired Val100 are separately in the release ZIP.

## 1. Locked source / research methodology

- **Original vanilla MATD3/MASAC learner unchanged**, SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`, actor & critic LR `3e-4`, MATD3 `policy_delay=2`, 2 continuous XY actions per UAV, independent actors/critics, MLP `256×256 ReLU`. No LayerNorm, pre-tanh regularizer, critic penalty, gradient clipping, Huber, weight decay, or output normalization.
- **Frozen scenario YAML unchanged**, SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`. Physics/MDP code only changed **behind explicit opt-in env variables** in this isolated branch.
- True Vast GPU `RTX3060 12GiB`, NVIDIA Warp `1.18`, PyTorch `2.7.1`, FP32 all model/loss/replay, fixed seed44, E1024, B2048, U4, raw proposed action replay, 262144 capacity for 12 GiB GPU. 240-step bounded runs (452 optimizer updates) were 0 fully completed 1000-step episodes; 1000-step bounded runs complete exactly 1024 episodes **not 20,000**.
- V215 mode0 **CPU/GPU action-adapter and Warp implementation checks** and **V214 vs V215 240-step MATD3 original reward/optimizer journals byte identical + actors tensor identical at T0/100/200**.
- Running 1000 vector steps changes amount of training relative to T200; comparisons must match training budget, env config, action semantics, checkpoint and Val100 seed144044.

## 2. The user-supplied ZIP is not a fully working source patch

`UAV_V215_REAL_V214_FORENSICS_BIJECTIVE_SERL_SOLUTIONS_20261202.zip` is an ~16 KB research pack with nine files, not the complete UAV Git repo. The file `mission_v80_shield_bijective_patch.diff` changes the `_candidate_v80` kernel signature but omits the necessary caller argument in `mission_v80.py`. It is therefore **not executable as-is**. This branch implements the fully-wired optional warp decoder + CPU equivalent and validations.

## 3. The actual causal chain: action aliasing is multi-layered

Action pipeline in frozen V157 Warp environment is

```
MATD3/MASAC actor raw logits z -> tanh(z) in [-1,1]^2
   -> project/clamp raw 2D action to disk [-1,1]^2 ∩ ||a||_2 <=1   [stage 1]
   -> commanded v = v_max * a_disk                                 [stage 1]
   -> acceleration cap ||v_candidate - v_previous|| <= a_max * dt [stage 2]
   -> V80 66-candidate safety geometry shield                     [stage 3]
   -> true world transition, DS sensing/network, reward           [stage 4]
```

- Uniform square area beyond unit disk is **1 − π/4 ≈ 0.2146**, **not 21.46% empirical actor samples**. For a tanh-saturated actor, fractions near the corners can approach 100%; observed MATD3 actual radius>1 is 100% in V214 step240.
- V214 read-only GPU measured action gradients `mean(|∂Q1/∂a|)~0.05842` with almost completely outward component `99.74%`, while tanh `mean(|∂Q1/∂z|)~1e-7`, and a learned `|Q1(a)−Q1(Π_disk a)|~0.0340`. This supports **critic projection non-invariance plus actor boundary drive** but not a unique root cause or the claim true `Q^π` gradient must point inward.
- The `first_visit` reward and Adam scale invariance in the user's ZIP are hypotheses, not isolated by controlled intervention here. Adam's gradient normalization is approximate and depends on moment initialization and `eps`; an input norm `14.6` alone does not prove causation.
- GPU **paired 16-world experiment** holds identical V157 state, velocities, traffic seeds, discrete actions. Between raw `(.8,.8)` vs `(1,1)` the candidate velocity / shielded velocity / next position / reward are **identical** with mode=0 *and with each experimental bijective mapping*, because `a_max=5m/s²` clips both desired velocities along the same direction. This **falsifies** the ZIP claim that square→disk bijection solves `100%` of action aliasing in the full environment.
- All four modes preserve bound `||disk_xy||<=1`, and map1/2/3 distinguish the raw pair **before acceleration cap** as verified CPU-vs-Warp. The exact one-step output aliases again after acceleration cap. A policy can still saturate `tanh` despite a mathematically bijective decoder.
- `Shirley–Chiu` concentric map constant absolute Jacobian `π/4` w.r.t. the **disk output** (apart from nondifferentiable sector boundaries). MASAC policy entropy is evaluated for its tanh raw action, **NOT** automatically an equal entropy distribution over the final shielded physical velocities; factorization and shield mask break that naive implication.

## 4. Experiment switches (this is NEVER vanilla V157 MDP when nonzero)

All three modes are opt-in via distinct process environment variables, never simultaneous decoder+penalty:
```bash
UAV_V215_DISK_MODE=0  # default: legacy original radial normalize disk
UAV_V215_DISK_MODE=1  # Elliptical Grid (Fong)
UAV_V215_DISK_MODE=2  # Gauge map
UAV_V215_DISK_MODE=3  # Shirley–Chiu concentric
UAV_V215_DISK_PENALTY_WEIGHT=0     # default original reward
UAV_V215_DISK_PENALTY_WEIGHT=0.1   # experimental SE-RL reward added to original V157
UAV_V215_DISK_PENALTY_SQUARED=0    # linear excess: -w*sum(max(||clamp(a)||-1,0))
UAV_V215_DISK_PENALTY_SQUARED=1    # squared excess, not yet GPU trained
```
The penalty is team reward `w * sum over six UAVs`, not per-UAV mean. GPU reward gate compared real actions (0.8,0.8) and (1,1) starting from the **same 16 GPU states** and verified exact penalties `0.0788225` vs `0.2485281`, with action motion, collision-shield output, and baseline reward matching. The existing `reward_components[...,5]` now aggregates **legacy shield penalty plus experimental disk penalty** when activated; exact penalty separately available as `buffers["v215_disk_penalty"]`. No terms silently changed in baseline mode.

Original V214 `world_shield_layers.jsonl` field `unit_disk_clip_fraction` on this branch is **fraction of raw proposed actions whose radius>1**, NOT the percentage of physically clipped-by-disk actions in the bijective modes, which do not radially clip.

## 5. What worked vs what failed (actual GPU)

| Technique | Proven on RTX3060 GPU | Did it cure MATD3 tanh? | Decision |
|--|--|--|--|
| Strict vanilla MATD3, original disk decoder | reproduces exact V214 training byte-for-byte | NO: 100% saturation T200 | Preserve as canonical baseline |
| Elliptical Grid decoder | CPU/Warp agreement, 16-world same physical alias, T200 100% saturation | NO | Negative result, do not promote |
| Gauge Map decoder | CPU/Warp agreement, 16-world same physical alias, T200 100% saturation | NO | Negative result, do not promote |
| Concentric Shirley–Chiu map | mathematical+GPU decoder input and physical alias tested; 240-step train check pending | NOT established | experimental only |
| SE-RL disk residual `w=0.1` linear | exact 16-world reward gate and T200 100% saturation | NO at T200 | experimental only |
| MASAC elliptical | 240-step GPU 0% T200 saturation | YES at T200, not full horizon | compare same-budget MASAC legacy |
| Adam/input scale modification, LayerNorm, FACMAC, PenaltyCritic | not applied | UNVERIFIED | excluded from vanilla source |

Any decrease in shield cost alone is NOT success; require paired heldout evaluation `Return`, Discovery, Delivery, Coverage, and corrected shield intervention. Validation seed144044, episode count100; no new Test1000. An `E=1024, vector_steps=1000` run completes 1024 train episodes but is **not** 20k episodes.

## 6. Code: reproducing physical/counterfactual and training evidence

```bash
cd /workspace/uav_v215_environment_disk_ablation_20261202
source /workspace/.venv-uav-v211/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=.:research/zhang_xue/src pytest -q tests/test_v215_disk_mdp_ablation.py tests/test_v214_readonly_causal_probe.py
PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v215_projection_gpu_matrix.py
PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v215_serl_penalty_gpu_gate.py
# strict vanilla MATD3 original:
UAV_V215_DISK_MODE=0 UAV_V215_DISK_PENALTY_WEIGHT=0 python scripts/gpu/v214_launch_probe.py --mode matd3 --out /workspace/v215_evidence/NEW_control
# non-vanilla scenario, unchanged algorithms:
UAV_V215_DISK_MODE=1 UAV_V215_DISK_PENALTY_WEIGHT=0 python scripts/gpu/v214_launch_probe.py --mode matd3 --out /workspace/v215_evidence/NEW_elliptical
UAV_V215_DISK_MODE=0 UAV_V215_DISK_PENALTY_WEIGHT=0.1 python scripts/gpu/v214_launch_probe.py --mode matd3 --out /workspace/v215_evidence/NEW_diskpenalty
```

## 7. Paper quality and scope

- **Fujimoto et al., ICML 2018**, TD3 original, https://proceedings.mlr.press/v80/fujimoto18a.html ; primary code https://github.com/sfujim/TD3/blob/master/TD3.py. Delay2, actor/critic LR3e-4.
- **Haarnoja et al., ICML 2018**, SAC maximum entropy, https://proceedings.mlr.press/v80/haarnoja18b.html . MASAC can behave better in short runs, not guaranteed long-term.
- **Markgraf et al., *Transactions on Machine Learning Research* (2026)** https://mlanthology.org/tmlr/2026/markgraf2026tmlr-safe/ : SE-RL vs SP-RL, Lemma 2 vs 3 distinctions, SE-RL action penalties Eq(19)/(20). PenaltyCritic specifically **SP-RL** contribution, NOT a drop-in fix for SE-RL. The MDP and constraints differ from V157, so paper does not prove return gain.
- **Kasaura et al., *IEEE Robotics and Automation Letters* 2023**, https://arxiv.org/abs/2304.08743, official source https://github.com/omron-sinicx/action-constrained-RL-benchmark. DPre+ changes critic training to pre-projected actions **and** adds a penalty. Our reward-only mode is NOT a reproduction of full DPre+; there is no a priori optimal coefficient in UAV V157.
- **Fong 2015**, analytic square↔disk mapping https://arxiv.org/abs/1509.06344; **Shirley & Chiu 1997**, concentric square-to-disk https://www.tandfonline.com/doi/abs/10.1080/10867651.1997.10487479; **Lambers 2016 JCGT** https://jcgt.org/published/0005/02/01/.
- Conferences ICML/NeurIPS/ICLR are not *journal* Q1 quartile. RA-L and TMLR are journals; **Q1 status depends on exact year and database classification**. Do not label every arXiv paper A*.

## 8. Required scientific boundaries

- A 240-step MATD3 T200 result of **100% saturation** for these decoders is direct GPU negative evidence, not proof of failure at all seeds.
- 100-world evaluation after only T200, even paired, cannot prove best long-run return.
- No experiments so far prove unique root cause, resolve all downstream physics aliasing, eliminate safety shield, or select optimal reward weight.
- Do not merge an experimental decoder/penalty into vanilla training or overwrite frozen V157 scenario; compare in separate release/branch.

## 9. Actual Val100 comparison and decision

Validated **all nine** real GPU paired 100-world checkpoint evaluations, recorded in RESULTS_ALL_REAL_GPU_VAL100.md. Training to 1,000 vector steps means exactly 1,024 complete episodes, **not** 20,000. None of the studied MATD3 decoder/penalty variants stopped tanh saturation. Report includes paired confidence intervals on worlds conditional on only one training seed. See real raw JSON in evidence folder.
