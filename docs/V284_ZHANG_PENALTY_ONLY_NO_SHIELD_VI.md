# V284 — Zhang force + penalty-only safety; no 66-candidate Safety Shield

Ngày thực nghiệm: 2026-12-06. GitHub branch `experiment/v284-zhang-reward-no-shield-matd3-20261206`. V283 reference branch `experiment/v283-zhang-force-xy-hybrid-20261206`.

## Paper basis, scope

Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV 9(2), 3827–3842, DOI <https://doi.org/10.1109/TIV.2024.3352581>, sec IV-C Eq (29–32):

- `r3=-omega3*(rentry+rcollision)`: entry into detected no-fly zones and distance below `dsafe`; tuned `omega3=30` (sec V-C).
- `r4=-omega4` on out-of-AoI, `omega4=20`.
- Paper also has uncertainty-reduction reward Eq27 and target detection reward Eq28. This V284 tests **removal of Safety Shield and replacement of safety penalty only**. Other reward terms (GCS delivery, first_visit coverage, AOI, etc.) remain V283; it is NOT an exact replication of Zhang's whole reward.
- Zhang uses circular no-fly regions; current scenario has **zero separate NFZ** and **20 buildings with rectangular footprints**. For this experiment `rentry` means entering one of the simulated building footprints at flight height 50m; buildings are 110m high. This is a documented adaptation, not literal Zhang geometry.

## Physics implementation

- V283 (control): `Zhang-force action` from normalized actor XY, `Fmax=5N`, `m=1`, `vmax=15m/s`, then 66-candidate shield, physical collision detection/termination, and intervention penalty.
- V284 (treatment): **same force decoder**, but in `WarpParallelMissionV80.step` dispatches **only `_move_nominal_force_v284`**, not `_move_v80_open` / projection / 3 sweeps. Actual `v` is exactly nominal velocity resulting from actor force (unless UAV battery is empty). `intervention=0`.
- After existing task reward, `_zhang_penalty_v284` computes per-UAV endpoint violations and adds `-30*(building_entry + pair_agent_violation) -20*(outside_AoI)` to scalar shared reward (and component 4). A colliding pair costs `-60` because both agents incur a penalty, consistent with a team sum of per-UAV rewards. No termination from collisions, buildings, or AoI violation; **invalid action or network overflow still fail closed** as a software integrity guard.
- Each step logs three counts: `(entry, collision-agent, outside)`; per-window `safety_failure_type_counts` bit1/2/4 are repurposed **violation flags**, not actual fatal safety failures. Output metadata says `shield_mode=DISABLED_ZHANG_REWARD_PENALTY` and `feasible_66cand_shield=false`.
- `zhang_local_ds_v280` was patched for this mode: outside `[0,1000]×[0,1000]` a UAV has **no native DS cell**. It now returns unknown `[m(F),m(U)]=[0,1]` instead of clamping to a border cell; unchanged old behavior for shielded V283. This is needed because UAVs can move outside AoI in V284.
- All random geometry, 6 UAVs, 40 targets, network/HELLO/ACK/GCS, 20×20 native DS map, FP32 replay and 55D Zhang-style local observation are retained. Communication remains learned masked `SILENT/GCS/PEER`.

## Verification

- TDD test red→green for two-UAV pair collision (no termination, team -60), building entry (-30), outside AoI (-20), exact force nominal executed even when colliding, no 66-candidate movement launch, reward-components sum invariant, and out-of-AoI DS unknown.
- Tensor contracts and old V283 branch isolation tests; targeted CPU/CUDA tests on Vast, broader Sandbox regression.

## Experiment design

**Matched full flow** on Vast RTX3060, seed44: E32, 1000 vector steps, horizon1000, batch256, learning starts512, replay capacity65536 compact FP32, 4 updates per vector step, MATD3 force + learned 3-class communication, heldout 8 episodes seed55. Exactly same parameters as archived V283 shielded fullflow, differing in shield vs safety reward, plus necessary no-cell DS handling outside AoI.

Observe **pre-tanh logits**, saturation fraction `|tanh(z)|>0.99`, collision/entry/out-AoI violations, episode return and GCS target delivery. Training at 1000 vector steps is **32 completed episodes** and 3,940 optimizer updates; not user’s full 20k-episode training. Do not claim convergence.

## Important scientific limitations

1. Collision reward is a *learning signal*, not a physical safety guarantee. Outside-AoI trajectories are permitted: do not present any positive `safety_gate_pass` (no fatal termination) as proof of safety.
2. Without shield the actor observation position values may exceed `[0,1]` outside AoI. Distribution shift can amplify tanh saturation; quantify out-of-AoI counts rather than assuming all saturation comes from the optimizer.
3. Data are a **one-seed ablation**; holding train settings constant except safety mechanism does not prove unique root cause if policy changes the state distribution. Need multi-seed paired runs for statistical inference.
4. Training uses MATD3 (with learned 3-category communication), not Zhang's DCDDPG. Reward penalty follows Zhang but the rest of scenario remains a scientifically distinct extension.

## Raw evidence

Six matched raw evidence files (summary, progress, optimizer logs for each V283 and V284). SHA256 compared Vast to Sandbox: 6/6 exact matches.

## Completed GPU full-flow experiment

Identical RTX3060 setup: seed44, 32 environments, 6 UAVs, 1000 vector steps, 32 training episodes and 32,000 transitions; batch256, learning starts512, replay65,536 FP32, updates-per-step4 = 3,940 MATD3 gradient updates. Heldout: 8 episodes with seed55, horizon1000.

| Metric | V283: shield on | V284: Zhang penalty only |
|---|---:|---:|
| GCS delivery % | 30.6250 | 10.9375 |
| UAV coverage % | 27.0000 | 19.2187 |
| Mean heldout return | 34.9709 | -124293.8441 |
| Final battery remaining % | 19.2708 | 30.2205 |
| 40-target full success fraction | 0.0000 | 0.0000 |
| Final XY action saturation % | 95.8659 | 99.4466 |
| Final mean absolute pre-tanh logit | 10.8761 | 16.7801 |
| Last500 optimizer updates mean saturation % | 94.7600 | 99.4590 |

## XY tanh saturation trace (percent of action dimensions with abs(tanh(z)) > 0.99)

| Optimizer update | V283 shield | V284 penalty only |
|---:|---:|---:|
| 2 | 0.000 | 0.000 |
| 50 | 0.000 | 0.000 |
| 100 | 91.471 | 4.785 |
| 200 | 97.038 | 85.319 |
| 300 | 100.000 | 100.000 |
| 500 | 100.000 | 94.987 |
| 800 | 100.000 | 98.307 |
| 1000 | 100.000 | 98.405 |
| 2000 | 97.396 | 98.958 |
| 3000 | 95.052 | 91.081 |
| 3940 | 95.866 | 99.447 |

## Violation counts, per UAV-step (not independent crash incidents)

| Violation | Train 32 episodes | Heldout 8 episodes |
|---|---:|---:|
| Building footprint entry | 715 | 477 |
| UAV-agent unsafe pair separation | 3,126 | 2,188 |
| UAV outside AoI | **182,872** | **45,788** |

Outside-AoI agent-step frequency: 95.25% of all training agent-steps and 95.39% of all heldout agent-steps.

Safety failure termination count is zero in V284 by design. This does NOT mean zero physical violations; the above totals show extensive out-of-bounds and other geometric violations. The flag named safety_gate_pass checks only fatal termination and cannot certify safety in the no-shield arm.

The negative heldout return is largely driven by repeated boundary penalties. It is NOT meaningful to compare return scales as if V283 and V284 optimize identical reward functions; GCS delivery/coverage remain mission metrics but the experienced state distribution also changes.

## Scientific result

Under one matched GPU seed, disabling the shield does not cure deterministic Actor tanh saturation. Final V284 99.45% saturated vs V283 95.87%; in V284 almost all agent-steps are outside AoI. Shield-free training does not prove a new optimizer bug; this is one environment ablation with drastically changed on-policy occupancy and only 32 training episodes.

Zhang Eq29-32 penalty weights are borrowed, but rectangular buildings replace circular no-fly zones and the task reward and hybrid MATD3 learned-SILENT/GCS/PEER architecture remain project extensions. This is NOT an exact replication of Zhang DCDDPG.

## Reproduction files

- v283_shield_h1000_matched_summary.json / progress.jsonl / optimizer.jsonl
- v284_noshield_h1000_summary.json / progress.jsonl / optimizer.jsonl
- MANIFEST.sha256; use sha256sum -c MANIFEST.sha256 inside docs/V284_EVIDENCE.
