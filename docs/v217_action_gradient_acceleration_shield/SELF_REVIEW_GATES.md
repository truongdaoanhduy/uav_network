# V217 — Skeptical SELF-REVIEW and verification boundaries (same AI, no second reviewer)

1. **Risk:** Q gradient via autograd may be incorrect due to a code bug. **Check:** four sign-quadrant paired Q probes at update448 compared with independent central finite differences of the SAME fitted network (eps=0.001). MATD3 raw mean absolute error 6.328e−5, MASAC 7.529e−5, MATD3 centered 4.806e−5. **Limitation:** this verifies gradient of the approximator, not true environment Q gradient.

2. **Risk:** two nominally different raw actions may not be physically equivalent. **Check:** GPU Warp V157 on 16 worlds, candidate, v_safe, positions, immediate reward plus 12 identical followup actions. (.8,.8) vs (1,1) and (.25,.25) vs (.5,.5) in the reset state produced EXACT equal 12-step reward, observation, position, route mask. Positive control (.05,.05) vs (.12,.12) produced different physics/return. **Limitation:** K=12 real CUDA counterfactual, not infinite expected Q estimate.

3. **Risk:** acceleration plateau inferred from the unit-disk projection instead of independent acceleration. **Check:** (.25,.25) and (.5,.5) both have ||a||<1, decoded desired velocities differ 5.3033m/s, but _clamp_vel_v80 maps both to same candidate at previous v=0. **Limitation:** equality is state-specific; after 10/45 presteps no longer always equal.

4. **Risk:** safety intervention mistaken for shield-only action alias or collision probability. **Check:** isolate pairwise condition candidate_delta>1e-3 and v_safe_delta<1e-5, report selected witness frequency 2/96 and 1/96, do not extrapolate to training population. Original safety tests unchanged.

5. **Risk:** added probes modify training behavior or RNG stream. **Check:** all three V217 training runs actor tensors EXACT at step0,100,200, optimizer/reward JSONL BYTE-EXACT versus their appropriate original controls (V216 MATD3 raw, V216 MATD3 centered, V214 MASAC raw). Algorithm and V157 SHA256 original pinned. **Limitation:** no offline complete critic checkpoint parity; optimizer log and policy parity are strong but not a hash of every critic tensor.

6. **Risk:** comparing off-policy Q at action extremes proves a policy failure cause. **Check:** report both fixed quadrant and ON-policy radial direction tests. For MATD3 at update448, 100% of sampled actor actions support on-policy a→0.9a null ray, but fitted Q1 changes ~0.011655 mean absolute. MASAC on-policy null fraction 0%. **Limitation:** replay minibatch 64 and one training seed, not full cohort. Directional action-gradient mismatch can be associated with saturation but is not proven necessary/sufficient.

7. **Risk:** geometric area 91.273% misread as action frequency. **Check:** explicitly label 1−π/36 as analytical action-square area at previous velocity zero (v_max15, a_max5, dt1), not measured actor distribution and not true for arbitrary v_prev.

8. **Risk:** shipping a speculative fix as vanilla baseline. **Decision:** code is diagnostic-only; no changes to canonical_continuous.py, V157 YAML, action semantics, reward, shield, lr or delay. No new method adopted.

**Actual gates:** NVIDIA RTX3060 CUDA 3 trained probes × 452 learner updates (240 vector steps), 27 matched pair/context GPU trials, 3 matched 12-step groups; 95 passed, 2 skipped full regression on Vast. No full 20k training, no fresh Val100 and no independent 5–10 training seeds. This is a SELF-REVIEW, not peer review or a guarantee of generalization.
