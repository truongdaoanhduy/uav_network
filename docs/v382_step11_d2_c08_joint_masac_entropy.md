# V382 Step11 — D2-C08: joint entropy for a shared team-Q MASAC baseline

**Source mathematical contract:** With independent decentralized policies, π_joint(a|o) = ∏_i π_i(a_i|o_i), hence log π_joint = ∑_i log π_i. The centralized critic in `VanillaMASAC` is a single team-Q, not average per-agent Q. The Bellman and actor entropy terms therefore sum over N agents, not mean over N.

## Root cause
`vanilla_masac.py` computed `(alpha_c*log_pi_c-alpha_d*H_disc).mean(dim=-1)` in BOTH target Q and actor loss, dividing entropy weights by N while using unscaled joint team-Q. This changed the intended maximum-entropy objective (effect scales with agent count). Does not crash Python and does not directly affect V379's active `HybridMATD3V344` learner; it is a mathematical mismatch in the optional VanillaMASAC baseline.

## Fix
Use a single `_joint_entropy_term_v382` helper with `sum(dim=-1,keepdim=True)` in target Bellman and actor objective. Keep existing per-agent **alpha optimizer sample means**, which represent alpha adaptation over agent state samples, not the log-density of a joint action. The shared critic/value/reward are otherwise unchanged.

**Why not scale Q by 1/N?** It would silently redefine the team reward target and affect comparisons to existing CTDE baselines. Why not change alpha initialization? Alpha values adapt; the joint policy entropy identity remains a sum for arbitrary alpha.

## Test evidence
RED: helper absent and the old update lines used `.mean`, inconsistent with factorized joint density. GREEN: explicit tensor objective and gradient property for N=3 (`2*log_pi-.5*H`) and real two-agent VanillaMASAC update with finite critic/actor losses; plus existing public import / MATD3 regression. Final scoped 13 PASS. GPU AMP/performance convergence NOT_RUN.

**Original source:** `git show 52ec6c8:uav_network/algorithms/baselines/vanilla_masac.py`.
