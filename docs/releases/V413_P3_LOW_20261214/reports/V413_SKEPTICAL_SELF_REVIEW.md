# V413 skeptical self-review — one AI, not independent subagents

This P3 release preserves the frozen V412 base and keeps full original V410 Fix A/B proposals.
RED tests were run before accepted patches; focused GREEN, older V412 selected regression
and GPU tests were run, with failure logs preserved in rejected_trials.

Decisions that reject shortcuts:
- D3-07: simply clearing frozen (auditor Fix A) fails because historical min uncertainty is
  retained; fix also rebases current belief. Legacy sticky-only fixture fixed to set active.
- D2-06: early regression failures were 3 fixtures that set positive TX airtime with
  zero TX union. Repaired those test inputs rather than weaken the production check.
- D4-13: first trial placed invalid-channel else at wrong ACK nesting; CPU/GPU smoke
  failures were real and the trial was corrected before being accepted.
- D5-09: baseline bounded radius uses FP32-rounded r² and failed fractional boundary
  RED. Compensated radius + operands passed 30,720 near-boundary CPU and CUDA checks.
- D4-08: 0.2 W awake idle power in RF blackout is an explicitly chosen energy
  model, not a mathematical error; no unrequested change to reward.
- D1-08/D5-08: copy savings do not remove full-batch Torch encoding; PARTIAL.
- D2-08: stable imports fixed, historical dead helpers retained; PARTIAL.
- D2-05: mixed Kahan effective/raw battery remains exposed outside normal preflight;
  ABI-safe comprehensive repair not proven. OPEN.
- D4-11: rx_lock legacy capture behavior is physically different from full SINR
  capture, and protocol parity is unproven. OPEN.
- D5-05: 5 production modules over 500 LOC remain and were not marked fixed.

No claims: 25 externally verified agents, full MATD3/MASAC optimizer convergence,
exact UavNetSim event trace parity, sm75 T4 parity, or compute-sanitizer clean.
