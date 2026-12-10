# V383 sequential CPU re-verification work in progress

Baseline: 10403e81e139f701a79aff172b344faed553edb3.
User sandbox worktree: /home/aduy/Downloads/UAV_NETWORK_V383_CPU_FIXES_20261210.
Branch: audit/v383-sequential-cpu-fixes-20261210. Original V382 worktree and V379 preserved.
CPU interpreter: /home/aduy/Documents/NCKH/uav_network/.venv/bin/python (3.13.2), Torch 2.7.1, Warp 1.18.0.
No CUDA execution. No full training or convergence claim. No agents spawned; work is sequential and SELF-REVIEWED.

Raw per-root RED/GREEN logs: /home/aduy/Downloads/V383_CPU_EVIDENCE_20261210.
The sequence prefix in each log identifies the root-cause step. The logs must be included in the final ZIP.
ORIGINAL_116_CLAIMS.csv preserves the supplied audit, including its own original classifications; these are claims, not this session's verdicts.
ROOTS.json captures the earliest root checkpoint. The authoritative latest per-ID accounting is `116_ISSUE_V383_INDEPENDENT_ADJUDICATION.csv`; no row is implicitly marked repaired. See `CPU_V383_SUMMARY_AND_OPEN_WORK.md` for the regression run and open gates. The final source/evidence ZIP is a separate distribution artifact.

## Independently verified counterevidence

The original Zhang T-IV 2024 PDF exists at /home/aduy/Documents/NCKH/uav_research_paper/Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf.
DOI: https://doi.org/10.1109/TIV.2024.3352581.
Eq.(28) explicitly uses upward belief-threshold crossings, WITHOUT ground truth and WITHOUT an ever-found latch.
Therefore V4-C03/V5-C02 proposals to add truth/latching are NOT repairs of Eq.(28); do not apply them under the current Zhang contract.
Eq.(27) is a signed consecutive-time uncertainty difference. Global training reward is allowed; it is not itself an observation leak.
tests/test_v383_zhang_claim_counterexamples.py verifies actor-zero observation is unchanged by unreceived remote evidence and verifies Eq.(28) recrossing behavior.
RadioListenWorldV345 requires w_loc_team=0: do not claim the legacy cognitive reward is duplicated without inspecting this condition.
Active Neighbor82 requires static_raw_count=True, eta=0.0 even though aoi_ewma=True. The latter flag does NOT mean counts are UQ8.8.
Never apply unconditional /256 to the active raw-count pipeline; V3-C20's ACTIVE severity is overstated. Nonraw optional branches remain to review.
Current obstacle3 module explicitly documents closest-center ordering, zero padding and ideal semantic recognition; those assumptions are not accidental implementation choices.
Zhang Eq.(26) gives a local F/U pair; a missing full FoV/map input is not by itself a bug.

Pinned UavNetSim source is present in third_party/UavNetSim (copied from baseline archive; Gitlink not initialized in this worktree).
phy/channel.py _evaluate requests all channel estimates at decode time, then weights interference by time-overlap ratio.
Its routing ACKs call Phy.unicast without requesting the main MAC resource; concurrent sidecars are deliberate source behavior.
Do not silently serialize ACKs to half duplex or integrate desired signal over changing gain and claim source parity.

## Completed commit sequence

a572bef fix(v383): count live dirty GCS intents in active one-hop resolver
f7dfe54 fix(v383): inherit legacy TX power for unspecified ACK RF setting
64a09d0 fix(v383): apply explicit E2E ACK RF power without DATA learning
7ec4a7b fix(v383): use allocated source ACK slots on single-channel mode two
fb301f5 fix(v383): use actual ACK RF power in carrier sensing
188b656 fix(v383): stop billing carried ACK airtime for dead radios
a31a37f fix(v383): synchronize RF baseline independently of SINR implementation
f0e10c5 fix(v383): require Neighbor82 packet and routing profiles to agree
1db1aa8 fix(v383): clear complete ACK diagnostics and overlap state on selective reset
8b30f37 fix(v383): snapshot preflight retirement and report unused reserve separately
184a8a1 fix(v383): prevent signed PA corrections from reviving inactive batteries
1fbb61b fix(v383): debit nonnegative actual radio energy in a single transaction
9a2e09d fix(v383): keep masked hybrid categorical and vanilla SAC density math in FP32
127d563 fix(v383): reject unsupported MASAC BatchNorm instead of silently dropping it
d9f70a0 fix(v383): preserve disabled clipping and enforce optimizer finite-loss safety
750bf5b fix(v383): preserve exact integer scalar metrics and empty reports
62d63e5 fix(v383): implement schema-advertised BF16 autocast without a scaler
f933da8 fix(v383): restore learner Adam and AMP state for exact next-update resume
2a5ad01 fix(v383): exclude Gitlink directories from regular source-file inventory
49cf090 fix(v383): replace pilot list replay with configurable uniform tensor ring
c3857f1 feat(v383): resume exact CPU world replay learner and RNG training state
a901337 fix(v383): align inactive RF actions across actor replay target and execution
794ad3a fix(v383): report undefined Neighbor82 PDR and protocol-specific FIFO losses
e2418ff fix(v383): wire Neighbor82 packet metric readers into active trainer output
982f372 fix(v383): exclude warmup-only resets and retain historical control FIFO metrics
49c2758 fix(v383): do not invalidate PDR when reusing a delivered cohort slot
63703b0 fix(v383): keep independent critic objective scale invariant across clipping modes
ff1c4b3 fix(v383): normalize hybrid actor objective over active samples consistently
cb096c6 fix(v383): clear stale replay measurement tail before restoring smaller snapshots
7f58525 fix(v383): preserve motion entropy target when RF coordinate is fixed
eb4edf6 fix(v383): reject conflicting and degenerate neural normalization settings
2a97d9e fix(v383): expose pruning epsilon and calibrated radio profile through CLI
9f21827 fix(v383): apply Zhang collision penalty once per involved UAV
2308fc1 fix(v383): clear violation diagnostics on selective reset and blocked steps
d684a3a test(v383): verify Zhang crossing reward and distinguish actor privacy from team reward
cf8c703 fix(v383): gate Neighbor82 telemetry cache updates on accepted sequence freshness
511d023 fix(v383): snapshot Neighbor82 sequence per queued HELLO frame


38. V3-C22: confirmed moving/cross-window interference mismatch, rejected proposed desired-signal integration because pinned Channel._evaluate queries all gains at decode time. Store RF overlap power*time per target frame/interferer, apply current gains at RX end including completed interferers. Added 1792 bytes/world at seven radios, exact layout accounting and selective reset/checkpoint preserved. RED 3 failures; source/static regressions 24 pass/3 CUDA skips; dynamic source-oracle/reset/layout/full-resume 11 pass. No CUDA execution.

39. V5-C19 / V2-C05 partial: capture completed episode return, true/false GCS detections, coverage, length and terminal reason BEFORE reset. Online means and bounded last-32 records, per-world partial returns included in full checkpoint. RED KeyError on actual two-step terminal worlds; GREEN 3 pass including bit-exact split resume. Scope is training episodes, not held-out evaluation.

40. V2-C04: active HybridMATD3 now rejects nonfinite actor forward loss and actor/critic gradients before Adam/Polyak, and rejects replay RF actions beyond learned cap. Real gradient hooks RED 3; GREEN 7 including dead RF and exact resume. Fixed epsilon/noise/tau and target argmax are disclosed algorithm choices, not proof of a convergence bug; no unvalidated annealing or estimator substitution applied.

41. V2-C23: increment FP16 completed-attempt count only after backward/unscale/norm collection succeeds, matching off/BF16 failure semantics. Real autograd exception followed by recovery: RED 1 FP16 failure/2 pass; GREEN 8 with precision and optimizer resume.

42. V4-C24: replace four-step braking inverse with closed-form inverse of the complete discrete stopping-distance sum in Warp and NumPy. RED 3 failures for stopping distances needing >4 steps/4 pass; GREEN 7 analytic distance checks. Legacy shield only; active no-shield policy unchanged.

43. V4-C13: legacy Manhattan grid blackout previously clamped off-map coordinates to a boundary cell, extending blockage indefinitely. Reject off-map points only for grid shape 0; physical circles retain their geometry. RED 1; boundary test passes; scoped regression 4 pass / 1 pre-existing 500-line policy failure (mission_v80_shield.py already 507 lines in baseline).

44. V2-C08 team entropy subpart: independent MASAC critics now use the same sum of all agents' entropy as shared team critic; their Q conditional expectations remain independent. Real target-network zero-Q probe, RED independent failed/shared passed; GREEN 13 incl real optimizer resume. Corrected checkpoint test to wait (max16) for a real FP16 applied critic step: larger team targets require scaler warmdown; no bypass of overflow guard. Alpha-mask optimizer state and numeric bounds remain a separate subpart under investigation.

45. V2-C08 masked-temperature subpart: replaced post-Adam parameter rollback with Adam availability masks that freeze parameter, first/second moments and independent bias-correction clocks. Dead UAV discrete temperatures also freeze, including fixed-entropy mode. Old scalar-clock optimizer checkpoints upgrade on the next active step. RED actual MASAC inactive clock/moment change; GREEN 13 with separate scalar-Adam numerical oracle, real MASAC updates, FP16 and optimizer resume. Numeric alpha overflow policy remains separate (no arbitrary paper hyperparameter clamp silently introduced).

46. V2-C10: both legacy canonical continuous learners now force local dead UAV recipients SILENT; NumPy/Torch trigger parity preserved. Actor counterfactual and objective use local alive mask, skip Adam completely for fully inactive agents, normalize partial batches over active rows. Canonical MASAC temperatures use independent masked Adam clocks. RED 2 on destinations; after destination-only patch RED 2 on actual actor drift; GREEN 6 including old checkpoint compatibility tests.

47. V2-C11 replay subpart: legacy GPUHybridReplayBuffer now handles batches larger than capacity by retaining newest transitions with correct wrap/cursor; explicit empty/invalid sample errors; rejects nonfinite/unrepresentable FP16 obs/state before mutation (never clips evidence silently). RED 3; GREEN 3. No claim that other unused Vanilla algorithm/collection semantics are fixed by a replay patch.

48. Repository 500-line rule: moved CLI/schema, radio action units, runtime input normalization, MAC storage/delivery and event queue/TX completion into one-way dependency modules, retaining historical imports. RED size gate; GREEN all 120 V383 tests. Controlled-seed before/after rollout compares every world/model/replay/progress/Torch/NumPy/Python RNG tensor bit-exact. Initial comparison differed only in unseeded process-start Python RNG, so repeated with identical initial Python/NumPy seeds; no simulator or learner divergence found. Pre-existing old V96 test still has unrelated baseline mission_v80_shield.py 507-line debt, disclosed separately.

49. V3-C11: Neighbor82 direct one-hop queue no longer enters/obeys DSDV's 600ms waiting-list gate after a newly available direct link. Full DSDV retains pinned poll semantics. RED neighbor failed/DSDV passed; GREEN 8 including accepted-HELLO freshness and exact resume. Periodic source-mode bookkeeping timer remains, but cannot hold Neighbor82 DATA.

50. V3-C21: backoff exponent now belongs to actual mixed-FIFO frame; older HELLO ignores unrelated DATA attempt history, and new DATA ignores an unowned stale retry counter. One shared FIFO ownership helper is used by DIFS and TX selection. RED 2 actual RNG/backoff mismatches; GREEN 5 including queued HELLO sequence and exact resume.

51. V3-C27: source-mode feed polling phase is re-anchored at broadcast HELLO TX completion (328us -> phase8), since pinned Drone.feed_packet yields mac_send then begins 10us polls. Unicast initial/retry phase semantics unchanged. RED actual finish function phase0; GREEN 5 with owner and full resume tests.


## V383 additional sequential verification (after the initial 51 roots)

52. V3xx broad regression first pass: 1104 passed, 26 failed, 68 skipped; 20 failures historic SHA/ancestor locks, 5 bad synthetic multichannel CCA fixture inputs, 1 device-validation order. Original result retained untouched.
53. Device validation order: explicitly reject unsupported learner backend before replay-capacity preflight. Commit `bc8dfbc`; focused 7 pass / 2 GPU skips.
54. CCA test fixture: reproduced two mismatches in untouched V382, gave synthetic packet realistic unexpired route, 10 CPU pass / 10 skips. Commit `9570c76`. No production PHY changed for this fixture.
55. Real CPU Neighbor82 1001-step eval: 1001 replay entries, one completed 529-step episode, overflow 0, no learning. Actual 4-env/16-step MATD3 learned radio pilot: 15 updates, 64 transitions, finite critic loss, zero MAC overflow.
56. MATD3 shared categorical hybrid issue: CPU RED 2 on soft categorical critic/FP16, modified _relaxed_destination to ST one-hot FP32, CPU GREEN 21. Commit `6e93f62`.
57. Fixed incidental 501-line style regression from device-order comment; 127/127 V383 tests green. Commit `6f05fb3`.
58. The full 116-row matrix has explicit verdict/commit/log references, including 37 claims not independently verified. Historic SHA locks retained as designed.
59. Full filtered 203-file V3xx CPU suite finished 1112 passed, 68 skipped, 20 exact historic SHA/ancestor test IDs deselected, zero failures, 173.70s. Original 1104/26/68 log retained alongside full exact deselection JSON and JUnit.
