# V388: independent sequential verification of the V387 93-claim audit

Baseline: 8ab0409f72089d82a664a3f6b69ca2a5148c2231, preserved in its own worktree. Upstream UavNetSim c2703f24eb58cdb557a5f67ded5c7b0368a964ed, initialized in this worktree. CPU only. Original audit ZIP: 369597 B, SHA256 2057848832dc23aae8da3e73da87c12be71f289a5e986e892464911b6ce7dda4, 34 members, CRC valid. 93 claim IDs are not 93 independent root causes. Original historical exclusions are retained as recorded in V387; no new behavioral test is excluded to manufacture a pass.

## 001: Y1-C01 / Y2-C03 — defined-only coverage denominator

Confirmed: fresh runs and mixed terminal-world batches infer previous coverage samples from the number of episodes, even when earlier episodes had no targets. A prefix of nine undefined episodes followed by coverage 0.5 reports 0.05. Existing tests only checked a no-target-only run (value zero cannot expose the wrong denominator).

Fix: increment each existing per-metric count from zero. Legacy checkpoint migration still reconstructs available historical counts and preserves its explicit approximation flag if history is incomplete. No change to coverage definition, truth counts, or target scenario.

Evidence: 001_coverage_RED.log = 4 failed / 1 passed. 002_coverage_GREEN.log covers zero prefixes 0,1,9,33; JSON round-trip; mixed simultaneous terminal worlds; legacy migration; real episode-reset integration; complete world/replay/optimizer resume.

## 002: Y1-C02 / Y2-C01 — matching active entropy denominators

Confirmed: entropy is normalized over live rows but continuous target entropy is averaged over the full batch. For one live row in four, the default fixed-RF target becomes -0.5 instead of -2.0. The mismatch changes the alpha dual derivative; it does not by itself prove every training run reaches the +5 clamp.

Fix: target_c.sum()/count uses the identical live-row measure. Preserved target definition, alpha clamp, dead-only skip, and learned-power conditional dimensionality. RED 4 fail / 2 pass with real MASAC actor/alpha backward across independent/shared actors and live fractions 1/4,1/2,1. GREEN tests also cover dead-agent freezing, separate-Adam oracle, team entropy and full learner optimizer/scaler restoration.

## 003: Y1-C04 / Y3-C03 LOC subpart; Y1-C08 size-test blind spot

Confirmed inject_v67.py has 550 physical lines, absent from the older four-file size gate. Moved four payload helpers to inject_payload_v388.py (412 and 144 lines respectively), preserving historical imports. This is a structural fix, not evidence that quota fairness or loop complexity is resolved.

RED 1 size-gate failure. GREEN 18: size, actual own/peer payload filling, full replay/optimizer/world resume, legacy packet capacities. All four extracted function ASTs exactly match V387 (007_payload_ast_identity.log). Data-mule early exits and timer-based rotation remain separate subclaims.

## 004: Y1-C06 / Y4-C09 / Y5-C01 — invalid-world information credit and grid bounds

Confirmed actual OneHop world still updates GCS minima/credit while failed, step-blocked, or post-step-blocked. On a small real network the component launches literal 400 cells instead of its grid size. Now zero delta and preserve minimum for invalid worlds (also MAC overflow); validate buffer shapes and use network num_cells for allocation/update/reset. Added the two enabled reward-ablation flags to runtime settings. Preserved the opt-in DS objective; no AoI formula or reward weight changed.

RED 4 fail; GREEN 9 with healthy-vs-blocked worlds, later valid credit recovery, four-cell actual Warp network, repeated-credit/selective-reset tests, full world/replay/optimizer resume and edited source line gate. This component guard does not imply the active trainer previously continued after its explicit overflow exception. AoI semantics and full manifest-discrepancy coverage remain separate.

## 005: Y2-C06 / Y5-C06; Y1-C05 metric subpart

Confirmed public result reads after the final auto-reset, returning a fresh episode instead of the just-completed one. Capture the final per-world GCS/production snapshot before reset, label its last-step scope explicitly; completed run aggregates remain separate and checkpointed.

A cohort-invalid episode genuinely makes an ALL-episode PDR untrustworthy: keeping that value None is correct, so the proposal to silently discard those failures and report the subset as the full run is rejected. Added separately labelled valid-completed subset counts/PDR/weighted delay while retaining all raw counters, invalid-episode count, and nullable full-run estimates. Legacy state with invalid history cannot be reconstructed: flag it and report a subset only since migration rather than inventing old valid counts.

RED 2 actual reader/integration failures; GREEN 6 includes completed-episode reader/reset, full world/replay/optimizer resume, and size gate. Active-seconds/null-power downstream are distinct subclaims, not closed by this patch.

## 006: Y1-C03 / Y3-C01 — ACK queue ownership and incorrect GCS fix proposal

Confirmed three behaviors: frozen ST_IDLE can evict its contention head; DSDV custom app-ACK path misses safe DATA-tail eviction; repeated identical GCS application ACKs occupy multiple slots. Protect frozen head while still permitting safe tail eviction, enable the custom app-ACK policy in mode2 DSDV, and coalesce exact live (src,dst,seq) ACK identities without changing an active frame or channel. PHY hop ACK path unchanged.

Rejected synthesis B's proposed PKT_HELLO victim in GCS q_type: actual mode2 HELLO is generated into a separate dsdv_ctrl FIFO, so such a victim cannot solve ACK-only app queue saturation. New real control-enqueue test demonstrates q_count=0, ctrl_count=1. Existing V387 GCS test inserted synthetic DATA; it never proved actual GCS ACK-only behavior.

RED 3 fail / 2 pass; GREEN 12 with real ACK-only queue, duplicate coalescing, frozen qcap1/2 ownership, DSDV, bounded unique-ACK overflow, prior custody tests and full resume. Distinct required ACKs exceeding finite capacity still produce an explicit drop; do not evict unrelated ACKs or claim unbounded guaranteed delivery. A durable outbox/reserved-capacity research policy is a separate remaining subclaim.

## 007: regression correction — preserve default DSDV ACK behavior

Full recorded V387 CPU command plus new tests: 014_full_cpu_regression.log = 1206 PASS, 4 FAIL, 74 SKIP, 20 historical SHA DESELECTED (246.82s). The four unchanged tests caught root006 applying ACK coalescing/priority to default DSDV, violating the preserved legacy baseline. No tests were removed or expectations weakened.

Correction: coalescing is explicitly opt-in, default False for every profile. Default DSDV DATA queue behavior is preserved; dsdv_app_ack_priority_v388 enables the alternative explicitly. Neighbor82 retains its existing DATA-tail priority with the frozen-head safety correction. Both flags are validated as strict booleans through runtime, world dataclass/factory, V380 JSON and CLI; recorded in effective runtime settings/world parameters and included in checkpoint contracts.

015 focused regression: 68 PASS, including all four prior failures. 016 flag/CLI/world-manifest/full-resume/size tests: 12 PASS. Source files changed from V387 remain <=500 physical lines. A further full regression is required after this correction. This supersedes root006's broad default-policy wording; coalescing is an available experimental policy, not a proof of guaranteed delivery or unchanged DSDV semantics.

## 017 full CPU gate after ACK policy correction

Recovered after Sandbox reconnection: 1213 PASS, 0 FAIL, 74 SKIP, 20 pre-existing historical-SHA DESELECTED, 308.03s. Exact 242-file command and explicit PYTHONPATH in 017_full_cpu_command.json; machine-readable 017_full_cpu_regression.xml and full log retained. This verifies source at 10d680039138fa243bd8f14142d69b1764166884; it is not a claim that every remaining audit allegation has been independently reproduced or fixed.

## 008: Y2-C04 — accumulated bounded FP32 residual must not become negative flight

Reproduced with the actual radio-debit Warp kernel, 16 worlds x 6 UAVs: a 1mJ debit at 1000J is rounded in the visible FP32 battery, yielding about -2.25mJ signed team flight residual even though no flight occurred. Every individual residual is within the already existing 2mJ allowance, but the old trainer applies a separate 1mJ team abort. This proves the component inconsistency; no claim that ordinary funded-flight trajectories necessarily encounter it.

Preserve legacy flight_j as a signed diagnostic (the V387 test remains unchanged). Add nonnegative flight_physical_j plus explicit signed rounding_j; trainer records energy_battery_rounding_j and uses the physical estimate. Visible battery drain = radio + physical flight + retirement + rounding, rather than silently hiding the discrepancy. Original per-UAV 2mJ unfunded-debit rejection is unchanged; a deliberate 3mJ unfunded UAV is rejected even when teammates pay extra flight.

018 RED 1 fail/1 pass. 019 GREEN 8 includes actual radio rounding, material per-UAV fraud guard, old signed-energy/ACK-fallback tests, exact full checkpoint resume and 500-line gate. This does not close PA slope, Kahan exhaustion/reset, union-airtime or unattributed-energy subclaims.

## 009: Y3-C02 / Y4-C02 union-airtime subpart

Confirmed: source direct PHY ACK sidecars overlap main TX; additive TX airtime is correct for PA joules, but subtracting that sum from wall time undercharges RX/idle. Added per-radio tx_union_airtime_us_v388 measured at every source event interval. It is independent of additive frame airtime, resets selectively and per window, and accumulates across Moving-PHY slices using existing clear_accumulators controls. Mode0/1 retain additive/half-duplex fallback. Actual debit and funded-idle baseline now use the union in mode2; PA accounting remains additive.

A 300us main TX plus two overlapping 100us ACKs produces 500us additive TX but 300us receiver-blocking union; old idle debit is short by 40uJ. 020 RED actual timeline failure. 021 GREEN 16 (overlap, real HELLO crossing 3 windows, slice accumulation, selective reset, memory bytes, funded-idle and full resume). 022 adjacent-domain regression 22 PASS. Updated a pre-existing zero-TX synthetic fixture to clear the new union as well; expected credit unchanged. FP32 assertions allow one representable-value rounding unit, far smaller than the reproduced 40uJ error. New storage is 28 bytes/world for seven radios. The separate reserve-upper-bound and duplex-design allegations remain open.

## 010: Y3-C06 — stale dead-radio RF interference

Confirmed raw RF overlap exposure and received-energy diagnostics both integrate a stale ST_TX/direct ACK after radio_alive becomes zero. Added liveness guards in both transmitter scans, preserving already accumulated overlap while alive. No channel model, desired decode-time gain or ACK duplex change.

023 RED 4 failures: main/sidecar x dead-before-start/dies-halfway. 024 GREEN 24 covers expected analytic SINR and historical interference prefix, dynamic decode-time gains, union energy/window carry and ACK power. Does not claim source UavNetSim models battery depletion identically; this enforces the project's explicit radio_alive contract.

## 011: Y2-C02 shared-actor objective dilution subpart

Confirmed a shared actor optimizes loss/N over all six agents even if only one has any live samples. Filter the per-agent objectives by active_mask.any(0) before averaging; apply the same definition to dense and returned actor-loss telemetry. Independent actor step semantics unchanged.

025 RED 2 fail/1 pass for 1,3,6 eligible agents using actual shared actor samples, zero-valued real critics, exact policy objective and real Adam first moments (gradient clipping disabled only in test oracle). 026 GREEN 18 including active entropy target, dead-alpha moments and learner checkpoint resume. Sampling and shared-critic-Q allegation subparts are separately reviewed next.

## 012: Y2-C02 dead-recipient distribution and shared-Q counterevidence

Confirmed shared/independent MASAC can sample non-SILENT recipients for a retired agent if the observation's link bits remain stale. Common valid_destinations now intersects local alive before retaining SILENT, consistently enforcing the physical constraint for MASAC/MATD3 callers. Motor/RF ABI otherwise unchanged.

027 RED 2 fail/1 pass. 028 GREEN 23 includes actual policy probabilities/log-densities/actions, active shared actor moments, alpha target/moment tests and resume. Shared team-Q expected value is retained: with a dead policy correctly reduced to a point mass at SILENT, each conditional expectation estimates the same team Q. Multiplying Q by alive then retaining the N divisor would incorrectly scale a constant Q=5 to 5/N. A real constant-output twin-critic test verifies Q=5 survives with one live agent. Alternative survivor-normalized conditional averaging can change variance but is not required for correctness; no team-value discount introduced as a purported mask fix.

### Root 013 — Y4-C18: reset compensation when a battery is clamped empty

The audit is confirmed for all three motion kernels and legacy listening. An exact half-ULP exhaustion leaves nonzero Kahan compensation after a zero clamp (030: four real CPU assertion failures). A shared clamped debit clears compensation both on exhaustion and on an already-empty battery. Repeated funded 1 mJ debits retain the accumulated cost; this does not relax energy-ledger tolerances. Actual-radio debit already had the correct reset.

To preserve the 500-line module limit, two segment geometry functions and three optional disk-penalty functions were moved unchanged with old-name reexports. AST identity is recorded in 032_kahan_extraction_identity.json; the motion modules now have 498/455 lines. Scoped CPU verification: 033_kahan_GREEN.log, **24 passed**. An extra historical V96 source-string assertion failed in 031; the same assertion also fails on immutable V387 (032_historical_v96_baseline.log), and was never part of the inherited 235-file suite. It has not been hidden or changed.

### Root 014 — Y2-C21: AMP scale underflow

Confirmed with actual CPU GradScaler and Adam: repeated finite individual gradients whose FP32 norm overflows eventually make scale zero, and validate_precision_state rejects the checkpoint (034 RED). Both scaler backoff paths now retain at least the smallest normal FP32 scale, without imposing an artificial floor of 1. The regression performs 170 real skipped attempts, checks that Adam never moves, validates each checkpoint, then proves a finite update recovers. 035 GREEN: **16 passed**. CPU arithmetic evidence does not establish CUDA behavior. Public scaler APIs follow PyTorch v2.7.1 official amp_examples.rst (https://github.com/pytorch/pytorch/blob/v2.7.1/docs/source/notes/amp_examples.rst).

### Root 015 — Y2-C20: optimizer skips must reach learner scheduling

Confirmed on real CPU FP16 autograd/scalers for both MATD3 and MASAC (036: four failing assertions). MixedPrecision now exposes the last applied status per group without altering checkpoint counter schemas. A skipped critic cannot advance the update clock, schedule a policy update, interpolate targets, or report gradient clipping as applied. A skipped actor cannot advance the actor/entropy schedule or update MASAC temperatures. MATD3 only updates delayed targets after an applied actor step. MASAC may still interpolate a successfully updated critic after an independently skipped actor; this reflects the parameter group that actually changed.

037 additionally exposed a test recovery assumption: the default initial FP16 scale could naturally overflow again after the injected hook was removed. The recovery test now selects scale 16 using the public state API before injection; it verifies the next finite real update applies. 038 GREEN: **18 passed**, including resume, optimizer safety and size contracts. CPU FP16 tests do not certify CUDA AMP.

### Regression checkpoint 039 and union fixture completion

250-file CPU suite at 1bde058: **1239 passed, 1 failed, 74 skipped, 20 inherited ancestor-SHA exclusions**, 343.51 s. The sole failure was V386's manually constructed TX fixture: 400 ms main airtime but zero newly introduced TX union. Populate the same 400 ms non-overlapping union; all original funded-debit/pro-rata expectations remain unchanged. The actual-frame union tests already construct these accumulators via MAC events. 040 scoped rerun: **8 passed**. Full rerun remains required after subsequent roots; 039 is not reported as a clean suite.

### Root 016 — Y4-C19: transient state across selective reset

All four mission buffers retain stale values after reset (041: four CPU assertion failures). Selective device-mask clearing now covers battery_pre_motion_v384, step_radio_energy_j, preflight_retire_v383 and step_retired_writeoff_j; unselected worlds keep their exact values. Allocation guards preserve construction order during the first parent reset. 042 caught a missing HAS_WARP import in the new helper, corrected before commit. 043 GREEN: **17 passed**, including bit-exact full-state resume, union energy and exhausted-battery tests. Network-side union/listening arrays already use the network reset path.

### Root 017 — Y2-C24 actor BatchNorm subclaim

Schema accepted MASAC actor_batch_norm=True while HybridActor has no BatchNorm layers (044: three failures, also invalid truthy strings/numbers). Explicitly reject this unsupported stochastic-actor option and validate both actor-normalization flags as actual booleans. Default models and checkpoints are unchanged. 045 GREEN: **18 passed**, including existing normalization/resume contracts and real MATD3/MASAC smoke. Live-view replay exports and generic checkpoint RNG subclaims still require separate review.

### Root 018 — Y4-C04 / Y5-C14: swept collision multiplicity

Actual three-trajectory crossing charges six rather than three UAV collision indicators (046 RED). Track endpoint and swept participant bitmasks and charge each UAV at most once, excluding every UAV already charged by the endpoint kernel. 047: **17 passed, 4 CUDA skips**. Added a mixed endpoint-pair/third-crossing case to ensure deduplication applies per UAV, not merely per pair; 048 scoped result recorded. The existing swept_penalty_optin default remains unchanged: enabling continuous collision penalties by default is a scientific objective change, distinct from correcting the opt-in's arithmetic.

### Root 019 — Y1-C04 / Y3-C03: data-mule tie rotation and bounded threshold scans

Confirmed repeated equal-generation payload prefixes for different packet sequences at the same clock (049 actual inject_v67 RED). Tie offsets now advance with the next offer sequence while preserving the prior time rotation and sequence-one layout; no wire field or packet capacity changed. Quota and rank scans stop once their yes/no threshold is known, without changing which generations qualify. Existing work-conserving own/peer reserve and E2E-window tests remain intact. 050 was an invalid test-path invocation, not a run; corrected 051: **22 passed, 6 CUDA skips**. Module extraction was already verified in root 003.

### Root 020 — Y4-C01 / Y2-C11 / Y1-C05, Y2-C13: post-preflight samples and time units

A real one-step Neighbor82 run with positive but unfunded battery counted six active UAV-seconds and commanded-power samples despite retiring all radios before the MAC window (052 RED). Count/sample only the pre-step active UAVs not retired by preflight; move power sampling after the successful physical step, and multiply active samples by dt_s. Energy-stat accumulation is extracted to a dedicated helper; the trainer remains below 500 lines. Unused _sample/_frame_radio_energy_j_per_world imports are removed. 054: **8 passed**; 055 adds the 0.25 s accumulator unit test and existing power/resume/size contracts. The active World still validates dt_s=1; this is not a claim of arbitrary-dt mission support. `energy_flight_j` remains the combined non-radio flight/avionics ledger; splitting a new sensing model requires separately specified physical parameters and is not invented here. Y4-C01 therefore still has a research/modeling subpart.

### Root 021 — Y2-C18 common RF canonicalization subclaim

Confirmed two distinct common-core errors (056): SILENT discarded a still-valid requested RF setting, and a dead agent used normalized RF 0 rather than -1/P_MIN. canonical_continuous now preserves alive learned RF independently of new recipient selection, masks dead motion and emits minimum dead RF; fixed-power and motor-only ABIs stay unchanged. 057 GREEN: **14 passed**, including the historical SILENT semantic test, real MASAC soft targets and algorithm smoke. Core MATD3 inactive optimizer/regularizer handling remains a separate subclaim.

### Root 022 — Y2-C18 core MATD3 inactive objectives/optimizers

Three real Adam counterexamples (058) confirm that exhausted actor parameters drift under regularization and cached moments, in both shared/independent variants. Mask Q and both regularizers by live sample count, average shared objectives over eligible agents, and exclude fully dead independent optimizers. Fully dead batches do not advance the actor clock. 059 GREEN: **17 passed**, including real AMP skip clocks, critic scaling, hard categorical contracts and algorithm smoke. This does not assert critic values vanish when an agent dies: critics predict team return, which can remain nonzero for surviving teammates.

### Root 023 — Y2-C18 MASAC raw counterfactual RF identity

The MASAC `_sample()` path multiplied the full continuous vector by the live mask before downstream value-enumeration, while the executed common-core RF action already defines exhausted radio power as normalized P_MIN=-1 and preserves alive SILENT power for pending frames. This creates a value-network mismatch between sampled raw RF for dead participants and the canonical action. A real learned-RF MASAC policy/observation test reproduced it (060: one failure in an otherwise passing three-case module). `_sample()` now delegates this mapping to the same `canonical_continuous` utility already used when actions are assembled; the log-probability alive mask, SILENT entropy and fixed/motor-only modes are unchanged. The focused test and neighboring dead-mask, entropy, MATD3 and smoke modules are GREEN (061: 21 tests; 062: 20 tests). This establishes only the raw sampled-action invariant; separate counterfactual Q semantics are not silently altered.

### Full CPU checkpoint 063 — V388 up to Root 023

After the MASAC raw-action fix, exact inherited selection plus all 22 current V388 test modules: **1258 passed, 74 skipped, 20 inherited ancestor-SHA deselected, zero failed**, exit code 0, 175.59 s. The 20 SHA-seal tests are recorded separately, not silently marked passed. Source SHA b1475dcdbed7958e8730eed69023b06fd5e633aa; machine-readable 063 command JSON, full output, JUnit XML retained in CPU_EVIDENCE. GPU remains untested.

### Root 024 — Y5-C10: correct observation normalization in Warp and reference CPU

Confirmed with real Neighbor82 Warp CPU state and independent NumPy/SimPy environment, not formula-only mocks. With data mule active, three of six origins each carrying 400 dirty cells (1200 of 2400) reported obs[11]=1.0 rather than 0.5; six eligible destinations (five peer radios plus GCS) reported obs[13]=6/7 instead of 1.0. 064 RED: 2 failures, 065 RED: 3 failures including the independent reference runtime. Both paths now divide dirty entries by (actor_n * cells) when mule is enabled, otherwise just cells; valid peer/GCS route count divides by actor_n, excluding self, rather than radio_n. 066 GREEN: 3 tests, 067 GREEN: 14 adjacent tests; the non-mule baseline preserves 200/400=0.5 independently in both paths. This intentionally changes observation values without altering shape, MAC, evidence counts or packet outcome; old checkpoints trained under the distorted feature scale should not be described as behaviorally equivalent after this patch. A new full CPU gate follows this commit.

### Full CPU checkpoint 068 — V388 up to Root 024

At source commit 05b329316271653e833146c7ac9877fdaaeb8776, ran exact inherited 250-file class plus **all 23 test_v388*.py files**, preserving 20 pre-existing ancestor-SHA exclusions: **1262 passed, 74 skipped, 20 deselected, zero failed**, exit code 0, 178.01 s. Full logs, JUnit XML and repeatable argv in CPU_EVIDENCE/068_full_cpu.*. All 61 Python source/test modules changed from V387 (8ab0409) stay at <=500 lines. This is a CPU regression gate, not proof of CUDA parity, long-horizon MARL training convergence or closure of 93 unique audit claims.
