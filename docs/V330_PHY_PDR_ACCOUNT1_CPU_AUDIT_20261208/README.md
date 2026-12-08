# V330 — CPU-only source PHY snapshot and matched PDR, 8 Dec 2026

Branch: experiment/v330-phy-pdr-cpu-validation-20261208 (based on V329 b37388b3f938f824dfb9a0bd3a5a238cce20edf2). Reference UavNetSim submodule pin c2703f24eb58cdb557a5f67ded5c7b0368a964ed, unmodified.

## User's Kaggle credentials
- The **local, gitignored** file /home/aduy/Documents/NCKH/uav_network/key.txt has been normalized to **exactly one enabled kaggle.accounts entry named account_1**. Former account_2..account_5 entries were removed from active key.txt. W&B and Hugging Face settings retained.
- Ten historical plaintext key backups at the explicitly reviewed local paths were sanitized: old Kaggle accounts replaced with the same account_1 entry, any trailing unstructured old Kaggle tokens discarded, while other service sections retained. All files use chmod 0600. No credential bytes printed or committed.
- New offline guard scripts/check_kaggle_account1.py verifies this invariant and never authenticates, starts a Kaggle GPU, or prints tokens.
- No Kaggle job or external GPU was launched, no GitHub Actions secrets or variables were changed, no Kaggle remote account was deleted. Historic remote secrets/workflows are not verified here.

## Why 110-byte HELLO?
Pinned UavNetSim HELLO 90 B. The mission's V89 opt-in adds 20 B: x,y,vx,vy as four float32 (16 B) and a 32-bit timestamp (4 B). The Warp kernel records timestamp at MAC TX and models its 4 B airtime, not actual raw wire serialization. V327 original CPU ablation verifies:
- 90 B → airtime 360 microseconds, DSDV routes still update; Actor peer observation slots are missing/age 1 rather than valid from on-air packets.
- 110 B → airtime 440 microseconds, +80 microseconds (+22.2%) per HELLO, successful PHY decode conveys peer pose/velocity with a non-oracle neighbor cache, improving input for decentralized motion/collision awareness. Channel contention/airtime increases.
- The production scenario has obs_schema_v2: true. Do not remove telemetry without replacing or intentionally ablating actor peer slots; if the objective is pure UavNetSim networking parity, disable telemetry and use 90 B.

## PHY moving-window divergence and V330 CPU remediation
Root cause: original project mission V80 invoked n.step(duration_us=1_000_000) before _move_v80/_update_phy. Thus gain held constant for an entire one-second network window even while UAV will move. The pinned source A2A model computes on-demand snapshots and considers a pair stale once >=100_000us have elapsed **or** either endpoint moved >=1 meter since its stored snapshot (source: phy/sionna_rt.py::_is_stale).

V330 adds a **disabled-by-default, CPU-only opt-in** source_dynamic_phy_v330 (or environment UAV_V330_DYNAMIC_PHY_CPU=1). Only Zhang no-shield force motion, DSDV, UavNetSim A2A, cpu are permitted. It computes the post-action velocity once, predicts trajectory within the one-second step, and runs 100 MAC windows ×10ms with PHY snapshots. It maintains separate per-link snapshot caches, each refreshed only on the above 100ms/1m rule, and updates HELLO pose offers from the predicted trajectory. Actual position/battery/reward remain committed afterward using unchanged Zhang _move_nominal_force_v284. Baseline V329 remains unchanged when flag is absent.

**Scope limitation:** Original SimPy queries gain at actual packet/CCA/reception event timestamps, with continuous 100ms mobility updates; V330 checks staleness at 10ms sample boundaries and predicts motion using a one-step post-action velocity. Real original per-event packet traces and sampled Warp results can differ within those 10ms slices, and the source uses different mobility dynamics. The V330 cache remains authoritative after mission motion: eager post-step PHY recompute is deliberately disabled for this opt-in (protected by test). This is measurable progress, **not full event-by-event source parity or a CUDA-ready implementation**. No GPU tests were run. Do not enable this experimental mode in a GPU/Kaggle production job.

## PDR source workload mismatch and isolated solution
Source entities/drone.py::generate_data_packet runs independent of RL action, default Poisson arrival rate 5 packets/sec per drone, uniform random destination among others, standard 1024-byte DATA payload. Source Metrics.record_generated counts each DATA before attempting MAC admission or resolving DSDV next hop; destination delivered IDs are kept in a set for every destination. Our V329 Zhang application creates DS DATA only when Actor selects GCS/PEER, has fresh DS evidence and destination route exists. GCS-specific action, offered, queue-admitted, received ratios are **not** the same source all-destination generated-PDR denominator.

V330 adds gpu/source_workload_v330.py. It accepts an explicit **identical traffic tape** of (time_us,source,destination,id) for one independent Warp DSDV CPU benchmark and inserts real DATA into the MAC even with no route, before queue admission. It counts generated traffic before possible queue drops and unique deliveries for **all** destination nodes, uses (58 B headers + 1024 B payload) ×4 microseconds/B, and suppresses the research-only DS E2E ACK; source hop ACK remains. It rejects any mixing with RL application traffic. A helper generates distribution-compatible Poisson arrivals; matching RNG bit streams require replaying **the exact same tape** on both simulators (not the helper's seed alone). Source-style PDR is a separate benchmark: **do not modify RL generation to make numeric ratios match**.

CPU positive tests compare the original pinned source Metrics.record_generated against Warp source_bench_generated on identical tapes, including a no-route case, and exercise real direct DATA PHY delivery with PDR 100%. They do not establish full source/Warp per-packet trace parity for different geometries, mobility policies, or channel RNG.

## Evidence / scope
- V300–V330 component suite (final rerun): **312 PASS, 64 SKIP**, 2 obsolete historical tests deselected. CUDA skipped.
- UavNetSim original tests: 28 PASS on CPU.
- V330 direct CPU tests (moving A2A, source traffic matched tape, key guard): 10 PASS after new snapshot-cache test (4 PHY + 4 PDR + 2 account), run separately.
- MATD3 full-flow test with explicit CPU moving PHY: 16 env × 10 steps, 160 replay rows, 3 learner updates, all 10 overflow checks; **1,024 env × 5 steps**, 5,120 replay rows, 5 learner updates, all five overflow checks, valid PDR cohorts and zero lost DSDV controls.
- Selected 100x risk-based self-review gates PASS, same AI, not independent review; rerun after final changes.
- Prior V328 seven-case negative counterexample harness is deliberately **excluded** because it asserts V327 defects are present, so it is not a valid V330 positive test. Historic obsolete V299 freeze and V307 PHY scratch-shape tests also excluded with justification.

## CPU reproduction (use existing project Python)
Run from V330 repo root and set PYTHONPATH to `$PWD/research/zhang_xue/src:$PWD`.

- `python -m pytest -q tests/test_v330_dynamic_a2a_cpu.py tests/test_v330_matched_source_pdr_cpu.py tests/test_v330_kaggle_account1_local.py`
- `python scripts/check_kaggle_account1.py` — read-only, no token output.
- `UAV_V330_DYNAMIC_PHY_CPU=1 python scripts/gpu/audit_v324_cpu_source_fullflow.py --output /tmp/v330_matd3.json --envs 16 --steps 10`
- `cd third_party/UavNetSim && python -m pytest -q tests`

**Kaggle gate remains CLOSED:** no hardware deployment until event-time source parity, CPU deterministic protocol trace checks for changing geometry and matched workload, then a controlled CPU↔CUDA parity test, all succeed. These are not established by the reported CPU smoke tests.
