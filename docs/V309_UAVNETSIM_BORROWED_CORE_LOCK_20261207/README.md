# V309 — UavNetSim-borrowed PHY/MAC source lock (2026-12-07)

**Scope:** verify and freeze the *reused* UavNetSim source parameters and selected PHY/MAC behaviors on Warp, while preserving custom cooperative-search networking. **Not** a claim that the entire UavNetSim simulator has been ported bit-for-bit. **Not** a completed MATD3 training run.

## Source pin and executable guard

- Upstream: https://github.com/Zihao-Felix-Zhou/UavNetSim
- UavNetSim upstream commit: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
- Local UAV Git HEAD at audit: `3ebd6d5ec83f217955e5d528427d3f063975afc4` plus **existing uncommitted** V306–V308 and new V309 changes. No remote push performed.
- `scripts/gpu/v309_uavnetsim_borrowed_contract.py` checks checked-out commit and verifies **byte equality** against `git show <commit>:<file>` for seven borrowed source files; imports the upstream Python config in a **subprocess** and checks numerical parameters against Warp source and effective environment. A mismatch fails before training.
- Upstream files watched: `utils/config.py`, `utils/ieee_802_11.py`, `phy/a2a.py`, `phy/channel.py`, `mac/csma_ca.py`, `routing/parameters.py`, `routing/greedy/greedy.py`. SHA-256 of each file is recorded in the effective manifest and GPU JSON evidence.
- New launcher: `scripts/gpu/run_v309_uavnetsim_borrowed_core.py`; previous V298 launcher and YAML not modified. The V309 launcher demands the V298 MATD3 reference lineage, sets the new V309 flag, and prevents user-supplied conflicting source/scenario overrides.

## Strict V309 network settings

| Upstream borrowed item | Pinned source | V309 effective | Evidence |
|---|---|---|---|
| Radio standard / frequency / rate | IEEE 802.11b, 2.4 GHz, 2 Mbps, 22 MHz | Matches | Upstream config subprocess; V309 contract |
| Transmit power | 0.1 W | Matches | Contract |
| Thermal noise / figure | -174 dBm/Hz, NF 7 dB | 4.38957709293155e-13 W | Contract |
| CCA / decode threshold | -82 dBm / 6 dB | Matches | Contract |
| A2A gain | free-space exponent 2; urban NLoS exponent 3, excess loss 12 dB | Matches *numeric A2A formula* | Source `phy/a2a.py`; CPU+CUDA comparison |
| DIFS / SIFS / slot | 50 / 10 / 20 us | Matches | Contract |
| CW / retry backoff | CW_MIN=31, initial draw from [0,CW-1], BEB | Matches *CW bounds* | Source `mac/csma_ca.py`, tests S4; RNG streams differ |
| MAC ACK | 30 bytes at 2 Mbps = 120 us; timeout 180 us | Matches | Contract, SimPy/Warp S1/S3/S4 |
| Max retries / packet lifetime | 5 tries / 10s | Numeric values match | Contract; hop TTL semantics differ |
| Max packet queue | 200 packet slots | **200; physical slot 199 tested** | Warp q_count/order uint8, active_slot int16; CPU+CUDA |
| HELLO interval + jitter | 500000 us + randint(1000,2000) each period | Same **range** and deterministic independent GPU RNG | CPU+CUDA periodic 2-cycle tests; not identical Python draws |
| Interference | Overlap-weighted SINR | Opt-in V307 weighted receiver integration enabled in V309 | SimPy/Warp S2/S5, V307 tests |
| Radio ACK wait behavior | Separate ACK receive while sender waits | Opt-in V307 ACK timer enabled in V309 | SimPy/Warp S1–S4 and regression tests |
| IP/MAC/PHY lower headers | 20+14+24=58 bytes = 232us | **232us reused** | Contract imports upstream header lengths |
| Custom DS application header | Not present as DS in UavNetSim | **12 additional bytes = 48us** | `communication/common.py` |
| DATA airtime | Upstream-derived 232us lower header | **280 + 32×K us**, K=0..62 DS entries | `data_frame_profile="uavnetsim_plus_ds_app"` |

**Important source-correction:** an earlier V309 pilot used 232+32×K us (upstream lower headers only), omitting the custom DS application header. This was found in self-review and corrected **before** the final 1,024-environment smoke test. Strict V309 now uses a uniquely named derived mode `uavnetsim_plus_ds_app`; the historical `v300_legacy` and bare `uavnetsim_header` experiments are untouched.

## Real code changes

- `gpu/state_v67.py`: `active_slot` is `int16` (was `int8`), independent `hello_rng`, `upstream_hello_jitter` flag.
- `gpu/layout_v67.py`: max queue from 127 to **200**, `active_slot` storage widened and `hello_rng` buffer declared.
- `gpu/kernels/reset_v67.py`: independent deterministic HELLO-RNG initialization.
- `gpu/kernels/events_v67.py`: widened physical slot assignments and per-period uniform **1000..2000 us** HELLO jitter when flagged; no change to V298 default path.
- `gpu/runtime_v67.py`, `gpu/mission_v79.py`, `gpu/mission_v79_parameters.py`: feature plumbing, validation and effective data frame profile.
- `scripts/gpu/run_v81_real_rollout.py`, `scripts/gpu/effective_manifest_v304.py`: V309 strict overrides and embedded upstream provenance; historical V304 manifest schema preserved without the V309 flag.
- `scripts/gpu/v309_uavnetsim_borrowed_contract.py` source/parameter verifier, `scripts/gpu/run_v309_uavnetsim_borrowed_core.py` isolated launcher.
- `tests/test_v309_uavnetsim_borrowed_contract.py`: pinned source, model constants, launcher guard, queue 200/201, slot199 actual TX/ACK, HELLO jitter and A2A gain CPU+CUDA.

## Evidence and test scope

| Executed check | Real result | Notes |
|---|---|---|
| Targeted GPU suite: V309 + V308 SimPy/Warp S1–S6 + V307 + V302 + V304 manifest | **60 passed** | RTX 3060, pytest; includes CPU and CUDA parametrizations |
| Broad Sandbox CPU regression V298–V309 (excluding historical immutable V299 source gate) | **118 passed, 27 skipped, 1 deselected** | CUDA-specific cases skipped on Sandbox; one historical gate excluded |
| Old V299 frozen-source gate | **FAILED as historically expected** | It requires no changes between V299 commit and the *current* V305 HEAD: inherently incompatible with intervening V300–V305 code; never edited/deleted |
| Strict V309 1024 environments × 2 vector steps on RTX 3060 | **integration_pass=true**, effective manifest includes V309 source pin | No MATD3 parameter updates; duration is only 2/1000 episode steps |
| Safety gate during that random-action smoke | **false** | Random warmup actions generate collisions; not evidence of mission safety or convergence |

See `evidence/` for pytest summaries, CUDA JSON result, effective manifest with per-file SHA-256, and historical-gate failure. `git diff --check` was clean.

## Explicitly NOT covered by this freeze

- Whole-UavNetSim bitwise/timeline equivalence in arbitrary traffic/topologies. Existing S1–S6 tests are **bounded cases**, not a general proof.
- UavNetSim SimPy first HELLO emitted at its chosen initial schedule vs Warp jittered reset phase; both independent RNG sequences and event times differ.
- UavNetSim multi-channel/adjacent-channel collisions vs Warp's single shared channel.
- UavNetSim channel evaluates each transmission; Warp uses first-acquired `rx_lock`, optional same-slot strongest capture and half-duplex assumptions. This **may differ** for late-capture/hidden-terminal cases.
- UavNetSim Greedy and DSDV are not fully ported; custom path-vector routing / loop mask / TTL still implement cooperative evidence delivery. No destination sequence numbers; do **not** label custom routing DSDV.
- Default UavNetSim application traffic (Poisson, 1024-byte payloads) vs UAV's 8-byte DS evidence entries and extra 12-byte application header; GCS E2E ACK, data mule, AoI, PDR cohorts are **research-specific**.
- Endpoints of radio blackout, building occlusion geometry, A2G using A2A law, 1s sample-and-hold mobility during packet events: research assumptions, not validated as upstream equivalents.
- `enable_pdr_audit` is **off by default**; setting `pdr_cohort_v308_optin` alone does not collect PDR. Not part of V309 upstream borrowed source lock.
- Long episodes, 20K MATD3 training, statistical PDR/throughput validation, and memory measurements including all Warp allocations: **not performed**.
- `cuda_peak_memory_bytes` in rollout JSON is **PyTorch allocator only**, not total Torch+Warp VRAM.

## Reproducible commands

From the source root, with your working Python environment and dependencies installed:

```bash
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python -m pytest -q \
  tests/test_v309_uavnetsim_borrowed_contract.py \
  tests/test_v308_upstream_simpy_timeline_parity.py \
  tests/test_v307_network_optins.py \
  tests/test_v302_packet_capacity_profiles.py \
  tests/test_v302_relay_admission_ack.py \
  tests/test_v302_uavnetsim_header_profile.py \
  tests/test_v304_effective_manifest.py

PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python \
  scripts/gpu/run_v309_uavnetsim_borrowed_core.py \
  --algorithm matd3 --envs 1024 --steps 2 --batch-size 2048 \
  --learning-starts 4096 --replay-capacity 65536 \
  --allow-no-updates --allow-experimental-physics \
  --output /tmp/v309_smoke.json
```

**Disposition: partial source lock COMPLETE for supported borrowed parameters and tested primitives; full UavNetSim equivalence NOT PROVEN.** Treat the V309 source pin + execution-time fail-closed contract as immutable for comparisons. Do not fold V309 into historical V298 without versioned re-baselining.

## Additional risk-based verification (100x Solo, SAME assistant self-review)

The deterministic 100x Solo **critical/network** audit was executed in Sandbox with
explicit project PYTHONPATH, targeted V309 unit/invariants and V308 upstream
SimPy differential tests. The audit reports **4/4 selected gates PASS**:

git diff check, V309 unit suite, V309 invariant suite (same cases run twice
under separate gate names; NOT an additional independent property-based proof),
and pinned SimPy–Warp differential suite. Evidence:
`evidence/100x_solo_network_critical_audit.json`. This is a deterministic
runner, **not a second AI or independent reviewer**. GPU parity proof comes
from the separately executed Vast CUDA tests rather than the Sandbox audit.

**Compatibility qualification:** V298 launcher and YAML keep their historical
flags, but shared Warp memory layout now stores `active_slot` as int16 and
adds a separate HELLO RNG array; raw network-state binary/checkpoint layout
is therefore **not byte-compatible** with V298/V305. No checkpoint resume
compatibility was claimed or tested. Reproduce previous baseline training
from its original pinned Git commit if checkpoint byte compatibility matters.
