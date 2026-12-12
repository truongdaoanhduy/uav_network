# Agent 2A — Full Codebase, CUDA World & Remaining Failures Audit (V398)

- **Workspace audited**: `/working_dir/c_1576c711e877ab7e/work_v398/`
- **Scope**: (1) CUDA World compilation failures, (2) complete classification of all 264 remaining CPU failure elements (`REMAINING_CPU_FAILURES_V397.json` / `.csv`) and `ISSUES_142_V397.csv`, and (3) production `baselines_clean/` & V397 source-delta integrity.

---

## 1. CUDA World Compilation Failures — Exact Root Cause

### Verdict
**Real architectural / kernel-design code bug in the Warp MAC kernel (`step_v67_masked` / `NetworkBuffersV67`), NOT purely an external compiler/environment issue.**
There is no Warp syntax error, no dynamic indexing error, no host-device mismatch, and no NVRTC crash. The Clore host's 2-core Intel Celeron G3900 @ 2.80 GHz (`audit/v397_followup/evidence/gpu/CLORE_START_STATE.json`) slows compilation wall time, but a **27,487-line `.cu` / 57.6 MB `.ptx` monolithic kernel** is fundamentally non-viable for CUDA JIT/PTXAS on any GPU (including Kaggle T4).

### Evidence from V397 GPU Trials & Direct Warp CUDA Codegen
1. **All 12 other Warp modules compile and load cleanly on CUDA (`sm_86`, RTX 3060, Warp 1.18.0, CUDA Toolkit 12.9, Driver 13.0)**:
   - In `GPU_FULL_WORLD_WARM_NOINLINE_ALL_600S.json` (`forward_only=False`), all 12 non-MAC modules (`reset_v67`, `gcs_information_gain_v387`, `mission_v288`, `diagnostic_reset_v383`, `blackout_aoi_v395`, `random_scene_v230`, `mission_v79_reset_obs`, `mission_v93_validation`, `gcs_rf_v323`, `phy_v67`, `mission_v89_hello_peer`, `one_hop_world_v365`) compiled in **0.16s–20.15s** each (0.11s–8.36s with `forward_only=True`).
2. **Single failing module**: `step_v67_masked` (`research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:21–30`, `@wp.kernel(module="unique", module_options={"enable_backward": False})`), which calls `_step_v67_lane` (`research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:125–273`). Because `WarpParallelMissionV79.__init__()` runs `reset()` → `_reset_with_device_mask()` → `step_v67_masked` (`mission_v79.py:252,323,347`), the CUDA world cannot even finish instantiation.
3. **Direct Warp CUDA codegen reproduction on V398 production source (`mod._run_codegen(mod.options, is_cpu=False)`)**:
   - Generated CUDA source size: **1,111,248 bytes (27,487 lines)** in a single `.cu` translation unit.
   - Emitted device functions: **143 `static CUDA_CALLABLE` functions** pulled transitively into `step_v67_masked` (covering the entire CSMA/CA state machine, 6 barrier phases, DSDV routing/purge, overlap-weighted SINR, PHY ACK sidecars, queue management, and energy accounting inside one `while ev <= max_ev:` loop).
   - **`@wp.struct NetworkBuffersV67`** (`research/zhang_xue/src/zhang_xue/gpu/state_v67.py`): contains **185 `wp.array` fields** (~56–64 bytes per `wp::array_t<T>` descriptor → **~10.1–11.8 KB per struct instance**; 561 lines in the generated C++ struct definition).
   - **By-value struct passing**: `NetworkBuffersV67_3712df68` is passed/declared **by value 119 times** across the 143 functions in `step_v67_masked.cu`.
4. **The two-sided CUDA compilation trap**:
   - **Production tree (default inlining)**: Inlining 143 helper functions into `_step_v67_lane`'s `while` loop produces an enormous CFG and register-liveness graph, causing `build_cuda` / `load_cuda` to time out (`audit/v396_matd3_followup/evidence/gpu/RED_WORLD_CUDA_STARTUP.log`, `TRY_WORLD_CUDA_CU12_DEFAULT.log`).
   - **V396/V397 `TRY_NOINLINE_ALL.patch` (`@wp.func(inline=False)` across 39 files / 156 functions)**: Preventing inlining lets NVRTC finish PTX emission in **113s** (`build_cuda` ends), **but** because Warp passes `@wp.struct` arguments **by value**, every non-inlined call site must copy the ~10.4 KB `NetworkBuffersV67` struct onto the CUDA `.param` / local stack. This explodes the generated `.sm86.ptx` to **57.6 MB** (`57,647,501` bytes; setting `max_unroll=0` only trims it to `57,626,801` bytes, a **0.036%** reduction, proving loop unrolling is not the bottleneck). Subsequent driver PTX JIT (`warp/_src/build.py:151 load_cuda`) or direct CUBIN compilation (`cuda_output="cubin"`, even at `optimization_level=0`) stalls past the 600s budget (`exit_code=124`, `cuda_steps_observed=0` across all 5 V397 trials; forward-only trial stopped at 324.6s with SIGTERM because `step_v67_masked` already sets `enable_backward=False`).

### Fix Direction (for future CUDA World work)
Either (i) decompose `step_v67_masked` into smaller per-phase kernels / narrow sub-structs (passing only the 5–15 arrays each helper actually touches rather than a 185-array, 10.4 KB monolithic `@wp.struct`), or (ii) continue using the verified **CPU World + CUDA Learner** execution path (`execution_path: real_cpu_world_cuda_learner_with_explicit_transfers`) for production training.

---

## 2. Complete Classification of All 264 Remaining CPU Failures & `ISSUES_142_V397.csv`

`audit/v397_followup/REMAINING_CPU_FAILURES_V397.json` contains **264 failure elements** across **259 unique test identities** (3 tests in `tests/test_v223_baseline_contract.py` emit multiple subTest failure elements: 4 + 2 + 2 = 8 elements for 3 identities).

### Summary Breakdown (Exact Sum = 264)

| Classification | Count | Share |
|---|---:|---:|
| **(a) Genuine remaining runtime/logic bugs in codebase** | **3** | **1.1%** |
| **(b) Legacy / superseded test contracts (V60–V386) conflicting with V387–V398 fixes** | **177** | **67.0%** |
| **(c) Missing optional dependencies, CUDA GPU hardware, external artifacts, or submodule pin** | **84** | **31.8%** |
| **Total** | **264** | **100.0%** |

---

### (a) Genuine Remaining Runtime / Logic Bugs — 3 Failure Elements (2 Distinct Code Bugs)

1. **[HIGH — Production `OneHopWorldV365` / DSDV `route_mode == 2`] Unconditional relay-guard bypass in `event_finish_v383.py:224–225`**
   - **Failing test (1 element)**: `tests/test_v365_optional_one_hop_power.py::test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav`
   - **Exact defective code** (`research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:223–225`):
     ```python
     vis=s.q_visited[e,tx,slot]
     allow_relay=((dims.route_mode==2 and ptype==PKT_DATA)
         or (hops<=dims.max_hops and (vis & (wp.uint32(1)<<wp.uint32(rx)))==wp.uint32(0)))
     ```
   - **Impact (reproduced live in this audit)**: In production `OneHopWorldV365` (`dims.route_mode == 2`), `_forbid_unselected_intermediate_relay_v365` (`scripts/gpu/one_hop_world_v365.py:108–136`) sets `s.q_visited[e, r, slot] = 0b0111111` to forbid all intermediate UAVs from relaying a one-hop Actor-selected DATA packet. Because `(dims.route_mode == 2 and ptype == PKT_DATA)` is **OR'd** with the visited-bit and `max_hops` checks, `allow_relay` evaluates to `True` unconditionally for all DSDV `PKT_DATA`. When DSDV's route to GCS changes in-flight to route through UAV1, UAV1 silently relays the packet to GCS (`stats_gcs=1`, `stats_gcs_hops_v312=2`, `stats_loop=0`, 7 ledger entries delivered to GCS). This completely defeats the V365 one-hop visited guard in production.
   - **Fix**: Enforce the visited-bit check even in `route_mode == 2` (or gate `q_visited` checking explicitly when `one_hop` / visited bits are set, rather than short-circuiting `allow_relay = True`).

2. **[LOW — Non-production `route_mode != 2` only] Frozen backoff never resumed after DIFS in `events_v67.py:90–101`**
   - **Failing tests (2 elements)**: `tests/test_v93_simultaneous_mac.py::test_equal_slot_both_radios_start_before_carrier_sense_changes[False-True-cpu]` and `[True-True-cpu]` (both `difs=True`).
   - **Exact defective code** (`research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:90–101`):
     ```python
     same_owner=False
     if dims.route_mode==2:
         owner_pid=_candidate_owner_pid_v395(s,dims,e,r,t)
         ...
         same_owner=(owner_pid!=0 and s.frozen[e,r]!=wp.uint8(0)
             and s.backoff_rem[e,r+dims.n_radio]==owner_pid)
     if same_owner:
         rem=s.backoff_rem[e,r]
     else:
         rem=_rand_slot_v67(s,dims,e,r,exponent)*dims.slot_us
     ```
   - **Impact (reproduced live in this audit)**: When `dims.route_mode != 2`, `same_owner` stays `False` even when `s.frozen[e, r] == 1` and `backoff_rem == 0`, so both radios re-draw random backoff slots (`ST_BACKOFF` = 2) instead of immediately entering `ST_TX` (3). **Does not affect production `OneHopWorldV365`**, which runs `route_mode == 2` with V395 owner-bound backoff resumption.

---

### (b) Legacy / Superseded Test Contracts — 177 Failure Elements

All 126 elements in V397's mechanical legacy buckets plus **51 of the 54** `behavior_or_other_needs_adjudication` elements were verified against production code to be outdated V60–V386 test contracts intentionally superseded by V383–V398 fixes:

| V397 Category / Sub-group | Count | Verified Reason for Conflict |
|---|---:|---|
| `historical_frozen_source_guard` | 50 | Old V152–V353 SHA locks on files intentionally modified in V383–V397 (`canonical_continuous.py`, `mac_v67.py`, `data_power_world_v343.py`, `mission_v89_hello_peer.py`, etc.). |
| `hash_or_pin_assertion` | 33 | Hardcoded historical SHA-256 digests (V137–V360 gate locks G01–G11). |
| `historical_layout_or_size_contract` | 13 | Old file-count (30 vs 45), line-count (`<= 450` / `<= 500` on `runtime_v67.py` / `run_v81_real_rollout.py`), and `requirements/` listing (`clore-cu126.txt` added). |
| `source_text_contract` | 13 | Exact-substring grep assertions on refactored kernels (`mac_v67.py`, `events_v67.py`, `mission_v79_kernels.py`, `mission_v80.py`, `canonical_continuous.py`). |
| `legacy_configuration_lock` | 8 | V290–V308 tests passing legacy flags rejected by V288 lock (`V288 locks no shield, Zhang force, and disables legacy cognitive reward`). |
| `legacy_kernel_call_abi` | 7 | Direct `wp.launch` calls using old argument counts (`_v215_post_reward_disk_excess` 7 vs 8, `_sense_visible_radius_v267` 18 vs 19, `step_v316_masked_chunk` 10 vs 12). |
| `manifest_or_inventory_contract` | 2 | `test_v63_source_integrity` / `test_v64_portable_archive` manifest check run before final manifest refresh. |
| **Adjudicated from `behavior_or_other_needs_adjudication`** | **51** | Verified item-by-item below: |
| ↳ V393 acceleration-aware energy reserve (`test_v358` ×5, `test_v371` ×1) | 6 | `mission_v80.py:217` upgraded `full_step_reserve_j` from steady-state `804.638 J` to `accel_full_step_reserve_v393_j = 828.64628638 J`. |
| ↳ V394 peer FoV invisible sentinel (`test_v333` ×2, `test_v336` ×4) | 6 | `zhang_peer_fov_v333.py:35–37` intentionally changed invisible peer slots from `0.0` to `1.0` so 0m collisions are distinguishable (`test_v394_domain5_fixes_p1p2.py:116–137`). |
| ↳ V384 CCA channel selector fixture gap (`test_v323` ×4, `test_v324` ×1) | 5 | `_selected_cca_channel_v384` validates `0 <= q_dst < n_radio`; V323/V324 direct kernel fixtures leave `q_dst` at reset sentinel `-1`, falling back to `SOURCE_CH_0 = 1`. |
| ↳ V384 overlap-energy fixture gap (`test_v329` ×2) | 2 | `late_receive_expiry.py:warp_late_finish` calls `_finish_tx_v67` directly without populating V384 overlap-weighted `rx_sig_energy`, yielding `sinr=0`. |
| ↳ V383 HELLO RX timestamp semantics (`test_v312` ×1, `test_v331` ×1) | 2 | `mac_delivery_v383.py:56,65` stores receiver `s.now[e]` (2000 / 600000) instead of sender TX timestamp (1000 / 500000), verified by `test_v383_hello_cache_freshness.py`. |
| ↳ V395 confirmation AoI trigger (`test_v248` ×1) | 1 | `mission_v79_kernels.py:411` uses `gcs_trigger_rx_us` (confirming packet RX time) rather than prior `gcs_last_rx_us` (`29.673` vs `30.613`). |
| ↳ V394 building FoV sign unification (`test_v285` ×1) | 1 | `zhang_building_fov_v285.py:55` uses `(x - bx)/map_m` (`-0.055`, matching `peer_fov`), flipping sign vs V285's `+0.055`. |
| ↳ V387/V395 once-per-cell & cognitive reward (`test_v353` ×1, `test_v366` ×1) | 2 | `zhang_once_per_cell_v387=True` default & `v288_cognitive_bonus` zeroed at `t=0` before valid discovery. |
| ↳ V395/V396 CUDA world probe unblock (`test_v367` ×1) | 1 | `p.validate()` no longer rejects `device="cuda:0"` to allow isolated CUDA world testing. |
| ↳ V392/V393 battery obs tolerance (`test_v343` ×1) | 1 | `positions` and `reward` match bit-for-bit; `obs` battery feature differs by `3.15e-4` vs old `atol=2e-7`. |
| ↳ V388+ lifecycle / reset contracts (`test_v246` ×2) | 2 | Disk penalty skips zeroed-battery dead UAV (`battery[e,i] <= 0.0`); reset initializes `dest = -1` (silent sentinel) rather than `0`. |
| ↳ Legacy V60–V86 / V158–V182 / V297 / V311 / V359 static & behavioral contracts | 22 | `test_v60` (2, new config JSONs), `test_v65` (2, old algo grep), `test_v69`/`v70`/`v75`/`v76` (4, expanded buffer byte/VRAM sizes after V383–V395 fields), `test_v72` (3: route telemetry denom `n_radio-1` = 1/3 vs 1/4, expanded `q_expiry` shape 96 vs 32, raw_count mode now supported), `test_v79` (1, `zhang_max` no longer raises), `test_v85`/`v86` (2, `event_driven_comm_action` checks alive/obs fields on zeroed 518-dim array), `test_v158`/`v162`/`v165`/`v173`/`v182` (5, old frozen pins/q_expiry shape 192 vs 64/ScopedStream grep), `test_v297` (1, `q_cap=200` now supported), `test_v311` (1, upstream pin exit code 2), `test_v359` (1, G10 fingerprint drift). |

---

### (c) Missing Optional Dependencies / GPU Hardware / External Artifacts — 84 Failure Elements

| V397 Category | Count | Root Cause |
|---|---:|---|
| `requires_cuda` | 39 | Tests require an active CUDA GPU (`RuntimeError: CUDA GPU required`) and were executed on a CPU-only machine. |
| `upstream_checkout_metadata` | 33 | `third_party/UavNetSim` submodule absent or at commit `5ac7855d0ea54c669b00ffde9e2da625785af3ed` instead of legacy pinned `c2703f24eb58cdb557a5f67ded5c7b0368a9`. |
| `external_evidence_missing` | 9 | `tests/test_v223_baseline_contract.py` references hardcoded local paths (`/home/aduy/Downloads/gpu_evidence/...`) outside the archive. |
| `historical_git_object_unavailable` | 3 | `git show 107d965f...` / `git -C ...` fails because git object history is not bundled in the source release zip. |

### `ISSUES_142_V397.csv` Audit
- **142 historical issue rows** tracked:
  - **89 rows** map to named V397 regression tests (`1`–`5` tests per row): **all 89 passed (`v397_failed == 0`)**.
  - **53 rows** have **0** one-to-one named tests in V397 (`v397_named_tests == 0`); historical evidence availability is tracked, and V397 explicitly does not claim those 53 rows were independently re-proved.

---

## 3. Production `baselines_clean/` & Scenario Integrity Audit

### Test Execution Verification (Run Live in This Audit)
- `pytest baselines_clean/test_baselines_and_replay.py baselines_clean/test_unified_e2e_v395.py -k "not cuda"`: **36 passed, 0 failed** (61.94s).

### File-by-File Audit

1. **`baselines_clean/unified_e2e_train_eval_2xt4.py` (1,982 lines)**
   - **FP32 enforcement**: Clean. Explicitly sets `torch.set_float32_matmul_precision("highest")`, `torch.backends.cuda.matmul.allow_tf32 = False`, and `torch.backends.cudnn.allow_tf32 = False` (`L111–115`). Zero fp16/bf16/autocast/GradScaler usage.
   - **Host-sync hygiene**: Clean. Zero `.item()`, `.cpu()`, `.numpy()`, or `torch.cuda.synchronize()` calls inside the rollout horizon loop or training inner loop. All `.cpu()` calls are strictly confined to checkpoint `state_dict()` (`L218–230`, `L576–588`, `L983`, `L1004`), end-of-eval summary (`L1166`), and periodic log-interval flush (`L1576`).
   - **Scenario & reward wiring**: Instantiates `make_one_hop_world_v365(..., hello_frame_bytes=82, neighbor82_v377=True, learned_ack_power_v392=..., horizon=...)` with `P_MIN_W=0.025`, `P_MAX_W=0.100`, `P_ACK_MAX_W=0.100`, `gcs_information_gain_v387`, `funded_idle_baseline_v386`, and `compose_information_reward_v393`. Propagates `strict_host_checks` cleanly.
   - **Inherited world caveats**: Directly affected by **(i)** the `event_finish_v383.py:224` relay-guard bypass (when `OneHopWorldV365` experiences an in-flight DSDV route change) and **(ii)** the `step_v67_masked` CUDA compile timeout (when `device="cuda:0"` is used for the world).

2. **`baselines_clean/gpu_ring_replay_1m_fp32.py` (511 lines)**
   - **FP32 & host-sync hygiene**: Clean. Zero host syncs in `add_batch()` / `sample()`. Only 2 `.cpu()` calls: `stats()` (`L464`, using `torch.float64` strictly to pack exact int64 counters before `.cpu().tolist()`) and `state_dict()` (`L481`).

3. **`baselines_clean/masac_benchmarl_fp32.py` (754 lines)** & **`baselines_clean/flash_masac_dist_fp32.py` (1,116 lines)**
   - **FP32 & host-sync hygiene**: Clean. Zero `.item()`/`.cpu()`/`.numpy()` sync calls and zero FP32 violations in either file. Both return detached 0-D GPU scalar tensors from `update()`.
   - **V397 zero-range RF fix inheritance**: Both reuse `ContinuousActionAdapter` from `matd3_benchmarl_fp32.py` (`self.adapter.learned_cont_mask`), so both automatically inherit the V397 `self.power_scale > 0.0` fix for entropy/log-prob masking when `power_cap_w == p_min_w`.

4. **V397 Source Delta (`audit/v397_followup/SOURCE_CHANGES_V397.json` & `.patch`)**
   - **Production learner change (1 line)**: `baselines_clean/matd3_benchmarl_fp32.py:121` changed `x is None` → `x is None and self.power_scale > 0.0` in `ContinuousActionAdapter.learned_cont_mask`. Verified sound with zero regressions.
   - **Other modified files**: `pyproject.toml` (sets `testpaths = ["tests", "baselines_clean", "research/zhang_xue/tests"]`), 4 audit/GPU comparison scripts (`compare_zhang_max_sum_v363.py`, `compare_rf_controlled_v374.py`, `compare_rf_six_arm_v372.py`, `v178_ds_monitor.py` — DS `logmf`/`logme` `wp.float64` caller precision alignment), and 11 existing test files. No regressions or spec drift introduced by V397.
   - **Minor doc hygiene note**: `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py:6` docstring still states `"invisible peer slots receive three zeros"`, whereas V394 intentionally changed invisible peer slots to `1.0` (`L35–37`).
