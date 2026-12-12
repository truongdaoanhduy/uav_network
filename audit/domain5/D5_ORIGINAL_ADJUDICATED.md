# Domain 5 Adjudicated Verification Report (V394 UAV Simulation Audit)

**Role**: Domain 5 Adjudicator (3rd Independent Verification Agent)  
**Scope**: World Orchestration, Observations, Rewards, Action Mapping, Warp Parallel GPU/CPU Safety & FP32 Integrity  
**Target Codebase**: `/working_dir/c_1576c711e877ab7e/work_v394/UAV_NETWORK_V394_SOURCE`  
**Inputs Adjudicated**:
- Agent A Discovery Report: `/working_dir/c_1576c711e877ab7e/audit_out/discovery/D5_agentA.md` (27 findings: `D5A-01` – `D5A-27`)
- Agent B Discovery Report: `/working_dir/c_1576c711e877ab7e/audit_out/discovery/D5_agentB.md` (22 findings: `D5B-01` – `D5B-22`)

**Authoritative Ground-Truth Hierarchy**:
1. **Zhang et al. (2024)** — Primary base for UAV kinematics, DS map, NFZ/collision, observations (Eq. 26), and rewards (Eq. 27–33).
2. **Xue et al. (2026)** — Blackout zone mechanism only.
3. **UavNetSim-v1** (`third_party/UavNetSim/`) — Primary base for networking.
4. **Target Execution** — Strict **FP32** training with parallel **NVIDIA Warp** environments (**CPU + GPU/CUDA**).

---

## Executive Adjudication Summary

Every finding from Agent A (27) and Agent B (22) was clustered, cross-referenced, and verified directly against the live V394 source code (including callers and callees). Two high-profile single-agent critical claims (`D5B-05` post-debit battery skip and `D5A-06` ACK power ceiling crash) were disproven by live caller inspection and rejected as false positives.

| Adjudication Verdict | Count | Canonical IDs | Severity Breakdown |
| :--- | :---: | :--- | :--- |
| **`CONSENSUS_CONFIRMED`** | **13** | `D5-01` – `D5-13` | 3 P0, 5 P1, 5 P2 |
| **`ADJUDICATOR_CONFIRMED`** | **14** | `D5-14` – `D5-27` | 2 P0, 2 P1, 10 P2 |
| **Total Confirmed Bugs** | **27** | `D5-01` – `D5-27` | **5 P0, 7 P1, 15 P2** |
| **`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`** | **4** | `T5-01` – `T5-04` | Decision items for user |
| **`REJECTED_FALSE_POSITIVE`** | **4** (+1 sub-claim) | `R5-01` – `R5-04` (`R5-05`) | Disproven by live source |

---

## Canonical Confirmed Bug List (`D5-01` – `D5-27`)

### P0 — Critical (GPU/CUDA Blockers, State Corruption & Concurrency Races)

#### `D5-01` — Hard CPU-Only Device Locks & Hardcoded CPU Execution Across Core Runtime, Factory, Trainers, and Metrics
- **Source IDs**: `D5A-01`, `D5A-02` ↔ `D5B-01`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P0 (Critical)**
- **Reachability**: Immediate / Guaranteed on any CUDA Warp run of V330–V394.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:61, 82, 90, 96, 105, 110`
  - `scripts/gpu/hello_data_experiment_v338.py:44-45`
  - `scripts/gpu/one_hop_world_v365.py:204, 222-286`
  - `scripts/gpu/train_one_hop_power_v365.py:298`
  - `scripts/gpu/train_joint_radio_v345.py:44-45`
  - `scripts/gpu/one_hop_final_metrics_v392.py:69, 131`
- **Verified Root Cause**: Six constructor guards in `GPUWorldV80Params.validate()` unconditionally raise `ValueError` whenever `self.device != 'cpu'` for `neighbor82_v377` (L61), `ack_power_w_v373 != 0.1` (L82), `gcs_hello_power_w_v373 != 0.1` (L90), `radio_listen_energy_v345` (L96), `data_power_control_v343` (L105), and `source_dynamic_phy_v330` (L110). Downstream, `make_world_params` rejects `device != 'cpu'` (`hello_data_experiment_v338.py:44-45`), `make_one_hop_world_v365` has no `device` parameter, `hop_mask_v365` defaults to `learner_device='cpu'` and is called without `learner_device` (`train_one_hop_power_v365.py:298`), `_obs95` hardcodes `learner_device='cpu'` (`train_joint_radio_v345.py:44-45`), and `one_hop_final_metrics_v392.py` hardcodes `'world_device': 'cpu'` (L69) and `'cuda_parity_tested': False` (L131).
- **Concrete Evidence**: Verified verbatim in all six files; e.g., `mission_v80.py:105`: `if self.data_power_control_v343 and (not self.hello_power_control_v337 or self.device!="cpu"): raise ValueError(...)`.
- **Impact**: Completely blocks running V330–V394 parallel NVIDIA Warp environments on GPU/CUDA.

#### `D5-02` — Per-Step `.numpy()` / `.cpu()` / `bool(...all())` Host-Device Synchronization Storm & Forced CPU Tensor Returns
- **Source IDs**: `D5A-07` ↔ `D5B-02`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P0 (Critical)**
- **Reachability**: Every training step in `train_one_hop_power_v365.py` and every call to `gcs_information_gain_v387` / `one_hop_energy_ledger_v386`.
- **Exact File:Line**:
  - `scripts/gpu/gcs_information_gain_v387.py:69-70` (`np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64), axis=1)` -> returns CPU tensor)
  - `scripts/gpu/one_hop_energy_ledger_v386.py:15-18, 24-25, 31, 35, 57-58, 63, 83-90, 102-103` (11 `.numpy()` D2H syncs/step in `decompose_step_energy_v386`; 6 `.detach().cpu()` calls + forced CPU return in `funded_idle_baseline_v386`)
  - `scripts/gpu/one_hop_episode_metrics_v383.py:24-33` (8 `.numpy()` copies *inside* `for e in np.flatnonzero(done):`)
  - `scripts/gpu/one_hop_energy_stats_v388.py:9, 17`
  - `scripts/gpu/one_hop_metrics_v387.py:9-12`
  - `scripts/gpu/one_hop_world_v365.py:160-162`, `scripts/gpu/one_hop_action_units_v383.py:8`, `scripts/gpu/compact_actor_obs_v370.py:13`, `scripts/gpu/local_power_obs_v376.py:31`, `scripts/gpu/data_power_world_v343.py:67-90`
  - `scripts/gpu/train_one_hop_power_v365.py:250-252, 328, 369-374, 432-434, 445`
- **Verified Root Cause**: Hot-loop helpers synchronously copy Warp arrays to host NumPy arrays and return CPU PyTorch tensors regardless of `world.device`/`learner_device`. `capture_completed_episodes` repeats 8 full-batch `.numpy()` transfers per completed world inside the `for e in np.flatnonzero(done):` loop.
- **Concrete Evidence**: `gcs_information_gain_v387.py:69-70` returns `torch.as_tensor(value, dtype=torch.float32)` on CPU; `one_hop_episode_metrics_v383.py:25-33` executes `b['truth'].numpy()[e]`, `b['gcs_tp'].numpy()[e]`, `b['episode_id'].numpy()[e]`, `b['episode_step'].numpy()[e]`, `b['gcs_fp_ever'].numpy()[e]`, `b['termination_reason'].numpy()[e]`, `b['terminated'].numpy()[e]`, `b['truncated'].numpy()[e]` inside the per-world loop.
- **Impact**: Causes immediate cross-device tensor errors when `world.device` or `learner_device` is CUDA, and collapses parallel CUDA throughput via dozens of pipeline flushes per step.

#### `D5-03` — Zero-Copy Scratch-Buffer Aliasing Corrupts Saved Observations in All Four Zhang FOV Helpers
- **Source IDs**: `D5A-04` ↔ `D5B-03`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P0 (Critical)**
- **Reachability**: Guaranteed whenever `world.device == learner_device` (CPU→CPU or CUDA→CUDA) and caller retains `obs` across a subsequent call (e.g., `obs` vs `next_obs` or replay buffer).
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_building_fov_v285.py:86`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_eq26_nfz_v286.py:93`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py:53`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v336.py:36`
- **Verified Root Cause**: All four helpers reuse a persistent per-world Warp scratch array (`_zhang_*_scratch*`) and return `wp.to_torch(cache).to(device=learner_device, dtype=torch.float32)` without `.clone()`. When source and target device/dtype match (FP32 same-device), `Tensor.to(...)` returns an aliasing view of the Warp buffer.
- **Concrete Evidence**: Verified on all four exact lines; compare `one_hop_world_v365.py:211` which explicitly appends `.clone()`.
- **Impact**: The next call overwrites the scratch buffer in-place, silently mutating previously stored `obs` tensors and corrupting TD targets/replay buffers.

#### `D5-14` — Subclass `__init__` Ordering Runs Initial 600 ms Warmup Before `dims` Flags & Subclass Buffers Exist
- **Source IDs**: `D5A-03` (Agent A only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P0 (Critical)**
- **Reachability**: Guaranteed on Episode 0 of every `WarpParallelMissionV80`, `RadioListenWorldV345`, and `OneHopWorldV365` instantiation.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:242` (`self.reset()` at end of `WarpParallelMissionV79.__init__`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:139-175` (`hello_power_control`, `data_power_control`, `ack_tx_power_w`, `radio_listen_energy`, `_v330_*`, `zhang_violations`, `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, `full_step_reserve_j` all set/allocated *after* `super().__init__(params)`)
  - `scripts/gpu/radio_listen_world_v345.py:29-53` (`full_step_reserve_j` RX adjustment and `v288_*` buffers initialized *after* `super().__init__(params)`)
  - `scripts/gpu/one_hop_world_v365.py:144-152` (`ack_power_control_v392 = 1`, `gcs_min_u_v387`, `gcs_info_delta_v387`, `_v365_hop_mask` initialized *after* `super().__init__(params)`)
- **Verified Root Cause**: `WarpParallelMissionV79.__init__` executes `self.reset()`—running a 600 ms MAC/DSDV warmup via `step_v67_masked`—before subclasses configure `self.network.dims` power/listen flags or allocate subclass buffers.
- **Concrete Evidence**: `mission_v80.py:139` calls `super().__init__(params)` before lines 140–146 set `self.network.dims.hello_power_control=1`, `data_power_control=1`, `ack_tx_power_w`, `radio_listen_energy=1`. Likewise `one_hop_world_v365.py:144` calls `super().__init__(params)` before line 148 sets `ack_power_control_v392=1`.
- **Impact**: Episode 0's 600 ms warmup executes with `hello_power_control=0`, `data_power_control=0`, `ack_tx_power_w=0.0`, `radio_listen_energy=0`, and `ack_power_control_v392=0`, producing an inconsistent initial radio/neighbor/energy state compared to every subsequent episode reset.

#### `D5-15` — Parallel Sibling-UAV Battery Mutation Race on Overflow in `debit_actual_radio_v383`
- **Source IDs**: `D5A-05` (Agent A only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P0 (Critical)**
- **Reachability**: Triggered whenever any UAV hits an invalid airtime/energy condition in `debit_actual_radio_v383`; diverges between CPU sequential execution and CUDA parallel execution.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:318-327`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:9-70`
- **Verified Root Cause**: `debit_actual_radio_v383` launches in parallel over `(self.envs, 6)`. If thread `(e, u)` detects `ack_us < 0` (L29), `busy_us > dt_s * 1e6 + 1.0` (L45), or `joules < 0.0` (L54), it sets `net.overflow[e] = wp.uint8(1)` and returns early, while sibling threads `(e, u')` concurrently mutate `battery[e, u']`, `comp[e, u']`, `actual[e, u']`, and `radio_alive[e, u']` before `reject_mac_overflow_v248` runs at `mission_v80.py:325`.
- **Concrete Evidence**: `radio_energy_v383.py:14-69` performs validation and in-place battery mutation inside the same `(envs, 6)` kernel with no inter-thread barrier.
- **Impact**: Non-deterministic partial state corruption across sibling UAVs in overflowed environments, breaking CPU/CUDA parity and clean rollback on MAC overflow.

---

### P1 — High (Precision Target Violations, Observation/Reward/Energy Invariants & State Leakage)

#### `D5-04` — `ledger_rx_age_s` Uses FP16 (`wp.float16` / `np.float16`), Violating Strict FP32 Target
- **Source IDs**: `D5A-11` ↔ `D5B-18`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Always active across all V67–V394 worlds.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py:256` (`ledger_rx_age_s: wp.array4d(dtype=wp.float16)`)
  - `research/zhang_xue/src/zhang_xue/gpu/layout_v67.py:199` (`"ledger_rx_age_s": ((r_n, u_n, cells), np.float16)`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:274` (`s.ledger_rx_age_s[e, r, o, cid] = wp.float16(0.0)`)
- **Verified Root Cause**: `ledger_rx_age_s` is the sole floating-point state field stored in IEEE 754 binary16 instead of FP32.
- **Concrete Evidence**: Verified verbatim on all three lines.
- **Impact**: Violates the strict FP32 target; at 512–900 s episode horizons, FP16 has 0.5 s quantization steps (1.0 s above 1024 s), introducing step-function quantization error into age-of-information calculations.

#### `D5-05` — Peer FOV `0.0` Invisible-Slot Collision Ambiguity, Dead-UAV Visibility, Cross-Module FOV Sign Flip & Inconsistent Radius Bounds
- **Source IDs**: `D5A-09`, `D5A-10` (sign-flip part) ↔ `D5B-10`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Always active when using `zhang_peer_fov_v333`, `zhang_peer_fov_v336`, `zhang_building_fov_v285`, or `zhang_eq26_nfz_v286`.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py:17-36`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v336.py:26, 33`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_building_fov_v285.py:54-55, 76`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_eq26_nfz_v286.py:54-55, 83`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:28`
- **Verified Root Cause**:
  1. `_peer_fov_v333` (reused by `v336`) encodes unseen peers (`d > radius_m`) as `(0.0, 0.0, 0.0)` with no visibility bit—bit-for-bit identical to a peer colliding at exact `0 m` offset—and never takes `battery` as an input, leaving dead/retired UAVs visible indefinitely.
  2. `zhang_building_fov_v285.py:54-55` emits `(bx - x) / map_m` (`obstacle - uav`), whereas `zhang_eq26_nfz_v286.py:54-55` emits `(px - bx) / map_m` (`uav - obstacle`, matching Zhang Eq. 26).
  3. FOV radius caps disagree across modules: `mission_v79_parameters.py:28` and `zhang_peer_fov_v336.py:26` allow `<= 250.0 m`, `zhang_eq26_nfz_v286.py:83` caps at `<= 200.0 m`, and `zhang_building_fov_v285.py:76` caps at `<= uav_alt_m * 4.0`.
- **Concrete Evidence**: Verified directly in all five files.
- **Impact**: Policies cannot distinguish "no peer nearby" from "exact 0 m collision" or live peers from retired UAVs; switching between `v285` and `v286` silently flips spatial vector signs and valid radius bounds.

#### `D5-06` — Missing `prior_ack` in Actor Observations Under Learned ACK Power & Unreset Fixed-Power Priors on Step 0 / Reset
- **Source IDs**: `D5A-12` ↔ `D5B-11` (`prior_ack` + initial/reset prior parts)
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Active whenever `ack_power_mode == 'learned'` (V392) or when `fixed_hello_w_override != 0.1` / `max_learned_power_w != 0.1` with `prune_fixed_power_obs_v376=False`.
- **Exact File:Line**:
  - `scripts/gpu/train_joint_radio_v345.py:43-50` (`_obs95`)
  - `scripts/gpu/one_hop_world_v365.py:214-219` (`hop_observation95_v365`)
  - `scripts/gpu/local_power_obs_v376.py:33-43`
  - `scripts/gpu/train_one_hop_power_v365.py:181-182, 460-461`
- **Verified Root Cause**:
  1. `_obs95` / `hop_observation95_v365` only concatenate `[prior_hello, prior_data]`; prior ACK power (`ack_power_setting_v392`) is never exposed even when `ack_power_mode == 'learned'`.
  2. `train_one_hop_power_v365.py:181-182, 460-461` initialize and reset `prior_hello` and `prior_data` to `POWER_REF = 0.1` regardless of `fixed_hello_w_override` or `max_learned_power_w` in fixed-power modes.
- **Concrete Evidence**: Verified directly in all four files.
- **Impact**: Breaks Markovianity for V392 learned ACK power control and feeds a false `0.1 W` prior observation on step 0 of non-0.1W fixed-power runs.

#### `D5-07` — Missing Temporal Decay `exp(-eta * age)` in `_compute_zhang_reward_v288` and `update_gcs_info_v387`
- **Source IDs**: `D5A-14` ↔ `D5B-14`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Triggered whenever `static_raw_count == False` (EWMA mode) and `ds_aoi_eta > 0`. (In default V364+ `zhang_max_fusion_v364=True`, `mission_v79_parameters.py:15` enforces `static_raw_count=True` and `ds_aoi_eta=0.0`, so this affects non-MAX EWMA ablations.)
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`
  - `scripts/gpu/gcs_information_gain_v387.py:38-48`
  - Contrast: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:402-403`
- **Verified Root Cause**: Both `_compute_zhang_reward_v288` (`mission_v288.py:66`) and `update_gcs_info_v387` (`gcs_information_gain_v387.py:38`) compute `factor = 1.0 if static_raw_count != 0 else 1.0 / 256.0` and omit `wp.exp(-eta * age)` completely.
- **Concrete Evidence**: Neither kernel even accepts `eta` or `episode_step` as parameters.
- **Impact**: In EWMA mode (`static_raw_count=False, ds_aoi_eta > 0`), Zhang `r1/r2` rewards and GCS information gain diverge from the decayed belief maps used in `_reward_v79` and actor observations.

#### `D5-08` — Selective Reset State Leakage, Unmasked Full-Batch Execution & `gcs_hello_power_w_v373` No-Op in `WarpParallelMissionV80`
- **Source IDs**: `D5A-08` ↔ `D5B-06`, `D5B-08`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Active on every selective `reset(done)` / `auto_reset_gpu()`, on blocked worlds during `step()`, and on direct `WarpParallelMissionV80` instantiation with `gcs_hello_power_w_v373 != 0.1`.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:89-92, 150-155, 340`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:247-322, 351-353, 364-390`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:212-217, 251-256`
- **Verified Root Cause**:
  1. `mission_v80.py:340` executes `wp.copy(w["battery_pre_motion_v384"], w["battery"])` unconditionally across all envs, overwriting the snapshot for already-`step_blocked`/`done` envs.
  2. `mission_v79.py:351-353` (`build_rf_positions_v323`) and `mission_v79.py:374-389` (`_observe_core_v79`, `_observe_map_v79`, `observe_hello_peers_v89`) launch across all `self.envs` unconditionally during selective reset.
  3. `mission_v80.py:150-155` (`_v330_*` caches) and `mission_v79.py` (`candidates`, `v_safe`) are not cleared on reset; `reset_v67.py:212-217, 251-256` leaves first-third `q_expiry` and queue/pending payload fields populated with prior-episode bytes.
  4. `gcs_hello_power_w_v373` is validated in `mission_v80.py:85-92` but never applied in `WarpParallelMissionV80` (only applied in subclass `OneHopWorldV365._capture_hello_offers`).
- **Concrete Evidence**: Verified line-by-line across all three files.
- **Impact**: Wastes O(E) compute on selective resets, overwrites terminal `battery_pre_motion_v384` snapshots, risks stale cache/payload reads across episodes, and silently ignores `gcs_hello_power_w_v373` when using `WarpParallelMissionV80` directly.

#### `D5-16` — Hardcoded `0.1 W` Power Reset in `reset_world_v67` Corrupts Non-0.1W Warmup & Fixed-Power Profiles
- **Source IDs**: `D5B-07` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Triggered on every `reset()` / `auto_reset_gpu()` whenever `tx_power_w != 0.1`, `ack_power_w_v373 != 0.1`, or (outside `OneHopWorldV365`) `gcs_hello_power_w_v373 != 0.1`.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:169, 196-198, 205`
- **Verified Root Cause**: `reset_world_v67` hardcodes `direct_ack_power_v392`, `hello_power_setting`, `data_power_setting`, `ack_power_setting_v392`, and `frame_tx_power` to `0.1`, ignoring `dims.tx_power_w` and `dims.ack_tx_power_w`. (Note: `OneHopWorldV365._capture_hello_offers` at `one_hop_world_v365.py:179-185` *does* patch `gcs_hello_power_w_v373` before warmup on subsequent resets, but not `ack_power_w_v373` or `tx_power_w`.)
- **Concrete Evidence**: `reset_v67.py:196-198,205`: `s.hello_power_setting[e, r] = 0.1; s.data_power_setting[e, r] = 0.1; s.ack_power_setting_v392[e,r] = 0.1; s.frame_tx_power[e, r] = 0.1`.
- **Impact**: 600 ms warmup frames on reset transmit at `0.1 W` instead of configured power settings, corrupting initial neighbor discovery, HELLO SNR, and warmup energy accounting.

#### `D5-17` — `full_step_reserve_j` Violates Upper-Bound Invariant Under Mode-2 Concurrent ACK Sidecar Overlap
- **Source IDs**: `D5B-13` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P1 (High)**
- **Reachability**: Reachable in mode-2 (`dsdv` / `neighbor82`) with `energy_full_step_preflight=True` when a UAV near retirement transmits concurrent main + ACK sidecar frames.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:166-175`
  - `scripts/gpu/radio_listen_world_v345.py:36-39`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 32-53`
- **Verified Root Cause**: `full_step_reserve_j` assumes total radio TX airtime is bounded by `dt_s` (`1.0 s`) and complementary to RX/IDLE airtime (`radio_listen_world_v345.py:30-39`). However, `radio_energy_v383.py:3-4, 32-53` charges additive PA airtime `total_us = main_tx_us + ack_us` (which can exceed `dt_s` when source ACK sidecars overlap main TX) alongside `listen_s = dt_s - busy_us * 1e-6` (union-merged).
- **Concrete Evidence**: `radio_energy_v383.py:3-4`: *"Mode-2 source ACK sidecars may overlap a main TX... Their airtime is additive"*, while `radio_listen_world_v345.py:37-39` adds only `dt_s * max(0.0, radio_rx_power_w_v345 - rf_pa_dc_power_w(0.5))`.
- **Impact**: A UAV passing preflight retirement with battery just above `full_step_reserve_j` can overdraw its battery during a high-ACK-overlap step, violating the funded-step energy invariant.

---

### P2 — Medium / Low (Diagnostics, Ledger Checks, Schema/Manifest Drift, Guards & Hardcoded Constants)

#### `D5-09` — `accumulate_energy_stats_v388` Includes Stationary GCS & Unfiltered Worlds in Distance Diff, Plus Redundant `energy_other_tx_j` Alias
- **Source IDs**: `D5A-25` ↔ `D5B-16`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Every training step in `train_one_hop_power_v365.py:356`.
- **Exact File:Line**: `scripts/gpu/one_hop_energy_stats_v388.py:9, 14, 16-18, 21-22`
- **Verified Root Cause**: `distance` computes `np.linalg.norm(positions[:, :, :2] - pos_pre, axis=-1).sum()` over all 7 radio indices (including index 6 GCS) and all worlds (without masking by `active` / unblocked), while `active_uav_seconds` uses post-preflight `active`. Additionally, `energy_other_tx_j` (L14, L21) is an exact duplicate alias of `energy_ack_tx_j` (L22).
- **Concrete Evidence**: Verified verbatim on lines 14–22.
- **Impact**: Mismatched numerator/denominator scopes if blocked worlds ever shift positions, and duplicate telemetry keys that risk double-summing in downstream scripts.

#### `D5-10` — Unprotected `@wp.kernel` / `@wp.func` Decorators Outside `if HAS_WARP:` Guards
- **Source IDs**: `D5A-23` ↔ `D5B-04`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Any import in an environment without `warp-lang`.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py:4` (`clear_violations_v383` outside `if HAS_WARP:` at L9)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:9`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_preflight_v383.py:4, 14`
  - `scripts/gpu/one_hop_world_v365.py:32, 63, 76, 105`
  - `scripts/gpu/gcs_information_gain_v387.py:15, 25`
- **Verified Root Cause**: `@wp.kernel` / `@wp.func` decorators execute unconditionally at import time (and `one_hop_world_v365.py:24` imports `warp` directly without `HAS_WARP`).
- **Concrete Evidence**: Verified on all cited lines.
- **Impact**: Raises `AttributeError` or `ImportError` during non-Warp unit tests or schema/manifest tooling imports.

#### `D5-11` — Schema & Effective Runtime Manifest Drift Across V378–V394 and Unrecorded Per-Step `os.environ` Side-Channel
- **Source IDs**: `D5A-22` ↔ `D5B-22`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Every V380 config validation, V378 manifest generation, and V80 step.
- **Exact File:Line**:
  - `scripts/gpu/v380_neighbor82_schema.py:43-45`
  - `scripts/gpu/effective_runtime_manifest_v378.py:34-52, 80-87`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:260-284`
  - `scripts/gpu/data_power_world_v343.py:34-37`
- **Verified Root Cause**:
  1. `v380_neighbor82_schema.py:45` prints `extra={sorted(set(raw)-REQUIRED)}`, falsely reporting valid optional keys (`replay_capacity`, `dsdv_app_ack_priority_v388`, `coalesce_queued_app_ack_v388`) as `extra` when a required key is missing, and lacks V392–V394 keys (`ack_power_mode`, `reward_information_mode_v393`, `reward_local_weight_v394`, `reward_gcs_weight_v394`, `accel_energy_optin_v393`).
  2. `effective_runtime_manifest_v378.py:34-52` only diffs 4 YAML fields, `radio_dimensions_effective` (L80–87) omits power/listen/priority flags, and the four `os.environ` flags (`UAV_V215_DISK_MODE`, `UAV_V215_DISK_PENALTY_WEIGHT`, `UAV_V215_DISK_PENALTY_SQUARED`, `UAV_V218_ACCEL_MODE`) read per-step in `mission_v80.py:260-284` are never recorded.
- **Concrete Evidence**: Verified directly in all four files.
- **Impact**: Confusing schema error messages, incomplete runtime manifests, and avoidable per-step `os.environ` overhead.

#### `D5-12` — Dead FP32 Propulsion Power Computation in `_move_nominal_force_accel_v393`
- **Source IDs**: `D5A-26` ↔ `D5B-17`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P2 (Low)**
- **Reachability**: Every step when `accel_energy_optin_v393=True`.
- **Exact File:Line**: `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:88-92`
- **Verified Root Cause**: Computes `v`, `x`, `p_blade`, `p_ind`, and `p_par` via `wp.sqrt` and immediately discards them, using `_zeng_accel_power_w_v393(...)` on line 94.
- **Concrete Evidence**: Lines 88–92 are completely unused by lines 93–98.
- **Impact**: Wasted FP32 ALU cycles per UAV per step and misleading dead code.

#### `D5-13` — Hardcoded `1000.0` Map Boundary in `_zhang_penalty_v284` & Pervasive 6-UAV / 7-Radio / 20×20 Hardcoding
- **Source IDs**: `D5A-21` ↔ `D5B-12`
- **Status**: `CONSENSUS_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Triggered immediately if experimenting with non-1000 m maps, non-6 UAV swarms, or non-20×20 grids.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:125` (`x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144, 172-208, 211, 233`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:151-165, 256`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:19-20`
  - `scripts/gpu/one_hop_world_v365.py:71, 152, 160, 217`, `scripts/gpu/compact_actor_obs_v370.py:11, 18-20`, `scripts/gpu/local_power_obs_v376.py:27`
- **Verified Root Cause**: Arena bounds (`1000.0`), UAV count (`6`), radio count (`7`), cell count (`400`), and observation slice offsets are hardcoded literals rather than parameterized from `SimDimsV67` / `MissionV79Params`.
- **Concrete Evidence**: Verified directly at `zhang_no_shield_v284.py:125` and cited files.
- **Impact**: Prevents swarm-scaling or alternate map-size experiments without editing 15+ files; silently evaluates Zhang Eq. 32 out-of-bounds against `1000.0 m`.

#### `D5-18` — `violation_counts` Wiped Unconditionally for Already-Blocked/Done Envs in `_zhang_penalty_v284`
- **Source IDs**: `D5B-09` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Triggered if `step()` is called while any env is already `done` (`blocked == 1`) before `auto_reset_gpu()`.
- **Exact File:Line**: `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:113-115`
- **Verified Root Cause**: `for k in range(3): violation_counts[e, k] = 0` runs *before* `if blocked[e] != wp.uint8(0): return`, whereas `safety_reason[e]` is preserved.
- **Concrete Evidence**: Verified verbatim on lines 113–115.
- **Impact**: Silently erases terminal-step `violation_counts` on frozen `done` worlds while leaving `safety_reason` intact.

#### `D5-19` — Kahan Compensation Omitted from `actual` Radio Debit & Retirement Writeoff at Battery Exhaustion
- **Source IDs**: `D5A-16` (Agent A only)
- **Status**: `ADJUDICATOR_CONFIRMED` (downgraded P1 → P2)
- **Severity**: **P2 (Medium)**
- **Reachability**: Triggered only on the exact step a UAV's battery clamps to `0.0` with non-zero Kahan compensation `comp[e, u]`.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:57-68`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_preflight_v383.py:19-22`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:57-71`
- **Verified Root Cause**: `debit_actual_radio_v383` computes `actual[e, u] = wp.min(battery[e, u], joules)` before applying Kahan compensation `y = -joules - comp[e, u]`, and `commit_retirement_v383` sets `writeoff[e, u] = wp.max(0.0, battery[e, u])` while zeroing `compensation[e, u]`.
- **Concrete Evidence**: Verified on lines 57–68 of `radio_energy_v383.py` and 19–22 of `energy_preflight_v383.py`. Severity is P2 (not P1) because `one_hop_energy_ledger_v386.py:67-68` already accounts for `comp_delta` when `post > 0` and permits `-2e-3` J tolerance, so the error is bounded to ~1 FP32 ULP misattribution between radio and propulsion on exhaustion.
- **Impact**: Minor (sub-millijoule) energy attribution drift at the exact battery depletion / retirement boundary.

#### `D5-20` — Missing ACK Energy & Hardcoded `pa_dc_w = 1.0` in Legacy `_frame_radio_energy_j_per_world`
- **Source IDs**: `D5A-17` (Agent A only)
- **Status**: `ADJUDICATOR_CONFIRMED` (downgraded P1 → P2)
- **Severity**: **P2 (Medium)**
- **Reachability**: Reachable only in legacy `train_joint_radio_v345.py` or external callers (the active `train_one_hop_power_v365.py` uses `decompose_step_energy_v386`).
- **Exact File:Line**: `scripts/gpu/train_joint_radio_v345.py:58-69`
- **Verified Root Cause**: Computes `(us * 1e-6 + hello_extra + data_extra + radio_rx_idle).sum(-1)`, hardcoding `pa_dc_w = 1.0 W` and omitting `ack_extra_energy_j_v392` / `ack_power_w_v373` deltas instead of reading `world.buffers['step_radio_energy_j']`.
- **Concrete Evidence**: Verified verbatim on lines 60–66.
- **Impact**: Under-reports radio energy if called with non-0.1W TX or ACK power.

#### `D5-21` — `safety_reason` Overwritten with `=` Instead of `|=` in `_zhang_penalty_v284` and `reject_mac_overflow_v248`
- **Source IDs**: `D5A-18` (Agent A only; `finish_reset_outcomes_v246` sub-claim rejected as `R5-05`)
- **Status**: `ADJUDICATOR_CONFIRMED` (downgraded P1 → P2)
- **Severity**: **P2 (Medium)**
- **Reachability**: Low current impact because `validate_actions_v246` clears `safety_reason[e] = 0` at step start and both kernels guard on `blocked[e] == 0`; becomes a real masking bug if any pre-penalty kernel sets `safety_reason` without blocking.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:158` (`safety_reason[e] = wp.uint8(flags)`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v93_validation.py:59` (`reason[e] = wp.uint8(128)`)
- **Verified Root Cause**: Direct assignment `=` instead of bitwise OR `|=` (unlike `_extra_swept_penalty_v306` at `zhang_no_shield_v284.py:264`, which properly uses `|`).
- **Concrete Evidence**: Verified on both lines.
- **Impact**: Fragile diagnostic bitmask handling that could silently wipe prior non-blocking flags.

#### `D5-22` — Energy Ledger Uses Caller-Supplied `ack_power_w` Fallback & Tolerates Negative ACK Airtime (`>= -2 us`)
- **Source IDs**: `D5B-15` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Every step in `train_one_hop_power_v365.py:333`.
- **Exact File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:19-20, 28-34` (compare `radio_energy_v383.py:29`)
- **Verified Root Cause**: `decompose_step_energy_v386` allows `other_us >= -2` (silently clamping `-1`/`-2 us` to `0`, whereas `radio_energy_v383.py:29` flags any `ack_us < 0` as `overflow`) and uses caller-supplied `ack_power_w` rather than `world.network.dims.ack_tx_power_w`.
- **Concrete Evidence**: Verified verbatim on lines 19–20 and 28–34.
- **Impact**: Masks tiny negative ACK airtime discrepancies and permits silent drift if a caller passes a mismatched `ack_power_w` argument.

#### `D5-23` — `metrics_v313.py` Silently Ignores `control_lost > 0` for `neighbor82` Routing Profile
- **Source IDs**: `D5B-19` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Any `neighbor82` evaluation calling `read_neighbor82_production_metrics_v381`.
- **Exact File:Line**: `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76`
- **Verified Root Cause**: `if np.any(control_lost > 0) and net.routing_profile == 'dsdv': raise RuntimeError(...)` skips the control-FIFO overflow assertion when `routing_profile == 'neighbor82'`, even though `neighbor82` shares the same bounded HELLO FIFO (`dsdv_ctrl`).
- **Concrete Evidence**: Verified verbatim on line 76.
- **Impact**: Dropped HELLO82 control packets due to FIFO overflow go undetected by `metrics_v313.py`.

#### `D5-24` — `min_ack_setting` (`0.1`) and `max_*_setting` (`0.0`) Report Fabricated Defaults When `active_samples == 0`
- **Source IDs**: `D5B-20` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Triggered on any run/checkpoint window where `power_active_samples == 0`.
- **Exact File:Line**:
  - `scripts/gpu/train_one_hop_power_v365.py:208-211`
  - `scripts/gpu/one_hop_final_metrics_v392.py:114-123`
- **Verified Root Cause**: `max_hello_setting`, `max_data_setting`, and `max_ack_setting` initialize to `0.0` and `min_ack_setting` initializes to `0.1`. When `power_active_samples == 0`, `mean_p_*` returns `None`, but `min_p_ack_setting_w` emits `0.1` and `max_p_*_setting_w` emit `0.0`.
- **Concrete Evidence**: Verified verbatim in both files.
- **Impact**: Pollutes automated metric aggregation with fabricated min/max power values on zero-sample runs.

#### `D5-25` — Routing-Profile Validation Contradiction Between `mission_v80.py` and `runtime_v67.py`
- **Source IDs**: `D5B-21` (Agent B only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Medium)**
- **Reachability**: Triggered when instantiating `GPUWorldV80Params(neighbor82_v377=True, routing_profile='dsdv', ...)`.
- **Exact File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:61` (`self.routing_profile not in ('dsdv', 'neighbor82')`)
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:117-118` (`if neighbor82_v377 and routing_profile != "neighbor82": raise ValueError(...)`)
- **Verified Root Cause**: `mission_v80.py` permits `(neighbor82_v377=True, routing_profile='dsdv')` while `runtime_v67.py` rejects it.
- **Concrete Evidence**: Verified verbatim on both lines.
- **Impact**: Passes `params.validate()` only to fail later inside `WarpCompressedRadioNetworkV67.__init__`.

#### `D5-26` — `actor_continuous_learned_dim` Hardcodes `0/2/3` Instead of Using `model` Dimensionality
- **Source IDs**: `D5A-24` (Agent A only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Low)**
- **Reachability**: Currently dormant (`train_one_hop_power_v365.py:84-86` restricts `ack_power_mode == 'learned'` to `power_mode == 'learned_both'`), brittle if learned ACK is ever combined with other modes.
- **Exact File:Line**: `scripts/gpu/one_hop_final_metrics_v392.py:96-99`
- **Verified Root Cause**: Returns hardcoded `0/2/3` for non-`learned_both` modes instead of `model.actor_policy_cont_dim` / `model.cont_dim`.
- **Concrete Evidence**: Verified verbatim on lines 96–99.
- **Impact**: Would misreport continuous action dimensionality if learned ACK power is ever unlocked for `fixed_hello_learn_data` or `fixed_both_learn_route`.

#### `D5-27` — Hardcoded `pa_slope = 5.0` (`5.e-6`) Literal in `radio_energy_v383.py`
- **Source IDs**: `D5A-27` (Agent A only)
- **Status**: `ADJUDICATOR_CONFIRMED`
- **Severity**: **P2 (Low)**
- **Reachability**: Active in fixed-ACK mode (`ack_power_control_v392 == 0`); currently matches `mission_v79.py:141` (`self.pa_slope = 1.0 / 0.20 = 5.0`).
- **Exact File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:40`
- **Verified Root Cause**: PA slope is hardcoded as `5.e-6` J/µs per W instead of being passed via kernel parameter / `SimDimsV67`.
- **Concrete Evidence**: Verified verbatim on line 40.
- **Impact**: Silent divergence if `pa_slope` is ever changed in `WarpParallelMissionV79` or calibrated to a different radio PA efficiency.

---

## Intentional Design Choices & Research Trade-Offs (`T5-01` – `T5-04`)

These behaviors are real in V394 code, **not** accidental bugs, and reflect documented research design choices that the user should explicitly confirm or override:

| ID | Source ID | File:Line | Verified Behavior & Design Rationale |
| :--- | :--- | :--- | :--- |
| **`T5-01`** | `D5A-13` | `mission_v80.py:27`, `mission_v288.py:79-88`, `one_hop_world_v365.py:240-243`, `train_one_hop_power_v365.py:168` | `zhang_once_per_cell_v387` defaults to `False` in the base world factory to preserve Zhang et al. (2024) Eq. (28) repeated-crossing baseline, while `train_one_hop_power_v365.py:168` explicitly enables `zhang_once_per_cell_v387=True` for Neighbor82 and `dsdv_anti_farm_v394`. |
| **`T5-02`** | `D5A-10` (center-only NFZ) | `zhang_eq26_nfz_v286.py:3-13, 52-69` | `v286` explicitly documents adopting **center-in-circular-FOV** as its Zhang Eq. (26) observable predicate (with `zhang_building_fov_v285.py:47-53` providing the footprint-nearest-point alternative). Wide buildings whose wall enters FOV before their center are intentionally unobserved in `v286`. |
| **`T5-03`** | `D5A-15` | `one_hop_reward_v393.py:1-56`, `mission_v288.py:17-18`, `mission_v80.py:406, 415`, `train_one_hop_power_v365.py:392-393`, `radio_listen_world_v345.py:67-80` | `one_hop_reward_v393.py` defines deliberate research reward ablation presets (`zhang_oracle_v392`, `gcs_delivered_v393`, `gcs_balanced_v393`, `weighted_gcs_v394`) atop Zhang's published weights ($\omega_1=30, \omega_2=10, \omega_3=30, \omega_4=20$). `peer_novel` is already zeroed when `network_information_gain_reward_v387=True` (`train_one_hop_power_v365.py:392-393`). |
| **`T5-04`** | `D5B-11` (scale asymmetry) | `train_joint_radio_v345.py:30-40`, `one_hop_action_units_v383.py:3-10` | `_normalize_prior_power_v385` intentionally normalizes actor power observations over `[0.025, max_power_w]` to `[-1, 1]` (*"Actor sees the executed controllable span, not a frozen 0.5 W span"*), while replay-buffer executed actions stay on the global `[0.025, 0.5]` W scale for checkpoint ABI compatibility. |

---

## Rejected / Disputed Log (`R5-01` – `R5-05`)

Every rejected finding below was disproven directly in live V394 source code:

### `R5-01` — `D5B-05` [CRITICAL] (Agent B): "Post-Debit Battery Skip in Zhang Violation Penalties Gives Last-Joule UAVs a Free Pass"
- **Verdict**: `REJECTED_FALSE_POSITIVE`
- **Code Proof**: Agent B read the parameter name `battery` inside `_zhang_penalty_v284` and `_extra_swept_penalty_v306` (`zhang_no_shield_v284.py:103, 171`) and assumed `mission_v80.py` passed post-debit `w["battery"]`. In reality, `mission_v80.py:340` snapshots `wp.copy(w["battery_pre_motion_v384"], w["battery"])` before motion, and lines **404** and **411** explicitly pass `w["battery_pre_motion_v384"]` into **both** `_zhang_penalty_v284` and `_extra_swept_penalty_v306`:
  ```python
  # mission_v80.py:403-412
  self._launch(_zhang_penalty_v284, self.envs, [
      w["positions"], w["battery_pre_motion_v384"], ...
  ])
  self._launch(_extra_swept_penalty_v306, self.envs, [
      w["positions"], w["velocities"], w["battery_pre_motion_v384"], ...
  ])
  ```
  Last-joule UAVs are already properly evaluated for all Zhang Eq. 29–32 and swept-path violations.

### `R5-02` — `D5A-06` [P0] (Agent A): "Contradictory ACK Power Ceiling (`0.5 W` Allowed in Params/Action Mapping vs `0.1 W` Rejected in World)"
- **Verdict**: `REJECTED_FALSE_POSITIVE`
- **Code Proof**: Agent A conflated two mutually exclusive modes:
  1. **Fixed V373 ACK power** (`ack_power_w_v373` in `[0.025, 0.5]` W at `mission_v80.py:78` and `one_hop_world_v365.py:253`) never calls `set_ack_power_v392`.
  2. **Learned V392 ACK power** (`set_ack_power_v392` at `one_hop_world_v365.py:162-163`, enforcing `[0.025, 0.1]` W) is explicitly gated in `train_one_hop_power_v365.py:84-86` to require `max_learned_power_w == 0.1` and `ack_power_w == 0.1`. `HybridMATD3V344._policy_to_executed_cont` (invoked in `model.act` and warmup at `train_one_hop_power_v365.py:273-277`) maps policy outputs `[-1, 1]` into `[-1, -0.6842]`, so `normalized_power_w_v365(executed[..., 4])` always lies strictly within `[0.025, 0.1]` W and never crashes `set_ack_power_v392`.

### `R5-03` — `D5A-19` [P1] (Agent A): "`_validate_open_actions` Hardcodes 3-Way Destination Range `0 <= d <= 2` and Ignores Extra Action Dimensions"
- **Verdict**: `REJECTED_FALSE_POSITIVE`
- **Code Proof**: `WarpParallelMissionV80.step()` enforces `tuple(continuous.shape) == (self.envs, 6, 2)` (`mission_v80.py:256`); power actions are never packed into `continuous`—they are validated separately in `data_power_world_v343.py:67-95` and `one_hop_world_v365.py:158-165`. Furthermore, `_validate_application_actions` (`mission_v80.py:225-234`) is explicitly designed as a virtual hook overridden by 8-destination worlds (`HelloRecipientWorldV341` / `DataPowerWorldV343` / `OneHopWorldV365`), where `dest in [0, 7]` is validated.

### `R5-04` — `D5A-20` [P1] (Agent A): "`runtime_v67.py` Hard-Caps `SOURCE_PHY_ACK_CAP = 8` (Silently Constraining `num_uavs <= 8`)"
- **Verdict**: `REJECTED_FALSE_POSITIVE`
- **Code Proof**: There is **no** silent truncation or overflow. `runtime_v67.py:156-161` explicitly raises a descriptive `ValueError` whenever `routing_profile in ("dsdv", "neighbor82") and int(num_uavs) > SOURCE_PHY_ACK_CAP`:
  ```python
  if routing_profile in ("dsdv", "neighbor82") and int(num_uavs) > SOURCE_PHY_ACK_CAP:
      raise ValueError(f"source PHY ACK requires >= {num_uavs} concurrent slots per radio; ...")
  ```

### `R5-05` — `D5A-18` Sub-Claim (Agent A): "`finish_reset_outcomes_v246` Leaves Non-Penalty `reward_components` Stale on Failed Reset"
- **Verdict**: `REJECTED_FALSE_POSITIVE` (sub-claim only; `safety_reason` `=` overwrite confirmed as `D5-21`)
- **Code Proof**: In `mission_v79.py:293-295`, `_clear_masked_diagnostics_v79` is unconditionally launched for all `done_wp` worlds *before* `finish_reset_outcomes_v246` runs at `mission_v79.py:316`, zeroing all 8 slots of `reward_components[e, :]` prior to writing `components[e, 4] = -penalty`.
