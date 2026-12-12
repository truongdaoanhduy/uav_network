# Track 1B — Independent GPU/CUDA Blocker & Remaining-21 Audit (V394 `work_v394_v2`)

**Auditor:** Agent 1B (Independent GPU/CUDA & Remaining-21 Auditor)  
**Target Codebase:** `/working_dir/c_1576c711e877ab7e/work_v394_v2`  
**Audit Date:** 2026-12-11  
**Source Baseline Checked:** `audit/master_domains_1_to_5/UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md` + live Python/Warp source across `research/zhang_xue/src/zhang_xue/`, `uav_network/`, and `scripts/gpu/`.  
*(Note: In `work_v394_v2`, the simulation/physics/world modules live under `research/zhang_xue/src/zhang_xue/{gpu,environment,communication,mobility,sensing,belief}` rather than `uav_network/{physics,simulation,world}`; `uav_network/` houses `algorithms/`, `experiments/`, and `experimental/`.)*

---

## 1. Executive Summary of Verified Live GPU/CUDA Blockers

While earlier Domain-5 patches moved a subset of buffers (energy ledger, idle baseline, GCS info gain, observation scratch) onto the World's Warp/Torch device, **end-to-end CUDA training is currently impossible in `train_one_hop_power_v365.py`** and, even once enabled, would be **severely throttled by ~85+ CUDA-to-CPU stream synchronizations per step/update**.

| Blocker Class | Live Evidence Summary | Severity |
|---|---|---|
| **Hard CPU-Only Locks & Missing `world_device` Wiring** | `train_one_hop_power_v365.py` has no `world_device` param (defaults World to `'cpu'`), forces `chosen`/`executed`/`h`/`d`/`active` to CPU (L301–314), `v380_neighbor82_schema.py:116–117` explicitly rejects `world_device != 'cpu'`, `one_hop_cli_v383.py` has no `--world-device`, `JointTensorReplayV383` hardcodes `device='cpu'` (L15, L27), `mission_v80.py:122` blocks V330 moving PHY on CUDA. | **P0 — Hard Crash / Blocked** |
| **Host-Device Sync Storm (`.numpy()` / `.cpu()` / `bool(...all())`)** | **~35+ syncs per env step** across `train_one_hop_power_v365.py` (18+ `.numpy()`/`.cpu()` calls + `_counters`/`_fresh_stats` 13 `.numpy()` calls), `one_hop_episode_metrics_v383.py` (8 `.numpy()` calls *inside* `for e in np.flatnonzero(done):`), `one_hop_energy_ledger_v386.py` (2 `.cpu().tolist()`), `one_hop_energy_stats_v388.py` (2 `.item()`), `data_power_world_v343.py` (6 `bool(...all())`), `hello_telemetry_world_v339.py` (2 `bool(...all())`), `one_hop_world_v365.py` (2 `bool(...all())`). Plus **~50+ syncs per `HybridMATD3V344.update()`** (`hybrid_matd3_v344.py:107–280`). | **P0 — Severe GPU Stall (10×–50× slowdown)** |
| **Per-Step `os.environ` Lookups** | **8 `os.environ.get()` calls per env step** in the active V394 path: 4× in `data_power_world_v343.py:34–37` (`_preflight_v80_motion_flags`) + 4× duplicate reads in `mission_v80.py:306–321` (`step`). Plus 4× in `matd3/learner.py:260,329,333,413`. | **P1 — Determinism & Overhead Hazard** |
| **Python Loops Over Envs / Agents / Slices** | `one_hop_episode_metrics_v383.py:24–47` loops over completed envs with per-env `.numpy()` readbacks; `hybrid_matd3_v344.py:112,162,235,258,274` loops over `N=6` agents with per-agent syncs; `mission_v80.py:238` (V330 only) loops 100× per step launching 5 kernels/slice (500 launches/step). | **P1 — Throughput Bottleneck** |
| **Warp Kernel CUDA Safety & Import Guards** | Active Warp kernels (`mac_v67.py`, `event_phases_v395.py`, `radio_energy_v383.py`, `mission_v288.py`, `gcs_information_gain_v387.py`, `one_hop_world_v365.py`, `phy_motion_v330.py`) are structurally CUDA-safe (proper `wp.atomic_add` on shared per-env counters, two-phase `validate → reject → commit` radio debit avoiding sibling races, per-`(e, c)` cell parallelism). However, **16 files** (including active `one_hop_world_v365.py` and `gcs_information_gain_v387.py`) lack `if HAS_WARP:` guards, and **zero CUDA execution parity tests** have run yet because the current sandbox lacks a CUDA driver. | **P1/P2 — Parity Unverified & Import Fragility** |

---

## 2. Exact Line-Level Inventory of Remaining GPU/CUDA Blockers

### 2.1 Hard `device != 'cpu'` Assertions & CPU-Only Device Wiring

| File | Exact Lines | Exact Code / Behavior | Root Cause & Impact |
|---|---|---|---|
| `scripts/gpu/train_one_hop_power_v365.py` | L48–65, L150–168 | `run_one_hop_cpu_v365` has `learner_device: str = 'cpu'` only; **no `world_device` parameter**. L158 calls `make_one_hop_world_v365(...)` without `device=`, defaulting to `'cpu'`. | Cannot instantiate a CUDA `OneHopWorldV365` from the production trainer. |
| `scripts/gpu/train_one_hop_power_v365.py` | L183–185 | `prior_hello = torch.full((envs, 6), init_hello)` (no `device=`); same for `prior_data`, `prior_ack`. | Allocated on CPU; forces H2D copies on every step when `world_device='cuda:0'`. |
| `scripts/gpu/train_one_hop_power_v365.py` | L301, L309–317, L326–327 | `chosen = action['destination'].detach().to(device='cpu', dtype=torch.int32).contiguous()` (L301); `executed = act.detach().cpu().contiguous()` (L309); `active = obs[..., 9].detach().cpu() > .5` (L314); passed directly to `world.step_radio_power(wp.from_torch(executed[...,:2]), wp.from_torch(chosen), h, d)` (L326–327). | **Hard crash on CUDA World:** `DataPowerWorldV343.step_radio_power:63,94` raises `ValueError('Radio action device must match the world')`. |
| `scripts/gpu/v380_neighbor82_schema.py` | L116–117 | `if raw.get('world_device','cpu') != 'cpu': raise ValueError('V380 trainer does not yet support a non-CPU World; CUDA parity unverified')` | Blocks any Neighbor82 JSON config from requesting `world_device: "cuda:0"`. |
| `scripts/gpu/one_hop_cli_v383.py` | L136–137, L145, L171 | CLI only exposes `--learner-device` (not `--world-device`). | Operators cannot pass `--world-device cuda:0` via CLI. |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | L15, L27 | `self.data = {k: torch.empty(..., device='cpu')}` (L15); `arrays = {k: torch.as_tensor(v).detach().to(device='cpu', dtype=torch.float32)}` (L27). | Forces full D2H copy on every `add_batch()` and H2D copy on every `sample()` even when both World and Learner are on `cuda:0`. |
| `scripts/gpu/one_hop_final_metrics_v392.py` | L67–72, L133, L135 | Labels non-CPU World `'V395_CUDA_WORLD_PARALLEL_RUNTIME_UNVERIFIED'` (L71), hardcodes `'replay_storage': 'cpu_fp32_tensor_ring'` (L135), `'cuda_parity_tested': False` default (L133). | Misreports replay storage if GPU replay is enabled. |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` | L122–123 | `if self.source_dynamic_phy_v330 and self.device != "cpu": raise ValueError("V330 moving PHY has no validated CUDA event-time path")` | Blocks V330 moving-PHY ablation on CUDA (not used in canonical Neighbor82, which keeps `source_dynamic_phy_v330=False`). |
| `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py` | L100–101, L117 | `if net.device != "cpu" or net.envs != 1 or net.routing_profile != "dsdv": raise ValueError(...)` | Benchmark-only CPU guard (DSDV 1-env SimPy reference workload). |
| `scripts/gpu/peer_ds_evidence_v340.py` | L67–71, L84 | `make_peer_world_v340(..., device='cpu')`, `wp.zeros(..., device='cpu')`, `wp.full(..., device='cpu')`, `wp.array(dest, ..., device='cpu')`. | Peer-then-mule diagnostic harness cannot run on CUDA. |

### 2.2 Host-Device Synchronization Storm (`.numpy()`, `.cpu()`, `.item()`, `bool(...all()/any())`)

#### A. Per-Step Environment Loop (`train_one_hop_power_v365.py` & Helpers) — **~35+ syncs/step**
1. **`scripts/gpu/train_one_hop_power_v365.py`**:
   - **L254–256**: `battery_pre = world.buffers['battery'].numpy()...`, `battery_comp_pre = world.buffers['battery_comp'].numpy()...`, `pos_pre = world.buffers['positions'].numpy()...` (**3 D2H copies/step**).
   - **L301, L303, L305–308**: `chosen.to('cpu')`, `bool(allowed.gather(...).all())`, 4× `int((...).sum())` (**6 syncs/step**).
   - **L309, L314, L318, L323**: `act.cpu()`, `obs[...,9].cpu()`, 2–3× `bool((...).any())` (**4–5 syncs/step**).
   - **L332**: `bool((n['overflow'].numpy()!=0).any()) or bool((world.buffers['step_blocked'].numpy()!=0).any())` (**2 D2H copies/step**).
   - **L346–350**: `float(aa.sum())`, `float(aa.max())`, `float(aa.min())` when `ack_power_mode == 'learned'` (**3 syncs/step**).
   - **L373**: `_fresh_stats(world, counters)` → calls `_counters(world)` in **`scripts/gpu/hello_data_experiment_v338.py:55`**, which calls `.numpy()` on **13 Warp arrays** (`COUNTERS`) every single step! (**13 D2H copies/step**).
   - **L374, L378–379**: `stats_peer.numpy()` + 6 keys in `previous` (`gcs_max_gain_v364`, `peer_max_gain_v364`, `source_direct_ack_phy_ok`, `source_direct_ack_phy_fail`, `stats_e2e`, `stats_retransmit_started_v393`) (**7 D2H copies/step**).
   - **L392, L400, L413–415, L447–449**: 6–7× `float(tensor.sum())` scalar extractions (**6–7 syncs/step**).
   - **L419**: `action['one_hot'].detach().cpu()` (**1 D2H copy/step**).
   - **L437–439, L450**: 4× `.numpy()` (`hello_tx_airtime_us`, `data_tx_airtime_us`, `tx_airtime`, `overflow` — note `overflow` was already copied at L332 and airtimes were already reduced in `decompose_step_energy_v386`!) (**4 redundant D2H copies/step**).
   - **L456, L461–464**: `bool(done.any())`; on any done world, re-runs `_counters(world)` (13 `.numpy()`) + 7 `.numpy()` copies (**20 D2H copies on reset steps**).

2. **`scripts/gpu/one_hop_episode_metrics_v383.py`** (called every step at `train_one_hop_power_v365.py:452`):
   - **L22–23**: `reward.detach().cpu().numpy()`, `b['done'].numpy()` (**2 D2H copies/step**).
   - **L24–33**: Inside `for e in np.flatnonzero(done):` — calls **8 full-array `.numpy()` copies per completed env** (`truth`, `gcs_tp`, `episode_id`, `episode_step`, `gcs_fp_ever`, `termination_reason`, `terminated`, `truncated`). At `envs=1024`, if 512 envs finish simultaneously, that is **4,096 full-buffer D2H copies in a single step**!

3. **`scripts/gpu/one_hop_energy_ledger_v386.py`** (called every step at `train_one_hop_power_v365.py:337`):
   - **L51, L57**: Re-uploads `battery_pre` and `battery_comp_pre` from CPU NumPy back to GPU (`torch.as_tensor(..., device=device)`) because the caller copied them to NumPy at L254–255!
   - **L67**: `guards = torch.stack(...).cpu().tolist()` (**1 sync/step**).
   - **L80**: `scalars = torch.stack(...).cpu().tolist()` (**1 sync/step**).

4. **`scripts/gpu/one_hop_energy_stats_v388.py`** (called every step at `train_one_hop_power_v365.py:361`):
   - **L22**: Re-uploads `pos_pre` from CPU NumPy back to GPU (`torch.as_tensor(pos_pre, device=curr.device)`).
   - **L25, L39**: 2× `.item()` calls (`distance`, `active_uav_seconds`) (**2 syncs/step**).

5. **Validation Syncs in World Step & Observation Adapters**:
   - `scripts/gpu/data_power_world_v343.py`: **L67, L69, L79, L81, L88–89** — **6 `bool(...all())` syncs/step**.
   - `scripts/gpu/hello_telemetry_world_v339.py`: **L34–36** — **2 duplicate `bool(...all())` syncs/step** (re-validates `hello_power_w` already checked in `DataPowerWorldV343`!).
   - `scripts/gpu/one_hop_world_v365.py`: **L166, L168** — **2 `bool(...all())` syncs/step** when `learned_ack_power_v392=True`.
   - `scripts/gpu/one_hop_action_units_v383.py`: **L8** — **2 `bool(...all()/any())` syncs** per call (called 2–3× per step for `h`, `d`, `a`).
   - `scripts/gpu/network_peer_observation_v339.py`: **L48** — `bool(torch.isfinite(decoded).all())` (**2 syncs/step** — called for `obs` and `next_obs`).
   - `scripts/gpu/network_peer_observation_v347.py`: **L79** — `bool(torch.isfinite(peers).all())` (**2 syncs/step**).
   - `scripts/gpu/train_joint_radio_v345.py`: **L36** (2–3× per obs × 2 obs = **4–6 syncs/step**), **L95–96** (**2 syncs/step** inside `_reward_from_novel_gcs_evidence_v362`).
   - `scripts/gpu/one_hop_metrics_v387.py`: **L9, L11–12** — `bool(mask.any())` + 5 scalar casts (**6 syncs/step**).

#### B. Per-Update Learner Loop (`uav_network/algorithms/baselines/hybrid_matd3_v344.py`) — **~50+ syncs/update**
- **L107, L110, L112–114** (`_as_obs`): 1 `isfinite`, 1 `mask[...,0].all()`, plus a Python loop `for u in range(6): if bool(mask[:,u,u+1].any())` (**8 syncs per call**; called 1× in `act()` and 2× in `update()` = **24 syncs**).
- **L180** (`act`): `bool(mask.gather(...).all())` (**1 sync/step**).
- **L201–227** (`_validated` in `update`): 12× `bool(...all()/any())` checks (**12 syncs/update**).
- **L258–268** (`update` critic loop): 6× `bool(torch.isfinite(loss))` + 6× `clip_grad_norm_(..., error_if_nonfinite=True)` + 6× `float(loss.detach())` (**18 syncs/update**).
- **L274–282** (`update` actor loop): 6× `bool((o[:,i,9] > .5).any())` (**6 syncs/delayed update**).
- **`uav_network/algorithms/core/one_hop_replay_v383.py:29`**: 6× `bool(torch.isfinite(v).all())` on every `add_batch()` (**6 syncs/step**).

### 2.3 Per-Step `os.environ` Lookups
1. `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:306, 311, 314, 321` — reads `UAV_V215_DISK_MODE`, `UAV_V215_DISK_PENALTY_WEIGHT`, `UAV_V215_DISK_PENALTY_SQUARED`, `UAV_V218_ACCEL_MODE` on **every `step()`**.
2. `scripts/gpu/data_power_world_v343.py:34–37` — `_preflight_v80_motion_flags()` reads the **exact same 4 `os.environ` variables** again on **every `step_radio_power()`**.
3. `uav_network/algorithms/matd3/learner.py:260, 329, 333, 413` — reads `UAV_FAST_TRAINING` 4× per `update()` (affects standard MATD3 learner, not `HybridMATD3V344`).

### 2.4 Warp Kernel CUDA Safety Assessment
Inspected live kernels across `research/zhang_xue/src/zhang_xue/gpu/` and `scripts/gpu/`:
- **Atomic safety (PASS):** All cross-thread shared per-env counters (`pdr_gcs_requested`, `pdr_gcs_offered`, `pdr_gcs_admitted`, `pdr_gcs_received`, `stats_peer`, `stats_gcs`, `stats_retry`, `stats_drop`, `stats_ttl`, `stats_mac_ack`, `stats_e2e`, `stats_control_generated_v312`, `gcs_max_gain_v364`, `peer_max_gain_v364`, `stats_retransmit_started_v393`) use `wp.atomic_add`.
- **Two-phase radio energy debit (PASS):** `radio_energy_v383.py:14–90` splits `validate_radio_energy_v383` → `reject_mac_overflow_v248` → `commit_actual_radio_v383`, eliminating sibling-thread partial-debit races on CUDA.
- **Event-phase barriers (PARTIAL — needs CUDA stress):** `event_phases_v395.py` runs 1 thread per environment (`e = wp.tid()`), so within-env MAC event phases have no inter-thread race; however, floating-point accumulation order and multi-sidecar ACK concurrency have never been executed on a real CUDA GPU.
- **V330 moving PHY (`phy_motion_v330.py:12–118`) (CUDA-SAFE CODE, UNVALIDATED PARITY):** All 4 kernels (`predict_rf_pose_v330`, `predict_rf_pose_clamped_v396`, `capture_predicted_hello_v330`, `apply_source_snapshot_policy_v330`) write to disjoint `(e, u)` or `(e, tx, rx)` indices with zero races. The `device != "cpu"` guard at `mission_v80.py:122` is purely a validation gate, not a kernel race bug.
- **Unguarded `@wp.kernel` / `@wp.func` (16 files — D5-10):**
  - Active production files: `scripts/gpu/one_hop_world_v365.py` (L24, L32, L63, L76, L105), `scripts/gpu/gcs_information_gain_v387.py` (L7, L16, L24, L47).
  - Core legacy kernels: `research/zhang_xue/src/zhang_xue/gpu/kernels/{events.py, injection.py, reset.py}`.
  - Audit/gate scripts (11 files): `audit_v318_phy_late_strong_counterexample.py`, `audit_v328_cases/{duplicate_ring16,exact_expiry_send,late_receive_expiry,mixed_fifo_priority}.py`, `preflight_v308_cuda_interop.py`, `v112_adverse_action_stress_gate.py`, `v121_horizon_monitor.py`, `v215_projection_gpu_matrix.py`, `v97_mac_backoff_slot_probe.py`, `v99_endurance_sticky_cuda_gate.py`.

---

## 3. Categorization of All 21 Unresolved Items

All 21 items from `UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md` are accounted for below (5 + 5 + 11 = 21).

### Category 1: Critical GPU / Training Blockers (5 Items — Must Fix for CUDA Training)

| ID | Original Status | Live Root Cause Summary |
|---|---|---|
| **D5-01** | `PARTIAL_CPU_PASS` | `train_one_hop_power_v365.py` lacks `world_device`, hardcodes CPU actions/replay (`L158, L183–186, L301–327`); `v380_neighbor82_schema.py:116` blocks non-CPU; `one_hop_cli_v383.py` lacks `--world-device`; `JointTensorReplayV383` hardcodes `device='cpu'`. |
| **D1-03** | `DEFERRED_GPU` | `mission_v80.py:122` blocks `source_dynamic_phy_v330` on CUDA; coupled to D5-01/D5-02 and requires a real CUDA parity gate once GPU hardware is attached. |
| **D5-02** | `PARTIAL_CPU_PASS` | ~35+ host-device syncs/step in `train_one_hop_power_v365.py`, `one_hop_episode_metrics_v383.py` (8 `.numpy()` inside per-env loop), `hello_data_experiment_v338.py` (`_counters` 13 `.numpy()`), `one_hop_energy_ledger_v386.py`, `one_hop_energy_stats_v388.py`, `data_power_world_v343.py`, `hello_telemetry_world_v339.py`, plus ~50+ syncs/update in `hybrid_matd3_v344.py`. |
| **D5-11** | `PARTIAL_CPU_PASS` | 8 `os.environ.get()` calls/step (`mission_v80.py:306–321` + `data_power_world_v343.py:34–37`) create per-step overhead and allow mid-run mutation not captured in checkpoints/contracts; `v380_neighbor82_schema.py:116` rejects `world_device`. |
| **D2-21** | `PARTIAL_CPU_PASS` | `peer_ds_evidence_v340.py:67–84` hardcodes `device='cpu'` for World and action buffers inside `run_peer_then_mule_v340()`, blocking GPU execution/parity testing of the peer-then-mule harness. |

### Category 2: Correctness / Parity Gaps Worth Fixing Now (5 Items)

| ID | Original Status | Live Root Cause Summary |
|---|---|---|
| **D5-17** | `PARTIAL_CPU_PASS` | `mission_v80.py:194–212` computes `radio_bound_w = base_radio_w + ack_streams * max_tx_dc_w`. While mathematically sound if `ack_us <= ack_streams * dt_s` and `main_tx_us <= busy_us`, there is **no kernel-level invariant assertion** verifying `ack_us <= ack_streams * dt_s * 1e6` and no adversarial stress test proving zero battery underflow under worst-case overlapping Mode-2 sidecar ACKs + max PA power + max RX power. |
| **D5-07** | `PARTIAL_CPU_PASS` | Live inspection found a **real subtle discrepancy**: in `mission_v79_fusion_v395.py:42–52`, `_fuse_uq88_v364` implements `exp(-eta * age)` for `static_raw_count == 0`, **but ignores `zhang_max`** (always sums `p += ...; n += ...`), whereas `_compute_zhang_reward_v288` (`mission_v288.py:79–84`, `enforce_c3 == 0`) applies `wp.max` when `zhang_max != 0`. Also lacks a unified regression matrix covering `(static_raw_count ∈ {0,1}) × (eta ∈ {0, 0.05}) × (zhang_max ∈ {0,1})` verifying single-discount (no double-decay). |
| **D4-02** | `PARTIAL_CPU_PASS` | `event_phases_v395.py` event-phase barriers are implemented, but lack a randomized radio-ID permutation invariance test suite (CPU + CUDA) proving zero tie-breaking bias across simultaneous TX/ACK/CCA microsecond collisions. |
| **D4-08** | `PARTIAL_CPU_PASS` | Direct PHY ACK 1 µs `source_listen_poll_due` scheduling is implemented, but lacks a targeted adversarial matrix testing same-timestamp main-TX vs. multiple sidecar ACKs under busy channel conditions (CPU + CUDA). |
| **D5-10** | `DEFERRED` | 16 files (including active `one_hop_world_v365.py` and `gcs_information_gain_v387.py`) execute `@wp.kernel`/`@wp.func` and top-level `import warp as wp` without `HAS_WARP` guards, breaking import-only tooling/docs/tests on non-Warp environments. |

### Category 3: Scope-Deferred / Non-Blocking (11 Items — Keep Deferred / Closed)

| ID | Original Status | Justification for Deferral / Closure |
|---|---|---|
| **D1-07** | `DEFERRED_FIXED_DT` | V394 explicitly locks `dt_s == 1.0` (`mission_v80.py:138–139`). Supporting variable `dt_s` requires re-versioning MAC windowing, sensing cooldowns, energy integration, and reward scaling. |
| **D1-19** | `PARTIAL_CPU_PASS` | Zhang weights (`zhang_omega3`, `zhang_omega4`) are already parameterized and tested. Zeng propulsion constants (`79.86`, `88.63`, `4.03`, etc.) are frozen physical aircraft constants for V394; parameterizing them has zero GPU/training impact. |
| **D2-18** | `PARTIAL_CPU_PASS` | Bitfield masking (13/19/11/3/9 bits) and per-cell RNG are fixed; 19-bit episode cap (`524,288`) is well beyond V394 training runs and guarded in `scene_v240`. Changing bit-packing would alter RNG streams and invalidate baseline reproducibility. (Only include CRN check in the CUDA parity gate.) |
| **D3-11** | `PARTIAL_CPU_PASS` | `communication/channel.py` is a legacy NumPy CPU reference, not used by Warp GPU training. Rewriting its peak-lock SINR model would break legacy regression fixtures without affecting production. |
| **D3-13** | `PARTIAL_CPU_PASS` | 4 legacy energy kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) are uncalled in production (replaced by `radio_energy_v383.py`) and retain frozen ABIs for backward compatibility. |
| **D3-14** | `PARTIAL_CPU_PASS` | Variable swarm size (`n_uav != 6`) requires redefining observation dimensions, actor/critic network architectures, replay shapes, and checkpoint ABIs. Out of scope for V394. |
| **D4-06** | `PARTIAL_CPU_PASS` | DSDV is legacy/non-production (production is Neighbor82); DATA relay `visited`/`max_hops` early-blocking was already relaxed. Full SimPy packet-trace oracle parity is a separate research effort. |
| **D4-10** | `PARTIAL_CPU_PASS` | Same variable-`n_uav != 6` scope as D3-14 and D5-13. Standalone 8-UAV HELLO codec already passes. |
| **D5-12** | `NOT_REPRODUCED` | **Independently verified in live code (`zhang_no_shield_v284.py:72–131`):** `_move_nominal_force_accel_v393` directly calls `_zeng_accel_power_w_v393(old_vx, old_vy, vx, vy, dt_s)` at L123 with zero dead FP32 propulsion code. Close as non-issue. |
| **D5-13** | `DEFERRED` | Hardcoded `1000.0 m` map / `20×20` grid / `6` UAV / `7` radio are fixed V394 experimental constants. Generalizing requires a new schema/ABI version and full retraining. |
| **D5-23** | `REJECTED_CONFLICT` | **Independently verified in live code (`metrics_v313.py:76–78`):** Neighbor82 intentionally reports bounded HELLO FIFO drops via metrics rather than raising the DSDV source-parity exception. Raising would break D4 Neighbor82 contract tests. Keep rejected. |

---

## 4. Exact Code-Level Fix Designs for Categories (1) and (2)

### Fix 1 (Covers D5-01, D1-03): End-to-End `world_device` Wiring & Device-Resident Replay

1. **`scripts/gpu/train_one_hop_power_v365.py`**:
   - Add `world_device: str = 'cpu'` and `replay_device: str | None = None` (defaulting to `learner_device` when `world_device == learner_device`, else `'cpu'`) to `run_one_hop_cpu_v365(...)`.
   - Validate `world_device in ('cpu', 'cuda:0')` and check `torch.cuda.is_available() and wp.is_cuda_available()` when `world_device == 'cuda:0'`.
   - Pass `device=world_device` to `make_one_hop_world_v365(...)` at L158.
   - Allocate `prior_hello`, `prior_data`, `prior_ack` on `w_dev = torch.device(world_device)` at L183–185.
   - Replace L301–327 hardcoded CPU transfers with world-device transfers:
     ```python
     w_dev = torch.device(world_device)
     chosen = action['destination'].detach().to(device=w_dev, dtype=torch.int32).contiguous()
     allowed = hop_mask_v365(world, learner_device=world_device)
     executed_w = act.detach().to(device=w_dev, dtype=torch.float32).contiguous()
     active_w = obs[..., 9].detach().to(device=w_dev) > 0.5
     h = (torch.full((envs, 6), fixed_h, dtype=torch.float32, device=w_dev)
          if fixed_h is not None else normalized_power_w_v365(executed_w[..., 2]))
     d = (torch.full((envs, 6), fixed_d, dtype=torch.float32, device=w_dev)
          if fixed_d is not None else normalized_power_w_v365(executed_w[..., 3]))
     h = torch.where(active_w, h, torch.full_like(h, P_MIN))
     d = torch.where(active_w, d, torch.full_like(d, P_MIN))
     ```
   - Pass `learner_device=learner_device` to `hop_observation95_v365(...)` at L257 and L362 so actor inference receives on-device tensors directly without a CPU round-trip.

2. **`uav_network/algorithms/core/one_hop_replay_v383.py`**:
   - Add `device: str = 'cpu'` to `JointTensorReplayV383.__init__` (L5):
     ```python
     self.device = torch.device(device)
     self.data = {k: torch.empty((capacity, *v), dtype=torch.float32, device=self.device)
                  for k, v in shapes.items()}
     ```
   - Update `add_batch` (L27) to transfer to `self.device` instead of `'cpu'`, and `sample()` (L46) to generate indices on `self.device` (`torch.randint` or `torch.as_tensor(rng.choice(...), device=self.device)`).
   - Update `state_dict()` (L53) to save `.detach().cpu().clone()` so checkpoints remain device-portable across CPU/CUDA.

3. **`scripts/gpu/one_hop_cli_v383.py` & `scripts/gpu/v380_neighbor82_schema.py` & `scripts/gpu/one_hop_final_metrics_v392.py`**:
   - Add `--world-device` (`choices=('cpu', 'cuda:0')`, default `'cpu'`) to `one_hop_cli_v383.py` and add `'world_device'` to `operational` flags (L145).
   - In `v380_neighbor82_schema.py:116–117`, accept `world_device in ('cpu', 'cuda:0')` and forward `parsed['world_device'] = raw.get('world_device', 'cpu')`.
   - In `one_hop_final_metrics_v392.py:135`, report `'replay_storage': f'{replay.device.type}_fp32_tensor_ring'` instead of hardcoded `'cpu_fp32_tensor_ring'`.

4. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:122` (D1-03 — V330 Moving PHY)**:
   - Keep `source_dynamic_phy_v330` gated behind an explicit opt-in flag (`allow_unverified_cuda_v330: bool = False`) until a 10-step CPU-vs-CUDA parity gate (`scripts/gpu/audit_v395_cuda_parity_gate.py`) passes on actual GPU hardware, then remove the CPU-only error.

---

### Fix 2 (Covers D5-02): Eliminate Host-Device Synchronization Storm

Implement a **zero-sync device-resident accumulator & deferred-validation architecture**:

1. **Device-Resident Step Snapshots & Counters (`train_one_hop_power_v365.py`)**:
   - Replace L254–256 `.numpy()` snapshots with on-device clones:
     ```python
     battery_pre = wp.to_torch(world.buffers['battery']).clone()
     battery_comp_pre = wp.to_torch(world.buffers['battery_comp']).clone()
     pos_pre = wp.to_torch(world.buffers['positions'])[:, :, :2].clone()
     ```
   - Replace `_counters(world)` / `_fresh_stats(world, counters)` (13 `.numpy()` calls/step) and `peer_counter` / `previous` (7 `.numpy()` calls/step) with a single **device-resident counter dict** (`{k: wp.to_torch(n[k]).to(torch.int64).clone() for k in ALL_KEYS}`) and accumulate totals into **0-D GPU accumulator tensors** (`gpu_sums[k] += delta.sum()`).
   - Perform **at most ONE batched sync per N steps** (or at episode completion / end of run) via `torch.stack(list(gpu_sums.values())).cpu()` to populate `sum_fields`.
   - Remove the 4 redundant `.numpy()` reads at L437–439 and L450 (reuse `ledger` tensors and batched error flag).

2. **Batched Error/Invariant Flag Instead of 30+ `bool(...all()/any())` Checks**:
   - Add a `strict_host_checks: bool = False` (default `True` on CPU, `False` on CUDA or configurable via `--strict-checks`) parameter to:
     - `DataPowerWorldV343.step_radio_power` (L67–90) & `HelloTelemetryWorldV339.step_hello_power` (L34–36 — also eliminate duplicate validation of `hello_power_w` when called from `DataPowerWorldV343`!)
     - `OneHopWorldV365.set_ack_power_v392` (L166–168)
     - `one_hop_action_units_v383.py:8`, `network_peer_observation_v339.py:48`, `network_peer_observation_v347.py:79`, `train_joint_radio_v345.py:36,95–96`
     - `one_hop_replay_v383.py:29`
     - `HybridMATD3V344._as_obs` (L107–114), `act` (L180), `_validated` (L201–227), and `update` (L261, L268, L280).
   - When `strict_host_checks=True`, **fuse all boolean conditions into a single scalar** before calling `.item()` once per call:
     ```python
     # Example in HybridMATD3V344._as_obs (replaces 8 syncs with 1):
     diag_self = torch.diagonal(mask[:, :, 1:N+1], dim1=1, dim2=2)  # (B, N)
     bad = (~torch.isfinite(o)).any() | (~mask[..., 0]).any() | diag_self.any()
     if bad.item():
         raise ValueError('Invalid observation or recipient mask')
     ```
   - In `HybridMATD3V344.update()` (L258–282):
     - Accumulate `critic_loss_sum` as a GPU tensor (`critic_loss_acc = critic_loss_acc + loss.detach()`) and convert with `.item()` only when logging.
     - Replace `if not bool((o[:, i, 9] > .5).any()):` (6 syncs) with a single pre-loop `active_per_agent = (o[:, :, 9] > 0.5).any(dim=0).cpu().tolist()` (1 sync for all 6 agents).

3. **Fix `one_hop_episode_metrics_v383.py` Per-Env `.numpy()` Loop (L22–48)**:
   - Keep `returns` as a device-resident FP64/FP32 tensor (`state['returns_t']`).
   - Only when `done_mask.any()` is true, index **only the completed env indices** on GPU (`idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)`) and copy the compact `(K,)` sliced tensors in a single batch to CPU:
     ```python
     done_t = wp.to_torch(b['done']).bool()
     returns_t = returns_t + reward.detach().to(device=done_t.device, dtype=torch.float32)
     if bool(done_t.any()):
         idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)
         targets = wp.to_torch(b['truth']).index_select(0, idx).sum(dim=-1).cpu().tolist()
         tps = wp.to_torch(b['gcs_tp']).index_select(0, idx).sum(dim=-1).cpu().tolist()
         fps = wp.to_torch(b['gcs_fp_ever']).index_select(0, idx).sum(dim=-1).cpu().tolist()
         ep_ids = wp.to_torch(b['episode_id']).index_select(0, idx).cpu().tolist()
         ep_steps = wp.to_torch(b['episode_step']).index_select(0, idx).cpu().tolist()
         reasons = wp.to_torch(b['termination_reason']).index_select(0, idx).cpu().tolist()
         terms = wp.to_torch(b['terminated']).index_select(0, idx).cpu().tolist()
         truncs = wp.to_torch(b['truncated']).index_select(0, idx).cpu().tolist()
         rets = returns_t.index_select(0, idx).cpu().tolist()
         env_ids = idx.cpu().tolist()
         returns_t.index_fill_(0, idx, 0.0)
         # ... update Python dict from small K-length lists ...
     ```
   - Reduces worst-case `envs=1024` episode capture from **4,096 full-buffer D2H copies** to **10 tiny `(K,)` slices** (and 0 copies on non-terminal steps).

4. **Fix `one_hop_energy_ledger_v386.py` & `one_hop_energy_stats_v388.py`**:
   - Accept device-resident `battery_pre`, `battery_comp_pre`, `pos_pre` tensors directly without CPU round-trips.
   - Add `return_tensors: bool = False` option to `decompose_step_energy_v386` so the hot training loop can accumulate the 15 energy scalars on-device and check the 6 guard flags via a single fused `any()` (or deferred error flag) instead of 2 `.cpu().tolist()` syncs/step.
   - In `accumulate_energy_stats_v388`, accumulate `distance` and `valid.sum()` into device-resident accumulators when `sum_fields` is GPU-backed.

---

### Fix 3 (Covers D5-11): Snapshot `os.environ` Motion Flags at World Construction

1. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`**:
   - Add a helper `_resolve_motion_ablation_flags(params: GPUWorldV80Params) -> tuple[int, float, int, int]` that parses and validates `UAV_V215_DISK_MODE`, `UAV_V215_DISK_PENALTY_WEIGHT`, `UAV_V215_DISK_PENALTY_SQUARED`, `UAV_V218_ACCEL_MODE` **once** inside `WarpParallelMissionV80.__init__` and stores them on `self._v215_disk_mode`, `self._v215_disk_weight`, `self._v215_disk_squared`, `self._v218_accel_mode`.
   - Record those exact snapshotted values in `effective_runtime_manifest_v378.py:77–80` (reading `world._v215_*` instead of `os.environ`) and in `training_contract()` (`one_hop_checkpoint_v383.py:44`), guaranteeing resume determinism.
   - Remove the per-step `os.environ.get` block from `mission_v80.py:306–330` and delete the duplicate `_preflight_v80_motion_flags()` from `scripts/gpu/data_power_world_v343.py:27–53, 71`.
   - *(Backward compatibility for tests that mutate `os.environ` mid-run: optionally expose a `refresh_motion_flags_from_env()` method for unit tests only.)*

---

### Fix 4 (Covers D2-21): Device-Parameterize `run_peer_then_mule_v340`

- In `scripts/gpu/peer_ds_evidence_v340.py:59–85`:
  - Add `device: str = 'cpu'` parameter to `run_peer_then_mule_v340(...)`.
  - Pass `device=device` to `make_peer_world_v340(...)` (L67), `wp.zeros(..., device=device)` (L68), `torch.full(..., device=device)` (L69), `wp.full(..., device=device)` (L71), and `wp.array(dest, dtype=wp.int32, device=device)` (L84).
  - Add `--device` CLI flag (L110) and include `'device': device` in the returned report dict (L89).

---

### Fix 5 (Covers D5-17): Formalize Mode-2 Overlapping ACK Energy Upper Bound

- In `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:28–31`:
  - Add an explicit kernel invariant guard in Mode 2 verifying that total ACK airtime cannot exceed the reserved sidecar stream bound:
    ```python
    if dims.route_mode == 2:
        ack_streams = wp.min(wp.max(0, dims.n_radio - 1), SOURCE_PHY_ACK_CAP)
        if float(ack_us) > float(ack_streams) * dt_s * 1.e6 + float(ack_streams):
            net.overflow[e] = wp.uint8(1)
            return
    ```
- In `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:198–203`:
  - Verify `max_tx_dc_w` uses `max(self.pa_static_w + self.pa_slope * maximum_rf_w, self.pa_dc_w)` and ensure `ack_streams` matches the exact kernel cap.
- Add an adversarial unit test (`tests/test_d5_17_ack_reserve_upper_bound.py`) that drives `SOURCE_PHY_ACK_CAP` overlapping sidecar ACKs at `0.5 W` + full-step `rx_power_w` + max acceleration propulsion from a battery initialized to `full_step_reserve_j`, asserting `battery_post >= 0.0` and zero unfunded radio debits.

---

### Fix 6 (Covers D5-07): Unify `_fuse_uq88_v364` `zhang_max` Handling in UQ8.8 Mode

- In `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py:42–52`:
  - Respect `zhang_max` in the `static_raw_count == 0` branch so it matches `mission_v288.py:79–84`:
    ```python
    for org in range(6):
        if int(net.ledger_gen[e, receiver, org, cid]) < 0:
            continue
        age = wp.max(0.0, float(t - int(net.ledger_gen[e, receiver, org, cid])))
        weight = wp.exp(-eta * age) * (1.0 / 256.0)
        plus = float(net.ledger_pos[e, receiver, org, cid]) * weight
        minus = float(net.ledger_neg[e, receiver, org, cid]) * weight
        if zhang_max != 0:
            p = wp.max(p, plus)
            n = wp.max(n, minus)
        else:
            p += plus
            n += minus
    ```
- Add a focused test matrix (`tests/test_d5_07_ds_decay_parity_matrix.py`) covering `(static_raw_count ∈ {0,1}) × (eta ∈ {0.0, 0.05}) × (zhang_max ∈ {0,1}) × (enforce_c3 ∈ {0,1})` verifying that `_compute_zhang_reward_v288`, `update_gcs_info_v387`, and `_reward_v79` agree and apply `exp(-eta * age)` at most once.

---

### Fix 7 (Covers D4-02, D4-08): Adversarial Event-Order & CUDA Parity Gate

- Create a standalone dual-device gate script (`scripts/gpu/audit_v395_cuda_parity_gate.py`) that runs on both `cpu` and `cuda:0` (when CUDA is available, and CPU-only in non-GPU CI):
  1. **D4-02 Permutation Invariance:** Permute radio IDs across simultaneous microsecond TX/ACK/CCA events and assert identical delivery/collision/retry totals across permutations and between CPU and CUDA.
  2. **D4-08 Direct-ACK Listener Poll:** Trigger simultaneous main-TX contention + multiple sidecar direct ACKs under busy CCA at identical timestamps `t_min`, verifying `source_listen_poll_due` is set to `t_min + 1` and `wait_idle_channel` (20 µs) is entered consistently on CPU and CUDA.
  3. **D5-01/D5-02 End-to-End One-Hop Parity:** Run `run_one_hop_cpu_v365(..., world_device='cuda:0', learner_device='cuda:0')` vs. `('cpu', 'cpu')` on identical seed/config for 12 steps and assert bit/FP32-tolerance parity on rewards, battery, PDR, and energy ledger.

---

### Fix 8 (Covers D5-10): Guard Remaining `@wp.kernel` / `@wp.func` With `HAS_WARP`

- In `scripts/gpu/one_hop_world_v365.py` (L24, L32–135) and `scripts/gpu/gcs_information_gain_v387.py` (L7–59):
  - Import `HAS_WARP, wp` from `zhang_xue.gpu.state_v67` instead of unconditional `import warp as wp`.
  - Wrap all `@wp.func` and `@wp.kernel` definitions in `if HAS_WARP:` (matching the pattern already used in `network_peer_observation_v347.py:15–17` and `mission_v288.py:13,23`).
- Apply the same `if HAS_WARP:` guard to `research/zhang_xue/src/zhang_xue/gpu/kernels/{events.py, injection.py, reset.py}` so the entire `zhang_xue` package is safely importable without `warp-lang` installed.

---

## 5. Recommended Execution Order

1. **Phase A (Unblock CUDA Execution — D5-01, D5-11, D2-21, D5-10):** Wire `world_device` + device-resident `JointTensorReplayV383`, cache `os.environ` at init, guard `HAS_WARP`, parameterize `peer_ds_evidence_v340.py`.
2. **Phase B (Remove GPU Stall — D5-02):** Eliminate per-step `.numpy()` / `.cpu()` / `bool(...all())` storms in `train_one_hop_power_v365.py`, `one_hop_episode_metrics_v383.py`, `one_hop_energy_ledger_v386.py`, `one_hop_energy_stats_v388.py`, `data_power_world_v343.py`, `hello_telemetry_world_v339.py`, and `hybrid_matd3_v344.py`.
3. **Phase C (Correctness Hardening — D5-17, D5-07):** Add Mode-2 ACK airtime upper-bound invariant + adversarial test; fix `_fuse_uq88_v364` `zhang_max` parity in UQ8.8 mode + matrix test.
4. **Phase D (Real-GPU Validation Gate — D1-03, D4-02, D4-08, D5-01):** Run `audit_v395_cuda_parity_gate.py` on Vast.ai / Kaggle T4 GPU to certify CPU-vs-CUDA parity, throughput speedup, and zero races.
