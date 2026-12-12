# Track 1A — Independent GPU/CUDA & Remaining-21 Audit Report (V394 `work_v394_v2`)

**Auditor:** Agent 1A (Independent GPU/CUDA & Remaining-21 Auditor)  
**Target Codebase:** `/working_dir/c_1576c711e877ab7e/work_v394_v2`  
**Target Execution Environment:** Kaggle 2×T4 GPUs (`cuda:0`, `cuda:1`) — Neighbor82 One-Hop MARL Training (`scripts/gpu/train_one_hop_power_v365.py`)  
**Source Baseline Audited:** `audit/master_domains_1_to_5/UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md` + live source inspection across `research/zhang_xue/src/zhang_xue/`, `scripts/gpu/`, and `uav_network/`.

---

## 1. Executive Classification of All 21 Unresolved Items

| # | ID | Upstream Status | Track 1A Classification | Live-Code Verdict & Rationale |
|---|---|---|---|---|
| 1 | **D5-01** | `PARTIAL_CPU_PASS` | **MUST-FIX (P0 BLOCKER)** | Active trainer (`train_one_hop_power_v365.py`) still instantiates World on `'cpu'`, blocks `cuda:1`, hardcodes `.cpu()` tensors that crash CUDA World calls (`step_radio_power`, `set_ack_power_v392`, `compose_information_reward_v393`, `torch.where`, `np.asarray(done)`), and `v380_neighbor82_schema.py:116` rejects `world_device != 'cpu'`. |
| 2 | **D5-02** | `PARTIAL_CPU_PASS` | **MUST-FIX (P0 THROUGHPUT)** | **~95–110 synchronous GPU→CPU stalls per step** plus up to **8,192 `.numpy()` stalls** on terminal steps (`envs=1024`) inside `one_hop_episode_metrics_v383.py:24-33`. Destroys T4 GPU utilization if unfixed. |
| 3 | **D1-03** | `DEFERRED_GPU` | **MUST-FIX (P1, COUPLED TO D5-01)** | Production Neighbor82 does not use V330 moving PHY (`mission_v80.py:72-76`), so V330 is not a Neighbor82 blocker. However, `mission_v80.py:122` blocks CUDA for V330 even though `phy_motion_v330.py` kernels have 100% disjoint per-thread writes. Gate V330 CUDA cleanly behind an opt-in verification flag while unblocking all Neighbor82 CUDA paths in `D5-01`. |
| 4 | **D5-11** | `PARTIAL_CPU_PASS` | **MUST-FIX (P1 DETERMINISM)** | 4 `os.environ` variables (`UAV_V215_*`, `UAV_V218_*`) are read & parsed **twice per step** (`mission_v80.py:306-324` AND `data_power_world_v343.py:34-37`), while `effective_runtime_manifest_v378.py:77-80` reads `os.environ` only at run end — risking silent mid-run drift and checkpoint contract mismatch. |
| 5 | **D5-17** | `PARTIAL_CPU_PASS` | **MUST-FIX (P1 ENERGY SAFETY)** | `mission_v80.py:201` bounds `extra_ack_w` by `min(radio_n-1, SOURCE_PHY_ACK_CAP)` instead of unconditional `SOURCE_PHY_ACK_CAP`, and `one_hop_world_v365.py:152` sets `ack_power_control_v392=1` *after* `super()._configure_before_initial_reset()` computes `full_step_reserve_j`. Easy 2-line algebraic hardening + CUDA adversarial test. |
| 6 | **D4-02** | `PARTIAL_CPU_PASS` | **MUST-FIX (CUDA VERIFICATION GATE)** | Core 6-barrier fix (`events_v67.py:234-247`, `event_phases_v395.py:28-218`) is **already implemented** and single-threaded per env `e` (zero cross-radio Warp thread race). Requires T4 CUDA-vs-CPU bit-parity + radio-ID permutation test to close. |
| 7 | **D4-08** | `PARTIAL_CPU_PASS` | **MUST-FIX (CUDA VERIFICATION GATE)** | 1 µs direct-ACK listener poll (`event_queue_v383.py:363-366`) is **already implemented**. Requires same-timestamp multi-sidecar ACK adversarial parity test on T4 CUDA to close. |
| 8 | **D1-07** | `DEFERRED_FIXED_DT` | **OPTIONAL / SCOPE-DEFERRED** | `dt_s = 1.0` is a frozen V394 contract enforced at `mission_v80.py:138-139`. Changing timebase requires re-versioning MAC, sensing, and energy models. |
| 9 | **D1-19** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | `zhang_omega3`/`zhang_omega4` are already parameterized (`mission_v80.py:24-25`). Hardcoded Zeng propulsion literals (`zhang_no_shield_v284.py:57-60`, `mission_v79_kernels.py:192-195`) are fixed physical constants of the V394 benchmark. |
| 10 | **D2-18** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | Per-cell RNG + bitfield masks are fixed; 19-bit episode field aliases only at `episode >= 524,288` (unreachable in Kaggle 2×T4 runs). Changing key encoding breaks RNG reproducibility. Run CUDA CRN parity check on T4 only. |
| 11 | **D2-21** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | `scripts/gpu/peer_ds_evidence_v340.py:67-84` is an auxiliary CPU diagnostic harness, not invoked by `train_one_hop_power_v365.py`. |
| 12 | **D3-11** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | `research/zhang_xue/src/zhang_xue/communication/channel.py` is a standalone NumPy CPU reference, not called in the Warp GPU training path. |
| 13 | **D3-13** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | 4 legacy energy kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) are uncalled in production (production uses `radio_energy_v383.py`). |
| 14 | **D3-14** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | Hardcoded 6-UAV / 7-radio topology in RF/mission ABI. V394 production is fixed at 6 UAVs / 7 radios; generalizing breaks actor/critic shapes and checkpoints. |
| 15 | **D4-06** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | Legacy DSDV relay (`route_mode == 2`, `routing_profile == 'dsdv'`) in `event_finish_v383.py:223-225`. Production routing is `neighbor82`, not DSDV. |
| 16 | **D4-10** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | Same 6-UAV / 7-radio ABI lock as `D3-14` (`mission_v89_hello_peer.py`, `dest_v341.py`, `network_peer_observation_v347.py:33`, `one_hop_world_v365.py:71`). Out of scope for V394. |
| 17 | **D5-07** | `PARTIAL_CPU_PASS` | **OPTIONAL / SCOPE-DEFERRED** | `gcs_information_gain_v387.py:41` and `_compute_zhang_reward_v288` (`mission_v288.py:64`) already delegate to `_fuse_uq88_v364` (`mission_v79_fusion_v395.py:9-34`) which applies Xue `exp(-eta*age)` once; baseline Zhang uses `eta=0`. Only relevant if running `ds_aoi_eta > 0` ablations. |
| 18 | **D5-10** | `DEFERRED` | **OPTIONAL / SCOPE-DEFERRED** | Unguarded `@wp.kernel`/`@wp.func` in `one_hop_world_v365.py:32,63,76,105`, `gcs_information_gain_v387.py:7,16,24,47`, `diagnostic_reset_v383.py:4`, `events.py`, `injection.py`, `reset.py`. Kaggle 2×T4 always has `warp-lang` installed; import-without-Warp does not block GPU training. |
| 19 | **D5-13** | `DEFERRED` | **OPTIONAL / SCOPE-DEFERRED** | Hardcoded 1000m map / 20×20 grid / 6 UAV / 7 radio (`zhang_no_shield_v284.py:107`, `mission_v80.py:181-188`). Fixed by V394 scenario spec. |
| 20 | **D5-12** | `NOT_REPRODUCED` | **ALREADY CLOSED / REJECTED** | Verified live at `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:72-129`: dead FP32 propulsion lines do not exist; line 122 calls `_zeng_accel_power_w_v393(old_vx, old_vy, vx, vy, dt_s)` directly. |
| 21 | **D5-23** | `REJECTED_CONFLICT` | **ALREADY CLOSED / REJECTED** | Verified live at `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76-78`: intentionally restricts DSDV control-FIFO exception to `net.routing_profile == 'dsdv'` while recording Neighbor82 control loss in metrics (`all_at_stop_control_fifo_lost`). |

**Summary Count:** **7 MUST-FIX** (5 requiring surgical code patches: `D5-01`, `D5-02`, `D1-03`, `D5-11`, `D5-17`; 2 requiring T4 CUDA verification gates: `D4-02`, `D4-08`), **12 OPTIONAL/SCOPE-DEFERRED**, **2 ALREADY CLOSED/REJECTED**.

---

## 2. Deep-Dive & Surgical Fixes for Every MUST-FIX Item

### 2.1 `D5-01` — Hardcoded CPU World, Missing Multi-GPU (`cuda:0`/`cuda:1`), and Immediate CUDA Device-Mismatch Crashes

#### Exact Live Defects Found
1. **`scripts/gpu/train_one_hop_power_v365.py`**:
   - **Lines 48–65 & 158**: `run_one_hop_cpu_v365()` has no `world_device` parameter and calls `make_one_hop_world_v365(...)` without passing `device`, defaulting to `'cpu'`.
   - **Lines 150–153**: `if learner_device not in ('cpu','cuda:0'):` rejects `'cuda:1'` (blocking dual-GPU execution on Kaggle 2×T4).
   - **Lines 183–185**: `prior_hello`, `prior_data`, `prior_ack` are allocated on CPU instead of `world_torch_device`.
   - **Lines 301, 309, 310–317, 321–327**: `chosen` is forced to `device='cpu'`; `executed` and `active` are forced to `.cpu()`; `h`, `d`, `a` are built on CPU. When `world.device` is `'cuda:0'` or `'cuda:1'`, **both** `world.set_ack_power_v392(a)` (line 325) and `world.step_radio_power(wp.from_torch(executed[...,:2]), wp.from_torch(chosen), h, d)` (lines 326–327) **immediately raise `ValueError`** (`ACK RF power must match World device` / `Radio action device must match the world`).
   - **Lines 387–412**: `mission`, `joules`, `idle_baseline`, `oracle_cog`, `oracle_disc`, `failed` are on `world.device` (CUDA), while `tries = torch.as_tensor(diff['stats_retry'], dtype=torch.float32)` (line 390) and `novel`/`peer_novel` (lines 396, 398, when `network_information_gain_reward_v387=False`) are on CPU -> **immediate `RuntimeError: Expected all tensors to be on the same device`** in `compose_information_reward_v393`.
   - **Lines 465–468**: `torch.where(done[:,None], torch.full_like(h, init_hello), h)` -> **immediate device-mismatch crash** when `done` is CUDA and `h`/`d`/`a` are CPU.
2. **`scripts/gpu/one_hop_metrics_v387.py:28`**:
   - `mask = np.asarray(done_mask, dtype=bool)` -> **immediate `TypeError`** when `done` is a CUDA tensor passed from `train_one_hop_power_v365.py:458-459`.
3. **`scripts/gpu/one_hop_cli_v383.py:136, 145, 171`**:
   - `--learner-device` is restricted to `choices=('cpu','cuda:0')` (blocks `cuda:1`).
   - No `--world-device` CLI argument; `world_device` is not in `operational` flags (line 145).
4. **`scripts/gpu/v380_neighbor82_schema.py:116-117`**:
   - Hardcoded block: `if raw.get('world_device','cpu')!='cpu': raise ValueError('V380 trainer does not yet support a non-CPU World; CUDA parity unverified')`.
5. **`scripts/gpu/data_power_world_v343.py:93-95`, `scripts/gpu/hello_telemetry_world_v339.py:38-39`, `scripts/gpu/one_hop_world_v365.py:170-171`**:
   - Check only `device.type != ('cuda' if 'cuda' in self.device else 'cpu')`. On Kaggle **2×T4**, if `world.device == 'cuda:1'` and tensor is on `'cuda:0'`, this check silently passes and causes cross-GPU Warp copy failure or unintended peer copy.
6. **`scripts/gpu/one_hop_checkpoint_v383.py:60, 88-89`**:
   - Line 60 saves `cuda_rng` only if `model.device.type == 'cuda'`, missing the case where `world.device` is CUDA.
   - Line 89 returns `prior_hello`/`prior_data`/`prior_ack` on CPU (from `pack()`), which will mismatch `world.device` on resume unless moved to `world_torch_device`.

#### Exact Surgical Fixes
1. **Device validation helper** (shared by `train_one_hop_power_v365.py`, `one_hop_cli_v383.py`, `v380_neighbor82_schema.py`):
   ```python
   def _validate_torch_device(name: str, label: str) -> torch.device:
       if not isinstance(name, str) or not (
           name == 'cpu' or name == 'cuda' or (name.startswith('cuda:') and name[5:].isdigit())
       ):
           raise ValueError(f'{label} must be cpu, cuda, or cuda:<index>, got {name!r}')
       dev = torch.device(name)
       if dev.type == 'cuda':
           if not torch.cuda.is_available():
               raise RuntimeError(f'{label}={name} requested but no CUDA GPU is available')
           idx = 0 if dev.index is None else dev.index
           if idx >= torch.cuda.device_count():
               raise RuntimeError(f'{label}={name} out of range (device_count={torch.cuda.device_count()})')
           return torch.device(f'cuda:{idx}')
       return dev
   ```
2. **In `scripts/gpu/train_one_hop_power_v365.py`**:
   - Add `world_device: str = 'cpu'` to `run_one_hop_cpu_v365(...)`.
   - Validate both `world_dev = _validate_torch_device(world_device, 'world_device')` and `learner_dev = _validate_torch_device(learner_device, 'learner_device')`.
   - Pass `device=str(world_dev)` to `make_one_hop_world_v365(...)` (line 158).
   - Allocate `prior_hello`, `prior_data`, `prior_ack` on `world_dev` (lines 183–185), and on resume (lines 239–240) `.to(world_dev)`.
   - Keep `chosen`, `executed`, `active`, `h`, `d`, `a` on `world_dev` (lines 301–327):
     ```python
     chosen = action['destination'].detach().to(device=world_dev, dtype=torch.int32).contiguous()
     executed_w = act.detach().to(device=world_dev, dtype=torch.float32).contiguous()
     active = obs[..., 9].detach().to(device=world_dev) > 0.5
     h = (torch.full((envs, 6), fixed_h, dtype=torch.float32, device=world_dev)
          if fixed_h is not None else normalized_power_w_v365(executed_w[..., 2]))
     d = (torch.full((envs, 6), fixed_d, dtype=torch.float32, device=world_dev)
          if fixed_d is not None else normalized_power_w_v365(executed_w[..., 3]))
     ```
     Pass `wp.from_torch(executed_w[..., :2].contiguous())`, `wp.from_torch(chosen)`, `h`, `d` to `world.step_radio_power(...)`.
   - Keep `tries`, `novel`, `peer_novel` on `world_dev` (lines 389–398) so `compose_information_reward_v393` executes 100% on `world_dev`.
   - Pass `learner_device=str(learner_dev)` to `hop_observation95_v365(...)` (lines 236, 257, 362) so actor forward runs directly on `learner_dev` without extra copies when `world_dev == learner_dev`.
   - Include `world_device=str(world_dev)` in `contract` (line 216) and `effective_config`.
3. **In `scripts/gpu/one_hop_metrics_v387.py:28`**:
   ```python
   if isinstance(done_mask, torch.Tensor):
       mask = done_mask.detach().to(device='cpu', dtype=torch.bool).numpy()
   else:
       mask = np.asarray(done_mask, dtype=bool)
   ```
4. **In `scripts/gpu/data_power_world_v343.py:93-95`, `hello_telemetry_world_v339.py:38-39`, `one_hop_world_v365.py:170-171`**:
   - Replace `device.type != ('cuda' if 'cuda' in self.device else 'cpu')` with exact device equality:
     ```python
     expected_dev = torch.device(self.device)
     if expected_dev.type == 'cuda' and expected_dev.index is None:
         expected_dev = torch.device(f'cuda:{torch.cuda.current_device()}')
     if tensor.device != expected_dev:
         raise ValueError(f'... must match world device {expected_dev}, got {tensor.device}')
     ```
5. **In `scripts/gpu/one_hop_cli_v383.py:136-172` and `scripts/gpu/v380_neighbor82_schema.py:116-118`**:
   - Add `--world-device` (default `'cpu'`, accepts `'cpu'`, `'cuda'`, `'cuda:0'`, `'cuda:1'`, etc.) and expand `--learner-device` to accept any valid `cuda:<idx>`. Add `'world_device'` to `operational` in `one_hop_cli_v383.py:145`.
   - In `v380_neighbor82_schema.py:116-118`, replace the CPU-only rejection with format validation (`cpu` or `cuda[:<idx>]`) and export `parsed['world_device'] = raw['world_device']` when present.
6. **In `scripts/gpu/one_hop_checkpoint_v383.py:60`**:
   - Save `cuda_rng` whenever `model.device.type == 'cuda' or 'cuda' in wdev`.

---

### 2.2 `D5-02` — Host-Device Sync Storm (~95–110 Syncs/Step + Up to 8,192 Syncs on Terminal Steps)

#### Complete Live-Code Sync Inventory (Per Vector Step)
| Location | Line(s) | Exact Sync Call(s) | Syncs / Step |
|---|---|---|---|
| `train_one_hop_power_v365.py` | 254–256 | `world.buffers[k].numpy().copy()` (`battery`, `battery_comp`, `positions`) | **3** |
| `network_peer_observation_v339.py` & `v347.py` | 48, 79 | `bool(torch.isfinite(...).all())` × 2 (called twice: `obs` & `next_obs`) | **4** |
| `train_joint_radio_v345.py` | 36 | `bool(torch.isfinite(power).all())` × 2–3 (called twice: `obs` & `next_obs`) | **4–6** |
| `hybrid_matd3_v344.py` (`act`) | 107, 110, 113 (×6), 180 | 9 separate `bool(...all()/any())` syncs | **9** |
| `train_one_hop_power_v365.py` | 301–323 | `.to('cpu')`, `bool(allowed...)`, 4× `int(...sum())`, `.cpu()` ×2, 3× `bool(...any())` | **11** |
| `one_hop_world_v365.py` | 166, 168 | `set_ack_power_v392`: 2× `bool(...all())` | **2** |
| `data_power_world_v343.py` & `hello_telemetry_world_v339.py` | 67, 69, 79, 81, 88, 89; 34, 35 | 6× `bool(...all())` + **2 duplicate** `bool(...all())` on `hello_power_w` | **8** |
| `train_one_hop_power_v365.py` | 332 | `n['overflow'].numpy()`, `step_blocked.numpy()` | **2** |
| `one_hop_energy_ledger_v386.py` | 67, 80 | 2× `torch.stack(...).cpu().tolist()` | **2** |
| `one_hop_metrics_v387.py` | 9, 11–12 | `bool(mask.any())` + 4× `float/int(...)` | **5** |
| `one_hop_energy_stats_v388.py` | 25, 39 | 2× `.sum().item()` | **2** |
| `hello_data_experiment_v338.py` (`_fresh_stats`) | 55 | 13× `world.network.data[k].numpy()` (`COUNTERS`) | **13** |
| `train_one_hop_power_v365.py` | 374, 378 | 7× `.numpy()` (`stats_peer` + 6 `previous` keys) | **7** |
| `train_joint_radio_v345.py` (`_reward_from_novel_gcs_evidence_v362`) | 95–96 | 2× `bool(...all()/any())` | **2** |
| `train_one_hop_power_v365.py` | 392, 400, 413–415, 447–449 | 7× `float(...sum())` | **7** |
| `one_hop_replay_v383.py` (`add_batch`) | 27, 29 | 6× `.to(device='cpu')` + 6× `bool(torch.isfinite().all())` | **12** |
| `hybrid_matd3_v344.py` (`update`) | 201–227, 261, 268, 280 | ~20× `bool(...all()/any())` + 6× `isfinite(loss)` + 6× `float(loss)` + 6× `any()` **per update** | **~32 × U** |
| `train_one_hop_power_v365.py` | 437–439, 450 | 4× `.numpy()` (`hello_tx_airtime_us`, `data_tx_airtime_us`, `tx_airtime`, `overflow`) | **4** |
| `one_hop_episode_metrics_v383.py` | 22–33 | 2× `.numpy()` + **8 × (# done envs) `.numpy()` inside `for e in np.flatnonzero(done):`** | **2 + 8·N_done** |
| `train_one_hop_power_v365.py` (on `done.any()`) | 456, 461–463 | `bool(done.any())` + 20× `.numpy()` re-snapshot | **1 + 20 (on done)** |

#### Exact Surgical Fixes
1. **Fix the catastrophic `O(N_done)` sync loop in `scripts/gpu/one_hop_episode_metrics_v383.py:22-33`**:
   - Maintain per-env running `returns` as a `torch.float64` (CPU) or `torch.float32` (on `world_dev`) tensor.
   - Check `done_t = wp.to_torch(b['done']).bool()`; only if `done_t.any()` is True, index ONLY the completed rows on-device (`idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)`) and transfer a single stacked `(K, 8)` tensor to CPU:
     ```python
     # On-device reduction for completed worlds only: 1 transfer instead of 8 * N_done!
     if bool(done_t.any()):
         idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)
         packed = torch.stack((
             idx.to(torch.int64),
             wp.to_torch(b['episode_id']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['episode_step']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['truth']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
             wp.to_torch(b['gcs_tp']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
             wp.to_torch(b['gcs_fp_ever']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
             wp.to_torch(b['termination_reason']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['terminated']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['truncated']).index_select(0, idx).to(torch.int64),
         ), dim=1).cpu().tolist()
     ```
2. **Eliminate per-step `.numpy()` state snapshots in `train_one_hop_power_v365.py`**:
   - Replace lines 254–256 with on-device `.clone()`:
     ```python
     battery_pre = wp.to_torch(world.buffers['battery']).clone()
     battery_comp_pre = wp.to_torch(world.buffers['battery_comp']).clone()
     pos_pre = wp.to_torch(world.buffers['positions'])[:, :, :2].clone()
     ```
   - Replace `_counters(world)` / `_fresh_stats(world, counters)` / `peer_counter` / `previous` (lines 187–192, 373–383, 461–464) with an on-device `torch.int64` tensor dictionary (`_counters_device(world)` using `wp.to_torch(world.network.data[k]).to(torch.int64).clone()`), computing deltas on-device and checking monotonicity in ONE stacked boolean reduction (`torch.stack([(d < 0).any() for d in deltas.values()]).any()`).
   - Accumulate all scalar sums (`sum_fields` counts, airtimes, energies, rewards, power sums, distances, active counts) in on-device GPU 0-D tensors during the loop and call `.cpu().tolist()` **once** at checkpoint/end-of-run!
3. **Coalesce guard predicates into single GPU→CPU transfers**:
   - In `data_power_world_v343.py:67-90`: stack all 6 checks into ONE `guards = torch.stack([...]).cpu().tolist()` (6 syncs -> 1 sync), and pass `_skip_hello_validation=True` to `step_hello_power` (eliminating the 2 duplicate syncs in `hello_telemetry_world_v339.py:34-36`).
   - In `one_hop_energy_ledger_v386.py:60-80`: fuse the `guards` sync (line 67) and `scalars` sync (line 80) or keep `scalars` on-device as tensors and return them without `.cpu().tolist()` until end-of-run (2 syncs -> 1 guard sync).
   - In `hybrid_matd3_v344.py`:
     - In `_as_obs` (lines 107–115): replace the 6-iteration `for u in range(N): if bool(mask[:,u,u+1].any()):` loop with a vectorized diagonal check `self_mask = mask[:, torch.arange(N, device=o.device), torch.arange(1, N+1, device=o.device)].any()` and stack all 3 checks into 1 sync.
     - In `_validated` (lines 201–228): stack all ~14 boolean checks into 1 `torch.stack([...]).cpu().tolist()` sync.
     - In `update` (lines 258–282): compute `active_any = (o[:, :, 9] > 0.5).any(dim=0).cpu().tolist()` ONCE before the actor loop instead of 6 syncs inside the loop; accumulate `critic_loss_sum` / `actor_loss_sum` as GPU tensors and `.item()` once at the end.
4. **Device-resident Replay Buffer option in `uav_network/algorithms/core/one_hop_replay_v383.py`**:
   - Add `device: str = 'cpu'` parameter to `JointTensorReplayV383.__init__`. On Kaggle T4 (16 GB VRAM), a 500k-transition FP32 replay buffer for `obs_dim=90` is `500_000 * (6*90*2 + 6*4 + 6*8 + 2) * 4 B ≈ 2.31 GB` — easily fits in T4 VRAM (leaving >13 GB for Warp + MATD3)! Storing replay on `learner_dev` eliminates all 6× `.to('cpu')` on `add_batch` and all 6× H2D copies on `sample`!

---

### 2.3 `D1-03` — `device != 'cpu'` Guard in `mission_v80.py:122` (V330 Moving PHY)

#### Live-Code Findings
- `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:122-123`:
  ```python
  if self.source_dynamic_phy_v330 and self.device != "cpu":
      raise ValueError("V330 moving PHY has no validated CUDA event-time path")
  ```
- **Production impact**: Neighbor82 (`neighbor82_v377=True`) explicitly forbids `source_dynamic_phy_v330=True` (`mission_v80.py:72-76`). Thus `D1-03` does **not** block Neighbor82 CUDA training once `D5-01` is fixed.
- **V330 kernel CUDA safety audit (`phy_motion_v330.py:35-118`)**:
  - `predict_rf_pose_clamped_v396` (lines 35–53): launched with `(envs, n.radio_n)`; each thread `(e, u)` writes exclusively to `rf[e, u, 0..2]`. Zero data races.
  - `capture_predicted_hello_v330` (lines 56–74): launched with `(envs, n.radio_n)`; each thread `(e, tx)` writes exclusively to `state.route_xyz[e, tx, 0..2]` and `state.hello_offer_pose[e, tx, 0..3]`. Zero data races.
  - `apply_source_snapshot_policy_v330` (lines 78–117): launched with `(envs, n.radio_n, n.radio_n)`; each thread `(e, tx, rx)` writes exclusively to `(e, tx, rx)` slices of `state.gain`, `last_time`, `last_episode`, `last_tx`, `last_rx`. Zero data races.
  - `mission_v80.py:237`: `wp.copy(self._v330_events_start, n.data['event_count'])` is device-to-device on `self.device`.

#### Exact Surgical Fix
- Keep `source_dynamic_phy_v330` disabled by default for Neighbor82.
- If V330 moving PHY ablation is run on CUDA, allow `self.device` to be CUDA once validated by a T4 CPU-vs-CUDA parity test (comparing `state.gain`, `event_count`, and `pdr_gcs_received` over 10 steps on `envs=4`), gated by an explicit `allow_v330_cuda_experimental: bool = False` flag (default `False` until T4 parity passes, then remove the guard at `mission_v80.py:122`).

---

### 2.4 `D5-11` — Per-Step `os.environ` Reads in `mission_v80.py` & `data_power_world_v343.py` and Manifest Drift

#### Exact Live Defects Found
1. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:306-330`**: Reads and parses `UAV_V215_DISK_MODE`, `UAV_V215_DISK_PENALTY_WEIGHT`, `UAV_V215_DISK_PENALTY_SQUARED`, and `UAV_V218_ACCEL_MODE` from `os.environ` on **every single `step()` call**.
2. **`scripts/gpu/data_power_world_v343.py:27-53`** (`_preflight_v80_motion_flags`): Duplicates the exact same 4 `os.environ` reads on **every single `step_radio_power()` call** (so 8 `os.environ.get()` calls + float/int parses per step!).
3. **`scripts/gpu/effective_runtime_manifest_v378.py:77-80`**: Reads `os.environ.get(k, '0')` at the **end** of training instead of reading the world's initialized configuration — so if an environment variable changed mid-run or between resume invocations, the manifest misreports what actually ran.

#### Exact Surgical Fix
1. Add a helper `_resolve_motion_ablation_env(zhang_force_action: bool) -> dict` in `mission_v80.py`, call it **once** in `WarpParallelMissionV80.__init__()` (after `super().__init__(params)`), and store the frozen tuple/dict on `self._motion_ablation_v80` (`disk_mode`, `disk_weight`, `disk_squared`, `accel_mode`, plus raw string dict for manifest).
2. In `mission_v80.py:306-330`: unpack `disk_mode, disk_weight, squared_text, accel_mode` directly from `self._motion_ablation_v80` (zero `os.environ` reads in `step()`).
3. In `data_power_world_v343.py:27-53`: replace `_preflight_v80_motion_flags()` body with a no-op / assertion that `self._motion_ablation_v80` is already validated (or validate once in `__init__`).
4. In `effective_runtime_manifest_v378.py:77-80`: read `dict(world._motion_ablation_v80['env_snapshot'])` instead of calling `os.environ.get(...)` at run end, and include `motion_ablation_env` in `one_hop_checkpoint_v383.py:training_contract()` so resume rejects mismatched env flags.

---

### 2.5 `D5-17` — Mode-2 ACK Sidecar `full_step_reserve_j` Upper Bound & Init Ordering

#### Exact Live Defects Found
1. **`scripts/gpu/one_hop_world_v365.py:148-153`**:
   ```python
   def _configure_before_initial_reset(self) -> None:
       super()._configure_before_initial_reset()
       params=self.params
       if self._learned_ack_power_v392:
           self.network.dims.ack_power_control_v392=1
   ```
   `super()._configure_before_initial_reset()` invokes `WarpParallelMissionV80._configure_before_initial_reset()` (`mission_v80.py:189-212`), which checks `self.network.dims.ack_power_control_v392 != 0` on line 196 **before** `OneHopWorldV365` sets it to `1`! (Currently masked only because `learned_ack_power_v392` requires `hello_power_control_v337=True`, which already sets `maximum_rf_w = 0.5`).
2. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:201-203`**:
   ```python
   ack_streams=min(max(0,self.network.radio_n-1),SOURCE_PHY_ACK_CAP)
   extra_ack_w=(ack_streams*max_tx_dc_w if self.network.dims.route_mode==2 else 0.0)
   radio_bound_w=base_radio_w+extra_ack_w
   ```
   Proof check against `radio_energy_v383.py:25-50` and `source_overlap_v383.py:80-87`:
   - `tx_union_airtime_us_v388` (`union_s`) accumulates `dt` whenever main TX OR any of the `SOURCE_PHY_ACK_CAP` sidecar ACK slots is active (`source_overlap_v383.py:80-87`).
   - Thus `main_tx_s <= union_s`, `ack_s <= SOURCE_PHY_ACK_CAP * union_s`, and `listen <= rx_w * (dt_s - union_s)`.
   - Total radio energy satisfies:
     $$E_{\text{radio}} \le (1 + N_{\text{ack}}) P_{\text{tx,max}} \, t_{\text{union}} + P_{\text{rx}} (dt - t_{\text{union}}) \le dt \cdot \max\!\big(P_{\text{rx}},\, (1 + N_{\text{ack}}) P_{\text{tx,max}}\big).$$
   - Using `ack_streams = SOURCE_PHY_ACK_CAP` unconditionally (instead of `min(radio_n - 1, SOURCE_PHY_ACK_CAP)`) guarantees `radio_bound_w = max(max_tx_dc_w, rx_w) + SOURCE_PHY_ACK_CAP * max_tx_dc_w >= max(rx_w, (1 + SOURCE_PHY_ACK_CAP) * max_tx_dc_w)` for **every** possible schedule, independent of frame duration or `n_radio` (for 7 radios, this adds only `2 * 1.4 W * 1 s = 2.8 J` to a ~300 J reserve, <1%).

#### Exact Surgical Fixes
1. In `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:201`:
   ```python
   ack_streams = SOURCE_PHY_ACK_CAP
   extra_ack_w = (ack_streams * max_tx_dc_w if self.network.dims.route_mode == 2 else 0.0)
   ```
2. In `scripts/gpu/one_hop_world_v365.py:148-153`: set `self.network.dims.ack_power_control_v392 = 1` **before** calling `super()._configure_before_initial_reset()` so `mission_v80.py:196` always observes the true flag.
3. Add a CUDA adversarial unit test on T4 that saturates all `SOURCE_PHY_ACK_CAP=8` sidecar slots + main TX at `0.5 W` + `radio_rx_power_w=0.25 W` with battery initialized to `full_step_reserve_j` and asserts `battery_post >= 0.0` and `overflow == 0`.

---

### 2.6 `D4-02` & `D4-08` — MAC Event Barriers & 1 µs Direct-ACK Poll (CUDA Parity Gate)

#### Live-Code Findings
- **`D4-02`**: `events_v67.py:234-247` + `event_phases_v395.py:28-218` already implement the 6-barrier phase separation (`_barrier1_finish_tx_v395` → `_barrier2_listen_polls_v395` → `_barrier3_timers_v395` → `_barrier3_ack_timeouts_v395` → `_prepare_starts_v93` → `_barrier5_start_tx_v395` → `_arm_idle_v67`). `_prepare_starts_v93` (`events_v67.py:108-122`) includes both `ST_SIFS` and `ST_BACKOFF` in `ready_mask` before any TX starts. Each Warp thread owns one entire environment `e`, so there are zero cross-radio GPU thread races.
- **`D4-08`**: `event_queue_v383.py:363-366` (`_v316_start_source_direct_ack`) already schedules `s.source_listen_poll_due[e, listener] = s.now[e] + 1` in `route_mode == 2` rather than immediately forcing `ST_IDLE`.
- **Action Required on Kaggle 2×T4**: Run a targeted CUDA-vs-CPU parity & stress gate (1) comparing CPU vs `cuda:0` traces over 50 steps (`envs=8`, Neighbor82) for exact `event_count`, `tx_airtime`, `pdr_gcs_received`, and `source_direct_ack_phy_ok` parity, and (2) running randomized radio-ID permutations + simultaneous main-TX / multi-sidecar-ACK microsecond collisions on CUDA. No invasive MAC rewrite is needed unless the T4 gate exposes a divergence.

---

## 3. Recommended Implementation Order for Kaggle 2×T4 Readiness

1. **Patch `D5-01` + `D5-11` + `D5-17`** (unblocks `world_device='cuda:0'` / `learner_device='cuda:0'` or `'cuda:1'`, freezes `os.environ` at init, hardens Mode-2 ACK energy reserve).
2. **Patch `D5-02`** (eliminates the ~100 syncs/step and the 8,192-sync terminal-step cliff; adds on-device `JointTensorReplayV383(device=learner_dev)`).
3. **Run T4 GPU Verification Gates (`D4-02`, `D4-08`, `D1-03`, `D2-18` CRN parity, `D5-17` adversarial ACK test)** on real Kaggle T4 hardware before launching full multi-seed training.
