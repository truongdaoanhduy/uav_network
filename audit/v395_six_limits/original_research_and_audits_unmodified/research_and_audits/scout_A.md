# Group 1B — Code & Open-Issues Scout A Diagnosis & Fix Blueprint (`work_v394_v3`)

**Target Workspace**: `/working_dir/c_1576c711e877ab7e/work_v394_v3/`  
**Scope**: Live-code diagnosis and surgical Python/CPU/CUDA fix blueprints for every remaining open code issue across Track 1/D5, Track 2 (`PARTIAL_CPU_VERIFIED_OPEN`), Track 3 (`T3-LIMIT-03/04/05/06/10`), and the 13-cell Kaggle 2×T4 notebook.

---

## 1. `T3-LIMIT-10` — V386 UQ8.8 `eta=0` Test Failure

### Evidence
- Failure log: `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log:5-225` (`1 failed, 164 passed, 12 skipped`, stopping on `-x`).
- Failing test: `tests/test_v386_w5_uq88_count_reward.py:8-18`:
  ```python
  w = make_radio_energy_world_v345(envs=1, enabled=True, idle_power_w=.2, rx_power_w=.25)
  w = RadioListenWorldV345(replace(w.params, static_raw_count=False, zhang_max_fusion_v364=False))
  s = w.network.state
  wp.to_torch(s.ledger_pos)[0,0,0,78] = 256
  wp.to_torch(s.ledger_neg)[0,0,0,78] = 0
  wp.to_torch(s.ledger_gen)[0,0,0,78] = 1
  apply_zhang_reward_v288(w)
  assert int(w.buffers['v288_discoveries'].numpy()[0]) == 0
  assert float(w.buffers['v288_discovery_bonus'].numpy()[0]) == 0.0
  assert 0. < float(w.buffers['v288_cognitive_bonus'].numpy()[0]) < 30.0
  ```
- Production guard hit: `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:190-191`:
  ```python
  if not self.static_raw_count and self.ds_aoi_eta == 0.0:
      raise ValueError("UQ8.8 mode requires positive ds_aoi_eta; use raw counts when eta=0")
  ```

### Root Cause (Two Coupled Issues)
1. **Primary failure (D2-19 parameter contract)**: `make_radio_energy_world_v345` builds from `make_world_params` whose frozen production YAML sets `ds_aoi_eta: 0.0` and `static_evidence_mode: raw_u16_count`. In Domain 2 (`D2-19`), `mission_v79_parameters.py:190-191` intentionally banned `(static_raw_count=False, ds_aoi_eta=0.0)` because UQ8.8 fixed-point saturates at `255.996` without exponential decay; this guard is locked by `tests/test_v394_domain2_fixes.py:14-15`. The legacy V386 test flipped `static_raw_count=False` without supplying a positive `ds_aoi_eta`.
2. **Latent secondary failure (D5 C3 blackout contract)**: Even after passing `ds_aoi_eta=0.02`, `GPUWorldV80Params.enforce_xue_blackout_c3_v395` defaults to `True` (`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:33`). When `enforce_c3 != 0`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:63-64` fuses the **GCS ledger (`receiver=6`)** via `_fuse_uq88_v364(net, e, 6, c, t, ...)`. The old test writes `256` into **UAV 0's ledger (`[0, 0, 0, 78]`)** instead of GCS (`[0, 6, 0, 78]`), which would yield `v288_cognitive_bonus == 0.0` and fail line 18 (`assert 0. < cognitive_bonus < 30.0`).

### Surgical Fix
- **Do NOT weaken `mission_v79_parameters.py:190-191`** (D2-19 guard is production-critical).
- Update `tests/test_v386_w5_uq88_count_reward.py`:
  1. Pass `ds_aoi_eta=0.02` in `replace(w.params, static_raw_count=False, zhang_max_fusion_v364=False, ds_aoi_eta=0.02)`.
  2. Write the UQ8.8 single-evidence sample (`256`) into the **GCS** ledger (`receiver=6`), consistent with D5 C3 (`enforce_xue_blackout_c3_v395=True`):
     ```python
     wp.to_torch(s.ledger_pos)[0, 6, 0, 78] = 256
     wp.to_torch(s.ledger_neg)[0, 6, 0, 78] = 0
     wp.to_torch(s.ledger_gen)[0, 6, 0, 78] = 0
     ```
     At fresh init (`episode_step[0] == 0`), `age = max(0.0, 0 - 0) = 0.0`, `exp(-0.02 * 0) = 1.0`, `plus = 256 / 256 = 1.0`, `m(T) = 0.80 < confirm_th (0.95)`, `m(U) = 0.20`, so `discoveries == 0`, `discovery_bonus == 0.0`, and `cognitive_bonus = OMEGA1_V288 * 0.80 = 16.0 ∈ (0, 30)` (whereas misinterpreting `256` as 256 observations would trigger discovery).
  3. Optionally add a second assertion or test case with `enforce_xue_blackout_c3_v395=False` writing `[0, 0, 0, 78]` to verify both code paths (`mission_v288.py:64` and `mission_v288.py:75-78`) decode UQ8.8 as `1/256`.

---

## 2. `T3-LIMIT-06`, `T3-LIMIT-05`, and `T3-LIMIT-04`

### 2A. `T3-LIMIT-06` — Exact Checkpoint Resume (`fast_train_eval_2xt4.py`, `gpu_ring_replay_1m_fp32.py`, `one_hop_world_v365.py`)

#### Current Code Diagnosis
- `baselines_clean/gpu_ring_replay_1m_fp32.py:417-450` **already has** strict `state_dict()` / `load_state_dict()` (schema `V395_T3_FP32_REPLAY`, validates dims, tensor names, dtypes, shapes, and `t_ptr == steps % time_capacity`).
- `baselines_clean/matd3_benchmarl_fp32.py:815-836` and `masac_benchmarl_fp32.py:686-707` **already have** `save()` / `load()` covering model weights, target networks, `ZeroDriftMaskedAdamFP32`, `BranchlessMaskedAdamFP32`, and `update_steps`.
- **What is missing**:
  1. `baselines_clean/fast_train_eval_2xt4.py:997-1010` writes ONLY `agent.save(model_file)` and sets `replay_not_saved=True, world_not_saved=True, exact_resume_supported=False`. There is no `--resume-from` CLI flag, no periodic checkpointing (`--checkpoint-interval`), and no loop restoration (`start_step`, `total_updates`, `obs`, RNG states).
  2. `scripts/gpu/one_hop_world_v365.py` (and `WarpOneHopZeroSyncAdapter` at `fast_train_eval_2xt4.py:246-471`) has **no `state_dict()` / `load_state_dict()`** to serialize/restore:
     - All `wp.array` entries in `world.buffers` (positions, velocities, battery, `battery_comp`, `episode_id`, `episode_step`, `truth`, `v288_*`, `gcs_min_u_v387`, `gcs_info_last_ep_v387`, `gcs_info_last_step_v387`, etc.)
     - Static/scene geometry buffers if randomized per episode (`world.build_wp`, `world.blackout_wp`, etc.)
     - All `wp.array` entries in `world.network.data` (MAC queues `q_*`, event heap, `now`, `ledger_pos/neg/gen`, `route_*`, `hello_rx_at_us`, `pdr_*`, `stats_*`, `overflow`, power settings, etc.)
     - Adapter state: `prior_hello`, `prior_data`, `prior_ack`, `_prev_retry`, plus the current rollout `obs`.
     - RNG states: Python `random.getstate()`, NumPy `np.random.get_state()`, PyTorch CPU `torch.get_rng_state()`, CUDA `torch.cuda.get_rng_state(device)` (when on CUDA), and `SyntheticNeighbor82Env._gen.get_state()` (for self-test).

#### Surgical Fix Blueprint
1. **`scripts/gpu/one_hop_world_v365.py`**: Add `export_state_dict()` and `load_state_dict(state)` on `OneHopWorldV365`:
   - Export `{k: wp.to_torch(v).detach().cpu().clone() for k, v in self.buffers.items() if isinstance(v, wp.array)}` and `{k: wp.to_torch(v).detach().cpu().clone() for k, v in self.network.data.items() if isinstance(v, wp.array)}` plus `build_wp` / `blackout_wp` (if `wp.array`) and `schema='V395_ONEHOP_WORLD_STATE'`, `envs`, `horizon`, `seed`, `learned_ack_power_v392`.
   - On `load_state_dict(state)`: fail closed on schema/envs/key/shape/dtype mismatch, then `wp.copy(dst, wp.from_torch(src.to(device=target_torch_dev).contiguous()))` for every array inside the active stream.
2. **`baselines_clean/fast_train_eval_2xt4.py`**:
   - Add `state_dict()` / `load_state_dict()` on both `WarpOneHopZeroSyncAdapter` (wrapping `world.export_state_dict()` + `prior_hello/data/ack` + `_prev_retry`) and `SyntheticNeighbor82Env` (`_pos/_vel/_battery/_step_count/_overflow/_gen.get_state()`).
   - Add CLI flags: `--save-full-checkpoint` (opt-in or default when `--checkpoint-dir` is set), `--resume-from <path>`, `--checkpoint-interval <int>` (optional periodic save).
   - Save bundle directory or `.pt` pair:
     - `policy_optimizer.pt` (lightweight, always saved for inference/eval)
     - `full_session.pt` (optional when `--save-full-checkpoint`: `replay.state_dict()`, `env.state_dict()`, `obs.cpu()`, `step`, `total_updates`, `torch_rng`, `cuda_rng`, `py_rng`, `np_rng`) — note that 1M replay is ~2.19 GiB on disk, so gate full-replay dump behind `--save-full-checkpoint` (and warn on Kaggle `/kaggle/working` 20 GiB disk quota).
   - Update manifest schema to `V395_TRACK3_EXACT_RESUME` with `exact_resume_supported=True` when full session is saved, and add a CPU unit test verifying **bit-exact trajectory parity** between an uninterrupted 10-step run and a 5-step + save + reload + 5-step run on both `SyntheticNeighbor82Env` and `OneHopWorldV365`!

---

### 2B. `T3-LIMIT-05` — Boundary Ring `F=32768` Overflow & Resampling Telemetry (`gpu_ring_replay_1m_fp32.py`, `fast_train_eval_2xt4.py`)

#### Current Code Diagnosis
- In `baselines_clean/gpu_ring_replay_1m_fp32.py:359-373`:
  - `overwritten = (bid >= 0) & (bid < min_valid_wid)` is computed BEFORE resampling, then resampled `self.resample_passes` (default 3) times, and finally `valid_mask = ~overwritten` is returned.
  - **Gap**: Zero telemetry is tracked! Neither `GpuRingReplayFP32` nor `fast_train_eval_2xt4.py` records:
    1. How many boundary transitions were ever written (`_boundary_ptr`) vs `boundary_capacity` (`F=32768`) — i.e., **whether boundary ring wraparound/churn has occurred** (`_boundary_ptr > boundary_capacity`).
    2. **Pre-resample overwritten hit rate** (fraction of sampled slots hitting an evicted boundary on draw 0).
    3. **Post-resample invalid rate** (`(~valid_mask).float().mean()`), i.e., samples dropped from critic/actor loss masking.
    4. **Live boundary occupancy** in the current `[0, valid_time_steps)` window vs `F`.
  - Worse, `fast_train_eval_2xt4.py:908-947` never logs `valid_mask` invalid counts or boundary ring utilization, so a silent high-churn regime on T4 would go completely unnoticed.

#### Surgical Fix Blueprint
1. **`baselines_clean/gpu_ring_replay_1m_fp32.py`**:
   - Add 3 device-resident FP32/int64 scalar accumulators (allocated once in `__init__`, zeroed in `reset()`, included in `state_dict()`):
     - `_stat_samples_drawn` (`int64` scalar)
     - `_stat_pre_resample_overwritten` (`int64` scalar)
     - `_stat_post_resample_invalid` (`int64` scalar)
   - In `sample()` (0 host syncs, pure device ops):
     ```python
     self._stat_samples_drawn.add_(batch_size)
     self._stat_pre_resample_overwritten.add_(overwritten.sum(dtype=torch.int64))
     # ... after resample loop ...
     self._stat_post_resample_invalid.add_((~valid_mask).sum(dtype=torch.int64))
     ```
   - Add `boundary_telemetry_tensors() -> torch.Tensor` returning a 4-element device tensor `[boundary_ptr, samples_drawn, pre_resample_overwritten, post_resample_invalid]` (so the trainer can bundle it into its **single** periodic `.cpu().tolist()` log sync with zero extra syncs!), plus `reset_telemetry()` and `boundary_telemetry() -> dict` for checkpoint manifests.
   - Expose `--boundary-capacity` CLI arg in `fast_train_eval_2xt4.py` (default `32768`, configurable e.g. `65536` if churn is observed; +141 MiB for `F=65536`).
2. **`baselines_clean/fast_train_eval_2xt4.py`**:
   - Bundle `replay.boundary_telemetry_tensors()` into the existing periodic log `torch.stack(...).cpu().tolist()` at line 925, print `b_ptr=... b_pre_ovf=...% b_inv=...%`, and persist final boundary telemetry in `RunSummary` and checkpoint manifest.
   - Add a fail-closed warning (or configurable `--max-boundary-invalid-rate`) if post-resample invalid rate exceeds threshold (e.g., `1%`).

---

### 2C. `T3-LIMIT-04` — Held-Out Terminal Matured-PDR with Real Actor Policy (`evaluate_terminal_pdr_v394.py`, `fast_train_eval_2xt4.py`)

#### Current Code Diagnosis
- `scripts/gpu/evaluate_terminal_pdr_v394.py:20-103` is strictly a **controlled stationary hover protocol** (`xy=0`, `dst=7` for `offer_steps`, then `dst=0` for the silent tail). It explicitly labels itself `scope: 'full episode, stationary deterministic traffic; NOT held-out MATD3 policy'`.
- `baselines_clean/fast_train_eval_2xt4.py:594-658` (`evaluate_vectorized`) runs the real learned actor (`agent_act(agent, obs, deterministic=True)`), but:
  1. It only tracks `eval_return`, `eval_ep_len`, `eval_alive_uavs`, `eval_gcs_tx` (raw action count `disc == 7`, NOT MAC offered/delivered packets!), and `eval_term_rate`.
  2. It calls `eval_env.step()` which triggers **`world.auto_reset_gpu()` BEFORE any PDR snapshot is taken**, destroying per-episode `pdr_gcs_offered`, `pdr_gcs_received`, and `pdr_seq_v308` cohort tables on any episode that finishes before `horizon`!
  3. It has no traffic-free TTL drain tail (`>= 12s`) or pre-reset per-world `accumulate_neighbor82_completed_v387` / `neighbor82_snapshot_before_reset_v388` accounting.

#### Surgical Fix Blueprint
1. **Add `evaluate_policy_terminal_pdr_v395(...)`** (in `scripts/gpu/evaluate_terminal_pdr_v394.py` or a dedicated `scripts/gpu/evaluate_policy_terminal_pdr_v395.py` + CLI `--checkpoint <policy_optimizer.pt>`):
   - Loads a real `CanonicalMATD3FP32` or `CanonicalMASACFP32` checkpoint (`algo`, `share_param`, `obs_dim`, `cont_dim`, `disc_dim` read from `ckpt['config']`).
   - Instantiates `OneHopWorldV365` via `WarpOneHopZeroSyncAdapter` (with **auto-reset disabled** during held-out terminal evaluation, or stepping `world.step_radio_power` directly without `auto_reset_gpu()` so completed episodes stay frozen at their terminal state until the single end-of-episode snapshot!).
   - Supports **two explicit, non-conflated evaluation protocols**:
     - **Protocol A (Full-Episode Natural Policy PDR)**: Policy runs deterministically (`deterministic=True`) for the full `horizon` (default 1000s) on held-out seeds (`seed + 10_000`); at each world's terminal step (or `t = horizon - 1`), `accumulate_neighbor82_completed_v387` and `neighbor82_snapshot_before_reset_v388` record `completed_pdr_percent`, `matured_valid_pdr_percent_v393`, `unmatured_episodes`, `censored_unreceived_at_reset`, `gcs_offered`, `gcs_received`, `mean_e2e_delay_ms`, `eval_return_mean`, and `radio_power_max_w`.
     - **Protocol B (Policy + Traffic-Free TTL Tail)**: Policy runs deterministically for `offer_steps <= horizon - 12` (e.g., `988` of `1000` steps), then for the last `12` steps `disc` is forced to `SILENT (0)` while flight/radio kernels continue (or hover), guaranteeing all in-flight GCS cohorts mature past TTL so `matured_valid_pdr_percent_v393` is non-`None` and uncensored!
   - Keeps **zero per-step host syncs** inside the rollout loop (accumulating `overflow_any` and `ep_return` on device, doing a single batched snapshot at episode end).
   - Wire an optional `--eval-terminal-pdr` hook at the end of `fast_train_eval_2xt4.py` (and a dedicated cell in the Kaggle notebook) to emit `policy_terminal_pdr.json` with `protocol: 'V395_REAL_POLICY_HELD_OUT_TERMINAL_PDR'`, `matd3_training_tested: True` (or `masac`).

---

## 3. `T3-LIMIT-03` (Remaining D5-02 Syncs) & Track 2 `PARTIAL_CPU_VERIFIED_OPEN`

### 3A. `T3-LIMIT-03` — Remaining D5-02 Host Syncs (Both Legacy AND Canonical Hot Path!)

#### Finding 1 — Legacy Trainer (`audit/track1/NUMPY_READBACKS_NEW.log`: 131 `.numpy()` calls / 2 steps = 65.5/step)
`audit/track1/measure_hotpath_numpy_v395.py` profiles the legacy `scripts/gpu/train_one_hop_power_v365.py`:
- `scripts/gpu/hello_data_experiment_v338.py:55` (`_counters(world)`): **39 calls** (loops `world.network.data[key].numpy()` per step).
- `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:44,48,75,79,80,81`: **38 calls** (per-step production PDR readback).
- `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:33-52`: **13 calls** (per-step GCS cohort readback).
- `scripts/gpu/train_one_hop_power_v365.py:196,197,266-270,347,390,394,453-455,466`: **41 calls** (`stats_peer.numpy()`, `hello_tx_airtime_us.numpy()`, `data_tx_airtime_us.numpy()`, `float(mission.sum())`, plus `decompose_step_energy_v386` at `one_hop_energy_ledger_v386.py:67,80` doing 2× `.cpu().tolist()`).
- **Verdict**: Legacy `train_one_hop_power_v365.py` is superseded by `baselines_clean/fast_train_eval_2xt4.py` for GPU training. If legacy CPU/GPU smoke parity is needed, gate `_counters` / `metrics_v312` / `metrics_v313` / `decompose_step_energy_v386` behind a `log_interval` or `end_of_run` flag rather than calling every tick.

#### Finding 2 — **CRITICAL UNDETECTED BUG: 12–15 Hidden Unconditional CUDA→CPU Syncs Per Step Inside Canonical `WarpOneHopZeroSyncAdapter`**
Static audit of the canonical Track 3 hot path (`baselines_clean/fast_train_eval_2xt4.py:333-471`) revealed **4–5 unconditional `bool(torch.isfinite(...).all())` host syncs inside EVERY `_read_obs()` call**, and `_step_impl()` calls `_read_obs()` **3 times per step** (lines 381, 441, 457) = **12 blocking GPU→CPU syncs/step** (15 with `learned_ack_power_v392=True`):

| # | Exact File & Line | Blocking Call | Calls / Step | Surgical Fix |
|---|---|---|---|---|
| 1 | `scripts/gpu/network_peer_observation_v339.py:48` | `if not bool(torch.isfinite(decoded).all()):` | 3× | Add `strict: bool = True` parameter; skip on CUDA when `strict=False` (fold finiteness into `acc_invalid` device tensor). |
| 2 | `scripts/gpu/network_peer_observation_v347.py:79` | `if not bool(torch.isfinite(peers).all()):` | 3× | Add `strict: bool = True` parameter; forward to `network_actor85_from_world_v339(..., strict=strict)`. |
| 3 | `scripts/gpu/train_joint_radio_v345.py:36` | `if not bool(torch.isfinite(power).all()):` inside `_normalize_prior_power_v385` | 6× (9× w/ ACK) | Add `strict: bool = True` parameter; forward from `_obs95(..., strict=strict)` and `hop_observation95_v365(..., strict=strict)`. |
| 4 | `baselines_clean/fast_train_eval_2xt4.py:381` | Redundant `obs_pre = self._read_obs()` only to extract `alive` | 1 full `_read_obs()` wasted | Read `alive = wp.to_torch(self.world.network.data['radio_alive'])[:, :self.num_agents] != 0` directly (eliminates 33% of obs kernel launches & syncs). |
| 5 | `scripts/gpu/one_hop_world_v365.py:220-222` & `train_joint_radio_v345.py:46` | `_obs95` launches `recipient_mask_v341` + `.clone()`, immediately overwritten by `hop_mask_v365` | 2× wasted Warp launches | Add `include_mask: bool = True` to `_obs95` so `hop_observation95_v365` skips `recipient_mask_v341` and writes `hop_mask_v365` directly. |
| 6 | `baselines_clean/fast_train_eval_2xt4.py:402,414-416` | Per-step `inspect.signature(self.world.step_radio_power)` and repeated local `from scripts.gpu... import ...` | 1× Python overhead/step | Cache `_step_accepts_strict` and imported functions once in `WarpOneHopZeroSyncAdapter.__init__`. |

Also add a **strict zero-sync regression test** (`tests/test_v395_zero_sync_hotpath.py`) that monkeypatches `wp.array.numpy`, `torch.Tensor.item`, `torch.Tensor.tolist`, `torch.Tensor.cpu`, and `torch.Tensor.__bool__` during `WarpOneHopZeroSyncAdapter.step(..., strict_host_checks=False)` (even on CPU with `strict=False` forced) and asserts **exactly 0 host syncs per step**!

---

### 3B. Track 2 `PARTIAL_CPU_VERIFIED_OPEN` (9 Items from `audit/track2/TRACK2_31_STATUS_AFTER_CPU.json`)

| ID | Summary of `unresolved_reason` | Fixable in Python/CPU Code Now? | Concrete Actionable Fix Blueprint |
|---|---|---|---|
| **T2-03** | Fixed-head actor MLP still outputs unused raw logits for fixed RF coordinates (zero grad) instead of pruning output dim; legacy 2/3D cores unchanged; GPU unmeasured. | **YES (canonical)** | In `_MATD3Actor` / `_MASACActor` (`matd3_benchmarl_fp32.py`, `masac_benchmarl_fp32.py`), optionally size continuous output head to `learned_cont_dim = sum(adapter.learned_cont_mask)` and scatter into `cont_dim` via precomputed index buffers (keeping full-head default for checkpoint backward compatibility, or gating via `prune_fixed_heads: bool = True`). Legacy cores stay frozen for historical comparison. |
| **T2-06** | `ZeroDriftMaskedAdamFP32` uses per-parameter Python loop (no fused CUDA kernel); Warp/World CUDA sync/throughput unprofiled. | **PARTIAL (optimize now, profile on T4)** | Vectorize `ZeroDriftMaskedAdamFP32.step()` using `torch._foreach_*` ops (or fused Triton/CUDA `torch.compile`-friendly tensor lists) to cut kernel launch count by ~6× per step on T4; fix the 12–15 hidden `_read_obs()` syncs above; add CUDA sync profiler gate in Kaggle notebook. |
| **T2-07** | Legacy `benchmarl_matd3_reference.py` still unmasked/hardcoded 6×95; canonical GPU benchmark unmeasured. | **NO (legacy frozen) / GPU-gated** | Canonical `CanonicalMATD3FP32` + `ZeroDriftMaskedAdamFP32` already solves alive-masking and zero momentum drift on 6×90/91. Legacy `benchmarl_matd3_reference.py` is kept untouched as historical reference; add deprecation warning banner if desired. |
| **T2-12** | Exact discrete `K`-enumeration hybrid SAC option not yet implemented; CUDA speed/parity vs upstream unmeasured. | **YES (optional mode)** | Add `discrete_critic_mode: Literal["st_gumbel", "exact_enum"] = "st_gumbel"` to `MASACConfig` (`masac_benchmarl_fp32.py`): when `"exact_enum"` and `share_critic=True`, evaluate masked valid-route expectation `sum_k pi_d(k) Q(s, a_c, e_k)` over `K=8` (masked by `valid_disc`) so researchers can ablate ST-Gumbel vs exact categorical expectation. |
| **T2-15** | Legacy `matd3/learner.py` & `masac/learner.py` still repeat actor forwards; `ZeroDriftMaskedAdamFP32` Python per-param ops unmeasured on CUDA. | **YES (canonical optimizer)** | Same `_foreach_*` vectorization of `ZeroDriftMaskedAdamFP32` as T2-06. Canonical `matd3_benchmarl_fp32.py` / `masac_benchmarl_fp32.py` already do single actor forward and per-agent dim-0 gradient clipping (`_clip_grad_norm_batched_or_global`). |
| **T2-19** | Canonical `matd3_benchmarl_fp32.py:802-805` updates `target_critic` inside `if update_steps % policy_delay == 0` using `critic_mask`, which is right when `policy_delay` fires, **but** if `actor_mask` is all-False on a delayed step, `target_critic` still tracks `critic` while `target_actor` freezes — wait: what if `critic_mask` was True on step `k` (odd) and False on step `k+1` (even, delayed)? Then `target_critic` skips EMA even though `critic` updated on step `k`! | **YES (surgical bugfix!)** | Track a device-resident boolean accumulator `self._critic_updated_since_target |= critic_mask` across steps `1..policy_delay`; on `update_steps % policy_delay == 0`, pass `self._critic_updated_since_target` as the `active` mask to `_foreach_polyak_update(self._target_critic_params, ...)` and zero it afterward! Add a CPU unit test covering odd-step valid critic update + even-step all-invalid replay batch (`valid_mask=False`) to prove `target_critic` still updates while `target_actor` does not drift. |
| **T2-26** | Legacy `core/replay.py` and `core/precision.py` untouched; real GPU VRAM/perf unmeasured. | **GPU-gated (canonical done)** | Canonical `GpuRingReplayFP32` + `configure_strict_fp32()` already replaces both. Real T4 VRAM/throughput will be measured in Kaggle notebook preflight + Mode A run. |
| **T2-27** | Same as T2-12: exact `K`-enumeration hybrid SAC option not implemented; BenchMARL exact distribution parity unverified. | **YES (paired with T2-12)** | Resolved simultaneously by the optional `discrete_critic_mode="exact_enum"` mode in `CanonicalMASACFP32` + CPU mathematical oracle test comparing ST-Gumbel vs exact enumeration on small `B, N, K`. |
| **T2-29** | Legacy `train_one_hop_power_v365.py` stays CPU; new CUDA pipeline never ran on real GPU; zero-sync unproven. | **PARTIAL (fix syncs now, run on T4)** | Fix the 12–15 hidden `_read_obs()` syncs in `WarpOneHopZeroSyncAdapter` (Section 3A) + add `test_v395_zero_sync_hotpath.py`; full GPU verification runs in the upgraded Kaggle 2×T4 notebook. |

---

## 4. Kaggle Notebook Audit & Unified End-to-End Upgrade Blueprint

### Location & Current State
- `kaggle_notebooks/` currently contains **only** `README_V206_IMPORT_TO_KAGGLE.md` (no `.ipynb` file).
- The actual 13-cell Track 3 notebook is at **`notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb`** (13 cells: 7 markdown + 6 code):
  - **Cell 02**: Hardcodes glob `V394_TRACK3_KAGGLE_2XT4_FP32_FULL_SOURCE_*.zip` (will **FAIL** if the user attaches `V394_ALL_TRACKS_FULL_CODE_*.zip` or a new V395 unified release ZIP!).
  - **Cell 04**: `pip install -r requirements.txt`.
  - **Cell 06**: Verifies 2× Tesla T4 GPUs, `wp.is_cuda_available()`, disables TF32.
  - **Cell 08**: Runs only 4 Track 3 CPU test files + `t4_fp32_memory_preflight_v395` on `cuda:0` and `cuda:1`.
  - **Cell 10**: Runs `audit/track1/kaggle_2xt4_parity_gate_v395.py --device cuda:0 --expected-gpus 2 --steps 3 --envs 2`.
  - **Cell 12**: Runs Mode A `dual_seed` for **MATD3 only** (`--outer-steps 200`, `--checkpoint-dir /kaggle/working/v394_track3_models`).
  - **Cell 13**: Markdown notes only — **no executable cells** for MASAC, zero-sync profiling, held-out real-policy terminal matured-PDR (`T3-LIMIT-04`), exact checkpoint resume verification (`T3-LIMIT-06`), boundary ring telemetry check (`T3-LIMIT-05`), or evidence packaging.

### Upgrade Blueprint for Unified End-to-End Kaggle 2×T4 Notebook (Place/Sync in Both `notebooks/` and `kaggle_notebooks/`)
1. **Cell 02 (Flexible Archive Discovery + SHA/Git Verification)**: Support `V394_*.zip` / `V395_*.zip` (or explicit `ARCHIVE_GLOB` override) with CRC check + `RELEASE_METADATA.json` logging.
2. **Cell 08 (Expanded Pre-Flight Gate)**:
   - Include fixed `tests/test_v386_w5_uq88_count_reward.py` (`T3-LIMIT-10`), new `tests/test_v395_zero_sync_hotpath.py` (`T3-LIMIT-03`), new exact-resume test (`T3-LIMIT-06`), new boundary-telemetry test (`T3-LIMIT-05`), and new MATD3 `T2-19` target-critic test alongside existing Track 3 tests.
   - Keep `t4_fp32_memory_preflight_v395` on `cuda:0` and `cuda:1`.
3. **Cell 10 (Enhanced CUDA Parity + Live GPU Zero-Sync & VRAM Audit)**:
   - Run `kaggle_2xt4_parity_gate_v395.py` on `cuda:0` (and quick smoke on `cuda:1`).
   - Add a **5-step live CUDA `WarpOneHopZeroSyncAdapter` zero-sync + peak VRAM probe** (`torch.cuda.max_memory_allocated()`, `torch.cuda.mem_get_info()`, and `cudaStreamSynchronize` / `.cpu()` hook count = 0 inside step loop) to close `T3-LIMIT-02` and `T3-LIMIT-03` on hardware.
4. **Cell 12 (Mode A — MATD3 Dual-Seed FP32 with Boundary Telemetry & Full Checkpoint Option)**:
   - Pass `--boundary-capacity 32768` (logging `b_ptr`, `b_pre_ovf`, `b_inv`), `--save-full-checkpoint` (or policy+optimizer + 1-cycle exact-resume smoke check), and capture live `env_sps`, peak VRAM, and GPU utilization (`nvidia-smi` snapshot).
5. **New Cell 14 (Mode A — MASAC Dual-Seed FP32)**:
   - Dedicated executable cell running `--algo masac` into `/kaggle/working/v395_models_masac` (separate directory, never mixing MATD3/MASAC checkpoints).
6. **New Cell 16 (Held-Out Real-Policy Terminal Matured-PDR — `T3-LIMIT-04`)**:
   - Runs `evaluate_policy_terminal_pdr_v395` on both MATD3 and MASAC saved checkpoints on `cuda:0` (both Protocol A natural full-episode and Protocol B traffic-free 12s TTL tail), writing JSON evidence to `/kaggle/working/v395_evidence/policy_terminal_pdr_*.json`.
7. **New Cell 18 (Exact Resume Verification + Evidence Bundle Export)**:
   - Runs a short 10-step exact-resume check (`--resume-from`) on `cuda:0` to verify `T3-LIMIT-06` on real CUDA, then zips all JSON logs, parity outputs, VRAM traces, and checkpoints into `/kaggle/working/V395_KAGGLE_2XT4_EVIDENCE_BUNDLE.zip` for download.

---

## 5. Priority Execution Order (What Can Be Coded & CPU-Verified Immediately)

1. **P0 — `T3-LIMIT-10`** (`tests/test_v386_w5_uq88_count_reward.py`): 5-line surgical fix → turns `SECONDARY_WIDE_CPU` from `164 pass / 1 fail` to `165 pass / 0 fail`.
2. **P0 — `T3-LIMIT-03` Hidden Hot-Path Syncs** (`network_peer_observation_v339.py`, `network_peer_observation_v347.py`, `train_joint_radio_v345.py`, `one_hop_world_v365.py`, `fast_train_eval_2xt4.py`): Eliminates **12–15 hidden blocking GPU→CPU syncs/step** + 33% redundant obs kernels + wasted `recipient_mask_v341` launch in `WarpOneHopZeroSyncAdapter`.
3. **P0 — `T3-LIMIT-04`** (`evaluate_terminal_pdr_v394.py` / `evaluate_policy_terminal_pdr_v395.py`): Implements real-actor held-out terminal matured-PDR (natural + 12s TTL tail).
4. **P1 — `T3-LIMIT-05`** (`gpu_ring_replay_1m_fp32.py`, `fast_train_eval_2xt4.py`): Zero-sync device counters for boundary ring occupancy, pre-resample overwrite rate, and post-resample invalid rate.
5. **P1 — `T3-LIMIT-06`** (`one_hop_world_v365.py`, `fast_train_eval_2xt4.py`): Full World + Replay + Adapter + RNG `state_dict()`/`load_state_dict()` + `--resume-from` + bit-exact resume test.
6. **P1 — Track 2 Code Gaps** (`T2-19` delayed critic target mask accumulator in `matd3_benchmarl_fp32.py`; `T2-06/T2-15` `_foreach_*` vectorization in `zero_drift_adam_fp32.py`; `T2-03` optional fixed-head output pruning; `T2-12/T2-27` optional `exact_enum` discrete critic in `masac_benchmarl_fp32.py`).
7. **P1 — Unified Kaggle 2×T4 Notebook** (`notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb` & `kaggle_notebooks/`): Upgrade from 13 cells to unified end-to-end verification + MATD3/MASAC training + held-out policy terminal PDR + evidence bundle export.
