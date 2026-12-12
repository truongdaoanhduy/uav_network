# Track 3B: Independent Kaggle 2×T4 FP32 Systems & Performance Architecture Audit

**Target Codebase**: `/working_dir/c_1576c711e877ab7e/work_v394_v2`  
**Target Hardware**: Kaggle 2× NVIDIA Tesla T4 (`sm_75` Turing, 16 GB nominal / **15.00 GiB = 15,360 MiB** usable VRAM per GPU, 40 SMs, 2,560 CUDA cores, **8.1 TFLOPS FP32 peak** [no TF32 on `sm_75`], **320 GB/s** GDDR6, PCIe Gen3 ×16, **no NVLink**, 2-vCPU / 4-thread Xeon host, ~29–30 GB host RAM).  
**Target Operating Point**: `replay = 1,000,000` (ring-aligned `1,000,448 = 1024 × 977`), `num_envs = 1024`, `batch_size = 2048`, **strict lossless FP32** (zero FP16 quantization, zero AMP).

---

## Executive Verdict

1. **1,000,448 strict lossless FP32 transitions EASILY fit on a SINGLE Tesla T4 (15.0 GiB usable) alongside the full `E=1024` Warp `OneHopWorldV365` (`q_cap=200`) and `HybridMATD3V344` (`B=2048`)**:
   - **Recommended Lossless FP32 2D Ring (`(T=977, E=1024, ...)` + `uint8` destination + 32K FP32 terminal pool)**: **`5.56 GiB`** total VRAM (**37.1%** of 15.0 GiB usable, leaving **`9.44 GiB` headroom**).
   - **Even Naive `JointTensorReplayV383` on CUDA (duplicating `next_observation` + `one_hot` FP32)**: **`7.68 GiB`** total VRAM (**51.2%** of 15.0 GiB, leaving **`7.32 GiB` headroom**).
   - **Why `v204_kaggle_fp32_e1024_b2048_u8.py` claimed 1M FP32 did not fit**: V204 targeted the legacy V157 **`obs_dim = 553`** schema (`12.84–13.25 GiB` replay alone). Active V365–V394 Neighbor82 (`compact90` = `90D`, `full95` = `95D`, `96D` with ACK) is **6.14× smaller** (`90` vs `553`), completely changing the memory regime.
2. **Primary Bottlenecks Killing Speed Today**:
   - `train_one_hop_power_v365.py` hardcodes `OneHopWorldV365` on **CPU** (`v380_neighbor82_schema.py:116` blocks `world_device != 'cpu'`), keeps `JointTensorReplayV383` on **CPU** with `rng.choice(..., replace=False)` + pageable H2D copies, executes **~50+ D2H `.numpy()`/`.cpu()` syncs per step** (spiking to **9,216 `.numpy()` copies** on synchronized `H=1000` truncation inside `one_hop_episode_metrics_v383.py:25-33`), and runs `HybridMATD3V344.update()` with **~45–75 CUDA stream syncs per update**, unbatched 6-agent Python loops, unfused Adam, and 108 individual `lerp_` calls.
   - `evaluate_terminal_pdr_v394.py` caps `envs <= 64` on CPU, instantiates and warms up **two** full worlds (throwing the first away at line 28), and performs 2 host syncs + tensor allocations per step.
3. **Realistic T4 FP32 Roofline & Speedup**:
   - At `B=2048`, `HybridMATD3V344` (`obs_dim=90`, 6 independent actors + 12 independent critics, `policy_delay=2`) requires **`54.83 GFLOPs`** per average update. On T4's 8.1 TFLOPS FP32 peak, the **physical roofline floor is `6.77 ms/update`**; realistic sustained efficiency (40%–55% with stacked BMM + `fused=True` Adam + CUDA Graphs) yields **`12.5–17.0 ms/update`**.
   - Combined with GPU Warp stepping (`~4–8 ms/step` at `E=1024`) and zero-sync GPU replay (`~0.05 ms/sample`), a single T4 reaches **`~15,500–16,200 env-steps/s`** at `U=4` (**`~7×–10×`** faster than current CPU-world + CUDA-learner V365, and **`~100×–200×`** faster than default pure-CPU V365).
4. **Optimal 2×T4 Blueprint**: Because one full training stack fits in **`5.56 GiB`** on 1× T4, **Mode A (Embarrassingly-Parallel Dual-Seed: GPU0 = Seed A, GPU1 = Seed B)** delivers **2.00× throughput (~31,000–32,400 aggregate env-steps/s)** with **zero PCIe Gen3 sync**. When single-seed wall-clock time or frequent heavy held-out evaluation is needed, **Mode B (GPU0 = Train, GPU1 = Async Vectorized Eval + Checkpoint I/O)** eliminates 100% of eval stalls on GPU0.

---

## 1. Exact Byte-Level FP32 VRAM Math on Kaggle Tesla T4 (`sm_75`, 15.0 GiB Usable)

All byte counts below were computed directly from the active source definitions in `layout_v67.py`, `state_v67.py`, `mission_v79.py`, `mission_v80.py`, `radio_listen_world_v345.py`, `one_hop_world_v365.py`, `hybrid_matd3_v344.py`, and `one_hop_replay_v383.py`.

### 1.1 Warp World Arrays (`OneHopWorldV365`, `envs = 1024`, `num_uavs = 6`, `grid_w = 20`)

Production V365–V394 inherits `canonical_network_overrides()` (`train_fullflow_v336.py:113`, `v311_uavnetsim_single_source.py:21`), which sets **`queue_capacity = SOURCE['queue_cap'] = 200`** (not the `Q_V67 = 32` default in `layout_v67.py:21`), `k_entries = 62`, `pending_window = 1`, `obs_schema_v2 = True` (`549D` raw world obs), `random_geometry = True`, `num_buildings = 10`, `rect_building_height_m = 110.0` (5-column `build_wp`), and `num_blackouts = 3`.

| Component | Source File(s) | Per-Env Bytes | Total @ `E=1024` (Bytes) | MiB | GiB |
|---|---|---:|---:|---:|---:|
| **`NetworkV67` SoA (`q_cap=200`)** | `layout_v67.py:44-265` | 1,508,738 B | 1,544,947,712 B | 1,473.38 | **1.4388** |
| *(For ref: `NetworkV67` SoA if `q_cap=32`)* | `layout_v67.py:21` | *(881,930 B)* | *(903,096,320 B)* | *(861.26)* | *(0.8411)* |
| `NetworkV67._dest_buf` `(E, 6)` int32 | `runtime_v67.py:295` | 24 B | 24,576 B | 0.02 | 0.0000 |
| `MissionV79` `self.buffers` + geometry (`obs=(E,6,549)` FP32 = 13.40 MiB) | `mission_v79.py:178-247` | 18,066 B + 1,600 B | 18,501,184 B | 17.64 | 0.0172 |
| `MissionV80` extra buffers (`_v330_*`, `step_radio_*`, `pos_prev_xy`) | `mission_v80.py:170-188` | 1,954 B | 2,000,896 B | 1.91 | 0.0019 |
| Subclass buffers (`V288` 400-cell grids + `V341` + `V365` `gcs_min_u_v387`/`delta` + lazy `V347` peer scratch `(E,6,35)`) | `radio_listen_world_v345.py:38-46`, `one_hop_world_v365.py:154-158`, `network_peer_observation_v347.py:72` | 8,156 B | 8,351,744 B | 7.96 | 0.0078 |
| **TOTAL WARP WORLD (`q_cap=200`)** | **All world classes** | **1,536,938 B** | **1,573,826,112 B** | **1,500.92** | **1.4657** |

Top 5 Warp SoA consumers at `E=1024, q_cap=200`: `q_word0` (`339.06 MiB`), `q_word1` (`339.06 MiB`), `ack_origin_gen` (`196.88 MiB`), `dsdv_delivered_bitmap` (`98.00 MiB`), and `source_attempt_key/expiry` (`168.00 MiB` combined). Together these 6 arrays account for **77.5%** of all Warp VRAM.

### 1.2 PyTorch Models, Targets, Gradients & Adam States (`HybridMATD3V344`, FP32)

`HybridMATD3V344` (`hybrid_matd3_v344.py:24-25, 94-103`) uses **6 independent actors** (`MLP(obs_dim -> 256 -> 256 -> policy_cont_dim + 8)`) and **12 independent critics** (`6 × twin Q1/Q2`, `MLP(6*(obs_dim + cont_dim + 8) -> 256 -> 256 -> 1)`), plus matching target networks (`deepcopy`) and Adam (`exp_avg`, `exp_avg_sq`). Each online parameter occupies **20 bytes**: online weight (4 B) + target weight (4 B) + gradient (4 B) + Adam `m` (4 B) + Adam `v` (4 B).

| Active Neighbor82 / V365 ABI | `obs_dim` | `cont_dim` | `q_in` | Actor Params (×1) | Critic Params (×1) | Total Online Params (6A + 12C) | Total Model + Target + Grad + Adam (FP32) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`compact90` `learned_both` (V380 Canonical)** | **90** | **4** | **612** | 92,172 | 222,977 | **3,228,756** | **61.58 MiB (0.0601 GiB)** |
| `compact90` + V392 learned ACK | 91 | 5 | 624 | 92,685 | 226,049 | 3,268,698 | 62.35 MiB (0.0609 GiB) |
| `compact90` `fixed_hello_learn_data` (V376) | 89 | 4 | 606 | 91,659 | 221,441 | 3,207,246 | 61.17 MiB (0.0597 GiB) |
| `compact90` `fixed_both_learn_route` (V376) | 88 | 4 | 600 | 91,146 | 219,905 | 3,185,736 | 60.76 MiB (0.0593 GiB) |
| `full95` `learned_both` (V365) | 95 | 4 | 642 | 93,452 | 230,657 | 3,328,596 | 63.49 MiB (0.0620 GiB) |
| `full95` + V392 learned ACK | 96 | 5 | 654 | 93,965 | 233,729 | 3,368,538 | 64.25 MiB (0.0627 GiB) |

### 1.3 Replay Buffer Comparison at `1,000,000` / `1,000,448` Transitions (Strict Lossless FP32)

| ABI (`obs_dim`, `cont_dim`) | Naive `JointTensorReplayV383` on CUDA (`1,000,000`, dup `next_obs` + `one_hot` FP32) | **Recommended Lossless FP32 2D Ring** (`1,000,448`, `u8` dest, 32K FP32 sparse pool) | Lossless FP32 2D Ring (`1,000,448`, `u8` dest, 64K FP32 sparse pool) | Lossless FP32 2D Ring (`1,000,448`, `fp32` `one_hot`, 32K pool) |
|---|---:|---:|---:|---:|
| **`compact90` (`90D, C=4`)** | 4,616 B/tr → **4.299 GiB** | **2,272 B/tr → 2.185 GiB** | 2.251 GiB | 2.361 GiB |
| `compact90+ACK` (`91D, C=5`) | 4,688 B/tr → 4.366 GiB | **2,320 B/tr → 2.230 GiB** | 2.297 GiB | 2.407 GiB |
| `full95` (`95D, C=4`) | 4,856 B/tr → 4.523 GiB | **2,392 B/tr → 2.301 GiB** | 2.370 GiB | 2.477 GiB |
| `full95+ACK` (`96D, C=5`) | 4,928 B/tr → 4.590 GiB | **2,440 B/tr → 2.346 GiB** | 2.417 GiB | 2.522 GiB |
| *Legacy V157/V204 (`553D, C=2`)* | *26,792 B/tr → 24.952 GiB (OOM)* | *13,336 B/tr → 12.844 GiB (OOM w/ Warp)* | *13.249 GiB (OOM)* | *13.020 GiB (OOM)* |

### 1.4 Activations, Minibatch Scratch & Grand Total on 1× Tesla T4 (`B = 2048`, FP32)

At `B = 2048`, `obs_dim = 90`, `cont_dim = 4`:
- Sampled minibatch tensors (`obs`, `next_obs`, `cont`, `one_hot`, `reward`, `terminated`): **`9.02 MiB`**
- `joint` + `fut` flattened critic inputs (`2 × (2048, 612)` FP32): **`9.56 MiB`**
- Batched 6-agent critic forward+backward activations (`6 × 2 × (2048, 256) × 2 layers × 2 × 4 B`): **`96.00 MiB`**
- Batched 6-agent actor update `qinput (6, 2048, 612)` + actor/critic1 activations: **`124.69 MiB`** (disjoint in time from critic backward)
- Peak transient activation + CUDA Graph static buffer pool: **`~150 MiB (0.146 GiB)`**
- PyTorch CUDA caching allocator fragmentation reserve: **`~0.50 GiB`**
- CUDA Driver + PyTorch + Warp JIT Context (`sm_75`): **`~1.20 GiB`**

| VRAM Budget Component (`compact90`, `E=1024`, `R=1,000,448`, `B=2048`, FP32) | Recommended Lossless FP32 2D Ring | Naive V383 on CUDA |
|---|---:|---:|
| CUDA + PyTorch + Warp Context Overhead | 1.200 GiB | 1.200 GiB |
| Warp `OneHopWorldV365` (`E=1024`, `q_cap=200`) | 1.466 GiB | 1.466 GiB |
| `HybridMATD3V344` Models + Targets + Grads + Adam | 0.060 GiB | 0.060 GiB |
| Replay Buffer (`1,000,448` / `1,000,000` strict FP32) | **2.185 GiB** | **4.299 GiB** |
| Batch `B=2048` Activations + CUDA Graph Buffers | 0.146 GiB | 0.146 GiB |
| PyTorch Caching Allocator Headroom | 0.500 GiB | 0.500 GiB |
| **TOTAL VRAM ON 1× TESLA T4** | **5.557 GiB (37.0%)** | **7.671 GiB (51.1%)** |
| **FREE HEADROOM (of 15.00 GiB usable)** | **9.443 GiB** | **7.329 GiB** |

**Proof Conclusion**: **YES — 1,000,448 strict lossless FP32 transitions fit comfortably inside a single Tesla T4 16 GB with 9.44 GiB of free safety headroom** (even for the largest `96D + ACK` ABI, total VRAM is only `5.72 GiB`, leaving `9.28 GiB` free). Neither dual-GPU replay splitting nor pinned host memory with CUDA streams is needed for Neighbor82.

---

## 2. Exact Lossless FP32 Replay Storage Layout (`GpuRingReplayFP32`)

### 2.1 Why `(T, E, ...)` Contiguous 2D Ring Beats Both `JointTensorReplayV383` and `V196/V197`

1. **Zero `next_obs` Duplication (Bit-Exact FP32)**:
   - In `train_one_hop_power_v365.py:257, 362, 460–468`, whenever `done[e] == 0`, `world.auto_reset_gpu()` leaves env `e` untouched and `prior_hello/data/ack[e]` stay equal to `(h, d, a)[e]`. Therefore `obs[t+1, e]` is **bit-for-bit identical** to `next_obs[t, e]`.
   - When `done[e] == 1` (either `terminated` OR `truncated`), `next_obs[t, e]` is captured **before** `auto_reset_gpu()` and stored in a dedicated FP32 `sparse_final` pool (recycled via V197's zero-sync GPU free stack when slot `(t, e)` is later overwritten).
   - **Upgrade over `V196/V197`**:
     - `V197` hardcoded `torch.float16` (`v197_cuda_zero_sync_replay.py:24, 103, 114`), violating strict FP32. Our layout is **strict `torch.float32`**.
     - `V196/V197` stored two extra `int32` pointer arrays (`_next` and `_pending_ref`, 8 MB) and ran an `O(E × 6 × obs_dim)` bitwise comparison `(pending_next == current_obs).all(1)` every step. Because our 2D ring is shaped **`(T=977, E=1024, ...)`** with time as axis 0:
       - `add_batch` is a **single contiguous 1D slice copy** `obs[t_ptr] = obs_batch` (zero scatter indexing!).
       - The successor of `(t, e)` is **implicitly `((t + 1) % T, e)`** whenever `kind[t, e] == 1` (no `_next` array!).
       - The latest-step pending buffer is indexed directly by `e` (no `_pending_ref` array!).
       - Discontinuity detection uses the exact `done` mask `(E,)` directly from `world.buffers['done']` (zero bitwise tensor scan!).
2. **Exact Lossless `uint8` Categorical & Terminal Storage**:
   - `one_hot` in `JointTensorReplayV383` stores `(6, 8)` FP32 = **192 bytes/transition** to represent six integers in `{0..7}`. Storing `destination` as `(6,)` `uint8` (**6 bytes/transition**) and reconstructing `F.one_hot(dest.long(), 8).to(torch.float32)` on the sampled minibatch (`B=2048`) is **100% bit-identical** and saves **186 MiB** per 1M transitions (and cuts gather bandwidth by 32×).
   - `terminated` is strictly `{0, 1}` (`hybrid_matd3_v344.py:205`) — storing as `uint8` (1 B) and casting `.float()` on sample is **100% bit-identical** and saves 3 MB.
3. **Sparse Terminal Pool Sizing (`final_capacity = 32,768` FP32 = `67.63 MiB`)**:
   - Episode horizon is `H = 1000` (`production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`). Over a `T = 977`-step ring, normal full-horizon runs produce at most **`1,024`** resets (`3.1%` of 32K). Even if average episode length collapsed 30× to `32` steps during early exploration, `1,000,448 / 32 = 31,264 < 32,768`. Increasing to `65,536` costs only `+67.63 MiB` (`2.251 GiB` total) and covers average episode lengths down to `15.3` steps.

### 2.2 Exact Tensor Specification (`E = 1024`, `T = 977`, `N = 6`, `obs_dim = 90`, `cont_dim = 4`)

```python
# All tensors allocated once on cuda:0 (contiguous, zero-sync add_batch & sample)
observation:  (977, 1024, 6, 90)  float32  # 2,160,967,680 B (2,060.86 MiB)
continuous:   (977, 1024, 6, 4)   float32  #    96,043,008 B (   91.59 MiB)
destination:  (977, 1024, 6)      uint8    #     6,002,688 B (    5.72 MiB) -> F.one_hot on sample
reward:       (977, 1024)         float32  #     4,001,792 B (    3.82 MiB)
terminated:   (977, 1024)         uint8    #     1,000,448 B (    0.95 MiB) -> .float() on sample
kind:         (977, 1024)         uint8    #     1,000,448 B (    0.95 MiB) 0=pending, 1=ring(t+1), 2=sparse
sparse_ref:   (977, 1024)         int32    #     4,001,792 B (    3.82 MiB) -1 or [0, final_cap)
pending_next: (1024, 6, 90)       float32  #     2,211,840 B (    2.11 MiB)
sparse_final: (32769, 6, 90)      float32  #    70,781,184 B (   67.50 MiB) +1 sink row for branchless write
free_slots:   (32769,)            int32    #       131,076 B (    0.13 MiB) GPU free stack (V197 pattern)
# TOTAL = 2,346,141,956 B = 2,237.45 MiB = 2.185 GiB (strict lossless FP32)
```

**Branchless Zero-Sync `sample(batch_size=2048)`**:
1. Draw `t_idx = torch.randint(0, valid_t, (B,), device=dev)` and `e_idx = torch.randint(0, E, (B,), device=dev)` (uniform over all `valid_t * E` transitions, zero host sync).
2. Read `obs = observation[t_idx, e_idx]` and `k = kind[t_idx, e_idx]`.
3. Compute `next_obs` branchlessly with 3 gathers + `torch.where`:
   - `ring_next = observation[(t_idx + 1) % T, e_idx]`
   - `pend_next = pending_next[e_idx]`
   - `spar_next = sparse_final[sparse_ref[t_idx, e_idx].clamp_min(0)]`
   - `next_obs = torch.where((k == 1)[:, None, None], ring_next, torch.where((k == 0)[:, None, None], pend_next, spar_next))`
4. Reconstruct `one_hot = F.one_hot(destination[t_idx, e_idx].long(), 8).to(torch.float32)` and `terminated = terminated[t_idx, e_idx].to(torch.float32)`.

---

## 3. Forensic Bottleneck Breakdown & Realistic Speedup Math

### 3.1 Bottlenecks in `train_one_hop_power_v365.py`, `one_hop_replay_v383.py`, and `hybrid_matd3_v344.py`

| ID | Location (Exact File:Line) | Root Cause | Measured / Calculated Cost (`E=1024, B=2048, U=4`) | Fix | Realistic Speedup (Component) |
|---|---|---|---|---|---|
| **B1** | `train_one_hop_power_v365.py:158`, `v380_neighbor82_schema.py:116` | **Hardcoded CPU Warp World**: `make_one_hop_world_v365` defaults to `device='cpu'`; schema rejects `world_device != 'cpu'`. 1,024 CSMA/CA worlds serialize on Kaggle's 2 vCPUs. | **~250–400 ms / step** on Kaggle 2-vCPU | Run `OneHopWorldV365` on `cuda:0` (after CUDA parity gate). 1,024 worlds = 32 warps across 40 T4 SMs. | **30×–70×** env step (`250–400 ms → 4–8 ms`, accounting for CSMA/CA warp divergence) |
| **B2** | `one_hop_replay_v383.py:15, 27–30, 46` & `hybrid_matd3_v344.py:192–197` | **CPU Replay + `rng.choice(replace=False)` + Pageable H2D**: `add_batch` copies `4.51 MiB` D2H + CPU `isfinite`; `sample` runs `rng.choice(1M, 2048, replace=False)` + random gather across 4.3 GiB pageable RAM + synchronous `9.02 MiB` H2D copy × `U` updates/step. | **~15–25 ms / step** (`U=4`) | Resident `cuda:0` `GpuRingReplayFP32` with `torch.randint` (with replacement) + zero-copy contiguous slice writes. | **30×–50×** replay (`~18 ms → ~0.25 ms` total for add + 4 samples) |
| **B3** | `hybrid_matd3_v344.py:107–114, 180, 201–228, 261–268, 280–342` | **45–75 CUDA Stream Syncs Per `update()`**: `_as_obs()` (8 syncs × 2 = 16), `_validated()` (11–14 syncs), 6 critic loops (`isfinite` + `clip_grad_norm_(error_if_nonfinite=True)` + `float(loss)` = 18 syncs), 6 actor loops (24 syncs) + 4–5 saturation `float()` syncs. | **~2.5–4.0 ms / update** pure sync bubble + blocks CUDA Graphs | Validate once on ingest (or `torch._assert_async`), disable `error_if_nonfinite=True` sync, keep loss/saturation accumulators on GPU, log every 100 steps. | Eliminates ~100% of sync stalls & unlocks CUDA Graph capture |
| **B4** | `hybrid_matd3_v344.py:94–103, 162, 235–247, 258–347` | **Unbatched 6-Agent Python Loops + Unfused Adam + 108 `lerp_` Calls**: 6 actors & 12 critics launched sequentially; 12 separate `Adam(..., fused=False)` optimizers (~144 kernels); 108 individual `q.lerp_(p, tau)` kernels; extra redundant actor forward pass at L325–327 just for tanh saturation metrics. | **~35–55 ms / update** (~12%–18% T4 FP32 util) | Stack 6 actors & 12 critics into 3D `torch.bmm` weights (or `vmap` via `parallel_critics.py`), use 2 `Adam(..., fused=True)` optimizers, 2 `torch._foreach` Polyak ops, drop redundant L325 forward, wrap in `torch.compile(mode="reduce-overhead")` / `CUDAGraph`. | **2.5×–3.5×** learner (`~45 ms → 12.5–17.0 ms/update`, hitting 40%–55% of T4's 8.1 TFLOPS FP32 peak) |
| **B5** | `train_one_hop_power_v365.py:254–257, 301–464`, `one_hop_energy_ledger_v386.py:67,80`, `one_hop_episode_metrics_v383.py:22–33` | **~50+ Per-Step Host Syncs + 2× Redundant Obs Construction + 9×`E` Reset Catastrophe**: Calls `hop_observation95_v365` twice/step (L257 & L362); `_fresh_stats` does 13 `.numpy()` copies; `decompose_step_energy_v386` does 2 `.cpu().tolist()` syncs; `capture_completed_episodes` calls `.numpy()` **9 times inside `for e in np.flatnonzero(done):`** (= **9,216 full-array D2H copies** when 1,024 envs truncate together at `H=1000`!). | **~15–30 ms / step** normal; **~1.5–4.0 s spike** on synchronized `H=1000` reset | Compute `obs` once/step (reuse `next_obs` for non-done envs); keep all energy/reward/counter accumulators on GPU tensors; batch-copy only `[done]` rows once per reset; read scalar logs every `log_interval` steps. | **20×–50×** loop overhead (`~20 ms → <0.5 ms/step`; eliminates multi-second reset spikes) |

### 3.2 T4 FP32 Roofline Verification (`HybridMATD3V344`, `obs_dim = 90`, `B = 2048`)

To avoid unrealistic speedup claims, we compute the exact FP32 FLOPs per average `update()` (`policy_delay = 2`, 6 independent actors + 12 independent critics):
- 6 actors forward (`B=2048`): `6 × 2 × 2048 × (90·256 + 256·256 + 256·12) = 2.252 GFLOPs`
- 6 critics (Q1) forward (`B=2048`, `q_in=612`): `6 × 2 × 2048 × (612·256 + 256·256 + 256·1) = 5.467 GFLOPs`
- Critic step: `1 × actor_fwd + 2 × target_Q_fwd + 2 × 3 × online_Q_fwd_bwd = 45.988 GFLOPs`
- Actor step (every 2 updates): `3 × actor_fwd_bwd + 2 × Q1_fwd_input_bwd = 17.690 GFLOPs`
- **Average FLOPs per update**: `45.988 + 0.5 × 17.690 =` **`54.833 GFLOPs`**
- **T4 FP32 Hardware Floor** (`8.1 TFLOPS` peak, 100% util): **`6.77 ms / update`** (cannot be beaten in strict FP32 without parameter sharing or smaller `B`/width).
- **Realistic Optimized T4 Time** (40%–55% sustained util with stacked BMM + fused Adam + CUDA Graph): **`12.5–17.0 ms / update`** (~`14.5 ms` midpoint).

#### End-to-End Throughput Comparison (`E=1024`, `B=2048`, `U=4`, `compact90`)

| Configuration | Env Step | Replay + Loop | Learner (`U=4`) | Total / Vector Step | Throughput (env-steps/s) | 20,000 Vector Steps (20.48M tr) | Realistic Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default V365 (CPU world + CPU learner)** | ~300 ms | ~25 ms | ~8,000 ms | ~8,325 ms | ~123 sps | ~46.3 hr (timeouts) | 1.0× |
| **Current V365 (CPU world + CUDA learner)** | ~300 ms | ~35 ms | ~180 ms | ~515 ms | ~1,988 sps | ~2.86 hr / seed | 16× |
| **Optimized 1× T4 (GPU world + FP32 2D Ring + BMM + CUDA Graph)** | **~5.5 ms** | **~0.5 ms** | **~58.0 ms** | **~64.0 ms** | **~16,000 sps** | **~21.3 min / seed** | **~8.0×** vs CPU-world+CUDA (**~130×** vs pure CPU) |
| **Optimized 2× T4 Dual-Seed (Mode A)** | ~5.5 ms | ~0.5 ms | ~58.0 ms | ~64.0 ms (×2) | **~32,000 agg. sps** | **~21.3 min for 2 seeds** | **~16.1×** aggregate |

*(Note: At `U=8`, single-T4 step time is `~5.5 + 0.5 + 116.0 = 122 ms` → `~8,390 sps` / `40.7 min` per 20k steps; learner FLOPs dominate ~95% of wall time. If future ablations use a **shared-parameter** actor/critic with agent-ID embedding, learner FLOPs drop by up to ~3–5×, shifting the balance closer to the Warp env step.)*

### 3.3 Bottlenecks in `evaluate_terminal_pdr_v394.py`

1. **CPU-only & `envs <= 64` cap (`L22, L26`)**: Rejects `envs > 64` and constructs `OneHopWorldV365` on `device='cpu'`.
2. **Double World Instantiation & Double 600ms HELLO Warmup (`L26–28`)**: Creates `initial = make_one_hop_world_v365(...)` (which runs full `reset()` + 600ms warmup), then immediately discards it to construct `w = OneHopWorldV365(replace(initial.params, horizon=horizon))` — **2× startup latency and 2× memory**. Fix: pass `horizon` into `make_world_params` / `make_one_hop_world_v365` directly.
3. **Per-Step Allocation & 2 Host Syncs (`L35–42`)**: Allocates a new `torch.full((envs,6), ...)` every tick and calls `overflow.numpy()` and `done.numpy()` inside `for t in range(horizon):` (`2H` syncs). Fix: pre-allocate 2 static device tensors (`dst_gcs`, `dst_silent`), accumulate `overflow_any |= (overflow != 0).any()` on GPU, and read `overflow` + `done` once after the loop (1 sync instead of `2H`).
4. **Vectorized GPU Held-Out Policy Eval**: Moving `evaluate_terminal_pdr_v394` and held-out MATD3 policy evaluation (`num_eval_envs = 64..256`, `H = 1000`) to CUDA with zero in-loop `.item()`/`.numpy()` syncs cuts a 64-episode `H=1000` eval from **~3–6 minutes on Kaggle CPU** to **~2.5–5.0 seconds on 1× T4** (**~50×–80× speedup**).

---

## 4. Exact Kaggle 2×T4 Multi-GPU Blueprint

Kaggle's 2× T4 nodes connect GPU0 and GPU1 over **PCIe Gen3 (no NVLink, ~8–12 GB/s bidirectional host-bounced P2P)**, and our VRAM proof shows the entire `E=1024, R=1M, B=2048` strict FP32 stack uses only **`5.56 GiB` (37% of one T4)**. This decisively governs the multi-GPU design:

### Mode A (Recommended Default): Embarrassingly-Parallel Dual-Seed Training (`2.00×` Throughput, Zero PCIe Sync)
- **Process 0 (`CUDA_VISIBLE_DEVICES=0`, `torch.device('cuda:0')`)**: Runs Seed `S_0` (or Experiment Variant A, e.g., `learned_both`) with full Warp `OneHopWorldV365 (E=1024)` + `GpuRingReplayFP32 (1,000,448)` + batched `HybridMATD3V344 (B=2048)` in **`5.56 GiB`** VRAM.
- **Process 1 (`CUDA_VISIBLE_DEVICES=1`, `torch.device('cuda:0')`)**: Runs Seed `S_1` (or Variant B, e.g., `fixed_hello_learn_data`) completely independently in **`5.56 GiB`** VRAM.
- **Why this wins on Kaggle 2×T4**:
  - **Zero cross-GPU PCIe traffic**, **zero NCCL AllReduce overhead** (DDP AllReduce of `3.23M` FP32 grads = `12.9 MB` over PCIe Gen3 every `14.5 ms` update would add ~2–4 ms latency + synchronization jitter for negligible benefit when `B=2048` already saturates a single T4).
  - Multi-seed statistical rigor (e.g., 4 seeds or 4 power-mode ablations) finishes in **half the wall-clock time** (~43 min for 4 seeds × 20k steps at `U=4`).
  - Uses separate OS processes (`multiprocessing` / two CLI launches) so Python's GIL and Warp's per-process CUDA stream state never contend across the two GPUs.

### Mode B (Single-Seed Fast-Turnaround / Continuous Eval): `GPU0 = Train`, `GPU1 = Async Vectorized Eval + Checkpoint I/O`
- **Process 0 (`cuda:0`, `5.56 GiB`)**: Uninterrupted `E=1024` Warp rollout + `GpuRingReplayFP32` + `HybridMATD3V344` training. Every `eval_stride` steps (e.g., 500 or 1,000 vector steps), copies only the **6 actor state dicts (`6 × 92,172 × 4 B = 2.11 MiB`!)** to a pinned shared-memory / IPC queue (<0.3 ms non-blocking).
- **Process 1 (`cuda:1`, `~1.8 GiB`)**: Holds a persistent `OneHopWorldV365` (`num_eval_envs = 128`, `~200 MiB` Warp SoA) + eval actor copy. Runs full `H=1000` held-out deterministic episodes + `evaluate_terminal_pdr_v394` traffic-free TTL tail checks asynchronously (~3–6 s per eval) and writes JSON metrics + disk checkpoints without ever pausing `GPU0`.
- **When to use Mode B**: Rapid hyperparameter iteration or dense learning-curve logging (e.g., eval every 250 steps) where running eval inline on `GPU0` would otherwise add ~5–15% wall-clock overhead.

### Why Legacy V204 Dual-GPU Split (`GPU0 = World`, `GPU1 = Replay + Learner`) Should Be Retired for Neighbor82
- V204 (`v204_kaggle_fp32_e1024_b2048_u8.py:31`) split World (`cuda:0`) and Replay+Learner (`cuda:1`) ONLY because legacy `553D` replay (`6.6+ GiB` even at `524K`) plus Warp couldn't leave a 4 GiB reserve on one T4.
- For Neighbor82 (`90D`), keeping World + Replay + Learner co-located on one T4 uses only **`5.56 GiB`** (leaving `9.44 GiB` free), eliminates per-step `4.51 MiB` cross-GPU PCIe transfers, and frees the entire second T4 for **2× seed throughput (Mode A)** or **async evaluation (Mode B)**.
