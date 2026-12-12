# Track 3A: Kaggle 2× Tesla T4 FP32 Systems & Performance Architecture (`work_v394_v2`)

**Role**: Agent 3A — Independent Kaggle 2×T4 FP32 Systems & Performance Architect  
**Target Codebase**: `/working_dir/c_1576c711e877ab7e/work_v394_v2`  
**Hardware Envelope**: Kaggle 2× NVIDIA Tesla T4 (`sm_75`, Turing, 16 GB = 14.901 GiB usable VRAM per GPU, 8.1 TFLOPS FP32 peak, 320 GB/s GDDR6, PCIe Gen3 x16 ≈ 12 GB/s H2D/D2H, **no NVLink**, **no TF32**).  
**Hard Constraints**: Strict IEEE-754 **FP32** storage & compute (`torch.set_float32_matmul_precision('highest')`, no AMP/FP16/BF16), **`replay = 1,000,000`** (aligned **`1,000,448 = 1024 × 977`**), **`num_envs = 1024`**, **`batch_size = 2048`**, 100% within **16 GB (14.90 GiB) VRAM per T4**.

---

## 1. Executive Systems Finding: Why V394 Fits 1M Strict-FP32 Replay on a Single T4 (Unlike V157/V203/V204)

Prior dry-plans (`scripts/gpu/v203_kaggle_fp32_e1024_b4096_u4.py`, `v204_kaggle_fp32_e1024_b2048_u8.py`) rejected 1M FP32 replay on a single T4 (`replay_capacity` capped at `524,288` / `655,360`) because they targeted legacy **V157**, where `obs_dim = 553` (`6 × 553 × 4 B = 13,272 B/transition`, so 1M copies of `obs` alone consumed **12.36 GiB**).

In **V394 Neighbor82** (`v380_neighbor82_schema.py`, `one_hop_world_v365.py`, `compact_actor_obs_v370.py`, `local_power_obs_v376.py`, `hybrid_matd3_v344.py`), the observation space is **6.1× smaller**:
- `num_agents (N)` = **6**
- `obs_dim` = **90** (canonical V380/V394 `compact90` `learned_both`), **91** (`compact90` + V392 `ack_power_mode='learned'`), **89 / 88** (V376 fixed-radio pruned), or **95 / 96** (`full95` / `full95` + learned ACK).
- `state_dim` = $N \times \text{obs\_dim}$ = **540** (or **546** with learned ACK; **570 / 576** for `full95`) — currently constructed as `obs.flatten(1)` (`HybridMATD3V344._joint`).
- `act_dim` = `cont_dim` (**4**: `[ax, ay, P_hello, P_data]`, or **5** with learned `P_ack`) + `disc_dim` (**8**: 8-way one-hop recipient `[SILENT, UAV0..5, GCS]`).
- `alive_mask` = **derived losslessly** from `obs[..., 9] > 0.5` (`HybridMATD3V344.act` line 176, `train_one_hop_power_v365.py` line 314).
- `reward` = scalar FP32 per env `()`; `terminated` = scalar binary `{0, 1}` (bootstrapping mask); `done` = `terminated | truncated` (episode reset boundary).

**Bottom Line**: Using **lossless FP32 `(E, T)` ring-buffer deduplication + `uint8` discrete destination encoding**, a full **`1,000,448`-transition FP32 replay buffer** occupies **2.186 GiB (2.347 GB)** for `obs_dim=90, cont_dim=4` (or **2.231 GiB / 2.396 GB** for `obs_dim=91, cont_dim=5`). Combined with the entire **1024-env Warp CUDA world (0.865 GiB)**, **FP32 models + Adam + activations (0.13 GiB)**, and **CUDA/cuBLAS/Warp context (~1.2 GiB)**, total single-T4 VRAM is **~4.4–4.6 GiB out of 14.90 GiB** — leaving **>10.3 GiB free headroom** on each T4. **No CPU offloading, no PCIe prefetch, and no 2-GPU replay sharding are required.**

---

## 2. Exact Byte-Level FP32 VRAM Budget (`replay = 1,000,000` & Aligned `1,000,448`)

All binary gigabytes use $\text{GiB} = 2^{30} = 1,073,741,824\text{ B}$ and decimal gigabytes use $\text{GB} = 10^9\text{ B}$.

### 2.1 Per-Transition Exact Byte Breakdown (`N = 6`, Strict FP32)

| Tensor Field | Shape per Transition | Naive FP32 Storage | V383 Current (`one_hop_replay_v383.py`) | **V394 Lossless Ring-Dedup (`uint8` dest)** | Notes |
|---|---:|---:|---:|---:|---|
| `obs` | `(6, D)` FP32 | `24·D` B | `24·D` B | **`24·D` B** | Stored once in `(E=1024, T=977, 6, D)` |
| `next_obs` | `(6, D)` FP32 | `24·D` B | `24·D` B | **0 B** (ring) + sparse pool | Implicit `(t+1)%T` except reset steps |
| `state` | `(6·D,)` FP32 | `24·D` B | 0 B (derived) | **0 B** (`obs.flatten(1)`) | Bit-identical zero-copy view |
| `next_state` | `(6·D,)` FP32 | `24·D` B | 0 B (derived) | **0 B** (`next_obs.flatten(1)`) | Bit-identical zero-copy view |
| `continuous` | `(6, C)` FP32 | `24·C` B | `24·C` B | **`24·C` B** | `C=4` (96 B) or `C=5` (120 B) |
| `discrete` (`one_hot` vs `dest`) | `(6, 8)` FP32 vs `(6,)` uint8 | 192 B | 192 B | **6 B** (`uint8` in `[0..7]`) | **32× smaller**; `F.one_hot(d.long(), 8).float()` on batch |
| `reward` | `()` FP32 | 4 B | 4 B | **4 B** | Strict FP32 |
| `terminated` | `()` FP32 vs `uint8` | 4 B | 4 B | **1 B** (`uint8` `{0,1}`) | Cast `.float()` on sample; bit-exact |
| `done` (trunc \| term) | `()` FP32 vs `uint8` | 4 B | 0 B | **1 B** (`uint8` `{0,1}`) | Separates `terminated` vs `truncated` (FlashSAC) |
| `alive_mask` | `(6,)` FP32 vs derived | 24 B | 0 B (derived) | **0 B** (`obs[..., 9] > 0.5`) | Exact invariant enforced in `HybridMATD3V344` |
| Ring metadata (`kind`, `sparse_ref`) | `()` uint8 + int32 | 0 B | 0 B | **5 B** | `kind∈{0,1,2}` (1 B) + `sparse_ref` (4 B); no `_next`/`_pending_ref` needed in `(E,T)` layout |
| **Total per transition (`D=90, C=4`)** | — | **8,964 B** | **4,616 B** | **2,273 B** | **3.94× smaller than naive, 2.03× smaller than V383** |
| **Total per transition (`D=91, C=5`)** | — | **9,084 B** | **4,688 B** | **2,321 B** | Includes learned ACK power (V392) |

### 2.2 Total Replay VRAM Across All V394 Schemas (`R = 1,000,000` and Aligned `R = 1,000,448`)

For the lossless ring-dedup buffer, we include:
- **Sparse terminal `next_obs` pool**: `F = 32,768` slots (+1 sink row for branchless zero-sync writes) + `32,769 × 4 B` GPU free-slot stack. At `R = 1,000,448`, `F = 32,768` handles average episode lengths down to **30.5 steps** (actual V394 horizon is `1000` steps, so typical active resets in 1M transitions is `~1,000–3,000`, giving >10× safety margin).
- **Pending-next vector**: `E = 1024` slots holding the most recent step's `next_obs` before the next vector step arrives.

| V394 Schema (`N=6`) | `D` / `C` | Capacity `R` | **[A] Naive** (`obs+nobs+s+ns`) | **[B] V383 Current** (no `s/ns`, FP32 `one_hot`) | **[C1] Ring-Dedup + FP32 `one_hot`** | **[C2] Ring-Dedup + `uint8` dest (Recommended)** |
|---|---:|---:|---:|---:|---:|---:|
| **Canonical `compact90` (`learned_both`)** | 90 / 4 | 1,000,000 | 8.348 GiB (8.964 GB) | 4.299 GiB (4.616 GB) | 2.361 GiB (2.535 GB) | **2.185 GiB (2.346 GB)** |
| **Canonical `compact90` (aligned `1024×977`)** | 90 / 4 | 1,000,448 | 8.352 GiB (8.968 GB) | 4.301 GiB (4.618 GB) | 2.362 GiB (2.536 GB) | **2.186 GiB (2.347 GB)** |
| **V392 `compact90` + `learned_ack`** | 91 / 5 | 1,000,448 | 8.464 GiB (9.088 GB) | 4.368 GiB (4.690 GB) | 2.408 GiB (2.585 GB) | **2.231 GiB (2.396 GB)** |
| **V365 `full95` (`learned_both`)** | 95 / 4 | 1,000,000 | 8.795 GiB (9.444 GB) | 4.523 GiB (4.856 GB) | 2.477 GiB (2.659 GB) | **2.301 GiB (2.470 GB)** |
| **V392 `full95` + `learned_ack`** | 96 / 5 | 1,000,000 | 8.907 GiB (9.564 GB) | 4.590 GiB (4.928 GB) | 2.522 GiB (2.708 GB) | **2.346 GiB (2.519 GB)** |
| **V376 `compact90` (`fixed_hello_learn_data`)** | 89 / 4 | 1,000,000 | 8.259 GiB (8.868 GB) | 4.254 GiB (4.568 GB) | 2.338 GiB (2.510 GB) | **2.162 GiB (2.321 GB)** |
| **V376 `compact90` (`fixed_both_learn_route`)** | 88 / 4 | 1,000,000 | 8.170 GiB (8.772 GB) | 4.210 GiB (4.520 GB) | 2.315 GiB (2.486 GB) | **2.139 GiB (2.297 GB)** |

#### Optional FastTD3 `playground_mode` Privileged Critic Delta
If a future CTDE critic appends privileged global state $p_t \in \mathbb{R}^{P}$ (so $s_t = [\text{flatten}(o_t), p_t]$), store **only** $p_t$ in the same `(E, T, P)` ring + sparse terminal pool (never duplicating `obs`):
- `P = 64` (e.g., global UAV/GCS truth & battery/queue summary): **+0.246 GiB** (total replay **2.432 GiB**).
- `P = 400` (e.g., full $20 \times 20$ GCS uncertainty map `gcs_min_u_v387` in FP32): **+1.540 GiB** (total replay **3.726 GiB**).
Even with a 400D privileged map, total single-T4 VRAM stays **< 6.2 GiB** (well under 14.90 GiB).

### 2.3 Complete Single-T4 End-to-End VRAM Budget (`E = 1024`, `B = 2048`, `R = 1,000,448`, FP32)

Exact measurements from `make_shapes_v67(num_uavs=6, grid_w=20)` in `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py`, `mission_v79.py` / `mission_v80.py` / `one_hop_world_v365.py`, and `HybridMATD3V344`:

| Component | Exact Bytes (`obs=90, cont=4`) | GiB | % of 14.90 GiB T4 | Source / Notes |
|---|---:|---:|---:|---|
| **Warp Network Buffers (`NetworkBuffersV67`, `E=1024`)** | 903,096,320 B | **0.841 GiB** | 5.6% | Top 3: `ack_origin_gen` (196.9 MiB), `dsdv_delivered_bitmap` (98.0 MiB), `source_attempt_key/expiry` (168.0 MiB) |
| **Warp Mission + OneHop Buffers (`E=1024`)** | 25,804,800 B | **0.024 GiB** | 0.2% | Includes `obs` (549D scratch), `gcs_min_u_v387`, `v288_*`, `_v365_hop_mask` |
| **Lossless FP32 Ring Replay (`R=1,000,448`, C2)** | 2,347,201,540 B | **2.186 GiB** | 14.7% | `obs` (2.013 GiB) + `cont` (0.089) + `dest u8` (0.006) + `rew/term/done/meta` (0.010) + `sparse F=32768` (0.066) + `pending` (0.002) |
| **HybridMATD3V344 Params + Grads + Adam + Targets** | 64,575,120 B | **0.060 GiB** | 0.4% | 3.23M trainable (6A + 12C) × 16 B + 3.23M targets × 4 B |
| **Peak Batch Activations + Sampled Batch (`B=2048`)** | 73,043,968 B | **0.068 GiB** | 0.5% | Includes batched 6-critic forward/backward + sampled `o, no, c, one_hot` |
| **CUDA Runtime + Warp JIT + cuBLAS + CUDA Graph Pool** | ~1,288,490,188 B | **~1.200 GiB** | 8.1% | Conservative Turing CUDA context + `torch.compile` inductor workspace |
| **TOTAL SINGLE-T4 FOOTPRINT** | **~4.70 GB** | **~4.38 GiB** | **29.4%** | **~10.52 GiB free safety reserve** (exceeds V203/V204's 4.0 GiB reserve by 2.6×!) |

> **Critical Bug Found in Existing `v197_cuda_zero_sync_replay.py`**: Lines 24, 103, and 114 of `scripts/gpu/v197_cuda_zero_sync_replay.py` hardcode `dtype=torch.float16` for `_sparse`, `encoded`, and `_pending_next` even when `obs_storage_dtype='fp32'` is passed to `super().__init__`! A new V394 zero-sync FP32 ring replay must **strictly enforce `torch.float32`** throughout and use bitwise `view(torch.int32)` equality (like `v196` line 95) or direct `done` boundary routing so `+0.0` / `-0.0` / exact IEEE-754 bit patterns are never aliased.

---

## 3. Audit of Current Throughput Bottlenecks (`train_one_hop_power_v365.py` & `hybrid_matd3_v344.py`)

Running `E = 1024, B = 2048` on the current code would be **100×–300× slower than T4 hardware capability** due to four architectural bottlenecks:

1. **CPU-Locked World & CPU Replay**:
   - `v380_neighbor82_schema.py:116` explicitly rejects `world_device != 'cpu'`.
   - `JointTensorReplayV383` allocates on `device='cpu'`, runs `rng.choice(self.size, size=batch_size, replace=False)` in NumPy on CPU ($O(R)$ per sample = **~15 ms/sample at 1M**!), and copies batches over PCIe every update.
2. **>40 Forced CPU–GPU Syncs per Environment Step (`train_one_hop_power_v365.py`)**:
   - Lines 254–256 (`.numpy()` on `battery`, `battery_comp`, `positions`), lines 301–309 (`chosen.to('cpu')`, `bool(...all())`, 4× `int(...sum())`, `act.cpu()`), lines 318–323 (3× `bool(...any())`), line 332 (`overflow.numpy()`, `step_blocked.numpy()`), lines 337–361 (CPU NumPy energy ledger), lines 373–386 (10+ `.numpy()` counter diffs), lines 418–420 (`replay.add_batch` CPU copy + 6× `isfinite`), lines 428–456 (15+ `int/float` reductions + `bool(done.any())`).
3. **>60 Forced CPU–GPU Syncs per Gradient Update (`hybrid_matd3_v344.py`)**:
   - `_as_obs` (lines 107–114): **8×** `bool(...all/any())` syncs, invoked in `act()` and twice in `_validated()`.
   - `_validated` (lines 201–228): **12+×** `bool(...all/any())` syncs on every single minibatch.
   - Critic loop (`for i in range(6)`): **18×** syncs (`isfinite`, `clip_grad_norm_(..., error_if_nonfinite=True)`, `float(loss.detach())`) + 6 sequential small GEMM launches + 6 separate Adam steps.
   - Actor loop (`for i in range(6)`): **24×** syncs (`bool((o[:,i,9]>.5).any())`, `isfinite`, `clip_grad_norm_`, `float(loss)`) + 4–5× diagnostic `float(...mean())` syncs.
   - Target Polyak update (lines 343–347): Python loop launching **36 separate tiny `lerp_` kernels**.
4. **Sequential Small-Batch Evaluation (`v176_deferred_eval.py`, `evaluate_terminal_pdr_v394.py`)**:
   - `v176_deferred_eval.py` evaluates 1 checkpoint at a time on `episodes=100` (under-utilizing T4's 40 SMs) and re-initializes the Warp runtime/world per checkpoint. `evaluate_terminal_pdr_v394.py` caps `envs <= 64` on CPU.

---

## 4. Zero-Sync Warp-CUDA (`wp.to_torch`) ↔ PyTorch FP32 Training Architecture

### 4.1 Direct `(E, T)` Zero-Sync FP32 Ring Buffer (`CudaRingReplayV394`)

Instead of flat `(R, ...)` indexing with `_next` and `_pending_ref` pointer arrays (`v196`/`v197`), use FastTD3's 2D **`(E=1024, T=977)`** ring layout (`R = 1,000,448`):
- **Contiguous O(1) slice writes**: At vector step `t_ptr = step % T`, write `obs[:, t_ptr]`, `cont[:, t_ptr]`, `dest[:, t_ptr]`, `rew[:, t_ptr]`, `term[:, t_ptr]`, `done[:, t_ptr]` in one coalesced GPU write.
- **Exact O(1) zero-sync `next_obs` resolution** (zero `.nonzero()`, zero `.cpu()`, zero host sync):
  - Maintain a **1-step pending buffer** `pending_next: (E, 6, D)` FP32 and a **sparse terminal pool** `sparse_next: (F+1, 6, D)` FP32 (`F = 32,768`, row `F` is a dummy sink row) with a GPU-resident free stack (`free_slots: (F+1,) int32`, `free_count`, `fresh_count`).
  - **Eviction-first recycling**: Before overwriting column `t_ptr`, release any `sparse_ref[:, t_ptr] >= 0` back onto `free_slots` using branchless `cumsum` + `torch.where(..., sink=F)` (fixing `v197`'s FP16 hardcoding to strict FP32).
  - **Previous-step finalization**: On `step > 0`, compare `pending_next` vs new `obs` bitwise (`view(torch.int32)`) — or use `prev_done` directly (when `prev_done[e] == 0`, `next_obs[e, prev_t]` is **guaranteed bit-identical** to `obs[e, t_ptr]`, verified in debug mode!). For reset envs (`broken = prev_done | ~bit_equal`), scatter `pending_next` into `sparse_next[slots]` via branchless `torch.where(broken, slots, F)`, setting `kind[:, prev_t] = torch.where(broken, 2, 1)`.
  - **Branchless Sampling (`B = 2048`)**: Sample `e = torch.randint(0, E, (B,))`, `t = torch.randint(0, valid_T, (B,))` on GPU (with replacement; at `R=1M, B=2048`, collision rate is `0.10%` and sampling takes **<0.05 ms** vs ~15 ms for NumPy `replace=False`).
    - `obs_b = obs[e, t]`
    - `ring_next = obs[e, (t + 1) % T]`
    - `pend_next = pending_next[e]`
    - `spar_next = sparse_next[sparse_ref[e, t].clamp_min(0)]`
    - `k = kind[e, t][:, None, None]`
    - `next_obs_b = torch.where(k == 1, ring_next, torch.where(k == 0, pend_next, spar_next))`
    - `one_hot_b = F.one_hot(dest[e, t].long(), 8).to(torch.float32)` (lossless, saves 186 B/transition = 178 MiB).
    - `state_b = obs_b.flatten(1)`, `next_state_b = next_obs_b.flatten(1)` (zero-copy view).
    - `alive_b = obs_b[..., 9] > 0.5` (derived on-the-fly).

### 4.2 Zero-Sync Warp ↔ PyTorch Rollout Loop

1. **Same CUDA Device & Shared Stream**: Initialize `OneHopWorldV365(..., device='cuda:0')` and `HybridMATD3V394(..., device='cuda:0')` on the **same CUDA stream** (`wp.stream_from_torch(torch.cuda.current_stream())`). All `wp.to_torch(...)` and `wp.from_torch(...)` calls are **zero-copy device pointer wraps** (0 bytes copied over PCIe).
2. **GPU-Resident Observation, Mask, Energy & Reward Composition**:
   - Move `hop_observation95_v365`, `compact_peer_distance_v370`, `prune_fixed_radio_obs_v376`, `decompose_step_energy_v386`, `gcs_information_gain_v387`, and `compose_information_reward_v393` to pure PyTorch CUDA / Warp kernels operating on `wp.to_torch(world.buffers[...])` with **zero `.numpy()` calls**.
   - **Pre-reset capture**: Capture `next_obs`, `reward`, `terminated`, `done` directly on GPU **before** `world.auto_reset_gpu()`.
   - **Unconditional GPU Auto-Reset**: Remove `if bool(done.any()):` host branch! Call `world.auto_reset_gpu()` (or a Warp kernel that early-returns on `done[e] == 0` in 1 warp instruction) unconditionally every step — eliminates 1 forced D2H sync per step.
   - **Deferred Async Telemetry**: Accumulate all episode/energy/PDR counters in GPU FP64/INT64 accumulator tensors; sync to CPU **once every 250–1,000 vector steps** (`log_interval`) for logging and overflow checks (`torch._assert_async((overflow == 0).all(), 'mac_overflow')` in hot loop, exact check at log boundary).
   - **Zero-Sync Exploration Noise**: Per-env exploration scale / epsilon stays on GPU via `torch.where(done, new_scale, scale)` (FastTD3 pattern).

### 4.3 `sm_75` (Tesla T4) PyTorch FP32 Model & Kernel Optimizations

Tesla T4 (`sm_75`) has **40 SMs**, **2,560 FP32 CUDA cores**, **8.1 TFLOPS FP32**, and **320 GB/s** bandwidth. Our MLPs are small (`256×256`), so Python dispatch and sequential 6-agent loops are **launch-bound**, not compute-bound.

| Optimization | Mechanism | T4 (`sm_75`) Impact | Strict FP32 Safe? |
|---|---|---|---|
| **1. Batched 6-Agent `bmm` Ensemble** (replaces `for i in range(6)`) | Stack 6 independent actors into `(6, in, 256) → (6, 256, 256) → (6, 256, out)` and 12 critics (`6×2`) into `(12, q_in, 256) → ... → (12, 256, 1)` using `torch.bmm` (exact math of `--v199-independent-bmm` & `--v196-batched-critics`). | **4.5×–6× fewer GEMM launches**; raises T4 SM occupancy from ~15% to >70%. | **Yes** (strict IEEE-754 FP32) |
| **2. Single Fused Adam (`fused=True`)** | Merge 6 actor optimizers into **1** `torch.optim.Adam(..., fused=True)` and 6 critic optimizers into **1** `torch.optim.Adam(..., fused=True)`. Use `zero_grad(set_to_none=True)`. | Replaces 12 Python optimizer loops (~72 kernel launches) with **2 fused multi-tensor CUDA kernels** (~3× faster optimizer step). | **Yes** (FP32 fused AdamW/Adam supported on `sm_75` in PyTorch 2.x) |
| **3. Foreach Polyak EMA** | Replace 36-tensor `.lerp_()` loop with `torch._foreach_mul_(tgt_ps, 1.0 - tau)` + `torch._foreach_add_(tgt_ps, src_ps, alpha=tau)` (FastTD3). | **36 launches → 2 kernels** (<0.05 ms). | **Yes** |
| **4. `critic.requires_grad_(False)` during Actor Update** | Freeze stacked critic params before actor backward, re-enable after (FlashSAC). | Saves ~33% of actor-step backward FLOPs + CUDA-graph safe. | **Yes** |
| **5. `torch.compile(mode="reduce-overhead")`** | Compile `update_critic` and `update_actor` with Triton fusion + CUDA Graphs (`torch.compiler.cudagraph_mark_step_begin()`). Note: disable all `bool(...any/all())` and `error_if_nonfinite=True` inside compiled region (check `isfinite` once per `log_interval` or via `torch._assert_async`). | **2×–3× end-to-end update speedup** on T4 by eliminating Python & kernel launch overhead on 256-wide MLPs. | **Yes** (strict FP32; set `torch.set_float32_matmul_precision('highest')`) |
| **6. Inactive-Agent Gradient Masking Without Sync** | Replace `if not bool((o[:,i,9]>.5).any()): continue` (which forces a host sync!) with branchless `active_sum = active_weight.sum().clamp_min(1.0)` + `has_active = (active_weight.sum() > 0).float()`, scaling loss by `has_active` (or masked Adam update). | Eliminates 6 CUDA syncs per actor step; 100% CUDA-graph compatible. | **Yes** |

**Roofline Estimate on 1× Tesla T4 (`B = 2048`, `obs = 90`, `cont = 4`, `policy_delay = 2`)**:
- Exact FLOPs per average gradient update (all 6 independent actors + 12 independent critics): **54.84 GFLOPs** (`55.55 GFLOPs` with learned ACK).
- At ~68% FP32 GEMM efficiency on T4 (`5.5 TFLOPS` effective with batched `bmm` + CUDA graphs): **~10.0 ms per gradient update** (vs ~45–80 ms unbatched with syncs).
- At `U = 4` updates per vector step (`E = 1024`): learner = **~40 ms/step**; at `U = 8`: learner = **~80 ms/step**.
- Combined with GPU Warp world step (`E = 1024`, ~25–60 ms/step depending on Neighbor82 MAC event density): **~65–140 ms per 1024-env vector step** = **7,300–15,700 env transitions/sec per T4** (14,600–31,400 env transitions/sec across 2×T4 in parallel-seed mode)!

---

## 5. Ultra-Fast Vectorized GPU Evaluation & Testing (`E_eval = 1024`)

Replace sequential `evaluate_one()` (`episodes=100`, re-instantiating Warp per checkpoint) and CPU-only `evaluate_terminal_pdr_v394` with a **persistent GPU Vectorized Evaluator** (`OneHopWorldV365(envs=1024, device=eval_device)` — only **0.865 GiB VRAM**):

1. **Held-Out Test1000 in 1 Single Rollout**:
   - Allocate 1 persistent `E = 1024` GPU world (slots `0..999` = canonical `Test1000` seeds, slots `1000..1023` masked/ignored).
   - Run 1 deterministic 1000-step loop with `@torch.inference_mode()` + `torch.compile` batched actor (`(1024, 6, 90) → (1024, 6, cont+8)`).
   - Accumulate per-episode return, length, battery, DS coverage, GCS PDR, and matured cohorts in GPU tensors; read to CPU **once** at `t = 1000`.
   - **Wall-clock time**: 1000 steps × ~30 ms = **~30 seconds total for full Test1000** (vs ~10–30 minutes sequential).
2. **Paired Batched Val100 (10 Checkpoints Simultaneously in 1 Rollout)**:
   - Partition the `1024`-env GPU world into **10 cohorts of 100 envs** (`slots [100k : 100(k+1)]`, `k = 0..9`), initializing **all 10 cohorts with the exact same 100 validation seeds** (`val_seed + 0..99`).
   - Stack the 10 checkpoint actor weights into a single `(10, 6, ...)` tensor and run **one** batched forward pass per step across all 1000 envs!
   - **Result**: 100% **paired** Val100 selection (fixing `v193`'s unpaired limitation!) at **10× throughput** (~3 seconds per checkpoint amortized!).
3. **Zero-Sync Terminal PDR Traffic-Free Tail (`evaluate_terminal_pdr_v394`)**:
   - Run directly on the same GPU world (no `envs <= 64` CPU cap), asserting `overflow == 0` once at episode end.

---

## 6. Kaggle 2× Tesla T4 Utilization Plan: Quantitative Trade-Off Comparison

Because Kaggle's 2×T4 are connected over **PCIe Gen3 without NVLink** (~12 GB/s P2P/host-staged), and a **single T4 holds the entire 1024-env Warp world + 1,000,448 FP32 replay + models in just ~4.4 GiB (29% of VRAM)**, we compare the three multi-GPU topologies:

| Topology | GPU 0 Role | GPU 1 Role | PCIe Traffic | Scaling Efficiency | Best Use Case |
|---|---|---|---|---|---|
| **Option A: 2× Independent Parallel Seeds (RECOMMENDED DEFAULT)** | Full Seed $A$ (World + 1M FP32 Replay + Learner + Periodic GPU Eval) — **4.4 GiB** | Full Seed $B$ (World + 1M FP32 Replay + Learner + Periodic GPU Eval) — **4.4 GiB** | **0 B/step** | **~1.98×–2.00×** (linear!) | **Production MATD3/MASAC multi-seed runs & ablations** (doubles experiment throughput in Kaggle's 12h session limit; e.g., 2 seeds or 2 power modes simultaneously). |
| **Option B: GPU 0 Train + GPU 1 Async Eval** | Full World + 1M FP32 Replay + Learner — **4.4 GiB** | Persistent 1024-env Eval World (Val100 / Test1000) — **1.5 GiB** | **~2.2 MB** per eval snapshot (actor weights only, every 1000 steps) | **1.00× train + 0% eval stall** | **Single-seed rapid iteration / live dashboarding** when frequent Val100 curves are needed without pausing training. (Note: GPU 1 is idle >85% of the time if eval only runs every 1000 steps, wasting ~43% of total Kaggle GPU-hours.) |
| **Option C: Dual-GPU Split (V203/V204 World on GPU0, Learner+Replay on GPU1)** | Warp World (`E=1024`) — **1.2 GiB** | 1M FP32 Replay + Learner — **3.5 GiB** | **~5.0 MB/step** (`obs`+`next_obs`+`act`+`rew` over PCIe = ~0.5 ms/step) | **1.05×–1.25×** (only if World & Learner overlap via double-buffered CUDA streams) | **Only justified** if Warp step time ≈ Learner update time and you strictly want 1 seed as fast as possible (pipelined 1-step-stale rollout). Still leaves ~1.5× less total throughput than Option A. |
| **Option D: PyTorch DDP (AllReduce across 2×T4)** | Half-batch `B=1024`, 500k replay | Half-batch `B=1024`, 500k replay | **12.9 MB AllReduce** per update (3.23M params × 4 B) over PCIe Gen3 ≈ **2.2–3.5 ms/update** | **~1.15×–1.35×** (communication-bound on small 256-wide MLPs; 22–35% overhead!) | **NOT RECOMMENDED** on Kaggle 2×T4 (no NVLink + tiny 3.23M-param MLPs make PCIe AllReduce a severe bottleneck). |

### Recommended Kaggle 12-Hour Execution Strategy
1. **Primary Mode — Option A (2× Independent Parallel Seeds)**: Launch two completely isolated processes (`CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`), each running `E=1024, R=1,000,448 (FP32), B=2048` in ~4.4 GiB VRAM. Zero PCIe contention, **2.0× total seed/ablation throughput**, and periodic paired Val100 runs inline in **~3–4 seconds** on a dedicated 100-env (or reused 1024-env) GPU world without noticeable stall.
2. **Post-Training / Checkpoint Sweep Mode**: Use both GPUs in parallel with the **10-checkpoint Paired Batched Val100** evaluator (20 checkpoints evaluated per ~30 s wave across 2×T4) followed by 1-wave **Test1000** (~30 s) on the selected best checkpoint.
3. **Hard Gate Prerequisite**: Before running production training on CUDA, pass a **CPU vs CUDA Warp parity gate** for `OneHopWorldV365` (`v380_neighbor82_schema.py:116` currently blocks `world_device='cuda:0'` until CUDA parity is verified). Once parity is certified, flip the schema gate to allow `world_device='cuda:0'` and remove all hot-loop `.numpy()` / `bool(...any/all())` host synchronizations.
