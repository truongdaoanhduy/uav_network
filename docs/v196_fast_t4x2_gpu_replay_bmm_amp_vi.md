# V196 — Experimental fast T4×2 / CUDA1 FP16 compact replay / six batched twin critics

## Scope and reproducibility

V196 is a **new experimental optimization branch**, based on V195 (`80fcd4a135f1bdcfd363a52cf93ba5fd15776ff0`). It **does not** overwrite V195, the V157 frozen scenario SHA, canonical learner/YAML hashes, reward equations, communication/network, Warp physics, actor dimensions (2 XY actions), or safety shield. The legacy E4096/B8192/R500K/Train20k mode remains default without V196 flags. All V196 flags are opt-in.

This is **not** a controlled one-variable Shared vs Independent comparison with V195: replay is quantized to FP16, E/B/episode/update budgets change, optimizers may be fused, and `--v196-batched-critics` **also fixes the alive-mask actor/alpha bug** in V192. For a fair paper, do separate ablations and paired seeds; hold architecture and critic count fixed within each arm. There is no measured 4× or 6× speedup yet.

## T4×2 fast experimental profile (MatD3 or MASAC)

| Property | V196 value |
|---|---|
| World | CUDA0, 1,024 parallel Warp worlds |
| Learner/replay | CUDA1, shared XY actor |
| Batch | 2,048 |
| Replay capacity | 1,024,000 transition records (exact multiple of 1024) |
| Replay | FP16 observation-only ring + sparse pre-reset final observations, GPU1 |
| Replay memory estimate | 6.852 GiB (includes FP32 action/reward, metadata, sparse pool) |
| Warmup | 131,072 transitions |
| Updates per vector step | 4 |
| Training completed episode target | 11,000 (allowed 10k–12k) |
| Approx. critic SGD updates at 11k full-length episodes | 42,000 (upper-bound estimate; depends on actual termination times) |
| Actor checkpoint cadence | each 100 vector steps, including step0 and final |
| Selection | paired Val100 on *every checkpoint*; final Test1000 on selected best only |
| Optional unpaired dual-GPU pool | **OFF** in fast profile: both GPUs allocated to world and learner |
| W&B / HF raw streams | preserved; window 32,64,128, default dashboard window32 |

### Critical replay correctness

An observation has 6×553 features. The 1.024M FP16 obs array alone is 6.329GiB; **6.329GiB is not the entire replay**. The implementation reserves 65,536 FP16 sparse next-obs records, one pending step and metadata; actual allocated tensors total ~6.852 GiB. It must also fit MATD3/MASAC online+target models, activations, grads and a 2,048 minibatch on the 16GiB T4, so preflight checks `>=4GiB` additional free VRAM **before replay allocation**. This is a necessary but not sufficient real GPU memory test.

`CudaCompactReplay` reconstructs `next_obs` from the immediately next vector step's `obs` only **when stored FP16 values are identical**. At a done/truncated auto-reset discontinuity it allocates a sparse final observation from *the pre-reset next observation*, avoiding the notorious terminal bootstrap bug. The most recent vector step uses a pending `next_obs`. When sparse capacity is exceeded the replay **raises an error, never silently corrupts**. Circular index and sparse-ref recycling are tested with wraparound. FP16 is an acknowledged approximation, not bit-identical FP32 replay. A GPU-to-CPU sync is still present for sparse slot allocation; next-phase profiling may remove it with GPU-only free-list kernels.

### Critic/actor optimization choices

- **BMM variant, not shared critic:** `torch.bmm` batches the 6 independent Q1 and Q2 networks across ensemble index. Six distinct online twin critics and six target twin critics + six optimizers remain. CPU tests verify equality of Q outputs and gradient vs six independent forward calls.
- **Alive-mask fixed in BMM variant:** actor gradient and MASAC alpha gradient exclude observation `obs[...,9]==0`. When *all* agents are dead, actor update is explicitly skipped, rather than update from dead agents. V195 legacy remains unchanged.
- `--v196-fused-adam`: enable `Adam(fused=True)` only on CUDA1 and only with fresh optimizers. Default off, must benchmark T4 compatibility.
- `--v196-amp-fp16`: with BMM, run the critic GEMM in FP16 autocast; calculate Bellman MSE, SAC `log_prob`/tanh Jacobian, entropy alpha in FP32. Use per-learner `torch.amp.GradScaler('cuda')` for critic/actor optimizer steps. Do not enable bf16 on T4.
- `torch._foreach_lerp_` updates target Polyak weights in BMM variant. CPU test verifies numeric parity with scalar PyTorch implementation.
- **Not included by default:** a single shared team critic (different CTDE algorithm), MASAC policy-delay2 (different learning rule), removing all `.item()` synchronization, torch.compile `max-autotune` (unbenchmarked T4 support). These must be separate switches/ablation if implemented later.
- Existing `v141_cpu_only_replay.py` pins **sampled minibatch only**; its `.pin_memory()` is not called on the entire 870MB replay every step. The fast CUDA replay avoids that CPU→GPU sampling path entirely.

## CLI dry-run (runs without GPU, prints exact plan)

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 --parameter-sharing \
  --v196-fast-t4-profile --v196-batched-critics --v196-fused-adam \
  --v196-amp-fp16 --replay-backend cuda_compact_fp16 \
  --world-device cuda:0 --learner-device cuda:1 \
  --episodes 11000 --episode-window-sizes 32,64,128 --offline-ok
```

Use `--execute` only after real T4×2 validation and with W&B and HF tokens set; omit `--offline-ok` in production to fail closed if tracking inaccessible. Kaggle notebook release already uses `RUN_FULL_FLOW=True` after checking Kaggle Secrets and GPU/disk.

## Important limitations / gates

- CPU tests validate packed 16-bit ring and BMM gradient equivalent; CUDA dual-device training, GPU1 VRAM peaks, throughput, AMP overflow rate, and complete Val100/Test1000 **NOT RUN** without a real T4×2 instance.
- Sparse pool overflow currently fails closed. It is not an unbounded memory allocation.
- Train 11k completed episodes at E1024 **does not imply** fixed number of vector steps or exactly 40k optimizer updates because episodes end at variable lengths. True transitions, updates and wall clock are journaled.
- A Torch fused Adam / FP16 setup does not guarantee 1.63× or 4× speedup; only paired timed microbenchmarks on Kaggle T4×2 can establish speedup.
- `--v196-amp-fp16` can be disabled to isolate numerical instability; `--v196-batched-critics` can also be disabled for comparison. If AMP causes NaNs or GPUs OOM, fail closed and report. There is no guarantee Kaggle session time limits permit Train11k + paired Val100 on all snapshots + Test1000.
