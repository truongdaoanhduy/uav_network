# Kế hoạch đúng cho 1 GPU Vast và 2 GPU Kaggle, Train / Val / Test, 1 seed và 20k

## 1. Cấu hình đối chứng sạch (không sửa thuật toán)
Đối chứng 4 arms: MATD3-IP, MATD3-PS(no ID), MASAC-IP, MASAC-PS(no ID). V157 fixed: 6 UAV, 15 targets, 2 actions XY, 1000 time steps episode, same maps/masks/reward/network. PS có 1 actor shared + 6 twin critics, IP có 6 actor independent + 6 twin critics. MASAC independent còn 1 alpha optimizer. FP32 highest compute, learning rate 0.0003 constant, replay observation FP16; actor/critic/reward/optimizers FP32, no AMP. Không bật fused Adam, LayerNorm, Huber, cosine LR, additional agent-ID trong baseline. Khác biệt duy nhất về kiến trúc là số lượng actor parameter.

| Experiment | E | B | U per vector step | R joint rows | R/E history | Episodes | Stride | Comment |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| First 1-seed reference | 1024 | 2048 | 4 | 1024000 | 1000 | 11000 | 500 | First complete science pipeline and time baseline |
| UTD budget comparison | 1024 | 2048 | 2 | 1024000 | 1000 | 11000 | 500 | Faster updates; NOT mathematically same training |
| 20k further data | 1024 | 2048 | 2 or 4 | 1024000 | 1000 | 20000 | 500 | Only after 11k and Kaggle runtime observed |
| Parallel E ablation | 2048 | 1024 | 2 | 1024000 | 500 | 11000 | 500 | May improve throughput; changes sample budget |
| Vast RTX3060 pilot | 2048 | 1024 | 2 | 524288 | 256 | 20000 (goal not reached) | 500 | Only first 66 vector steps actually run |

U/E = optimizer update calls per NEW transition; U*B/E = sampled SGD training rows per NEW transition. E1024 B2048 U4 => 4/1024 updates/trans and 8 sampled rows/trans. E2048 B1024 U2 => 2/2048 updates/trans and 1 sampled row/trans. Reducing U and increasing E in one change reduces sample reuse 8x. Cannot claim equal or better return without Val/Test. Episode target is actual completed episodes and may not equal vector steps.

## 2. VRAM location
2 GPUs Kaggle T4 x2: cuda:0 Warp mission (flight/network/DS/shield), cuda:1 Independent/Shared actor+critic, Adam optimizer, CudaCompactReplay R1024000 observation FP16. The two cards' VRAM are NOT pooled. V200 child worker command correctly chooses learner cuda:1 dryrun. Real T4×2 VRAM and runtime not tested.
1 GPU Vast: cuda:0 ALL components. RTX3060 12 GiB has passed R524288 compact (~3.71GiB replay); R1024000 (~6.85GiB replay) fails its conservative 5.5GiB headroom preflight on RTX3060 12GiB. A 24GiB GPU (3090/4090 etc) is the safe recommendation for R1M. 16GiB might fit based on static budget, but total peak memory must be measured; never claim it is impossible on all 16GiB GPUs.

## 3. Reliable exact run selection and command (DRY RUN by default)
Dual Kaggle T4x2, Independent MASAC example, from repository root (must use env with PyTorch CUDA and NVIDIA Warp installed):

    python scripts/gpu/v176_deferred_launch.py \
       --algorithm masac --gpu-mode dual --v196-fast-t4-profile \
       --v200-flex-baseline --v200-replay-capacity 1024000 \
       --v196-batched-critics --v199-independent-bmm \
       --replay-backend cuda_compact_fp16 \
       --envs 1024 --batch-size 2048 --v200-updates-per-step 4 \
       --episodes 11000 --v200-snapshot-stride 500 \
       --fp32-matmul-precision highest

1 GPU Vast 24GiB, Independent MATD3:

    .venv/bin/python scripts/gpu/v176_deferred_launch.py \
       --algorithm matd3 --gpu-mode single --v196-fast-t4-profile \
       --v197-vast-1gpu --v200-flex-baseline --v200-replay-capacity 1024000 \
       --v196-batched-critics --v199-independent-bmm \
       --replay-backend cuda_compact_fp16 \
       --envs 1024 --batch-size 2048 --v200-updates-per-step 4 \
       --episodes 11000 --v200-snapshot-stride 500 \
       --fp32-matmul-precision highest

For PS, replace --v199-independent-bmm with --parameter-sharing, maintaining all remaining flags including seed (default44). For MATD3/MASAC switch only --algorithm. When truly ready to run, attach --execute and configured secret credentials WANDB_API_KEY/HF_TOKEN; for local pilot without tokens use --offline-ok --no-strict-hf --execute, which does NOT upload. This V201 branch adds no new full-training CLI flags. No Kaggle job has been submitted by this assistant.

## 4. Evaluate/test flow: what is valid
- Before each env reset, record reward, done/termination reason, target delivery/discovery/coverage and current state of world. Avoid short episode bias.
- Actor-only snapshots every 500 vector steps plus step0 and last; immutable SHA256. Snapshot cadence affects candidate selection; align PS/IP.
- At end of completed Train11k/20k, evaluate EVERY actor snapshot deterministically on same held-out 100 completed episodes, common random seeds, Val100. Choose best checkpoint using validation rank ONLY.
- Test1000 deterministic on best-Val actor using independent test seed, exactly once, with immutable checkpoint hashes. No test leakage.
- For 1-seed debugging, report only observed curves, FPS, VRAM, NaNs, steps, learner updates, discoveries etc. For an inferential claim PS better than IP, later run at least 5 well-separated seeds (prefer10) and bootstrap 95% CI/IQM, Gorsane/NeurIPS 2022 & Agarwal/NeurIPS 2021.
- This codebase has excellent unit-contract evidence for Val100/Test1000 but NO end-to-end full 11k/20k completed real GPU result. Training 66 vector steps with 0 completed episodes is NOT a success nor policy quality proof.

## 5. Kaggle hard 12 hours and resume
Official Kaggle docs say Save & Run All should complete within 12 hours; working output limited ~20GB. Replaying a 6.85 GiB GPU ring into a .pt snapshot plus world and optimizer states may cause 7GB+ output. Atomic replace may temporarily need two copies of state file (roughly 14GB) plus actor bank, model and other outputs. Available 20GB is NOT a guarantee of safe storage, nor does 12h guarantee stable upload. Best effort is finish 11k + Val/Test well under deadline, measure actual walltime and remaining time. For 20k if split is needed, a safe solution must additionally:
(1) stop cleanly before deadline and write complete state;
(2) preserve compact ring pointers and sparse terminals, World, optimizer/alpha, CPU/CUDA/NumPy RNG;
(3) reconcile immutable Actor bank and episode/log journals at same vector-step;
(4) verify successful Kaggle output commit or external upload BEFORE original container shutdown;
(5) restore a compatible code/scenario version, then finish Val100/Test1000 once.
V201 **only validates (2) in small E8/R256 GPU integration**, and provides correct reusable replay serialization. (1)/(3)/(4)/(5) not enabled as full Kaggle resume, so V200 CLI deliberately still blocks resume and checkpoints under flex. Do not run 20k expecting it to resume across sessions.

## 6. 100x target vs actual engineering gain
100x Train walltime is not observed: optimizing only policy inference cannot automatically speed up Warp simulation and optimizer BMM, and Val100/Test1000 costs are separate. 100x percentage-metric accuracy is impossible if baseline >1% because max is 100%. Return ratio is poorly defined for negatives or near-zero denominator; compare raw return, discovery %, delivery %, coverage %, safety cost, confidence intervals instead. Proposed algorithm improvements belong to another branch after clean baselines are measured.
