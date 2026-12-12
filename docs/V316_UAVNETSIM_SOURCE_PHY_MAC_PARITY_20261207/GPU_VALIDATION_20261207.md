# V316 CUDA parity and full-flow verification (2026-12-07)

## Reproduced evidence

- Upstream source: `Zihao-Felix-Zhou/UavNetSim`, pinned commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
- **CPU**: 12/12 source-SimPy vs Warp trace cases PASS in separate processes, 1–6 hops × payload 20/508 bytes. Evidence: `evidence/isolated_process_cpu_12_cases.json`. The legacy broad CPU regression separately reported 250 passed / 29 CUDA-only skipped / one frozen-history deselected.
- **CUDA RTX 3060 12 GB**: **12/12 source-SimPy vs Warp trace cases PASS**, each in a fresh CUDA process at 60,000 µs. Exit code 0. Evidence: `evidence/isolated_process_cuda_12_cases.json`.
- Compared exact DATA and ACK TX start/end, same-radio ACK/DATA overlap, failed direct-ACK PHY count, one unique DATA at GCS, and zero Warp overflow.
- Previous monolithic GPU pytest suite: 73 PASS; a later mixed source-parity pytest command failed at its second CUDA case due to `Network SoA 35136 B exceeds safe 0 B` after previous JIT/module allocations left only ~805 MB free. This was a *test-process GPU memory retention/capacity* failure, not a numerical trace assertion. The isolated harness retains the normal production memory safety preflight.

## Actual 1024-environment result (NOT PASS)

A new RTX 3060 test used canonical MATD3/FP32, `envs=1024`, two vector steps, requested replay capacity 499,712, same upstream-derived single-channel DSDV/MAC/PHY flags. The attempt produced `world_steps=0` and terminated with:

```
RuntimeError: Error launching kernel: step_v67_masked on device cuda:0:
Warp CUDA error 2: out of memory
```

Output: Vast `/tmp/V316_RETRY_1024ENV2STEPS.json`; log `/tmp/V316_RETRY_1024ENV2STEPS.log`. This is **not** a successful 1024-env test. The failure happened during initial GPU world construction, before any training update. Do not relabel this as a learning instability or PHY math mismatch.

## Reproduce isolated GPU parity

From the project root on the RTX 3060 host:

```bash
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
export PYTHONDONTWRITEBYTECODE=1
/workspace/.venv-v305-review/bin/python scripts/gpu/audit_v316_cuda_isolated.py \
    --device cuda:0 --hops 1,2,3,4,5,6 --payloads 20,508 \
    --stop-us 60000 --output /tmp/V316_GPU_ISOLATED_ALL12.json
```

The script checks the pinned Git commit and rejects all source modifications except tracked machine-generated Python bytecode. It writes a report and logs for every case and exits nonzero if any check fails.

## Limitations

This certifies only the 12 static, explicitly seed-aligned cases. No proof of unrestricted SimPy event ordering, Python MT vs SplitMix RNG streams, unbounded source queues vs bounded GPU buffers, mobile-channel cache parity, arbitrary multi-source traffic, full DSDV under mobility, full 20k training, or 1000 heldout evaluation is claimed.

For 1024 environments on 12GB, investigate simulation kernel code-generation/memory footprint or provision more VRAM; **do not** silently shrink the baseline replay, switch FP32, or bypass the network memory safety check to produce a false PASS.

## Follow-up diagnostics for 1024 environments on RTX 3060 12GB

- Warp 1.18 documentation confirms unused adjoint code generation can be disabled for simulation-only modules. V316 enables `wp.set_module_options({"enable_backward": False})` in `events_v67.py` and `mission_v79_reset_obs.py`. Its network-state update forward functions are unchanged.
- Post-change CPU regression: **154 PASS, 6 SKIP**, and targeted 76 PASS, zero FAIL. See `evidence/forwardonly_cpu_broad.log` and `evidence/forwardonly_cpu_76pass.log`.
- Post-change CUDA controlled two-hop DATA, ACK, delivery, ACK loss and overflow checks all PASS; log on Vast: `/tmp/V316_FORWARDONLY_TWOHOP_GPU.log`.
- 1024-env/2-step rerun **still OOM** on RTX 3060. Runtime result `/tmp/V316_FORWARDONLY_1024ENV2STEPS.json`: `world_steps=0`, CUDA error 2 at `step_v67_masked`.
- Changing only its CUDA launch `block_dim` from 256 to 32 **still OOM**. Do not claim this fixes the VRAM issue.
- Experimental `events_v316_chunk.py` wraps the **same** `_step_v67_lane` kernel with a per-launch `world_offset` so small disjoint world tiles can be launched. CPU comparison tests at 1000us/6000us: **2 PASS**, comparing all 147 network SoA arrays, including masked world, no differences: `evidence/chunk_eq_cpu.log`. Whether this resolves GPU allocation requires a separate CUDA trial and must not be assumed.

No full 20K training or heldout result is claimed.

## Final reproducible GPU findings, same day

- After both forward-only module settings were actually applied to the source files, reran the **entire twelve-case GPU SimPy-versus-Warp harness** again: **12/12 PASS**, exit code 0. See `evidence/isolated_process_cuda_12_cases.json`.
- On the **current** V316 source tree, a new canonical MATD3 64-world, five-step smoke attempt **FAILED** before step one. During network initialization, GPU usage reached approximately **11,198 MiB of 11,912 MiB total**, leaving just 0.672 GiB free. The replay backend correctly rejected an additional 0.148 GiB allocation plus its 4 GiB safety reserve. The failure was **not** an actor update or packet trace mismatch.
- An A/B comparison reenabled backward generation in those same two modules without changing other files, and the **same 64-world replay preflight failed** (0.662 GiB free). Thus the forward-only change is **not sufficient to explain** the huge current network-kernel memory footprint; no regression in forward PHY/MAC trace is observed.
- Previously saved `/tmp/V316_GPU_MATD3_FINAL_64ENV5STEPS.json` reports 64 worlds × five steps and four learner updates as PASS, but its compiled module hashes differ from the latest code. **Do not reuse that earlier PASS as certification of the current tree**.
- New matrix `evidence/gpu_memory_failure_matrix.json` documents original 1024 OOM, forward-only 1024 OOM, blockdim32 1024 OOM, chunk64 1024 OOM, and 64-world current replay safety failure. The unmodified original UavNetSim source pin and 12 controlled trace checks all still pass.
- The special chunk kernel remains **diagnostic and unused in canonical training**. CPU 2 tests (147 SoA fields) show equivalent state, but its first 1024-world GPU launch is OOM; this is not a viable VRAM fix on the current RTX 3060.
- To train this exact FP32/1024 configuration without weakening safety checks, use a GPU with materially more available VRAM and rerun both memory and learning regression tests, or do a separately reviewed redesign of large Warp event-kernel device local memory. More VRAM is a plausible remedy, **not a verified 1024-world PASS**.

**Acceptance verdict:** controlled SimPy PHY/MAC packet trace **PASS** on CPU and CUDA; unrestricted UavNetSim/DSDV event parity **NOT PROVEN**; current full-flow 64-world smoke and 1024-world GPU allocation **NOT PASSED**; 20k-episode MATD3 and heldout evaluation **NOT RUN**. GitHub remains unmodified by this audit.
