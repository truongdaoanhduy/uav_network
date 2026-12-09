# V367 Clore GPU progress and remaining CUDA MAC blocker — 2026-12-09

## Scope and reproducibility

- Base Git commit: `85107f6b4f58ef6e5962e179e0ec3d206b0518d3` (V366).
- New experimental branch: `experiment/v367-warp-cuda-compile-audit-20261209`.
- Hardware: Clore NVIDIA RTX 3060 12 GiB; Python 3.12.3, PyTorch 2.7.1+cu118, Warp 1.18.0+cu12.
- Requirements were installed/verified previously in `/workspace/uav_gpu_audit/.venv`; `requirements.txt` is unchanged.
- No V364 training baseline, training rewards, networking equations, scenario YAML or checkpoint was modified.

## Finding A: oversized Warp compilation unit

`mission_v79_reset_obs.py` previously placed `step_v67_masked` in the same Warp module as `_reset_world_v79`, `_observe_core_v79`, `_observe_map_v79`, etc. The masked MAC warmup kernel invokes the full `_step_v67_lane` function tree. The previous V366 GPU probe got stuck compiling a ~27.4 MiB PTX module for >5 minutes; it did NOT finish the world initialization.

V367 isolates `step_v67_masked` as a unique Warp module, without altering its body. Real RTX 3060 CUDA JIT of the *remaining reset/observe module* now passes in 2.18 seconds, with no special optimization flag. CPU masked MAC chunk-equivalence tests also pass. This proves only that the reset/observation module compiles; it is **not** a complete world test.

The isolated MAC warmup module still exceeded separately bounded compilation trials: 75 seconds with default optimization, 70 seconds with `wp.config.optimization_level=0` (exit 124 in both cases). Splitting the Warp module is not sufficient to compile the full MAC event loop quickly. Do not assume the optimization-level flag is an effective fix. Do not enable full GPU networking or claim CPU/GPU parity.

## Finding B: leave the unverified GPU world locked

An isolated V367 scratch probe briefly tested a tightly gated CUDA validation override, but skeptical review rejected shipping even an opt-in bypass before actual MAC parity. The original V343 DATA-power and V345 RX/IDLE CPU-only parameter guards are **unchanged** in the resulting source branch. The V366 temporary local patch exists outside the repository at `/workspace/uav_gpu_audit/V367_cuda_guard_probe_local_only.patch` for future bounded investigation, but it is not applied. V330 CPU-only restrictions are also untouched.

## Finding C: a usable GPU-accelerated learning loop now exists

V365's one-hop pilot accepts an optional `--learner-device cuda:0` CLI switch. The *world, event-driven 802.11b PHY/MAC, HELLO/DSDV, packet routing, DS, sensing, reward, radio energy and replay storage stay on CPU*. The HybridMATD3V344 Actor, both centralized Critics, target networks and gradient updates execute on CUDA. Actor's selected actions are detached/transferred back to CPU for the previously verified Warp world. Replay samples transfer to GPU for learning. No gradients cross the simulator/learner boundary.

This arrangement is a valid **CPU-world + CUDA-learner pilot**, not a GPU simulation or CUDA network parity result. The existing CLI defaults to CPU. Power and action ABI are unchanged.

On the real Clore RTX 3060, the pilot command below completed successfully:

```bash
cd /workspace/uav_gpu_audit/repo
/workspace/uav_gpu_audit/.venv/bin/python scripts/gpu/train_one_hop_power_v365.py \
  --learner-device cuda:0 --envs 8 --steps 6 --batch 16 \
  --learning-starts 2 --updates-per-step 1 \
  --output /workspace/uav_gpu_audit/v367_real_replay_cuda_8env6steps.json
```

Observed: 48 actual replay transitions; 4 real MATD3 gradient steps; 672 HELLO packets generated; 180 peer DATA receipts; 21 GCS DATA receipts; 357 GCS MAX count gain; 1,497 peer MAX count gain; 0 MAC overflow worlds. Last losses finite; measured last-update tanh saturation 0 on motion, HELLO and DATA dimensions. This is a brief smoke test, **not convergence evidence**. An initial large critic loss is visible and must be assessed during a separate training-quality study.

## Baseline preservation

A clean V366 worktree at SHA `85107f6` ran the same CPU pilot (8 worlds, 6 steps, seed 44) as V367 default CPU. All **37 fields** emitted by the original runner matched the updated runner exactly; V367 only adds explicit `world_device`/`learner_device` metadata. This is a sampled deterministic parity check, not a proof over all configurations.

## Tests and logs

- New structural module-separation test and CPU-world CUDA-learner real replay + CLI tests.
- Original targeted V343, V345, V365 and V366 network tests passed 31/31.
- Original V316 masked MAC chunk-equivalence passed 2/2.
- GPU smoke results: `/workspace/uav_gpu_audit/v367_real_replay_cuda_8env6steps.json`.
- CUDA JIT logs: `/workspace/uav_gpu_audit/v367_mac_warmup_compile_O3.log`, `v367_mac_warmup_compile_O0.log`.
- CPU deterministic comparison: `/workspace/uav_gpu_audit/v366_cpu_reference_same_seed.json`, `v367_cpu_same_seed.json`.

## Latest self-review and selected regression scope

- Latest scoped V79 runtime/V364 networking/V343-V345 power/V365-V366 integration/V316 MAC and new V367 GPU tests: **59 passed, 0 failed** (`/workspace/uav_gpu_audit/v367_final_scoped_pass.log`). This is selected scope, not the entire repository test suite.
- Broader selected suite including old V79 contract tests: **62 passed, 2 failed**. Both failures reproduced unchanged against a detached V366 worktree on original SHA `85107f6`: `mission_v79_kernels.py` was already 533 lines (old 500-line check) and `queue_capacity=128` was already accepted despite legacy fail-closed assertion. This V367 branch does not modify or mask either unrelated legacy failure.
- SELF-REVIEW removed the temporary CUDA validation bypass from production source; only CPU world + CUDA learner is enabled for live simulations. `git diff --check` and `pip check` passed.

## Remaining work (not completed)

1. Redesign or decompose the massive Warp MAC event-loop kernel with behavior-preserving CPU tests **before** any further long CUDA compilation trial; alternative is keep the CPU network simulator and train the learner on GPU.
2. Obtain actual CUDA initial world execution and CPU-vs-CUDA state/packet parity for random scene, HELLO neighbor discovery, MAC DATA/ACK, DS MAX merge, reward and radio Joules. No parity claim until run and independently inspect every array.
3. Inspect whether the 600 ms HELLO reset warmup is an intended uncharged initial condition or should count against UAV radio energy; any scientific-semantic change needs separate controls and tests.
4. The 20,000 episode / replay 500,000 training target and convergence/saturation analysis are **not done** by this pilot (replay remains capped at 4,096).

**Never remove production CUDA guards or merge V367 to `main` without end-to-end parity.**
