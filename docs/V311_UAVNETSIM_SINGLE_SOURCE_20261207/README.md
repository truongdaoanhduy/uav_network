# V311 — UavNetSim single-source PHY/MAC on Warp (2026-12-07)

## Result and scope

V311 now **generates borrowed networking values directly from the pinned original UavNetSim Python modules**. It does not maintain a separate handwritten copy of the inherited IEEE 802.11b, A2A, ACK/CW, HELLO or queue parameters. Warp JIT consumes a generated immutable Python snapshot. An execution-time fail-closed guard checks the original source, commit SHA, source file hashes, regenerated snapshot and effective world parameters before training.

Upstream: https://github.com/Zihao-Felix-Zhou/UavNetSim ; pinned commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed.

This is a **source-verified port of borrowed PHY/MAC primitives, not an entire SimPy/UavNetSim port**. DS, GCS, blackout, custom path-vector and MARL motion remain the experiment's own architecture.

## Step 1 — Actual upstream source -> static Warp constants

The generator in scripts/gpu/generate_v311_uavnetsim_source.py:
1. Checks the exact upstream git commit and unmodified source bytes using git show.
2. Imports the original utils.config, phy.a2a, routing.parameters in a separate Python process.
3. Reads the original noise_power_watt() formula, 802.11b values, A2A model parameters and neighbor lifetime.
4. Extracts the periodic HELLO jitter endpoints from routing/greedy/greedy.py AST, rather than copying values by hand.
5. Generates research/zhang_xue/src/zhang_xue/communication/uavnetsim_borrowed_v311.py containing SOURCE, SOURCE_PIN and SHA-256 for seven original files. --check recomputes and fails if missing/stale/tampered.

Source files watched: utils/config.py, utils/ieee_802_11.py, phy/a2a.py, phy/channel.py, mac/csma_ca.py, routing/parameters.py, routing/greedy/greedy.py.

Pure Python source is loaded at build/preflight; CUDA kernels receive compile-time literals. No SimPy interpreter or Python imports run inside GPU kernels.

## Step 2 — Shared borrowed config and PHY

| Item | Original UavNetSim value/source | Effective V311 |
|---|---|---|
| Frequency, bandwidth, bit rate | 2.4GHz, 22MHz, 2Mbps (utils/ieee_802_11.py) | Source-generated |
| TX power | 0.1W (utils/config.py) | Source-generated |
| Noise, NF | -174dBm/Hz, 7dB -> 4.3895770929315463e-13W | Original noise_power_watt() output |
| CCA and SINR thresholds | -82dBm and 6dB | Generated linear values |
| A2A reference gain G0 | (c / (4 pi f))^2 (phy/a2a.py) | Derived from original model |
| LoS / NLoS | free_space exponent2; urban exponent3 with 12dB extra loss | Source-derived G0 and excess factor, pinned 2/3 fast-path assertion |
| CSMA DIFS/SIFS/slot | 50/10/20us | Source-generated |
| CW min, retries | 31, 5 | Source-generated |
| ACK bytes/airtime/timeout | 30B/120us/180us | Source-generated |
| Queue capacity | 200 | Strict V311 uses 200 |
| Packet lifetime | 10s | Source-generated |
| HELLO interval/lifetime/jitter | 0.5s/2.0s/1..2ms each period | Source-generated, GPU deterministic SplitMix64 |
| Lower-layer header | IP20B+MAC14B+PHY24B = 58B / 232us | Source-generated |
| DATA app header | Not in original UavNetSim DS | Project-specific additional 12B / 48us |
| HELLO telemetry | Not in original packet | Project-specific additional 20B / 80us |

Effective DATA airtime: 232 + 48 + 32*K microseconds for K project-specific 8-byte DS entries; exactly the same numeric airtime as V298/V309 when K matches. Source HELLO 360us; mission HELLO 440us with 20-byte pose telemetry.

Changes:
- communication/common.py: upstream IP/MAC/PHY headers, CSMA timing, ACK, CW, packet TTL and HELLO derived from generated SOURCE. A separate legacy CPU-reference default QUEUE_CAP_PKTS=64 is deliberately retained; UAVNETSIM_QUEUE_CAP_PKTS=200 exposes the original value.
- gpu/state_v67.py: PHY power/noise/CCA/SINR, CSMA constants, HELLO timing and jitter all from SOURCE.
- gpu/kernels/phy_v67.py: upstream G0 and urban excess loss. The compiled fast exponent2/3 path checks the chosen upstream model at import.
- gpu/kernels/events_v67.py: upstream HELLO airtime and jitter constants; same Warp event scheduling/PRNG algorithm retained.
- gpu/runtime_v67.py: DATA header timing computed from source plus project app header rather than hard-coded 280us.
- scripts/gpu/v311_uavnetsim_single_source.py: source-bound V311 effective overrides and fail-closed verification.
- scripts/gpu/run_v311_uavnetsim_single_source.py: distinct V311 launcher inheriting V309 and V298 experiment lineage.
- scripts/gpu/run_v81_real_rollout.py and effective_manifest_v304.py: V311 flag, preflight, source hashes, effective config in manifest.
- tests/test_v311_uavnetsim_single_source.py: source generation, tamper detection, consistency and rejected overrides.
- scripts/gpu/v310_v298_v309_network_ab_probe.py: three-way V298/V309/V311 comparison with V309=V311 counter assertions.

## Step 3 — Evidence already executed

| Execution | Observed result |
|---|---|
| Red test before implementation | Failed due missing V311 generator, as expected |
| Original-source generator regeneration/check | PASS; seven upstream source hashes matched |
| Temporary tampered generated file | --check fails as designed |
| Sandbox broad regression V298–V311 | 124 passed, 27 skipped (GPU-only on Sandbox), 1 deselected historical immutable-V299 source gate |
| Final RTX 3060 selected upstream PHY/MAC and CPU/CUDA SimPy tests | **67 passed** |
| 100x Solo critical/network | 4/4 selected gates PASS; same AI self-review, not independent reviewer |
| Strict V311 GPU 1,024 env x 2 vector steps | integration_pass=true, source-bound contract PASS; **no learner updates** |
| Strict V311 GPU 128 env x 5 vector steps | integration_pass=true, **5 actual MATD3 updates**, no convergence claim |
| 128 env x 20 steps, seed44, scripted flight, three modes (GCS-first, peer-only, silent) | **V309 and V311 identical** across all audited packet counters, UAV final positions and target truth |

GCS-first three-way example: DATA received at GCS = V298 **7,270**, V309 **7,294**, V311 **7,294**; retry events = 12,781 / 12,383 / 12,383. This checks a finite experiment, not whole-simulator equivalence.

S0–S6 real SimPy vs Warp covers single-hop frame/ACK, partial-overlap hidden terminals, relay full-queue custody, retry/CW and known TTL divergence, multi-sender distributional PDR/throughput tolerance, and same-slot capture. The suite has bounded and tolerance checks, **not bit-identical all-event equivalence**.

Old V299 immutable-source test is not relevant to a working tree that has developed through V300–V311. It was not deleted or rewritten. CUDA-only tests skip on CPU-only Sandbox as expected.

## Step 4 — What is NOT copied blindly

- Original default mission 10 drones, 600m map, Poisson traffic, 1024B payload, Gauss-Markov mobility and default battery values are *not compatible with the intended 6 UAV+GCS, DS data, Zhang force action, 15 target / 10 buildings / 3 blackout scenario*. They remain separate project configuration.
- Upstream default routing **Greedy** and its DSDV implementation are not ported to the project, which uses a custom HELLO-based path-vector route-mask and data mule. Do not call it DSDV.
- Warp uses SplitMix64 vs original Python Random. Backoff bounds, jitter support and selected timelines are tested, but random streams differ.
- Warp receiver lock/capture, single-channel model, mobility sample-and-hold per 1-second episode step and 3D building-ray LoS/blackout rules are project implementations. Late-capture, multi-channel and arbitrary traffic have no whole-UavNetSim parity proof.
- Original Sionna RT does not run inside Warp kernels or batch over 1024 independent UAV worlds in the current implementation. UavNetSim's A2A model is the verified efficient GPU channel.
- Upstream HELLO is 90B; the mission's 20B pose telemetry makes it 110B. Application DS packet and GCS E2E ACK do not exist in the upstream format.
- PDR mature cohort measurement remains a separate task; enabling its V308 buffer alone does not activate PDR audit. Not silently modified here.

## Commands

From the repo root with Python + Warp/CUDA dependencies and original pinned UavNetSim git submodule:

    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
    python scripts/gpu/generate_v311_uavnetsim_source.py --check
    python -m pytest -q tests/test_v311_uavnetsim_single_source.py tests/test_v309_uavnetsim_borrowed_contract.py tests/test_v308_upstream_simpy_timeline_parity.py
    python scripts/gpu/run_v311_uavnetsim_single_source.py --algorithm matd3 --envs 1024 --steps 2 --batch-size 2048 --learning-starts 4096 --replay-capacity 65536 --allow-no-updates --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 --output /tmp/v311_smoke.json

Short actual learner updates:

    python scripts/gpu/run_v311_uavnetsim_single_source.py --algorithm matd3 --envs 128 --steps 5 --batch-size 128 --learning-starts 128 --replay-capacity 4096 --updates-per-step 1 --uniform-warmup-transitions 128 --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 --output /tmp/v311_train_smoke.json

## Delivery and limits

- Code and numerical checks complete in current local working tree. No 20k episode training or all-topology statistical proof.
- No GitHub commit/push performed; original upstream repository untouched.
- Source-only ZIP excludes .git and GPU checkpoints. V311 strict preflight **requires a Git checkout with pinned UavNetSim metadata**. To run code from the ZIP, restore source into a checked-out project with its Git submodule (or clone pinned submodule); simply unzipping without any .git will not satisfy fail-closed source verification.
- All actual evidence JSON and test logs are under evidence/.
