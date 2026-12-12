# V331 — HELLO 90 B and no neighbor telemetry in Zhang Actor (2026-12-08)

## Decision and scientific identity
User explicitly requests eliminating the project-only extra 20 bytes from the active experiment while keeping UavNetSim's HELLO packet size. V331 is a new scientific baseline; V313 and V330 stay untouched in their own frozen scenario and launch scripts.

Pinned upstream UavNetSim: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, `HELLO_PACKET_LENGTH=90 bytes` at 2 Mb/s, 360 microseconds on air. Historical V89 adds 4 float32 values (sender x,y,vx,vy) and a 32-bit timestamp: +20 bytes, 440 microseconds (22.2% longer). This is **optional and not required to route DSDV**. It adds receiver-visible neighbor features after successful HELLO reception. It may help coordination, but costs control airtime and changes the UavNetSim packet format.

## Relevant published literature (not evidence of a need to extend this MATD3)
- A novel Q-learning-based routing scheme using an intelligent filtering algorithm for flying ad hoc networks (2023): regularly exchanges ID, position, velocity, energy via HELLO: https://link.springer.com/article/10.1016/j.jksuci.2023.101817
- A smart filtering-based adaptive optimized link state routing protocol in flying ad hoc networks for traffic monitoring (2024): extended HELLO with position, speed, heading, energy: https://www.sciencedirect.com/science/article/pii/S131915782400123X
- A Novel Optimized Link-State Routing Scheme with Greedy and Perimeter Forwarding Capability in Flying Ad Hoc Networks (2024): HELLO adds coordinates and velocity: https://www.mdpi.com/2227-7390/12/7/1016
- An energy-aware routing method using firefly algorithm for flying ad hoc networks (2023): HELLO position; velocity estimated from successive beacons: https://pmc.ncbi.nlm.nih.gov/articles/PMC9873979/
- These approaches illustrate that location-aware HELLO messages exist in FANET research. **They do not justify this precise custom +20B for the pinned UavNetSim DSDV+Zhang+MATD3 scenario**. The source Zhang paper is not claimed to contain or require the 20B telemetry.

## Before / after
| Feature | Historical V313/V330 | New V331 (selected) |
| --- | --- | --- |
| Original UavNetSim DSDV HELLO | 90 B base | 90 B |
| Extra HELLO position/velocity/timestamp | 20 B | 0 B |
| Total HELLO modeled frame airtime | 440 microseconds | 360 microseconds |
| `obs_schema_v2` | true | false |
| Raw world observation | 549 dimensions | 514 dimensions |
| Actor observation | 95 dimensions | 60 dimensions |
| Central critic joint input state | 570 dimensions | 360 dimensions |
| Extra neighbor slots in Actor | 5 × 7 = 35 | 0 |
| Local cell DS `[F,U]` from private evidence | retained | retained |
| Eq26 scene building footprint-center pairs | 20 × 2 = 40 | same |
| MAC routing profile, source PHY parameters | DSDV A2A | unchanged |
| 802.11/DS networking and reward | as frozen | unchanged |

The 60D Actor feature order is: 14 self/route features (index 9 repurposed into alive indicator), 2 local DS masses, 1 preserved GCS distance, 40 footprint center coordinates, 3 local legal SILENT/GCS/PEER mask flags. The removed 35 dims are the only peer pose/age observation slots. **60D is this research project's derived observation ABI, not an exact Zhang paper stated dimensionality**.

## Implementation and safety
- New scenario `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v331_hello90.yaml` is the copy of V313 with `obs_schema_v2: false`; exact remaining scenario fields unchanged.
- New entrypoint `scripts/gpu/train_fullflow_v331.py` (do **not** use historical `train_fullflow.py`) pins the new YAML SHA256, the same learner YAML, and Actor 60D. Built command uses `--canonical-v331`.
- The shared rollout runner has a new V331 provenance flag and rejects mixed V313/V331 identities. It performs a full V331 manifest check, source network contract check, and source 90B setting. Historical V313 command and checksum remain intact. **No Kaggle jobs are launched**.
- `zhang_local_ds_v280.py` now checks raw514 or raw549 by world schema; DS is read directly from local ledger, not from received HELLO.
- `actor_adapter.py` adds `zhang_eq26_footprint60`, requires raw514+mask3 and outputs 60D identically for NumPy/Torch. 95D remains historical.
- A separate `BenchMARLMATD3Hello90V331` uses the identical MATD3 learner algorithms but strict 60/360 model dimensions and a distinct checkpoint ID. Frozen V295 remains locked at 95/570, old checkpoint loading continues to reject foreign model formats.
- The V331 label does not imply the network MAC is now completely identical to source SimPy. Known V330 differences in PHY event granularity, source DATA workload, random generator, and application protocol remain. V330 moving PHY is experimental CPU-only and disabled for V331.
- Frame durations are verified via actual Warp `_frame_airtime_v67`, source constants, and two parallel DSDV HELLO route decoding tests.

## Verification
Evidence JSON in this folder contains results and the scope of tests actually run. Core CPU self-test:
```bash
cd /home/aduy/Documents/NCKH/UAV_V331_HELLO90_ZHANG60_20261208
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
python -m pytest -q tests/test_v331_hello90_actor60_cpu.py
python scripts/gpu/audit_v331_hello90_cpu.py --envs 16 --steps 10 --output /tmp/v331_local16.json
python scripts/gpu/audit_v331_hello90_cpu.py --envs 1024 --steps 5 --output /tmp/v331_local1024.json
```
- Scope: CPU-only, zero Kaggle spending. No CUDA benchmarks, no convergence claim, no 20K episode training.
- The study deliberately preserves old frozen benchmark tests and source files. Historical V297 CUDA JSON SHA no longer matches source `events_v67.py` already in V330, and is not a V331 regression.

## Recorded results
- **V300–V331 CPU suite:** 316 PASS / 64 SKIP (no CUDA) / 2 deselected obsolete V299/V307 assertions.
- **V29xx suite, excluding V297 frozen GPU-source-hash/queue-127 tests:** 72 PASS / 8 SKIP. Source `events_v67.py` at V330 SHA equals V331 SHA, proving the stale V297 GPU hash is unrelated to HELLO90 change.
- **Original pinned UavNetSim tests:** 28 PASS.
- **Focused HELLO90, V327 HELLO and V295 MATD3 tests:** 17 PASS / 1 CUDA SKIP. Frozen V313 compatibility + V331 tests also passed 24/24.
- **MATD3 V331 full flow CPU:** 16 worlds × 10 steps, 160 replay transitions / 3 updates; 1024 worlds × 5 steps, 5120 replay transitions / 5 updates. Both have valid measured PDR counters and no active DSDV-control loss in these runs.
- **Self-review:** 4 of 4 selected risk-based gates passed; one AI only, not independent review.

No Kaggle usage or CUDA execution was performed.
