**V316 source-equivalence audit:** see `docs/V316_UAVNETSIM_SOURCE_PHY_MAC_PARITY_20261207/README.md`. Controlled 1–6 hop original SimPy vs Warp MAC/PHY packet traces match for 20B and 508B; previous V315 half-duplex source mismatch fixed. Full dynamic SimPy event parity NOT proven.

**V315 source-events/PHY-MAC audit (2026-12-07):** See docs/V315_UAVNETSIM_DSDV_EVENT_AND_MAC_TRACE_20261207/README.md. Original SimPy two-hop ACK+DATA can overlap on the SAME UAV radio, unlike production Warp half-duplex. Complete source packet-trace parity is NOT claimed.

> **Kiểm toán V314, 07/12/2026:** 27/27 thông số nguồn UavNetSim khớp; đã sửa HELLO DSDV, held-out PDR và reset/t0. **Không khẳng định SimPy–Warp hoàn toàn tương đương.** Xem docs/V314_UAVNETSIM_FINAL_CONFORMANCE_20261207/README.md.

# RUN CURRENT UAV FULL FLOW — V313

**One command for the whole scientific flow** (requires Warp/CUDA and pinned UavNetSim git submodule):

```bash
cd /home/aduy/Documents/NCKH/UAV_V278_OBS_ABLATION_20261206
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python scripts/gpu/train_fullflow.py --output /tmp/v313_matd3_dsdv_20k.json
```

**One optional smoke test** (same scientific PHY, MAC, routing, app, actor and reward; only runtime scale reduced):

```bash
python scripts/gpu/train_fullflow.py --smoke --output /tmp/v313_smoke.json
```

Only **three files** contain current user-level choices:

1. `scripts/gpu/train_fullflow.py` — immutable single production profile: MATD3 / DSDV / A2A / 1024 envs / 20K completed episodes target / 500K-class FP32 replay.
2. `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv.yaml` — UAV mission, DS sensor, GCS, obstacles and blackout. **No duplicated UavNetSim radio scalar**.
3. `configs/learners/production_matd3_v313.yaml` — MATD3 only, no MASAC.

Network source truth: pinned original `third_party/UavNetSim` → verified generator `scripts/gpu/generate_v311_uavnetsim_source.py` → generated `uavnetsim_borrowed_v311.py` → GPU kernels.

**Active:** UavNetSim analytic A2A, IEEE 802.11b CSMA/CA + ACK/CW/SINR/retry + queue200 + DSDV + single channel, application DS to GCS with multi-hop relay and app E2E watermark, Zhang action/reward, MATD3, heldout evaluation on SAME network (seed 10044, 1000 worlds after full training). **Inactive:** Greedy, custom HELLO path-vector, Sionna RT, multichannel, learned communication, peer app dissemination, data mule, MASAC, BN variants, safety shield.

Existing older scripts remain **historical dependencies** for tests and reproducibility, not user-facing production alternatives. Do not delete them without a separate migration with import/behavior coverage.

Outputs: full `.json`, source `.effective.json`, easy-to-read `.summary.json`; **not** a checkpoint. The full 20K training and 1000-world heldout are configured but **not yet run**. In smoke tests, PDR is only an at-stop ratio; completion cohort PDR tracked separately.

Detailed rationale, source attribution and evidence: `docs/V313_ONE_CANONICAL_FLOW_20261207/README.md`.
