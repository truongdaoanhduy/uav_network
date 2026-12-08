# V329 — UavNetSim Networking Remediation (2026-12-08)

**Pinned source:** Zihao-Felix-Zhou/UavNetSim, commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed (unchanged submodule).
**V328 negative audit:** commit 2d8389977f076d4b1db12944365cb7daef22b1f2.
**V329 branch:** experiment/v329-networking-parity-fixes-20261208.
**Verdict:** CPU-tested corrections, NOT full source/SimPy/CUDA parity; original training scenario/MATD3 algorithm and GPU remain untouched.

## Known V328 differences and V329 disposition

| V328 issue | Upstream UavNetSim | Warp V329 and validation |
|---|---|---|
| Mixed DATA/HELLO FIFO | One common arrival-ordered transmitting_queue | **FIXED in CPU test**: DATA and HELLO share per-radio increasing admission tickets; ongoing retry retains ownership |
| After-expiry PHY DATA delivery | Successful PHY received packet credited without second deadline check at RX | **FIXED in DSDV source profile**; legacy DS mode retains stricter freshness rule, and source PDR numerator now matches late delivery |
| Exact expiry at MAC admission | feed_packet admits only strictly before expiry | **FIXED in CPU test**: transmitting-queue DATA at exact expiry is discarded; waiting_list poll retains source > expiry |
| Delivery dedup after 17 packets | Unbounded Python set of packet IDs | **FIXED within declared bound**: exact 16,384-id per-source/receiver/episode bitmap. Out-of-range fails closed (source remains unbounded) |
| DSDV route metric 7 | Accepts advertised metric 6, stores 7 | **FIXED in CPU test**: DSDV accepts up to metric 126; 127 remains infinity sentinel |
| Moving A2A snapshots | Refresh at 100 ms or displacement 1m | **OPEN**: Warp still does network.step(1s) before updating UAV position/gain. Original gain after 25m move is 64% of earlier gain |
| Generated-PDR when no route | Source auto-generated DATA counted before route lookup | **INSTRUMENTED but OPEN**: Actor-driven GCS request is counted separately, but no auto-generated DATA when route gate rejects; workloads intrinsically differ |

**Extra bug found and corrected by V329:** When route reappeared, a DATA leaving the DSDV waiting_list was assigned a new arrival ticket yet still occupied its *old physical q_order position*, wrongly overtaking a newer DATA already queued for transmission. A red→green two-DATA regression now confirms waiting-list reentry appends to the physical DATA FIFO and preserves source enqueue order.

### V329 code changes

- research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py: FIFO selection, waiting-list append, strict TX expiry, source late RX handling.
- .../kernels/mac_v67.py and .../kernels/pdr_v251.py: dedup bitmap, original late-frame cohort accounting and DATA admission ticket.
- .../kernels/routing_v312.py: DSDV HELLO admission ticket.
- .../kernels/inject_v67.py: GCS action request count before route gating, and successful bounded queue-admission count.
- .../runtime_v67.py: DSDV route metric 126 capacity.
- .../state_v67.py, .../layout_v67.py, .../kernels/reset_v67.py and .../metrics_v313.py: new backing buffers, reset/bookkeeping and distinct PDR denominators.
- tests/test_v329_network_source_parity_fixes.py: 11 positive CPU parity/regression tests, including late-PDR numerator, DSDV waiting-list ordering and reset of new counters/bitmap.

### Similarities versus intentional extensions and unverified gaps

| Networking area | Status |
|---|---|
| IEEE 802.11b RF config | Same tested source profile: 2.4 GHz, 2 Mbps, transmit power 0.1 W, SINR threshold 6dB, NF 7dB, CCA -82 dBm |
| CSMA/CA | DIFS 50us, SIFS 10us, slot 20us, CWmin31, up to five attempts; forced-backoff and randomized CPU checks pass. Not exhaustively equivalent to SimPy on every tied event |
| Channel allocation and PHY overlap | Channels 1/6/11 with overlapping-channel interference; randomized CPU tests; Python MT19937 draws cannot be bit-identical to Warp SplitMix64 |
| PHY LoS/NLoS | Borrowed A2A formula in sampled cases; NOT equivalent over continuous movement, all terrain or original online backend |
| DSDV network layer | Source-style sequence numbers, periodic/triggered HELLO, 500ms purge, 600ms waiting-list poll and route selection; remaining dynamic resource limits/SimPy ordering |
| DATA/HELLO TX queue | Source FIFO semantics for confirmed CPU cases. Source Python queue is dynamic; Warp DATA cap 200 and HELLO cap 200, with explicit overflow |
| Hop-level ACK and relay | Borrowed direct PHY ACK/SIFS behavior; Warp has up to 8 simultaneous independent ACK frames/radio and retry map 512; not source-unbounded |
| Trigger dedup | Warp finite non-evicting hash cap 1024; source Python unbounded ID set |
| Application DATA | Pinned source default 1024B, mission sends custom DS evidence header and up to 62 records ×8B; intentionally different airtime |
| HELLO packet | Pinned source 90B, mission 110B (+20B XYZ/velocity/time telemetry for Actor), hence different channel time |
| DS, AoI, application E2E ACK | Mission additions, absent from pinned source; E2E acknowledgement is NOT a substitute for hop ACK |
| GCS, blackout, mobility | Fixed (0,0) GCS; blackout/buildings can overlap; RL Zhang motion, energy/reward differs from source Gauss-Markov; intentional mission extension |
| PDR generated traffic | Source automatically generates source DATA independently of RL action; mission generates only after Actor action and route checks. **Never compare these PDR percentages as equal denominators** |
| GPU and capacity | 16,384 DATA sequence dedup cap per origin/receiver and per episode. No CUDA execution this turn, so no VRAM/performance claim |

### New PDR stages (all at the project GCS, not source-wide all-destination PDR)

1. gcs_action_requests: Actor requests GCS when evidence is dirty, even if route lookup fails or action is masked.
2. gcs_offered: application DATA generated and offered into cohort after GCS destination/route selection; can exceed accepted queue packets.
3. gcs_data_admitted_to_tx_queue: DATA successfully placed into finite MAC queue.
4. gcs_received: unique DATA PHY-delivered to GCS, counting source-compatible late reception for DSDV.

Production metric reader tracks completed, active and at-stop requests/admissions separately alongside existing offered/received. Reset history is preserved.

### CPU verification evidence, no Vast

- Original pinned UavNetSim tests: **28 PASS** (no modifications to submodule).
- V329 positive source-aligned tests: **11 PASS**; 1 of these first failed (RED) then passed after the additional waiting-DATA physical queue correction.
- V300–V329 component suite: **302 PASSED, 64 SKIPPED, 2 DESELECTED** (final run on 2026-12-08). V328 historic negative-counterexample harness is deliberately excluded: it asserts that divergences *still exist* and is supposed to fail on corrected code.
- Two further historical test assertions are obsolete even on unchanged V328: V299 source-freeze policy, and V307 PHY-scratch shape (expects 3 elements while V328 allocates 84 for 2 UAV + GCS). They are explicitly deselected; no production rollback to satisfy outdated test.
- V324-derived MATD3+DSDV CPU full flow **16 env × 10 steps = 160 replay, 3 learner updates**; **256 env × 60 steps = 15,360 replay, 60 learner updates**; **1,024 env × 5 steps = 5,120 replay, 5 learner updates**. All completed with checked overflow, no DSDV-control losses.
- 256×60 active/at-stop counters: 20,614 requests, 20,614 offered, 20,614 admitted; 20,553 received; 0 invalid cohort, 0 lost DSDV controls. This reflects this particular action-driven workload, not exact original-source PDR or a general PDR benchmark.
- 100x-solo risk-selected checks on V329 tests, source differential, waiting-list invariant and git diff: all **4 gates PASS**. Same-AI self-review, NOT independent review.

Memory increase in 6 UAV + 1 GCS, qcap200: the bitmap alone is 7×7×512×4 = 100,352 bytes per environment, plus DATA/HELLO FIFO tickets 5,600 bytes each, 28 bytes for radio ticket counter, ~24 bytes for PDR stage counters, about 111,604 bytes/env or **109 MiB per 1,024 environments**. GPU memory and event throughput unverified.

### Reproduction

Set project PYTHONPATH to research/zhang_xue/src plus repository root. Use the project virtual environment's Python.

- Run positive networking fixes: python -m pytest -q tests/test_v329_network_source_parity_fixes.py
- Run original pinned source: cd third_party/UavNetSim && python -m pytest -q tests
- Run CPU MATD3 network integration: python scripts/gpu/audit_v324_cpu_source_fullflow.py --output /tmp/v329_smoke.json --envs 16 --steps 10
- Reproduce remaining two differences: python scripts/gpu/audit_v328_cases/a2a_snapshot.py and python scripts/gpu/audit_v328_cases/pdr_offer_action_gate.py

**Next work before a source-equivalence claim:** Interleave motion with source-compatible 100ms/1m A2A PHY snapshots and test packet trace changes at changing geometry; create a matched automatic DATA-generation workload and identical PDR numerator/denominator; run CUDA CPU-GPU event parity including simultaneous frame overlaps, ACK bursts, queue saturation and multi-episode resets. This V329 branch does not claim 20k-episode training or full event equivalence.
