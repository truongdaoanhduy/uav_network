# V301 — Networking source-first provenance and scientific acceptance ledger
Date: 2026-12-07 (Asia/Ho_Chi_Minh). Audited source: branch experiment/v300-a2a-network-full-audit-20261207, commit b15167e.
Scope: documentary audit, NO production changes, NO claim of newly executed CUDA regression. Preserve user untracked V283 artifacts.
UavNetSim pinned upstream: c2703f24eb58cdb557a5f67ded5c7b0368a964ed (submodule third_party/UavNetSim).
Source-level evidence: docs/V297_UAVNETSIM_PACKET_PARITY/README_VI.md and docs/V300_A2A_NETWORK_FULL_AUDIT/README_VI.md, FULL_HORIZON_ADDENDUM_VI.md.

## Classification
- MATCHED_SCALAR: upstream and GPU constants checked in V300 (15/15); NOT packet/event parity.
- EXPLICIT_EXTENSION: mission DS application, GCS, evidence, data mule and blackouts.
- NONPARITY: upstream packet length, queue, PHY overlap/capture, routing selection, hop TTL/retry.
- NOT_JUSTIFIED_OPTIMUM: packet entries 62, queue64, outstanding W=1, HELLO/route TTL pair.
- OPEN_CORRECTNESS: queue-full custody vs MAC ACK, stale E2E pending after dropped DATA, gen-only equal-version changes.

## Contract register
| Component | Current code | Authentic external basis | Decision / scientific claim |
|---|---|---|---|
| PHY A2A LoS/NLoS | gpu/kernels/phy_v67.py | pinned UavNetSim phy/a2a.py, phy/channel.py | Keep a named UavNetSim A2A baseline; no blanket Sionna RT equivalence |
| Threshold 6dB/2Mbps BW22MHz noise CCA-82 | gpu/state_v67.py; mission_v79.py | UavNetSim/utils/ieee_802_11.py and config.py | 15 matched scalars only, fixed-threshold approx; ns-3 PER sensitivity |
| MAC DIFS/SIFS/CW/ACK/retry | gpu/kernels/mac_v67.py; events_v67.py | pinned UavNetSim/mac/csma_ca.py; ns-3 Wi-Fi design | Fix observed no-parity ACK loss/capture before claiming equivalence |
| HELLO topology | gpu/kernels/events_v67.py,mac_v67.py | pinned UavNetSim/routing/greedy, routing/dsdv; RFC8966 Babel as alternative | Keep HELLO; choose a named protocol or explicitly label local path-vector |
| Hop routing | mac_v67.py | UavNetSim Greedy is upstream default; DSDV is option | Existing path-vector is NOT upstream DSDV |
| Relay buffer and MAC ACK custody | events_v67.py::_finish_tx_v67 + mac_v67.py::_qpush_v67 | ns-3 MAC frame exchange / link reliability semantics | PROBE required: receiver schedules ACK even if relay enqueue later fails |
| Packet identity & lifetime | inject_v67.py; state_v67.py | upstream Packet; RFC9171 BPv7 for DTN concepts | Explicitly separate packet ID, evidence record version, hop budget, TTL and age |
| DS record (origin,cell,gen,pos,neg) | inject_v67.py::_pack_w0_v67; mac_v67.py::_deliver_data_v67 | App extension, analogous provenance/version patterns; not UavNetSim packet | Keep only with exact layout spec and invariants for monotonic version/count snapshots |
| ACK watermark | inject_v67.py; mac_v67.py::_deliver_e2e_ack_v67 | App extension; RFC9000/9002 ACK concepts NOT the same protocol | Replay proof: matching destination+seq+snapshot, retransmit/duplicate safe |
| W=1 pending/destination | inject_v67.py::_inject_v67_lane | stop-and-wait analogue; RFC9002 recovery conceptual comparison | Benchmark W=1 vs 2/4; don't silently alter code |
| K=62 * 8 byte entries | gpu/layout_v67.py, inject_v67.py | Custom app codec, NOT UavNetSim 1024B default | Keep as an experimental mode; measure K=16/32/62 and reallocation checks |
| DATA airtime=280+32K us | gpu/kernels/events_v67.py | 2Mbps serialization + CUSTOM 70B overhead | 280us=70B; UavNetSim base header 464bit=58B=232us. Extra 12B not yet documented; spec before changing |
| HELLO 440us | gpu/state_v67.py | UavNetSim HELLO360us + 20B telemetry at 2Mbps=80us | Explicit extension, audit packet fields vs 20B claim |
| queue 64 | scenario YAML; gpu/layout_v67.py | UavNetSim MAX_QUEUE_SIZE=200 | 64 imposed by GPU cost, no optimum claim; 32/64/127 sweep; 200 needs wider slot index |
| Store-carry-forward | inject_v67.py, mac_v67.py | RFC9171 BPv7 bundles (reference only, NOT implemented) | Distinguish relay vs app-level custody, no claim BPv7 compliance |
| AoI / queue packet management | mission_v79_kernels.py; gpu/kernels/events_v67.py | Costa et al IEEE TIT 2016; Yates et al IEEE JSAC 2021 | Report GCS age vs delivery delay and useful DS updates per airsecond |
| Strongest capture | gpu/kernels/events_v67.py | UavNetSim PHY Channel._evaluate; ns-3 ErrorRateModel | Partial overlap mismatch verified V297; independent PHY tests necessary |
| RF battery cost | gpu/mission_v79.py | hardware-inspired P_PA=.5+Pt/.2 W; not field validated | Explicit approximation; ablate radio energy contribution |
| Application learned comm | uav_network/algorithms/baselines/zhang55_learned_comm_matd3.py | local Gumbel+MATD3 variant | Not automatically compatible with V298 fixed-comm runner; no implicit protocol change |

## External authoritative references (do not misrepresent as exact ports)
1. UavNetSim source: https://github.com/Zihao-Felix-Zhou/UavNetSim ; https://arxiv.org/abs/2507.09852
2. ns-3 official Wi-Fi model design: https://www2.nsnam.org/docs/models/html/wifi-design.html
3. IEEE/IETF routing alternative Babel RFC8966 https://www.rfc-editor.org/rfc/rfc8966.html (HELLO + IHU and feasibility).
4. DTN BPv7 RFC9171 https://www.rfc-editor.org/rfc/rfc9171.html (source+creation timestamp+sequence, lifetime, storage; not direct implementation).
5. QUIC loss recovery RFC9002 https://www.rfc-editor.org/rfc/rfc9002.html (ACK/recovery reference ONLY, not equivalent to current E2E ACK).
6. CBOR RFC8949 https://www.rfc-editor.org/rfc/rfc8949.html (optional standard serialization reference, NOT current 8B packed format).
7. Costa et al., 'On the Age of Information in Status Update Systems With Packet Management', IEEE TIT, 2016 https://doi.org/10.1109/TIT.2016.2533395
8. Yates et al., 'Age of Information: An Introduction and Survey', IEEE JSAC, 2021 https://doi.org/10.1109/JSAC.2021.3065072
9. UavNetSim upstream MAC references in mac/csma_ca.py, and DSDV original reference in routing/dsdv/dsdv.py.
10. RFC6298 https://www.rfc-editor.org/rfc/rfc6298.html (TCP RTO formula; not a mandate for this application).

## Order of work; NO PROD CHANGE authorized by this report
P0-A: Write deterministic 4-node forced relay-queue-full test: DATA decoded, relay enqueue fails, sender should not silently discard custody. Test existing implementation first; change ACK semantics only if verified.
P0-B: Force app DATA MAC drop and E2E ACK loss; assert recovery of pending and non-loss of DS record.
P0-C: Define full byte-exact DS frame layout including 12B unexplained overhead. Compare to pinned UavNetSim 1024B and a byte-matched upstream SimPy case. Do not assert equal wire-format on airtime match alone.
P0-D: MAC/PHY parity matrix: partial-frame-overlap SINR, simultaneous TX, hidden terminal, capture, ACK-loss/hop TTL, CW endpoint; keep non-parity fixtures as known failures.
P1-A: Version invariants: origin/cell/version/content binding, duplicate ACK, out-of-order ACK, same-generation updated counts and epoch overflow.
P1-B: Controlled W=1/2/4, K=16/32/62, Q=32/64/127 sweeps. Track successful unique GCS evidence entries, p95/99 queue occupancy, queue-full drop, age, retransmissions and airtime.
P1-C: Select Greedy original vs DSDV port vs named custom path-vector; compare 1/2/6-hop, route expiry, loop and recovery. Do not claim current protocol is DSDV.
P2: Single frozen trace replay across original UavNetSim SimPy and Warp + >=3 independent mission seeds + trained learned-comm policy, with published confidence intervals.
ACCEPT only when every P0 has tests and source correspondence, P1 design choices experimentally justified, exact known mismatches acknowledged.

## Observed engineering test status / limitations
- V297 report: strict packet-level parity disproven by at least ACK-loss TTL and capture fixtures.
- V300 report: 15 matching scalar params, 111 scoped network tests PASS/1 historical deselected, and full-horizon 1024x1000 seed44 scripted controller; NOT learned MATD3 proof or strict SimPy parity.
- This report's authoring environment currently has neither pytest nor warp imported; NO new GPU tests run.
