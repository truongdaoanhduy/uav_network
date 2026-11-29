# V165 — Kiểm toán V164, source UavNetSim gốc, Warp strongest-capture, kịch bản V157

Ngày: 30/11/2026. UavNetSim source pin c2703f24eb58cdb557a5f67ded5c7b0368a964ed (v2.0.0). V163 source be6efa1ef89ff823816fa487c5d7e5e99d346ccb; V165 separate experimental branch f8f67a50a92e925548481e61a80d209c94abbabc. Frozen scenario tag scenario-v157-v160-frozen-20261129 at 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f.

## 1. Chính xác điều gì có trong V164 user upload?

Zip user cung cấp UAV_V164_UAVNETSIM_UPSTREAM_ROOTCAUSE_AND_CAPTURE_ABLATION_20261130.zip, SHA256 326cc6d001b440cf46e42ad47deba29808628368341a16e8bcb098d079e1a3ae, **5 files**. Có one-method unittest và pure Python RxLockState / simulate_simultaneous_tx_rx_lock; **KHÔNG** sửa Warp GPU kernel hay GPUWorldV80Params. Compileall/unittest trong đó chỉ chứng minh cú pháp và mẫu Python, không chứng minh CUDA, simulation E4096 hoặc future RL convergence.

ĐÚNG về root cause: upstream phy/channel.py tính overlapping SINR trên từng Transmission, trong khi Warp mac_v67.py first rx_lock giữ UAV được duyệt trước, không chuyển sang nguồn mạnh hơn. Phương án V164 tính total_rx tức thời, chưa mô hình hóa các yếu tố phức tạp như preamble lock, partial temporal overlap, ACK concurrency, late arriving frames, CCA. Copy y nguyên Python reference vào Warp sẽ thiếu receiver scheduler & invariants.

## 2. Direct original SimPy proves TTL behaviour depends on total nodes

Read original pinned entities/packet.py Packet.__ttl=0, increase_ttl(); mac/csma_ca.py gọi pkd.increase_ttl() trước mỗi same-hop MAC (re)TX; entities/drone.py receive() drop nếu packet.get_current_ttl() >= simulator.n_drones+1. Forced loss of reverse MAC ACK, same single DATA sender+receiver, add original silent radio entities to reproduce n-dependent threshold with original MAC/PHY/Channel/Drone code **unchanged**.

| Total n_drones | DATA attempts | MAC ACK TX | RX drops ttl_exceeded |
|---:|---:|---:|---:|
| 2 | 5 | 2 | 3 |
| 3 | 5 | 3 | 2 |
| 4 | 5 | 4 | 1 |
| 6 | 5 | 5 | 0 |
| 7 | 5 | 5 | 0 |
| 8 | 5 | 5 | 0 |

Original source record: evidence/upstream/upstream_ack_loss_silent_0,1,2,4,5,6.json (all exit0); scripts/gpu/v165_original_simpy_ttl_nodecount_matrix.py. Wrapper initially failed to position newly added silent radios (IndexError); failure log preserved, wrapper test fixed without upstream modification. These runs prove **2-node mismatch does not imply same 3 ACK suppressions on one hop with 6/7 radio**; multi-hop retries may still accumulate, exact multi-hop parity not yet established.

Scientific semantics: conflation of simulated hop TTL and MAC retry is suspicious if counter is intended as IP hop limit. RFC1812 and RFC8200 specify TTL/HopLimit at IP forwarding nodes, distinct from 802.11 MAC frame retry counters. HOWEVER UavNetSim Packet.__ttl is an internal simulator counter, not an actual IP datagram TTL header. Avoid overconfident statement "upstream violates IEEE/IP" or "Warp 100% standards conformant." Retain Warp separation; report actual source behavior and this dependency on node count.

## 3. Source patch: V165 opt-in strong same-slot SINR capture

4 production files changed only on V165 experiment branch:
- research/zhang_xue/src/zhang_xue/gpu/state_v67.py: SimDimsV67.enable_strongest_capture, device int.
- research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py: WarpCompressedRadioNetworkV67(..., enable_strongest_capture: bool=False); fail-closed type.
- research/zhang_xue/src/zhang_xue/gpu/mission_v79.py: GPUWorldV79Params default false, validation, connect WarpParallelMissionV80 to network runtime.
- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py: switch to stronger signal ONLY when the currently locked sender is in same ready_mask (same DCF slot) and candidate > current, candidate SINR >= threshold, candidate passes sensitivity. For non-same-slot capture, no switch (no unsupported late-capture claim). Interference recomputed from actually active TX/ACK.

Nothing changed in frozen scenario_v157_ds_only_1km_step1000.yaml, canonical_continuous.py, actor continuous XY2, reward/sensing/safety, algorithm definitions, original UavNetSim source. Enable via GPUWorldV80Params.from_yaml(frozen_yaml, enable_strongest_capture=True) or ablation-only v165_capture_mission_endurance_gate.py --enable-strongest-capture. DO NOT append unknown YAML key to frozen YAML.

Original SimPy controlled 12dB collision case: both start TX at 70us, RX at382us, stronger packet decoded/ACK at392us. V165 default OFF (far tx0, near tx1) no ACK392; ON ACK392. Swap indices near=tx0: both modes ACK392. Equal powers: ON no spurious ACK392. Single packet: both modes ACK at372. Reverse ACK loss: no ACK successfully received, 5 retry and 1 drop; TTL remains separate.

Original exact V163 script run against V165 source with OFF shows full JSON snapshot equality for 3 packet cases single_312/collision_312/ack_loss_312, proving baseline device event state not changed in controlled tests. Prepatch feature contract 7 FAIL intentionally; after code patch 23 new tests PASS. Warp CPU/CUDA full results and E4096 real gates recorded in evidence/gpu.

## 4. Audit matrix: engineering correctness vs scientific assumptions

| Layer | Frozen V157 model | Engineering evidence | Scientific caveat |
|---|---|---|---|
| Map | 1000 x 1000 m, 6 UAV+GCS, 50m altitude, obstacles | CPU/GPU scenario tests; E4096 x1000 | parametric map, not a measured actual urban search deployment; 2D XY motion, not learned altitude |
| Sensing DS | 15 static targets, 20x20 belief, Pd0.85/Pf0.03, DS raw evidence/AoI | mass/ledger tests, snapshot/reward tests | repeated evidence correlation and target placement generalization, lack field calibration |
| Reward | discovery/confirmation/delivery, AoI, energy and safety | per-component reward sum and exception flags validated | weight selection is design, possible reward hacking, no evidence of multi-seed policy convergence |
| Safety | shield candidate filter, separation50m, speed15m/s, accel5m/s2 | sampled trajectory with 0 safety failures in large GPU tests | not a formal proof for every possible policy/adversarial state |
| PHY | 2.4GHz 22MHz 2Mbps TX0.1W noise4.389577e-13W, urban per-building12dB | upstream SimPy PHY event controls, Warp CPU/CUDA probe | no SionnaRT ray trace/calibrated channel and capture timing; 6dB threshold a model assumption |
| MAC | DIFS50us SIFS10us slot20us max retries5, ACK180us | same packet timing under normalized LoS payload; bounded queue test | upstream RNG uses randint(0,CW-1), frozen uses 0..CW, timing and queue differ (upstream200 vs Warp64) |
| Routing | HELLO/DV to fixed GCS, PEER OFF, compact telemetry | retries, ACK, delivery and overflow counters | not upstream routing Greedy/DSDV nor learned relay; silent PEER is an intentional baseline |
| UAV energy | rotary-wing Zeng et al. 2019 equation, E180000J | battery tests, no nonfinite energy under sampled trajectories | same physical form is not same aircraft parameter calibration |
| Agents | MATD3/MASAC decentralized XY2, centralized critics | 2-update optimizer smoke, gradients; held-out small sample | no 2000–3000 episode pilot or 5-seed 20k convergence metrics |
| Replay | E1024, CPU R500000, B2048 | replay shape memory/device/optimizer microbenchmark | 500000 /1024 =488.28 vector steps retained < 1000-step horizon; possible phase sampling bias |

Final claim: model = GPU-vectorized seven-state 802.11b DCF surrogate **parameterized by** pinned UavNetSim; not a byte-for-byte port of entire upstream. Even V165 ON only matches controlled simultaneous capture, not all partial-overlap, NLOS, packet payload/TTL, routing or mobility events.

## 5. Papers and standards (verified bibliographic sources, avoid unsupported rank claims)

1. B. Zhang et al., "Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps", IEEE Transactions on Intelligent Vehicles, 2024, DOI 10.1109/TIV.2024.3352581: https://ieeexplore.ieee.org/document/10388472. Related DS belief search, not this wireless stack.
2. Y. Zeng, J. Xu, R. Zhang, "Energy Minimization for Wireless Communication With Rotary-Wing UAV", IEEE Transactions on Wireless Communications, 2019, DOI 10.1109/TWC.2019.2902559: https://ieeexplore.ieee.org/document/8663615.
3. F. Daneshgaran et al., "Unsaturated Throughput Analysis of IEEE 802.11 in Presence of Non Ideal Transmission Channel and Capture Effects", IEEE Transactions on Wireless Communications, 2008: https://iris.polito.it/handle/11583/1662876. Supports importance of capture, NOT a fixed universal 6dB threshold.
4. Z. Zhou et al., "UavNetSim-v1: A Python-based Simulation Platform for UAV Communication Networks", IEEE/CIC ICCC 2025: https://arxiv.org/abs/2507.09852. Direct source pinned here is a later v2.0.0; not automatically identical to v1 paper implementation.
5. IETF RFC1812 (IPv4 TTL, network forwarding): https://www.rfc-editor.org/rfc/rfc1812.html; RFC8200 (IPv6 Hop Limit): https://www.rfc-editor.org/rfc/rfc8200.html; IEEE 802.11 original standard: https://pdos.csail.mit.edu/archive/decouto/papers/802.11.pdf.
6. "AoI- and DS-Enhanced Cooperative Search for Multi-UAV Systems Under Spatially Structured Communication Constraints", Electronics 2026: https://www.mdpi.com/2079-9292/15/9/1875. Novelty must be distinguished from this recent work; DO NOT assume Q1/A*.
7. FANS hardware study at 2025 international ns-3 conference: https://doi.org/10.1145/3747204.3747223, useful gap to real-world network interference.

Q1 is journal ranking by JCR/SCImago year/category; CORE A* is conference-specific and not applicable to journals.

## 6. Verdict and next tasks

GO for **the locked motion-only V157/V160 baseline** to proceed to bounded Pilot. GO for separate **V165 opt-in PHY capture ablation** if test and CUDA gates pass, but do not silently replace frozen baseline with capture=ON. NO-GO for "exact UavNetSim packet-event parity" or "all bugs eliminated / 100% scientific validity" or "MATD3/MASAC converge" until further targeted experiments. Repeatable traces, all source, original V163 full ZIP (nested V162/V161/V160), previous and final passing logs, and SHA manifests are archived with machine reports.

Paper-ready sentence: "We employ a CUDA/Warp event-driven seven-state IEEE 802.11b DCF surrogate parameterized using UavNetSim PHY/MAC constants. Direct original-SimPy packet-event tests match isolated DATA/ACK timing but reveal receiver capture and MAC retry/TTL differences. We implement an optional strongest-signal same-slot capture ablation while preserving the frozen two-action XY baseline."
