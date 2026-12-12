# V300 — Kiểm toán toàn bộ networking của kịch bản UAV dùng UavNetSim A2A / Warp GPU

**Ngày:** 07-12-2026, giờ Việt Nam. **Nhánh:** `experiment/v300-a2a-network-full-audit-20261207`. **Mã nguồn UavNetSim chuẩn:** `c2703f24eb58cdb557a5f67ded5c7b0368a964ed` (git submodule `third_party/UavNetSim`), MIT.

## Phạm vi và tuyên bố

**Đã chọn và chạy thực tế**: `uavnetsim_a2a` (`free_space` khi LoS; `urban` khi NLoS) trong kịch bản V298 GPU. 6 UAV + GCS, 1km × 1km, 20×20 DS map, 15 targets, 10 tòa nhà cao 110m, 3 blackout circles (100–140m), UAV altitude50m, GCS(0,0,0), seed44. Bộ đo V300 **giữ nguyên production network code**, chỉ thêm audit scripts/tests/evidence, không thay thuật toán MATD3, reward hay YAML V296.

**Không** công bố code là port đầy đủ UavNetSim: một số scalar IEEE802.11b và công thức A2A khớp; DSDV/SimPy/wire-format/queue/retry TTL không parity. UavNetSim A2A chủ yếu là **mô hình kênh**: MAC và routing Warp vẫn là implementation riêng. Mọi phần mới có kiểm thử tương ứng và giới hạn cụ thể.

## A. UAV→UAV có gì?

1. **PHY:** UAV0↔UAV1 có channel gain theo UavNetSim A2A, obstacle LoS bằng hình học 3D, cùng noise/SNR/interference/CCA; hard-blackout trong V298 làm gain=0 nếu đầu phát hoặc thu ở vùng blackout.
2. **HELLO broadcast** mỗi `HELLO_INT_US=500000` µs (0,5s), radio GCS cũng là node của giao thức. Packet được tranh chấp qua CSMA/CA. Chỉ HELLO **giải mã thành công qua PHY/MAC** mới cập nhật local route và local cache. Route TTL =2s; stale invalidated.
3. **Neighbor cache**: sender snapshot XY/VX/VY khi frame HELLO bắt đầu phát; receiver cập nhật 4 trường khi thực sự nhận. Actor adapter lấy 5 peers ×7 feature (DX,DY,DVX,DVY,valid,age,distance) trong 95D actor. Distance là redundant từ DX/DY; 35D HELLO actor cần ablation để chứng minh lợi ích; không nên bỏ HELLO khỏi networking.
4. **Routing**: mỗi UAV tự lưu next-hop, path length, visited path mask, expiry; routing qua HELLO/path-vector được quảng bá, không phải upstream DSDV; không được dùng vị trí thật của UAV khác để chọn peer ở mode `decentralized_peer_select=True`.
5. **DATA UAV→UAV**: action2 được phép nếu action mask/dirty ledger/route hợp lệ; DATA mang <=62 DS entries, 8bytes/entry (origin, cell, generation, poscount, negcount), không phải số bytes giống packet UavNetSim. Receiver merges ledger và gửi **E2E ACK ứng dụng** tới source; MAC ACK xác nhận mỗi hop truyền thành công.
6. **Relay**: nếu app destination=GCS mà next-hop=UAV1, UAV1 chuyển packet trên radio mà không phải app delivery tại UAV1; packet GCS chỉ tăng khi DATA đến GCS.
7. **Store–carry–forward/data mule**: UAV1 nhận app DATA từ UAV0 (điểm đến là UAV1), giữ ledger đa nguồn, rồi khi chính sách bảo gửi GCS có tuyến thì UAV1 đóng gói evidence từ UAV0 chuyển tới GCS. **Không tự động đẩy GCS nếu chỉ action peer**.

## B. UAV→GCS có gì?

- GCS node7, tọa độ (0,0,0); không có UAV physical battery/motion; tham gia HELLO, MAC ACK, E2E ACK. Được route trực tiếp (next hop GCS) hoặc qua 1–6 hops.
- V298 fixed communication rule: ưu tiên action1 gửi GCS nếu có route+dirty+mask, nếu không thì action2 peer có route+dirty, nếu không silent. *Không learned TX power, learned communication action*.
- GCS nhận DATA mới thực sự cập nhật `ledger_{pos,neg,gen}[gcs][origin][cell]`, `gcs_latest`, `gcs_last_rx_us`; reward/evaluation tính DS confirmation threshold 0.95 từ evidence GCS thực nhận. MAC ACK ≠ app E2E ACK ≠ target-confirmed. Ground truth chỉ dùng reward/eval; không cho Actor đọc.
- AoI của bằng chứng GCS: age(t)=max(0,t−generation_latest); one-packet last-delivery delay=max(0,t_rx−generation). Hai chỉ số khác nhau, rất dễ nhầm.
- V298 chưa có GCS-downlink broadcast updated DS map/policy commands. GCS chủ yếu là endpoint + ACK, không phải synchronization central oracle.

## C. Đối chiếu 15 thông số UavNetSim gốc

**Chạy máy, không chép tay:** `scripts/gpu/v300_uavnetsim_network_contract.py` đọc trực tiếp `utils/config.py` của upstream pinned commit, tạo actual scenario params và assert 15 scalar values. `network_contract.json` ghi **15/15 matched**:
Tx0.1W; carrier2.4GHz; BW22MHz; bit rate2Mbps; SNR threshold6dB; CCA−82dBm; DIFS50µs; SIFS10µs; slot20µs; CW_MIN31; MAX_RETX5; MAC ACK length240 bits (120µs); timeout180µs; packet lifetime10s; noise4.38957709293155×10^−13W.

Khác nhau cố ý hoặc chưa được port (12 loại, xem `network_contract.json`):
1. Gốc `CHANNEL_MODE=online` (Sionna RT), **chọn UavNetSim-supported A2A free_space/urban** tại V298.
2. CW support `[0,CW-1]` khớp nhưng random source Python Random gốc vs Warp SplitMix64 khác; seed không đảm bảo packet parity.
3. UavNetSim PHY interference tính phần thời gian overlap; Warp peak/time-block lock/SINR; strongest capture chỉ gần tương đương khi bắt đầu cùng slot.
4. DSDV original / Greedy original default vs custom path-vector HELLO/path mask.
5. UavNetSim queue200 vs Warp64, bị giới hạn tối đa127 do active_slot int8; memory vs buffering trade-off.
6. HELLO frame 360µs UavNetSim vs 440µs Warp (+20B telemetry), overhead vì Actor cần vị trí/vận tốc peer.
7. Upstream default DATA 1024B vs compressed DS entries <=62×8B + custom frame overhead.
8. Hop TTL + MAC retry gốc tăng TTL khi re-TX; Warp hop TTL/timestamp khác — **bằng chứng thất bại parity**.
9. GCS radio node7 + belief fusion là application extension riêng.
10. Hard blackout vùng tròn là scenario extension riêng; UavNetSim gốc không có exact hard outage geometry.
11. SimPy scheduler/resource vs CUDA Warp event state machine.
12. DS E2E ACK watermarks / generation / data mule riêng.

## D. Kiểm tra bằng packet thật theo tuyến

Real CUDA `scripts/gpu/v300_controlled_a2a_paths.py` (e=1, seed44, 7 radio, A2A enabled, CW0 capture ON; các node không tham gia radio muted để cách ly phép thử):

| Case | Condition | Evidence |
|---|---|---|
| Direct UAV0→GCS | A2A direct GCS SNR ~1745 linear | 1 DATA GCS, 2 MAC ACK (DATA + E2E), 1 E2E ACK, no drop |
| UAV0→UAV1→GCS (app data mule) | UAV0 sends action2 to peer, peer later sends action1 to GCS | 1 peer DATA before 1 GCS DATA, 4 MAC ACK, 2 E2E ACK; same cell3 gen3 arrives GCS |
| Multihop UAV0→UAV1→GCS (destination remains GCS) | Building blocks direct SNR 0.011 linear (<3.98); two links SNR219.61 and214.38 | route[0→GCS]=UAV1, 2 hops; GCS DATA1, MAC ACK4, app E2E ACK1, GCS gen3 |

`controlled_paths.json` contains all snapshots and assertions. Exact forced topology test does **not prove packet event identity with upstream SimPy**.

**Blackout** `scripts/gpu/v300_blackout_reconnection.py` real CUDA: when UAV inside circular blackout, gains to peer+GCS=0, no route, action1 cannot send. Source retains gen3. It exits blackout; PHY gain returns; HELLO route rebuilt; DATA reaches GCS with E2E ACK. `blackout_reconnect.json` has machine-checked assertions. This behavior is an extension over UavNetSim and is not instant Xue-style global fusion.

## E. Stress network with 1024 V298 worlds and moving UAVs

Actual WarpParallelMissionV288, parameters from dedicated V298 YAML + V298 exact runtime overrides, no safety shield; **scripted_waypoint spread controller instead of trained MATD3 Actor** to stress connectivity. e=1024, 90 vector steps, seed44, 6 agents/env, 10 independently randomized buildings, 3 randomized blackout circles, DS evidence from actual sensor. Four fixed-comm modes tested, same geometry/actions for each mode (each trial constructs same seed44 world).

| Metric aggregate over 1024 env | GCS-first fallback peer | GCS-only | Peer-only | Silent |
|---|---:|---:|---:|---:|
| app requests GCS | 209581 | 215682 | 0 | 0 |
| app requests PEER | 138710 | 0 | 336780 | 0 |
| delivered DATA GCS | 202986 | 209716 | 0 | 0 |
| delivered DATA peer | 125294 | 0 | 314862 | 0 |
| MAC ACK | 888137 | 647200 | 673033 | 0 |
| app E2E ACK | 327014 | 209205 | 314154 | 0 |
| retry events | 499151 | 276640 | 435693 | 0 |
| packet drops | 20927 | 6125 | 22447 | 0 |
| TTL drops | 407 | 279 | 192 | 0 |
| route-loop drops | 171 | 142 | 93 | 0 |
| true target confirmations GCS (cumulative across env) | 2334 | 2200 | 0 | 0 |
| false-positive confirmations *ever* | 642 | 595 | 0 | 0 |
| GCS received DS cells/env (mean) | 91.66 | 87.53 | 0 | 0 |
| overflow worlds | 0 | 0 | 0 | 0 |

At t=90s for GCS-first: direct GCS PHY SNR link fraction18.49%; valid GCS routing fraction41.05% (of all 6144 UAVs); multihop route fraction22.90% (of 6144 UAVs). Mean valid decoded HELLO peers per UAV1.054 (max5), reflecting sparse topology; many peers stale/blocked. Avg GCS-origin distance after spread ~898m. Mean age of GCS's latest received evidence for known cells 77s, but mean/median **last-delivered packet latency** is not same: median 0.006268s; p95 9.008s.

The `202986 / 209581 = 96.85%` ratio is **received/offered as-of-stop**, not final per-cohort PDR because unexpired offered packets may still be delivered within TTL 10s. The `stats_drop` number counts varied drop events (retries/other), **not number of unique lost DATA**. `max_queue_depth=4` only final snapshot, not peak occupancy during the 90s. No hard assurance of queue headroom in every event.

All 1024 worlds in this stress test had 0 MAC overflow, 0 PDR-invalid, and 0 mission done by t90. The separate full-horizon audit is in FULL_HORIZON_ADDENDUM_VI.md; neither test proves successful mission completion or RL policy convergence. The actor adapter produces 95D; `obs_dim_raw=549` (549 baseline raw features before 95D adapter).

**Control near spawn:** independent 128-env ×24-step motion stationary: all physical peers/GCS in range (100% SNR), all route via GCS, GCS-first requests17664, peer0; shows why need moving test to exercise peer.

## F. Original SimPy vs current CUDA MAC, live trace comparison

Run actual pinned original UavNetSim `scripts/gpu/v163_original_simpy_packet_event_probe.py` vs current Warp SplitMix64 `scripts/gpu/v297_warp_current_packet_probe.py --cw-mode upstream --enable-strongest-capture --device cuda:0`, same microsecond geometry and controlled airtime 312µs. (Upstream 20B DATA payload artificially matches 312µs but **different bytes** than Warp DS 8B entry.)

| Controlled case | Original UavNetSim SimPy | Warp CUDA A2A/MAC | Status |
|---|---|---|---|
| single312 | success1, MAC ACK1, delay492µs | GCS success1, MAC ACK1, no retries | MATCH controlled outcome |
| simultaneous collision312 | DATA RX success2, ACK success2, 1 interfered PHY failure | DATA RX2, MAC ACK2, retry1; initial strongest frame received at t382µs | MATCH first capture & aggregate outcome, not full parity |
| ACK lost312 | Data TX5, MAC ACK TX2; 3 hop TTL exceeded drops, data success5, MAC ACK RX0 | GCS1 unique, MAC ACK0, retries5, drop1, TTL drops0; **5 ACK TX** | **MISMATCH** |

Original MAC UavNetSim `mac/csma_ca.py` increments hop TTL at each MAC re-transmission and uses SimPy; GPU uses separate hop/time constraints. The ACK-loss example **disproves strict packet-level parity** despite matching scalar defaults and single/collision examples.

**Important remaining PHY difference**: original `phy/channel.py:Channel._evaluate` weighs interferers by fractional duration overlap, while Warp `mac_v67.py/events_v67.py` accumulates peak interference, keeps one preamble lock and uses block/cross-tick updates. Results can differ on partially overlapping packets. Need separate partial-overlap capture/hidden terminal fixtures before claiming perfect MAC parity.

## G. Tests / quality gates

- Real CUDA bounded direct/peer/data-mule/multihop/blackout: PASS, source-audited and rerun from exact Git HEAD.
- Real 1024 env ×90 steps, GCS-first/peer-only/GCS-only/silent: PASS (no overflow), with heavy retry/drop events; see separate 1000-step stress test in FULL_HORIZON_ADDENDUM_VI.md.
- Live original UavNetSim SimPy vs current CUDA packet timing: mixed match, **ACK/TTL parity FAIL**.
- Initial 13 original network test files: **102 PASS, 1 FAIL** in `regression_initial_legacy_failure.log`. The sole failing test `test_old_original_v163_probe_live_runs_on_capture_modified_kernel_with_flag_implicitly_off` tests *historical* legacy RNG/trace/sourceSHA against newer V251; not a current PHY correctness oracle. Failure preserved verbatim, no production change made.
- Additional V300 bounded tests + 13 original network suites excluding that **explicitly named stale historical fixture**: **111 PASS, 1 DESELECTED**, `NETWORK_REGRESSION_CLEAN.log`. One deselect is **not** a silent pass or fix.
- `strict_uavnetsim_packet_parity_proven=false` in source contract output.

## H. Remaining issues ranked

| Priority | Issue | Consequence | Recommendation |
|---|---|---|---|
| P0 for claim “UavNetSim exact” | Original DSDV vs custom path-vector | Next-hop sequence/loop/expiry may differ | Port DSDV or report custom protocol+parallel source tests |
| P0 for claim “MAC exact” | Hop TTL/retransmission mismatch (live counterexample) | Different ACK loss/drop process | Add consistent hop budget and parity fixture |
| P0 for claim “PHY interference exact” | Upstream overlap-weighted SINR vs Warp peak block-interference | Different packet pass/collision rate at partial overlaps | Build overlap-direction/hidden-terminal test grid, align semantics |
| P1 | Original queue200 vs Warp queue64 | Buffer overflow/drop distribution under burst not comparable | 64/127 sweep + peak queue occupancy / VRAM; changing to200 requires layout int8→int16 |
| P1 | 312µs test artificially matched lengths; default upstream1024B vs DS≤496B payload | Misleading “packet parity” if only airtime compared | Define app payload & headers aligned; separate network/app validation |
| P1 | HELLO telemetry +20B vs original HELLO | Additional RF control airtime, may affect throughput | Publish overhead; test with/without Actor HELLO but retain routing |
| P1 | Peer-only yields 0 GCS delivery | Peer dissemination alone cannot complete search | Maintain GCS-first + eventual GCS; consider backlog-aware scheduling later |
| P1 | V300 90s heavy retry/drop especially GCS-first | Network reliability/energy trade-off | report unique-seq PDR 10s matured, per-link loss, contention, queue peak |
| P2 | No proof of actor 35D HELLO necessity, distance feature redundant | Observation complexity/learning risk | 95D vs no peer telemetry vs remove 5 distance dimensions under same PHY |
| P2 | Only one full 1000-step seed, three seeds at 90 steps | Not a robust learned-policy evaluation | Run multi-seed learned-policy full horizon and confidence intervals |
| P2 | HELLO0.5s and TTL2s fixed; GCS no DS downlink | Routing staleness and outdated fusion | Sweep intervals, clarify design not UavNetSim original |

## I.1. Kiểm định độ ổn định qua 3 seed (bổ sung)

Đã lặp lại **4 chế độ giao tiếp** với các scene độc lập seed44,45,46; mỗi seed có 1.024 môi trường ×90 bước. Tất cả có overflow=0. Đây là **three-seed engineering robustness sweep**, không phải CI đủ mạnh cho luận văn và vẫn dùng scripted waypoint thay MATD3.

| Seed | GCS packets (GCS-first) | Peer packets (GCS-first) | Retry | Drop event | Target đúng GCS | Route multi-hop (%) |
|---|---:|---:|---:|---:|---:|---:|
| 44 | 202986 | 125294 | 499151 | 20927 | 2334 | 22.90 |
| 45 | 200050 | 130690 | 499376 | 21078 | 2441 | 22.27 |
| 46 | 203359 | 126245 | 491555 | 20799 | 2400 | 22.49 |

Bình quân GCS-first: **202132 DATA tới GCS** /seed, **127410 DATA tới peer**, **496694 retry** và **20935 drop event**. Peer-only vẫn **0 GCS DATA ở cả 3 seed**. Bằng chứng `THREE_SEED_SWEEP_SUMMARY.json` và hai `mission_e1024_s90_seed45/46.json`.

## I. Reproduce

Clone **with original UavNetSim submodule**:

```bash
git clone --recurse-submodules -b experiment/v300-a2a-network-full-audit-20261207 \
  https://github.com/truongdaoanhduy/uav_network.git
cd uav_network
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
export UAVNETSIM_UPSTREAM_SOURCE="$PWD/third_party/UavNetSim"

python scripts/gpu/v300_uavnetsim_network_contract.py \
  --upstream "$UAVNETSIM_UPSTREAM_SOURCE" --output /tmp/network_contract.json
python scripts/gpu/v300_controlled_a2a_paths.py --output /tmp/network_paths.json
python scripts/gpu/v300_blackout_reconnection.py --output /tmp/blackout.json
python scripts/gpu/v300_a2a_mission_network_probe.py \
  --envs 1024 --steps 90 --seed 44 --motion scripted_spread \
  --modes gcs_first peer_only gcs_only silent --output /tmp/network_1024.json
python -m pytest -q tests/test_v300_a2a_network_full_audit.py
```

Use a Python environment with PyTorch/CUDA NVIDIA Warp and the scenario requirements. For original UavNetSim baseline, see V297 original SimPy probe / V300 archived JSON. Never run these benchmarks **as a replacement for a 20k-episode MATD3 experiment**.

All evidence files under `docs/V300_A2A_NETWORK_FULL_AUDIT`. Frozen V298/V296 production kernels and config unchanged in V300. User's unrelated untracked `docs/V283_FULLFLOW_MATD3_EVIDENCE/` untouched. Self-review by the same AI, not independently reviewed.

See also FULL_HORIZON_ADDENDUM_VI.md for the actual complete 1000-step network audit.

Final rerun on pinned GPU source: 111 scoped network tests passed, one explicitly named historical V163 RNG fixture excluded (NETWORK_REGRESSION_FINAL.log). The original legacy failure is retained separately.
