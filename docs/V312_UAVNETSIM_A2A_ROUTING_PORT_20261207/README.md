# V312 — UavNetSim A2A + NVIDIA Warp Greedy / DSDV, 07/12/2026

**Trạng thái:** Đã triển khai và thử CPU/CUDA. Không phải port toàn bộ UavNetSim hoặc chứng minh MATD3 hội tụ.

Nguồn upstream: https://github.com/Zihao-Felix-Zhou/UavNetSim — commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed. V311 sinh PHY/MAC/A2A defaults từ bảy file UavNetSim gốc; V312 bổ sung kiểm tra commit + SHA256 của 11 file routing, MAC, packet, TTL và metrics.

## 1. Các phần UavNetSim đã port

| Chức năng | File gốc UavNetSim | Warp V312 |
|---|---|---|
| PHY A2A LoS/NLoS | phy/a2a.py | Mô hình LoS free-space exponent2; NLoS urban exponent3 + 12 dB, kế thừa snapshot V311 |
| IEEE 802.11b / MAC CSMA/CA | utils/config.py, mac/csma_ca.py | DIFS, SIFS, ACK, CW, retry, queue200, overlap SINR, ACK state; các tình huống bounded SimPy-Warp đã test |
| Greedy | routing/greedy/greedy_neighbor_table.py | Chọn láng giềng có 3D Euclidean distance tới đích nhỏ hơn sender, có local minimum; HELLO qua A2A MAC thật |
| DSDV | routing/dsdv/dsdv_routing_table.py | Destination sequence number, hop metric, self seq +2 khi gửi định kỳ, expiry và poisoning routes |
| TTL khi retransmission | mac/csma_ca.py, entities/packet.py, entities/drone.py | Q upstream TTL riêng tăng trên mỗi DATA TX, gồm retry; receiver từ chối ở TTL >= n_radios + 1 |
| PDR và delay | simulator/metrics.py | Unique GCS offers, successful GCS deliveries, PDR tại cutoff, E2E delay, bits delivered, HELLO count theo world |

Greedy và DSDV là hai ROUTING MODE thay thế nhau, không chạy cùng lúc. Chỉ bật qua launcher V312. Chế độ mặc định routing_profile=legacy để bảo vệ V298-V311. PHY đã khóa analytic A2A, KHÔNG bật Sionna RT.

## 2. Vì sao không port Sionna RT/đa kênh ngay

Sionna RT ray tracing đắt hơn nhiều so với A2A, không phù hợp tính toán event mạng cho 1024 world CUDA theo cách hiện tại. UavNetSim có sẵn analytic A2A riêng nên V312 dùng A2A đúng nhu cầu. Đa kênh KHÔNG đồng nghĩa ray tracing: source có channel assignment 1,6,11 và overlap abs(channel1-channel2)<5, nhưng phải port packet channel, sensing, ACK channel và collision đồng bộ. V312 giữ single-channel PHY/MAC để tránh thay thầm thí nghiệm chưa qua parity.

## 3. Thay đổi code

**Mới:** research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py; research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py; scripts/gpu/run_v312_uavnetsim_routing_a2a.py; scripts/gpu/v312_uavnetsim_routing_contract.py; tests/test_v312_uavnetsim_route_port.py.

**Nối mode opt-in vào source cũ:** gpu/state_v67.py, layout_v67.py, kernels/reset_v67.py, kernels/mac_v67.py, kernels/events_v67.py, kernels/mission_v89_hello_peer.py, runtime_v67.py, mission_v79.py, mission_v79_parameters.py, scripts/gpu/run_v81_real_rollout.py, scripts/gpu/effective_manifest_v304.py.

File source UavNetSim chính thức được giữ trong third_party/UavNetSim, submodule nguyên vẹn. V311 snapshot tự sinh không chỉnh bằng tay. Khóa nguồn routing bằng 11 hash trước khi training.

## 4. Bằng chứng đo thực tế

| Kiểm tra | Kết quả |
|---|---|
| Pytest trên RTX3060 gồm tests V312/V311/V309/V308/V307/V302/V298 | **88 passed** |
| Sandbox CPU broad regression | **135 passed, 29 skipped, 1 deselected**; test deselected là historical V299 frozen-source |
| CPU/CUDA same seed real packet+route+metric parity | **2 passed** (Greedy, DSDV) |
| Greedy source Python oracle vs Warp | PASS source best-neighbor/local-minimum scenarios |
| DSDV source Python oracle vs Warp | PASS source seq/metric/stale seq and link-expiry poisoning |
| Real 3-node 0→1→GCS 2-hop A2A/CSMA | PASS both routing modes |
| Source MAC retry TTL lost ACK | PASS CPU/CUDA; 2 successful ACK send attempts then 3 TTL rejects, source drop semantics |
| Greedy 1024 env ×2 steps | integration_pass=true, pinned source guard PASS |
| DSDV 1024 env ×2 steps | integration_pass=true, pinned source guard PASS |
| DSDV MATD3, 128 env ×5 steps | 5 actual learner updates, integration_pass=true |
| 100x Solo critical self-audit | 4/4 selected gates PASS, **not independent reviewer** |

**PDR warning:** 1024env×2 steps generated 6144 GCS offers and received 6144 in both source-mode runs, but all 1024 worlds have packet cohorts younger than their 10-second TTL. **100% at cutoff is NOT matured, full-episode PDR**. Window goodput (received bits / elapsed time) is not the exact same quantity as upstream's mean packet_length / per-packet latency; these are disclosed separately in output.

## 5. Differences needing further work

- Not full original DSDV event scheduling: triggered update on broken link and check_waiting_list, arbitrary asynchronous event interleaving and Random state streams not strictly equivalent, even though core route table rules and PHY test cases match.
- Greedy original reads destination Drone.coords in simulator; V312 network router has route_xyz; actor observation still does NOT gain destination oracle. This is source-model routing semantics, document before benchmark comparison.
- Custom DS evidence application, GCS E2E ACK watermarks, data-mule, blackout zones, 3D project geometry, AoI and MATD3 remain separate.
- Original Sionna RT, multiple channels, other alternative UavNetSim routing protocols (GRAD/OPAR/QGeo/QFANET/QMR/QRouting) or alternative MAC (ALOHA, TDMA) are NOT ported. Do NOT say whole-UavNetSim is ported.
- PDR mature-cohort through reset and full-episode multi-seed training are not validated. MAC receiver lock and capture equivalence holds only bounded tests.
- No GitHub push/commit in this task.

## 6. Run

From repo root with Warp/CUDA Python environment and pinned UavNetSim git submodule:

    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
    python scripts/gpu/generate_v311_uavnetsim_source.py --check
    python -m pytest -q tests/test_v312_uavnetsim_route_port.py tests/test_v311_uavnetsim_single_source.py tests/test_v308_upstream_simpy_timeline_parity.py

DSDV 1024 world smoke (no updates):

    python scripts/gpu/run_v312_uavnetsim_routing_a2a.py --routing dsdv --algorithm matd3 --envs 1024 --steps 2 --batch-size 2048 --learning-starts 4096 --replay-capacity 65536 --allow-no-updates --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 --output /tmp/v312_dsdv.json

Replace routing value with greedy for Greedy. Actual mini MATD3 updates:

    python scripts/gpu/run_v312_uavnetsim_routing_a2a.py --routing dsdv --algorithm matd3 --envs 128 --steps 5 --batch-size 128 --learning-starts 128 --replay-capacity 4096 --updates-per-step 1 --uniform-warmup-transitions 128 --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 --output /tmp/v312_train.json

A source ZIP without .git cannot independently run the fail-closed source verifier; restore/extract into an actual Git checkout with pinned UavNetSim submodule. Full evidence JSON/logs attached in evidence/.
