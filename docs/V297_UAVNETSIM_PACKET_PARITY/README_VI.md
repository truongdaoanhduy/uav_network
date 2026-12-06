# V297 — UavNetSim nguyên bản ↔ V296 Warp GPU: kiểm toán packet-level parity

Ngày: 2026-12-06. **Chỉ kiểm toán và tạo script kiểm chứng; không sửa code MATD3, reward, kịch bản V296 hay production networking kernels.**

**Phán quyết xác minh bằng chạy thật:** Strict packet-level parity với UavNetSim **KHÔNG ĐẠT**. Dù 3 mốc timestamp của gói đơn lẻ khớp, ít nhất hai phản ví dụ trực tiếp (capture và hop TTL khi ACK loss) làm kết quả packet khác nhau.

- UavNetSim original Git commit: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, https://github.com/Zihao-Felix-Zhou/UavNetSim/tree/c2703f24eb58cdb557a5f67ded5c7b0368a964ed. Source nguyên bản, không sửa.
- Frozen V296 MATD3 GPU training source: `6dbc79081c62d95d44a0b9285d54a6348a7c7348`; scenario SHA256 `5b447000ff5e52d7e1a97f24afed90824c05d796b67d35f94084507b4b8e8186`.
- Probe GPU: NVIDIA RTX 3060, Warp CUDA `cuda:0`, current MAC PRNG `mac_rng_v251` SplitMix64. RNG V163 cũ bị lỗi thời, V297 tạo script mới đồng bộ hàm RNG đang thực thi. Probe ép slot đầu tiên để kiểm MAC tương đương khi cùng input; đây không phải chứng minh random-seed parity.

## I. Thành phần có trong UavNetSim

| Thành phần | Upstream gốc | V296 |
|---|---|---|
| IEEE 802.11b / carrier 2.4GHz | `utils/ieee_802_11.py`; có | Cùng thông số |
| BW 22MHz, bitrate 2Mbps | Có | Có, dùng để tính noise/airtime |
| CSMA/CA, DIFS50µs, SIFS10µs, slot20µs | `mac/csma_ca.py`; có | Warp DCF tự viết |
| CW_MIN31, retry5 | `utils/config.py`; có | Cùng scalar nhưng backoff support khác |
| HELLO và routing tables | `routing/dsdv/*`; có | HELLO-DV + path masks khác cấu trúc |
| Interference, SINR, collision | `phy/channel.py`; có | PHY Warp riêng |
| DSDV | Có, nhưng routing **default gốc là Greedy** | Không chạy DSDV original |
| Sionna RT | Có; `CHANNEL_MODE="online"` default | Không dùng; free-space + simplified rooftop diffraction |
| SimPy | Có; `Resource(capacity=1)`, `Environment` | Warp custom event scheduler |
| Pure ALOHA, TDMA | Có | Chọn CSMA/CA, không dùng các chế độ kia |

Config upstream: Tx0.1W; CCA −82dBm; 802.11b SNR6dB; queue200; packet lifetime10 giây; 1024B DATA payload default. V296 có 7 radio (6 UAV + GCS) và queue64 thay vì default.

## II. Khác biệt MAC và mạng

1. **CW endpoint:** Upstream `randint(0,CW-1)`, nên CW31 cho 31 slots `[0,30]`, mean 15 slots=300µs. V296 frozen Warp `cw_inclusive_upper=1` nên 32 slots `[0,31]`, mean 15.5 slots=310µs. Các probe controlled dùng `--cw-mode upstream`, tức điều chỉnh điều kiện test, không phải hành vi V296 mặc định.
2. **Frame bytes:** UavNetSim default payload 1024B, PHY frame 8656bits tại 2Mbps: 4328µs. Warp packed DATA frame có `280 + 32*n_entries` µs: 1 entry=312µs, tối đa 62 entries=2264µs. Ca đơn `single_312` của upstream dùng custom 20B payload để đạt 312µs, trong khi Warp dùng 8B evidence entry và framing khác. **Matched airtime không chứng minh wire-format parity.**
3. **SimPy↔Warp scheduler:** Upstream xử lý packet theo SimPy resources/generators/interrupts; Warp dùng SoA event machine và simultaneous ready mask. Cùng DIFS/SIFS không bảo đảm cùng order mọi sự kiện.
4. **Capture:** Upstream SINR per-packet nhận tín hiệu mạnh hơn khi 2 UAV cùng phát; frozen Warp có `enable_strongest_capture=false` và first-lock, tại t382µs GCS chưa nhận packet. Chỉ bật `--enable-strongest-capture` **trong probe** thì counter nhận tại 382µs khớp upstream; V296 không bật.
5. **Hop TTL khi retry:** UavNetSim `DataPacket.increase_ttl()` mỗi MAC reTX, kiểm hop limit trong receive; Warp retry và hop lifetime không giống. ACK-loss test: upstream có 2 ACK TX trước 3 `ttl_exceeded` drops; Warp có 5 ACK TX, 5 retries, 1 drop. **Hop TTL khác với packet lifetime 10s.**
6. **Routing:** Upstream DSDV advertised table, sequence update và purge; Warp HELLO path-vector expiry, path mask chống loop, tối đa 6 hops, không phải DSDV. Probe này không kích hoạt timers đầy đủ nên **chưa chứng minh routing parity**.
7. **Queue:** UavNetSim 200 packet/tx queue. V296 64 packet/radio; SoA network footprint tại 1024 env: queue32 ~471.62MiB, queue64 ~585.16MiB, queue127 ~808.67MiB. Queue200 bị layout chặn do `active_slot:int8` và `Q_V67_MAX=127`. Chọn queue64 để giữ VRAM, nhưng behavior khi tắc nghẽn có thể khác.
8. **Radio rooftop:** V296 `rooftop_knife_edge` là dominant-edge xấp xỉ ITU-R P.526; không chạy Sionna RT hoặc sử dụng tham số urban scalar 12 dB mỗi building trong preset này.

## III. Kết quả chạy thật pin upstream ↔ current GPU

Phạm vi: 1–2 senders, fixed A2A LoS, no mobility/HELLO/DS, first backoff slots matched bằng intervention, custom airtime. Test không đại diện toàn bộ V296 6 UAV + GCS.

| Gate | UavNetSim SimPy | Warp GPU | Status |
|---|---|---|---|
| Single DATA TX start | t50µs | t50µs | MATCH timing |
| MAC ACK TX start | t372µs | t372µs | MATCH timing |
| MAC ACK RX complete | t492µs | t492µs | MATCH timing |
| Collision: 2 nodes TX together, t382µs | Sender1 delivered, SINR~12.04dB | GCS recv counter=0 | **MISMATCH** |
| Optional strongest-capture probe, t382µs | Sender1 delivered | GCS recv counter=1 | FIRST-RX outcome matches, V296 OFF |
| ACK loss | 2 ACK TX, 3 drops due TTL | 5 ACK TX, 5 retries, 1 drop | **MISMATCH** |
| 1024B vs native packed DATA | 4328µs | 312..2264µs | **MISMATCH** |

Programmatic receipt `V297_PARITY_RECEIPT.json`: `status=VERIFIED_EXACT_MATCH_IN_CONTROLLED_SINGLE_PACKET_BUT_STRICT_UAVNETSIM_PARITY_DISPROVEN`; `parity_proven=false`. JSON includes SHA256 of current kernel source and of the 10 trace/comparison JSON files. Upstream commit and immutable source checked by runner.

**Tests:** 11/11 new V297 tests PASS, combined 73 PASS / 2 deselected / 7 subtests PASS. Two old launcher SHA-pin tests V151/V157 fail if included (learner file changed relative to historical frozen hash), independent from this packet parity audit. Keep both failures in evidence instead of hiding or editing older pinned launchers.

## IV. E2E ACK watermark, timestamp và data mule

**E2E ACK watermark**: `ack_origin_gen[e,sender,destination,origin*400+cell]` lưu newest ACKed *generation* cho 1 ô DS do 1 origin UAV sinh ra. Nếu UAV0 gửi evidence cell42/gen12 tới UAV1, nhận E2E ACK từ UAV1 thì UAV0 có thể bỏ entry gen≤12 khi lần sau gửi cho **cùng UAV1**. **UAV1 đã ACK không có nghĩa GCS đã có evidence.** MAC ACK chỉ xác nhận qua hop còn E2E ACK gắn với DATA seq.

**Chống gửi lại evidence cũ:** Khi chuẩn bị gói, `gpu/kernels/inject_v67.py` kiểm `ledger_gen > ack_origin_gen`. Khi nhận gói, `gpu/kernels/mac_v67.py` dùng `ledger_gen`, số đếm pos/neg và các vòng dedup packet seq để tránh lặp/ghi đè. Generation đóng gói bằng timestamp có trần int16; cùng timestamp nhưng count thay đổi không thể phân biệt chỉ qua gen-only ACK, nên không gọi đây là hệ thống byte-exact theo UavNetSim.

**Data mule:** UAV B nhận ledger có origin từ A, lưu và chờ cơ hội gửi/relay về GCS khi topology thay đổi; khác relay cần tuyến liên tục ngay thời điểm gửi. V296 bật peer và data-mule, nhưng GCS-first heuristic có thể làm peer action ít được chọn khi có route GCS. Bật tính năng không tự chứng minh nó hiệu quả.

**62 entries ×8 bytes:** `K_V67=62`; mỗi entry 2×uint32: word0 chứa origin, cell, generation; word1 chứa counts positive/negative 2×uint16. Tối đa 496 byte evidence cộng overhead riêng. Airtime 280+32*n_entry µs. Đây là ứng dụng DS riêng, UavNetSim default dùng payload 1024 byte khác.

**HELLO telemetry:** UAV phát vị trí XY và vận tốc VxVy trong HELLO; receiver chỉ lưu cache nếu frame thực sự được giải mã, TTL2s; Actor nhận tối đa 5 neighbor×7 values với age và validity. Extra airtime HELLO=440µs so với legacy360µs, tức tăng 80µs tương ứng 20B. Hữu ích cho tính relative position/speed không oracle (Zhang-inspired); tính cần thiết cho Actor phải chứng minh bằng obs ablation, chưa chứng minh từ code.

**Xue vs V296 blackout:** Xue mô hình hóa buffer rồi đồng bộ thẳng vào global DS sau khi thoát vùng blackout. V296 không fuse ngay: phải truyền packet tới GCS trực tiếp, theo multihop route hoặc thông qua PEER; GCS chỉ update sau RX. Do đó V296 không tái lập công thức delay/synchronization của Xue.

**GCS evidence delay và target confirmation:** `gcs_latest[cell]` giữ generation mới nhất; `gcs_last_rx_us[cell]` thời gian microsecond GCS nhận. `delay=max(0,(rx_us-epoch_us)/1e6 - generation_seconds)`. GCS computes DS from **received** evidence then condition `m(F)>=0.95`. Trong reward/evaluation, simulator dùng truth để phân biệt true positive và false positive; không gửi ground truth cho Actor. Freshness bonus với true delivery là `6*exp(-delay/60)`. Age-of-Information tại thời điểm hiện tại `max(0,t-gcs_latest[cell])` không đồng nhất với delivery delay.

## V. Vì sao các thành phần UavNetSim bị bỏ/viết lại?

| Không trực tiếp chạy | Lý do thiết kế | Giới hạn |
|---|---|---|
| Sionna RT | Chi phí ray tracing/scene quá lớn để gọi trực tiếp trong mỗi bước của 1024 GPU env; chọn analytic RF nhanh | Không có multipath RT; phải hiệu chuẩn PHY |
| DSDV nguyên bản | Python per-node tables/seq process trên SimPy không được port; custom HELLO path-vector GPU | Không có DSDV behavioral equivalence |
| SimPy scheduler | CPU process/resource không chạy vectorized CUDA; viết lại GPU event scheduler | Event ordering/ACK/retry khác |
| Pure ALOHA/TDMA | Benchmark chủ đạo đã chọn CSMA/CA, không cần chạy đồng thời ba MAC | Thiếu hai MAC baseline nếu tuyên bố hiệu năng CSMA tốt nhất |
| Learned TX power | User bảo để sau; hiện tx=0.1W | Không có power-control policy |
| Learned SILENT/GCS/PEER | User bảo để sau; hiện local rule ưu tiên GCS | Không có learned communication policy |

## VI. Chứng minh packet-level parity thế nào?

Parity chỉ có ý nghĩa khi hợp đồng mô phỏng hai bên tương đương. Đề xuất các gate:

1. **Spec/source:** source pin, packet encoding/framing bytes, CW endpoints, RNG distributions, microsecond units, queue, ACK, retry/hop TTL vs lifetime. Hiện **FAIL**.
2. **PHY:** đóng băng link gain và test no-interference/hidden terminal/strong-weak capture, SINR threshold; so per-packet decode. Hiện **FAIL** collision capture trong frozen mode.
3. **MAC:** deterministic first backoff, freeze/restart, simultaneous start, ACK loss, timeout, retry+drop; so từng event. Hiện **PARTIAL** single packet; **FAIL** loss.
4. **Routing:** 1-hop/2-hop/6-hop, HELLO expiry, route loops, DSDV seq, recover links, path decisions. **NOT TESTED head-to-head**.
5. **App:** same evidence schema/bits, multi-origin ledger, generation/ACK, dedup, data mule, TTL. **NOT SAME SCHEMA**.
6. **Statistical validation:** 30+ seeds, matched stochastic traffic, PDR, latency, jitter, throughput, drops, retries, AoI, CI. **NOT RUN**. Distribution similarity không chứng minh event bit parity.
7. **Mission-level:** same frozen 6 UAV topology/obstacles/packet-driven network/sensor and fixed motion policy → compare GCS deliveries/DS/reward; only after lower-level gates. **NOT RUN**.

Hai counterexample ở Gate2/3 đã đủ **bác bỏ strict parity** hiện tại. Việc runner trả exit 0 có nghĩa là **phép kiểm thử kết luận nonparity thành công**, không phải toàn hệ thống tương đương.

## VII. Reproduce

Chạy trong root Git branch `experiment/v297-uavnetsim-packet-parity-20261206` với Python có simpy/warp/torch/numpy/matplotlib/scipy/pandas/shapely, CUDA. UavNetSim nguyên bản phải ở pinned commit.

```bash
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
python scripts/gpu/v297_full_upstream_warp_packet_parity_gate.py \
  --upstream /workspace/UavNetSim_V297_PIN_C2703F24 \
  --output-dir /workspace/v297_packet_parity_rerun \
  --device cuda:0

python -m pytest -q tests/test_v297_current_upstream_warp_parity.py
```

Runner không sửa UavNetSim original, YAML frozen hoặc các kernel network. Output directory **phải nằm ngoài source trees**.

## VIII. Evidence and source paths

- `upstream_simpy/*.json`: raw trace SimPy từ code UavNetSim gốc.
- `warp_cuda/*.json`: current Warp-V251 GPU snapshots.
- `ablation_capture/collision_capture.json`: opt-in capture trong probe, **không** ảnh hưởng V296.
- `production_cw/single_312.json`: captured CW frozen.
- `REAL_UPSTREAM_VS_FRESH_CUDA_COMPARISON.json`: exact matching timestamps và mismatches.
- `V297_PARITY_RECEIPT.json`: hashes, scope và scientific status.
- `targeted_regression_clean.log`, `targeted_pytest_initial_failures.log.gz`: test results (bao gồm inherited exceptions).

Nguồn:
- UavNetSim original: https://github.com/Zihao-Felix-Zhou/UavNetSim
- UavNetSim paper: https://arxiv.org/abs/2507.09852
- Xue (2026): https://doi.org/10.3390/electronics15091875
- Zhang (2024): https://doi.org/10.1109/TIV.2024.3352581
- Code V296: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`, `mac_v67.py`, `mac_rng_v251.py`, `inject_v67.py`, `mission_v89_hello_peer.py`, `layout_v67.py`, `gpu/kernels/roof_diffraction_v250.py`, `scripts/gpu/run_v295_matd3_reference.py`.

**Kết luận:** V296 dùng UavNetSim-inspired networking và một phần thông số IEEE 802.11b khớp, **không** phải port bit-exact/packet-event-exact. V297 cung cấp bằng chứng tái lập để xác nhận những gì khớp và hai phản ví dụ những gì không khớp.
