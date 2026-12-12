**Superseded by V316:** See `docs/V316_UAVNETSIM_SOURCE_PHY_MAC_PARITY_20261207/README.md`. V315 concluded two-hop source ACK/DATA overlap not reproducible under GPU half-duplex, but V316 implements original direct PHY ACK and verifies controlled 1–6 hop traces. Historical V315 snapshots remain for regression only.

# V315 — Đối chiếu DSDV và packet trace PHY/MAC gốc UavNetSim

**Ngày kiểm toán:** 07/12/2026. **Source pin:** c2703f24eb58cdb557a5f67ded5c7b0368a964ed. **Repository:** https://github.com/Zihao-Felix-Zhou/UavNetSim

## Kết luận khoa học

**29/29 giá trị nguồn UavNetSim đã kiểm khớp, DSDV events được bổ sung và chứng minh bằng test giới hạn. KHÔNG có sự tương đương mọi packet trace giữa SimPy và Warp.** V315 phát hiện trường hợp nguồn gốc phát ACK và DATA cùng lúc từ một UAV trong hai-hop, còn Warp giữ half-duplex. Không được biến điều này thành một báo cáo PASS 100%.

Flow production vẫn duy nhất: scripts/gpu/train_fullflow.py → DSDV + official UavNetSim analytic A2A + 802.11b CSMA/CA một kênh + ứng dụng DS/GCS + MATD3 FP32. Không thêm các mode Greedy/Sionna/MASAC mới. Source gốc third_party/UavNetSim KHÔNG sửa.

## A. Sửa DSDV và MAC theo source gốc

| Thành phần | SimPy gốc | V315 Warp đã làm |
|---|---|---|
| Periodic HELLO | Đầu tiên t=0, sau 0.5s + jitter | Giữ timer định kỳ, seq tự thân +2 |
| Purge timer | Độc lập HELLO, mỗi 0.5s | Thêm dsdv_purge_due cho từng radio |
| Mất liên kết | Poison metric infinity, tạo HELLO immediate | Thêm triggered event/ID, seq poisoning, route expiry theo source |
| Triggered flooding | Chuyển tiếp cùng ID một lần | Chuyển tiếp với dedup ID trong ring 64 |
| Control message queue | Python queue.Queue không giới hạn | GPU FIFO 32 phần tử/radio; overflow phát hiện và FAIL-CLOSED, không âm thầm gộp packet |
| Poisoned route nhận | DsdvRoutingTable.update_item làm mới updated_time ngay cả metric infinity | Route không forwardable nhưng giữ expiry=now+TTL; trước V315 đặt 0 và purge lặp |
| ACK timeout | Dsdv.penalize(packet) không làm gì | Không còn xóa DSDV/Greedy route khi MAC hết 5 lần retry |
| Drone.feed_packet | Poll mỗi 10 microsecond | Lấy 10 microsecond từ AST original entities/drone.py, áp vào DATA mới DSDV; retry không bị poll thêm |

**Đối chứng gốc:** chạy chính class Dsdv trong SimPy ở 3 radio 2.5 giây: 15 HELLO định kỳ, một triggered HELLO tại t=2,500,000 microsecond, route poisoning và seq giống Warp trong điều kiện đã định. Source Dsdv.packet_reception nhận cùng immediate packet ID hai lần chỉ forward một lần; Warp cũng vậy. Các test CPU/CUDA PASS.

**Giới hạn chính xác:** Python queue.Queue và processed-ID list không giới hạn nhưng CUDA FIFO32 và ring64 hữu hạn. Tràn FIFO gây sticky overflow (không im lặng), song đầy ID ring vẫn có thể khiến old ID tái xuất hiện. Hàm DSDV check_waiting_list kiểm 0.6 giây chưa được port y nguyên vì custom DS/GCS dùng pending window và watermark riêng. Do vậy không khẳng định toàn bộ DSDV SimPy giống hệt.

## B. PHY/MAC packet trace: một hop chính xác

Test dùng unmodified original CsmaCa + Channel + Drone.feed_packet + static routing wrapper, cùng packet length, channel gain, first MAC backoff; tắt HELLO để cô lập MAC.

| Event | UavNetSim SimPy | Warp |
|---|---:|---:|
| DATA bắt đầu | 60 µs | 60 µs |
| DATA kết thúc/được nhận | 372 µs | 372 µs |
| ACK bắt đầu | 382 µs | 382 µs |
| ACK kết thúc/nhận | 502 µs | 502 µs |
| Unique delivered | 1 | 1 |

Còn có bộ test original direct packet_coming không qua feed_packet: bắt đầu DATA ở t=50µs cả hai simulator. Hai frame length 312µs và 2264µs được kiểm. Đây là tương đương có điều kiện, không phải mọi RNG/random tie case.

## C. Hai hop KHÔNG khớp và nguyên nhân gốc xác nhận

Bằng chứng máy đọc được tại evidence/simpy_warp_packet_trace_comparison.json; chạy scripts/gpu/audit_v315_mac_traces.py trên CPU, CUDA.

| Event | Original SimPy | Warp half-duplex |
|---|---|---|
| UAV0 DATA | 60–372 µs | 60–372 µs |
| UAV1 ACK về UAV0 | 382–502 µs | 382–502 µs |
| UAV1 chuyển tiếp DATA | **430–742 µs, chồng ACK 72µs** | **560–872 µs, sau ACK** |
| ACK đầu tại UAV0 | **thất bại t=502, SINR 2.215273 dB, ngưỡng 6dB** | thành công |
| ACK timeout UAV0 | t=552 µs | không |
| UAV0 DATA retry | 1282–1594 µs | không |
| UAV1 DATA tiếp theo | 1892–2204 µs | không |
| Unique final DATA delivered | 1 | 1 |

Nguyên nhân: Source Greedy.packet_reception và Dsdv.packet_reception phát hop-level ACK qua direct Phy.unicast sau SIFS; DATA chuyển tiếp chạy qua CsmaCa.mac_send, resource của MAC không loại trừ nguồn phát ACK độc lập. Trong controlled source test dùng Greedy reception với route cố định, **một radio bắt đầu DATA trong khi chính nó đang phát ACK**. Receiver original cộng can nhiễu và thất bại ACK tại UAV0 với SINR thấp; sau đó ACK timeout, retry. Warp chỉ cho một TX/ACK trên một radio tại một thời điểm, không tái hiện hành vi phát chồng không hợp lý về mặt vật lý.

**QUYẾT ĐỊNH production:** giữ half-duplex nhất quán, KHÔNG cố bắt chước source collision từ cùng radio chỉ để đạt false 100% event parity. Nếu bắt buộc sao chép từng packet event gốc thì cần một **reference bug-compatible simulator riêng, chưa làm**, không dùng cho huấn luyện chính.

## D. Kết quả chạy đã được kiểm

- Source pin original unchanged; source snapshot sinh/kiểm từ **10 file** original, numeric config/công thức **29/29 PASS**.
- CPU broad V298–V315: **188 passed, 29 skipped GPU-only, 1 frozen-history test deselected**.
- CUDA RTX3060 selected CPU/GPU source/DSDV/PHY/MAC: **161 passed**.
- CUDA test mới riêng về nguyên nhân ACK/DATA same-radio, DSDV triggered, FIFO: PASS.
- GPU smoke sau sửa 10µs: 64 world ×5 steps, 4 actual MATD3 updates, integration PASS; 1024 world×2 steps, FP32 replay 499712, integration PASS. Gói GCS 6144/6144 tại cutoff **không phải PDR mature episode**.
- Stress 128world×100steps sau sửa poison expiry, trước chỉnh polling 10µs: số HELLO trigger **20837 → 8615**, forwarded **67486 → 26457**, FIFO lost0, PDR-invalid0; là kết quả có giới hạn phiên bản, không phải benchmark full 1000step.
- Không chạy 20K episode hoặc final heldout1000, không có bằng chứng hội tụ.

## E. Những điểm chưa tương đương và lộ trình kỹ thuật

1. ACK và DATA đồng thời cùng node trong source vs strict radio half-duplex Warp: **không ép cho giống ở production**.
2. Source SimPy event tie order + listen 1µs + wait_idle polling 20µs chưa đầy đủ theo từng trace; mới có bounded tests.
3. Python random.Random/queue.Queue unbounded, pending waiting_list 0.6s vs GPU SplitMix64/FIFO32/ring64 và custom GCS backlog: **không bit-exact**.
4. A2A cache original làm mới ở ≥100ms hoặc dịch chuyển ≥1m; Warp cập nhật theo bước mission 1s. Geometry source Airspace polygon/Shapely/terrain vs rectangles và blackout tùy chỉnh.
5. HELLO gốc 90B, custom 110B gồm 20B pose cho Actor; DATA app DS/GCS và E2E watermark không có packet y hệt trong upstream.

Không xóa source lịch sử cần cho test source oracle, giữ một entrypoint production. Không push GitHub, không thay upstream, không tạo checkpoint.

## Chạy lại

Làm việc tại repo root, export PYTHONPATH với thư mục research/zhang_xue/src rồi chạy:

- python scripts/gpu/generate_v311_uavnetsim_source.py --check
- python scripts/gpu/audit_v314_uavnetsim_conformance.py --output /tmp/v315_source_29.json
- python scripts/gpu/audit_v315_mac_traces.py --device cpu --output /tmp/v315_packet_traces.json
- python -m pytest -q tests/test_v315_dsdv_event_parity.py tests/test_v315_mac_packet_trace_exact.py
- python scripts/gpu/train_fullflow.py --smoke --output /tmp/v315_smoke.json
