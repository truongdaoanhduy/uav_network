# PHÁN QUYẾT CẬP NHẬT V161/V162 → V163: Chốt kịch bản motion-only, kiểm chứng packet-event thực với upstream SimPy

**29/11/2026 | Phán quyết:** GO để chạy Pilot trên frozen V157/V160; **NO-GO nếu tuyên bố exact packet-level parity với UavNetSim nguyên bản**. Đây là bản cập nhật của signoff V161/V162 người dùng cung cấp; bổ sung điều thực sự đo được, chỉ rõ điều vẫn khác.

## Bước 1. Toàn vẹn V161/V162/V163 và kịch bản đã đóng băng

| Mốc | Commit / bằng chứng |
|---|---|
| V157/V160 frozen tag | scenario-v157-v160-frozen-20261129; commit 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f |
| V161 | 9f1628e276703808a94f8bffbc173fa1c8c0f896; 919 pytest pass x3, GPU E4096x1000 PASS |
| V162 | e7bdc2ddcf3282da9a544a80d7455f4b23c16a4a; 922 pytest pass x3, GPU E4096x1000 PASS, masked learner smoke |
| V163 source | be6efa1ef89ff823816fa487c5d7e5e99d346ccb; 684 tracked source, root682+research144 checksum PASS, source policy 0 violations |
| Frozen YAML SHA256 | 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530 |
| Frozen canonical SHA256 | b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135 |

V163 bổ sung đúng 4 scripts chạy đối chứng upstream, 2 tests và các fixture được tạo từ trace thật; **không sửa physics, reward, safety shield, CUDA kernel, YAML, learner hay kích thước 2 action XY**. V157 map 1000×1000m, 6 UAV, 15 targets, DS-only 20×20, độ cao cố định 50m, horizon1000, pin180kJ, TX0.1W, mạng tự động GCS, PEER/data-mule OFF. Mọi claim training đa seed chưa có.

## Bước 2. Đối chiếu đúng UavNetSim upstream v2.0.0

**Nguồn**: https://github.com/Zihao-Felix-Zhou/UavNetSim, pin Git commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed; phiên bản 2.0.0 trong pyproject.toml. Đồng nhất các tham số 2.4GHz, 22MHz, 2Mbps, SNR6dB, slot20us, SIFS10us, DIFS50us, CWmin31, max-retries5, ACK_TIMEOUT180us, TTL10s, TX0.1W, CCA-82dBm là **parameter matching**, không phải cùng event trace.

| Thành phần | Original upstream | Frozen V157 Warp | Đánh giá |
|---|---|---|---|
| Thermal noise | 4.3895770929315463e-13 W | 4.38957709293155e-13 W | Sai số 8.05e-16 tương đối, KHÔNG bằng nhau từng bit |
| MAC backoff | Python randint(0,CW-1); SimPy polling và channel holding | GPU LCG inclusive 0..CW; 7-state event-driven | Khác RNG/scheduling |
| DATA payload | 1024B+464bit header, airtime **4328us = 4.328ms** | DS compressed ~312us payload example | Khác kích thước frame; bản cũ ghi 4.328us là sai |
| RF A2A | LoS alpha2, NLoS urban alpha3+12dB hoặc SionnaRT | FSPL alpha2 +12dB mỗi building intersect | Khác channel, không claim parity Sionna RT |
| Queue | 200 entries | 64 entries | Khác overflow/congestion |
| Routing | Greedy, DSDV, other options | HELLO/DV relay toward GCS, PEER OFF | Khác thuật toán, no learned network actions |
| Energy/default UAV | Zeng-style rotary, 100N, E20kJ, default 10 drones | Zeng-inspired lighter airframe and E180kJ, 6 UAV | Cùng công thức, khác tham số |

## Bước 3. THÊM: Real packet-event trên source original SimPy và Warp kernel

Đã CHẠY các hàm gốc không sửa CsmaCa, Phy, Channel, Greedy.packet_reception, Drone.receive, packet_coming. Dùng SimPy 4.1.1; fixed-position fixture để bỏ lưu lượng ngẫu nhiên; PHY A2A LoS original; sau đó so với chính Warp step_v67 kernel CPU và Vast RTX3060 CUDA (không dùng cleanroom DES làm bằng chứng thay thế).

| Case | Original SimPy UavNetSim | Warp real kernel | Kết luận |
|---|---|---|---|
| 1 DATA 20B payload, 312us | TX50us, RX362us, ACK TX372us, ACK done492us | Đúng 50/362/372/492us | PASS trong miền điều kiện chuẩn hóa |
| Original DATA 1024B | DATA airtime4328us | DATA nén312us (probe) | Khác format, không được gọi parity |
| 2 UAV cùng TX70us→RX382us | Near sender SINR +12.041dB được capture; far −12.041dB fail; ACK near392us | RX lock first-acquired far sender, cả hai fail, không ACK392 | **Real mismatched capture semantics** |
| ACK chiều ngược luôn mất | DATA TX5, ACK TX2, sau đó 3 TTL-exceeded drop | DATA retry5, ACK TX5, MAC dropped1 | **Real retry/TTL mismatch** |

**Phân loại:** PHY capture + TTL/retry là **P1 scientific-fidelity gap** nếu muốn tuyên bố upstream-equivalence. Đây không phải bug P0 tất yếu của frozen custom DCF model; sửa trực tiếp vào kịch bản đã khóa sẽ đổi data delivery/reward và invalidate so sánh. Nếu muốn fidelity, tạo **separate capture-aware/TTL semantics ablation branch** với tag/YAML mới, không âm thầm đổi V157.

## Bước 4. THÊM: chạy cả Simulator gốc với mobility, routing và scene upstream

Đã chạy official Simulator / Drone / GaussMarkov3D / Greedy / CSMA_CA / Phy / Channel A2A và scene upstream được compile: 3 UAV×2sec, seed44/45/46. Đây là full upstream app, nhưng scene/traffic/numberUAV khác V157. Lưu cả lỗi đầu tiên thiếu scene và bước official compile-scene rồi PASS.

| Seed | Generated | Delivered | PDR | PHY collisions | Packet events |
|---|---:|---:|---:|---:|---:|
| 44 | 36 | 35 | 97.22% | 2 | 316 |
| 45 | 32 | 32 | 100% | 5 | 325 |
| 46 | 30 | 30 | 100% | 0 | 216 |

Không dùng số PDR upstream để kết luận MATD3/MASAC tốt hơn hoặc performance V157.

## Bước 5. GPU & regression kiểm định cuối

- Original SimPy→Warp CPU→Warp CUDA: single packet timing matched, capture và TTL mismatch được phát hiện và tái hiện; Warp CPU và RTX3060 CUDA **toàn bộ event snapshot output equal** trong ba case.
- V163 E4096×1000 seed46 trên RTX3060 **PASS**, 0 safety-failure, overflow, reward NaN, reward-ledger error; **20/20 non-timing output fields V162=V163** (thay đổi chỉ 52.257s→52.406s và throughput).
- Root SHA manifest 682 + research144; project policy 684 tracked files zero violations; nguyên gốc V157/canonical byte-identical.
- Mọi log RAW (original original SimPy log, trace JSON, CPU/Warp CUDA, FAIL/ PASS suite, ZIP cold-extract) được giữ trong archive. **34 skipped** được nêu công khai.
- Nghiên cứu chưa đóng: RF field calibration, DS conditional independence, finite-horizon time-to-go, 500K replay aliasing, 2000–3000 episode pilot và 5-seed×20K hội tụ.

## Bước 6. Phán quyết khoa học được phép đưa vào paper Q1

**GO** cho frozen motion-only multi-UAV search baseline với GPU-vectorized **custom seven-state DCF network surrogate parameterized using UavNetSim-v2 PHY/MAC constants**, event-driven GCS data delivery và DS belief. Không thêm learned TX/routing/gimbal action vào baseline XY2.

**NO-GO** claim “packet-event-equivalent to original UavNetSim-v2”; real SimPy source cho phản ví dụ capture/TTL. Dùng các ca này làm limitation hoặc ablation có mục đích khoa học. Chỉ đưa câu kết luận packet parity (match isolated timing, mismatched capture and TTL) với evidence ở V163 report chi tiết.

Định hướng sau khi freeze: Pilot MASAC/MATD3 seed44 2000–3000episodes, theo dõi critic_loss, grad L2, alpha_mean, actor saturation, GCS delivery, team/legal coverage, AoI và shield. **Pilot dài hạn chưa chạy**; không khẳng định success/convergence.
