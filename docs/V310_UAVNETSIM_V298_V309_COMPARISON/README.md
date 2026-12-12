# Báo cáo V310: UavNetSim gốc ↔ Warp V298 ↔ Warp V309

Ngày kiểm chứng: 2026-12-07. Repo: `UAV_V278_OBS_ABLATION_20261206`, Git HEAD `3ebd6d5ec83f217955e5d528427d3f063975afc4` + thay đổi V306–V309 chưa commit.

## 1. Phạm vi và nguồn

**Nguồn UavNetSim**: https://github.com/Zihao-Felix-Zhou/UavNetSim, pinned commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

Đọc source gốc trong `third_party/UavNetSim/utils/config.py`, `utils/ieee_802_11.py`, `phy/a2a.py`, `phy/channel.py`, `mac/csma_ca.py`, `routing/greedy/greedy.py`, `routing/parameters.py`. `scripts/gpu/v309_uavnetsim_borrowed_contract.py` kiểm SHA-256 chính các file này và nhập trực tiếp config upstream trong subprocess.

**Đây KHÔNG phải kết luận cả UavNetSim được port y hệt**: GCS/DS, E2E ACK, path-vector, blackout, UAV motion remain custom.

## 2. Ba chiều so sánh thông số

| Nguồn / chức năng | UavNetSim | Warp V298 | Warp V309 | Đánh giá |
|---|---|---|---|---|
| IEEE 802.11b | 2.4GHz, 2Mbps, BW22MHz | Giống | Giống | Cả hai đúng |
| TX/NF/noise | 0.1W, NF7dB, 4.3895771e-13W | Giống | Giống | Cả hai đúng |
| CCA/decode | -82dBm, SINR >= 6dB | Giống | Giống | Cả hai đúng |
| A2A LoS/NLoS | G0/d², urban G0/d³ · 10^(-12/10) | Giống công thức | Giống công thức | Cả hai đúng, nhưng xác định LoS theo hình học tùy biến |
| MAC time | Slot20/SIFS10/DIFS50 µs | Giống | Giống | Cả hai đúng |
| CW | min31, RNG randint(0,CW-1) | `cw_inclusive_upper=0` | 0 | Cả hai đúng theo source, RNG stream khác |
| MAC ACK | 30B=120µs, timeout180µs, retries5 | Giá trị giống | Giá trị giống | State machine cần so sánh riêng |
| Queue capacity | 200 gói | **64** | **200** | V298 không khớp số nguồn |
| ACK wait FSM | ACK listen và timer có thể tồn tại đồng thời | Coupled implementation | `decouple_wait_ack=True` | V309 gần hơn trong bounded S1–S6 |
| PHY interference | Tỷ trọng thời gian overlap | Peak-sum | Weighted overlap | V298 sai cho một số chồng lấn từng phần |
| HELLO interval | 0.5s + jitter đều [1,2]ms sau mỗi HELLO | 0.5s, không jitter lặp | 0.5s + [1,2]ms lặp | V309 khớp khoảng jitter, khác RNG/first phase |
| DATA lower headers | IP20B + MAC14B + PHY24B = 58B, 232µs | 280µs tổng cả DS app | 232+48=280µs tổng | **V298 và V309 tương đương airtime với packet DS K như nhau** |
| DATA payload | 1024B mặc định | DS 12B app header + 8B × K | Như V298 | Khác ứng dụng, có lý do |
| HELLO airtime | 58+32=90B = **360µs** | **440µs** | **440µs** | Còn khác: custom 20B pose telemetry |
| Routing | Greedy mặc định, có DSDV riêng | Custom HELLO path-vector | Tương tự | Không phải Greedy/DSDV |
| TTL | MAX_TTL là hop logic + packet_lifetime10s | Custom hop/expiry | Custom hop/expiry | Chưa đồng nhất per-retry/hop semantics |

Nguồn code cụ thể:
- Upstream `utils/config.py:45–109`, `utils/ieee_802_11.py:62–68`, `phy/a2a.py:11–46`, `phy/channel.py:143–202`, `mac/csma_ca.py:67–70`, `routing/greedy/greedy.py:67–71`.
- Warp `gpu/state_v67.py:13–51`, `gpu/mission_v79.py:24–42`, `gpu/runtime_v67.py:274–303`, `gpu/kernels/events_v67.py:425–445`; V309 launcher effective overrides `scripts/gpu/run_v81_real_rollout.py:410–429`.

## 3. Vì sao V298 dùng 64 thay vì 200?

**Bằng chứng từ code**: `GPUWorldV79Params.queue_capacity=64`, `communication/common.py:53` cũng có `QUEUE_CAP_PKTS=64`. Trước V309, `layout_v67.py` dùng `active_slot` kiểu `int8`, giới hạn `Q_V67_MAX=127`. Vì vậy **không thể chỉ đặt config thành 200** mà giữ nguyên layout.

**Mặt chi phí**: Với cùng layout V309 hiện nay, `backing_bytes_per_environment_v67(6,20,q_cap=64,k_entries=62,pending_window=1)` = **605641 B/world**; q_cap200 = **1099729 B/world**. Chênh **494088 B/world**, tương ứng khoảng **482.508 MiB trên 1024 world**, chỉ tính network buffers theo công thức cấp phát (không phải tổng CUDA VRAM). Do đó q64 có ý nghĩa tiết kiệm bộ nhớ GPU.

**Giới hạn nguồn gốc quyết định**: Repo checkout chỉ cho thấy cấu trúc compact, default 64 và sự phụ thuộc V298 vào model V295 trước đó. Không có commit/document khẳng định người viết chọn chính xác 64 do tối ưu VRAM. Đây là giả thuyết kỹ thuật phù hợp, **không phải sự kiện lịch sử đã chứng minh**. V298 chỉ tuyên bố port *A2A + CW + capture*, không tự nhận whole-UavNetSim.

## 4. Các phép thử UavNetSim Python gốc ↔ Warp

Chạy thực tế trên môi trường có RTX 3060, pinned upstream SHA như trên:

- `pytest -q tests/test_v298_uavnetsim_a2a_backend.py tests/test_v309_uavnetsim_borrowed_contract.py tests/test_v308_upstream_simpy_timeline_parity.py`: **49 PASS** (CPU + CUDA).
- Chạy riêng `pytest -vv tests/test_v308_upstream_simpy_timeline_parity.py`: **21 PASS**, trường hợp S1–S6 CPU + CUDA (có S0 pin check).
- S1: 312µs, 2264µs DATA, SIFS10µs, ACK120µs, event times sát nguồn SimPy <=20µs.
- S2: DATA 2264µs bị chồng lấn ACK120µs hoặc HELLO440µs: UavNetSim và weighted-Warp nhận được ở hai trường hợp pass; **peak-sum V298/V305 false-drop** trong hai trường hợp đó. Một trường hợp SINR thấp vẫn fail cả hai.
- S3: relay 2 hop, queue đầy thì không ACK gói chưa nhận custody.
- S4: mất ACK, retry 5 lần, CW 31→63→127→255→511; **TTL per-retry upstream khác Warp per-hop**, test ghi nhận khác biệt chứ không xóa.
- S5: năm sender, 50 offered packets/1s, 3 seed; gate dùng **absolute PDR gap <=0.08, throughput relative gap <=15%**, KHÔNG phải exact parity.
- S6: hai sender cùng-slot, capture 9.54dB theo cả hai hoán vị transmitter index.

**Điểm chưa chứng minh**: PDR toàn episode, lịch MAC chính xác mọi event, routing Greedy/DSDV, multi-channel, late capture, 1024-byte default traffic, RF cập nhật liên tục thay vì giữ cố định theo tick 1s.

## 5. V298 ↔ V309: controlled real-GPU mission probe

Source chạy: `scripts/gpu/v310_v298_v309_network_ab_probe.py`. Kịch bản YAML **giống nhau**, seed 44/45/46, 128 world mỗi seed, 20 bước (1s/bước), scripted UAV spread, không cập nhật MATD3. Source kiểm định SHA-256 final UAV positions và truth **khớp giữa V298 và V309 ở từng seed và mode**. GCS/PEER communication policy giống nhau, nhưng mask/routing thay đổi phản ánh networking thực tế.

Cộng dồn 3 seed, mode GCS-first (384 world × 20 steps, không phải 384 episode hoàn chỉnh):

| Metric | V298 | V309 | Relative |
|---|---:|---:|---:|
| Successful DATA deliveries to GCS | 22381 | 22477 | +0.429% |
| MAC retry events | 38154 | 36631 | −3.992% |
| Packet drop events | 4631 | 4559 | −1.555% |
| GCS cells with received generation | 26228 | 26515 | +1.094% |
| MAC ACK | 58989 | 59151 | +0.275% |
| GCS send requests | 23760 | 23849 | +0.375% |

Seed 44: GCS-first V298→V309: GCS DATA 7270→7294, retry 12781→12383, drop 1615→1601. Peer-only: peer DATA 8588→8635, retry 13241→12742, drop 1904→1865. Silent negative control: no DATA, no retry/drop. **Max queue depth GCS-first = 3**, peer-only = 1 for both: this workload does NOT test benefits of q200 in congestion. PDR offers/receives at cutoff are **not matured 10s cohorts**, so deliberately not used as scientific PDR.

V309 has somewhat fewer retries in this limited test, but it is **not proof of better statistical performance or MATD3 convergence**. More importantly, its implementation is closer to UavNetSim's partial-overlap behavior.

## 6. Independent feature ablations — seed44 GCS-first

| Mode | DATA to GCS | Retry | Drop |
|---|---:|---:|---:|
| V298 original | 7270 | 12781 | 1615 |
| Only q200 | 7270 | 12781 | 1615 |
| Only weighted SINR | 7284 | 12368 | 1604 |
| Only independent ACK wait | 7270 | 12781 | 1615 |
| Only periodic HELLO jitter | 7273 | 12878 | 1613 |
| Full V309 | 7294 | 12383 | 1601 |

Kết quả: sửa SINR mang nhiều lợi ích nhất trong workload này; tăng queue không thay đổi gì vì không đầy; thêm HELLO jitter riêng làm retry tăng chút. Ảnh hưởng giữa flags có tương tác, không thể cộng tuyến tính.

## 7. Nguồn sự khác nhau và kết luận kiểm toán

- V298 launcher `scripts/gpu/run_v298_uavnetsim_warp_matd3.py` **có ghi rõ** "A2A+MAC UavNetSim-sourced" và "NOT whole UavNetSim". Nó kế thừa `queue_capacity=64`, `data_frame_profile=v300_legacy` và các state-machine cũ. Đây là lý do vận hành trong code, còn lý do lịch sử chọn 64 *không xác minh được*.
- V309 launcher `scripts/gpu/run_v309_uavnetsim_borrowed_core.py` bật đồng thời queue200, upstream-derived data profile, jitter, weighted SINR, decoupled ACK wait và pinned source guard.
- V309 vẫn có **2 bản khai báo hằng số PHY/MAC**, kiểm tra bằng upstream-derived contract thay vì dùng một shared source of truth. Refactor source adapter chưa làm.
- Cả hai không đại diện nguyên bản UavNetSim ở payload và routing. V309 là **source-verified borrowed PHY/MAC subset**, không phải perfect port.
- Không push GitHub, không thay đổi các nguồn v298/v309 production trong nhiệm vụ so sánh này. Tạo duy nhất script probe mới và tài liệu kết quả.

## 8. Tái lập

```bash
# Trong repo có môi trường Python + PyTorch CUDA + NVIDIA Warp:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python -m pytest -vv \
    tests/test_v298_uavnetsim_a2a_backend.py \
    tests/test_v309_uavnetsim_borrowed_contract.py \
    tests/test_v308_upstream_simpy_timeline_parity.py

PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python \
    scripts/gpu/v310_v298_v309_network_ab_probe.py \
    --envs 128 --steps 20 --seed 44 --motion scripted_spread \
    --modes gcs_first peer_only silent --variants v298 v309 \
    --output /tmp/v310_ab_seed44.json

PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python \
    scripts/gpu/v310_v298_v309_network_ab_probe.py \
    --envs 128 --steps 20 --seed 44 --motion scripted_spread \
    --modes gcs_first \
    --variants v298 queue200_only sinr_weighted_only ack_wait_only hello_jitter_only v309 \
    --output /tmp/v310_ablation_seed44.json
```

Machine-readable evidence in `evidence/`, source in `scripts/gpu/v310_v298_v309_network_ab_probe.py`.
