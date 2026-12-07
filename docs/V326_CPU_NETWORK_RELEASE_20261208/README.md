# V326 — Bàn giao networking CPU đã kiểm toán

**Ngày 08/12/2026; repo:** truongdaoanhduy/uav_network; nhánh `experiment/v326-uavnetsim-cpu-network-final-20261208`. **Source UavNetSim cố định:** `c2703f24eb58cdb557a5f67ded5c7b0368a964ed` (submodule, không sửa). Không dùng Vast/GPU trong lượt này.

## Lỗi thực sự đã tái hiện → tìm nguyên nhân → sửa → kiểm tra lại

**V324 MAC backoff 8µs:** chạy so original `CsmaCa.mac_send()` và Warp cho frozen/resumed backoff cho thấy thời gian sai 8µs ở một số seed. Nguyên nhân do port đã cộng lại thời gian chờ trong lúc resume, không phải tốc độ UAV. Sửa theo source và đối chiếu 50 seed trong `tests/test_v324_source_frozen_backoff_50seeds.py` PASS CPU.

**V326 phantom E2E ACK:** test RED tại `tests/test_v326_e2e_ack_custody_stats.py` xác nhận ACK sai seq có thể làm tăng `stats_e2e` dù không tồn tại pending hợp lệ. Nguyên nhân: `_deliver_e2e_ack_v67()` cộng thống kê trước khi so `pending_valid / pending_seq / pending_dst`. Sửa trong `mac_v67.py` để chỉ ghi nhận ACK sau khi khớp pending. TEST GREEN: ACK sai sequence, sai đích, gửi đến UAV khác, 64 ACK sequence giả, duplicate và ACK đúng đều PASS. Đây là **ACK ứng dụng DS**, không thay đổi ACK hop nguồn UavNetSim.

**V326 GPU false-positive guard:** script trước chỉ tìm từ “passed” trong pytest summary, có thể nhận CPU-only PASS dù CUDA SKIP. Thay bằng `pytest -vv` và kiểm tra **từng module có CUDA test** phải thực sự có trường hợp `cuda:0 PASSED`, không có CUDA SKIP/FAIL/ERROR. Unit tests `tests/test_v326_gpu_handoff_manifest_guards.py` PASS CPU. Kiểm tra không có GPU: từ chối chạy **trước khi tạo output**, không tự thuê/bật Vast.

**V326 nhãn provenance:** V323/V324 đã port source DSDV/802.11b nhưng báo cáo rollout còn ghi “custom HELLO-DV”. Đổi **metadata** chính xác thành `Pinned_UavNetSim_A2A_DSDV_80211b_CSMA_CA_ported_to_Warp__project_GCS_DS_E2E_extensions`; `strict_uavnetsim_packet_parity_proven=False`. Không thay đổi kết quả mạng bằng cách sửa nhãn.

## Dùng UavNetSim nơi có; extension nơi source không có

Bảng 12 thành phần và file nguồn gốc chi tiết ở `docs/V325_UAVNETSIM_NETWORKING_COMPONENTS_20261208/README.md` và `evidence/V326_SOURCE_COMPONENTS.json`.

| Tầng | Source UavNetSim | Quyết định |
|---|---|---|
| RF PHY/A2A, LoS/NLoS, SINR, CCA | `phy/channel.py`, `phy/a2a.py`, `scene/airspace.py` | **Port đúng công thức/cơ chế** vào Warp, so source gốc làm oracle |
| CSMA/CA, DIFS/SIFS/CW/backoff/retry/ACK từng hop | `mac/csma_ca.py`, `routing/dsdv/dsdv.py` | **Port source**, không dùng MAC tự chế thay thế |
| DSDV seq/HELLO/purge/waiting-list | `routing/dsdv` | **Port source**; GPU giới hạn capacity và báo fatal overflow |
| Channel 802.11b 1/6/11 | `allocation/channel_assignment.py` | **Port source**, GPU RNG SplitMix64 khác Python MT19937 |
| GCS cố định tại (0,0,0), anten RF trial z1.5 | Source không có class GCS chuyên biệt | Mở rộng **node ứng dụng**, tái sử dụng stack RF/CSMA/DSDV nguồn |
| Blackout chồng vật cản | Source có building/terrain, không có no-network mask | Mở rộng **rule radio**: endpoint trong blackout ⇒ gain0 |
| Target Pd/Pf, bản đồ DS/AoI, watermark, E2E ACK | Source không hỗ trợ | Mở rộng **application layer**, KHÔNG thay hop ACK bằng E2E ACK |
| HELLO tăng 90B/360µs → 110B/440µs | Source DSDV HELLO 90B | +20B peer pose/velocity để Actor 95D dùng; **công bố ablation** |
| Mobility/reward Zhang | Source có mobility nhưng kịch bản RL đã định nghĩa action Zhang | Không trộn random mobility UavNetSim vào chuyển động RL |

**Tại sao không gọi trực tiếp Python UavNetSim trên GPU?** Original được viết bằng Python/SimPy coroutine, Channel stores, Resource contention và các cấu trúc unbounded; CUDA Warp cần cấu trúc dữ liệu vector hóa/fixed-size, nên port theo source với differential tests là cần thiết. Không tự nhận SimPy↔Warp **tương đương hoàn toàn**.

## Bằng chứng đã thực hiện trên CPU

- Original pinned UavNetSim tests **28 PASS**; source pin SHA và 30 source scalar conformance **PASS**.
- V325 dynamic inventory **12 source-component groups PASS**.
- CCA 128 randomized cases, SINR 64 frame timelines, 50 seed SimPy-vs-Warp MAC parity, GCS/building/blackout/LoS, ACK multi-frame, ACK E2E lost/wrong/duplicate, pending lifetime W1/2/4 đều PASS trong các test đã chạy.
- MATD3 networking fullflow **64 env × 250 vector steps**, 16,000 replay rows, 249 learner updates, overflow checks 250/250 **PASS**.
- MATD3 networking fullflow **256 env × 20 vector steps**, 5,120 replay rows, 20 updates, overflow checks 20/20 **PASS**.
- Mới chạy lại 64 env × 2 steps sau sửa nhãn provenance: **PASS**.
- Hồi quy V300–V326: kết quả chính xác ghi trong `evidence/V326_FINAL_CPU_NETWORK_REGRESSION.log`.
- 33 file test networking V121–V298: **259 PASS, 36 SKIP, 6 DESELECT, 7 subtests PASS**. Các DESELECT là historical SHA learner V166/V212 và old V160/163 buffer/string fixture, *không được gọi PASS*. Thay bằng hành vi thực V326: pending mask expiry, source multi-frame buffer layout.

CPU PASS trong phạm vi những ca đã chạy, không phải chứng minh tất cả trạng thái vô hạn. Không tự tuyên bố mọi networking bug đã biến mất.

## GPU handoff — CHỈ khi có GPU được cấp sẵn

```bash
git clone -b experiment/v326-uavnetsim-cpu-network-final-20261208 \
  https://github.com/truongdaoanhduy/uav_network.git
cd uav_network
git submodule update --init --recursive
# Cài deps theo requirements.txt / pyproject.toml
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"

# Chạy source+CUDA tests và smoke 64env×5steps
python scripts/gpu/audit_v326_gpu_final.py \
  --output-dir /tmp/v326_gpu_smoke --smoke \
  --world-device cuda:0 --learner-device cuda:0

# Chỉ sau smoke PASS, chạy 1024env×1000 steps, cần đủ VRAM
python scripts/gpu/audit_v326_gpu_final.py \
  --output-dir /tmp/v326_gpu_1024_1000 --steps 1000 \
  --world-device cuda:0 --learner-device cuda:0
```

Runner fail-closed khi CUDA không có/không chạy được, kiểm tra source commit, từng module CUDA PASS, network overflow, replay rows và số updates. Không thuê GPU, không sinh checkpoint trong audit. **1.024 ×1.000 là kiểm thử tích hợp, không phải training hội tụ đủ 20.000 episode.**

## Giới hạn còn lại (không được giả nhận đã chứng minh)

1. Không có exhaustive parity **mọi** lịch cùng timestamp SimPy/Warp và per-node RNG bit-by-bit.
2. Source ACK/list/queue unbounded; Warp ACK8/radio, DSDV FIFO32, seen1024, retry-map512; overflow phải FAIL, không im lặng.
3. GCS anten1.5m và A2A là baseline nguồn, chưa đo mô hình air-to-ground chuyên biệt; terrain DEM và Sionna RT chưa được bật.
4. DS/AoI/watermark và blackout là project extension, không có original UavNetSim oracle.
5. Chưa chạy CUDA V326, chưa hoàn tất 20k episode.

**Self-review:** Các script/test do cùng một AI tạo và kiểm tra; chưa có independent reviewer. Tham khảo log, manifests và SHA trước khi trích dẫn paper.
