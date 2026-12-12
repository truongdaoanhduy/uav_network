# V394 Miền 4 — Báo cáo sửa lỗi và kiểm chứng CPU (MAC/Queue/ACK/DSDV/PDR)

## 1. Nguồn và ranh giới

- Mã gốc: **V394 + Miền 1–3**, commit `f6cf829c42f17310985e690aa7558284eefc255e`, nhánh Miền 3 riêng, không sửa.
- Mã Miền 4: nhánh `fix/v394-domain4-cpu-20261211`, worktree riêng `UAV_NETWORK_V394_D4_CPU_FIXES_20261211`.
- **Routing production V394: Neighbor82**, không có DSDV forwarding. Đường `routing_profile=dsdv` chỉ dùng đối chiếu UavNetSim lịch sử, không bật lại trong kịch bản chính.
- Upstream UavNetSim pin commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`; source có trong `third_party/UavNetSim`.
- Từ `D4_ORIGINAL_FIX_PLAN.md`: **20 phát hiện**. Theo test hiện có: **16/20** CPU pass (trong đó D4-15/16 đã sửa từ Miền 3), **4/20** chỉ CPU partial. Không có kết quả CUDA hoặc bằng chứng tương đương tuyệt đối source Packet/SimPy ở mọi kịch bản.

## 2. Kết quả từng phát hiện

| ID | Mức | Kết quả | Thay đổi / Bằng chứng |
|---|---|---|---|
| D4-01 | HIGH | `CPU_PASS` | Preflight attempt-cap before changing frame/TTL; stop event loop on overflow; `P0_P1_RED_VALID.log` |
| D4-02 | HIGH | `PARTIAL_CPU_PASS` | Barrier-based ordered TX-finish/listen/timer/start/arm event schedule; CPU timeline tests pass, no exhaustive randomized radio-ID permutation/CUDA; `P0_EVENT_PHASES_SECOND.log` |
| D4-03 | HIGH | `CPU_PASS` | TX-start DSDV DV snapshot only; guard in-flight HELLO immutability; `P3_D4_TARGETED_A2.log` |
| D4-04 | HIGH | `CPU_PASS` | Packet-scoped attempt budgets survive temporary route loss; bounded retry and no fictitious retransmission; `P1_RETRY_AFTER3.log` |
| D4-05 | HIGH | `CPU_PASS` | Only evicting never-TX source DATA clears E2E pending; already-attempted packet retains custody; `P0_P1_RED_VALID.log` |
| D4-06 | MEDIUM | `PARTIAL_CPU_PASS` | DSDV DATA relay no local visited/max_hops early blocking; E2E ACK retains loop guard. Upstream packet-trace parity not fully proved. DSDV is not production routing; `P2_PDR_CHUNK_AFTER2.log` |
| D4-07 | MEDIUM | `CPU_PASS` | Use finished frame duration before state mutation in source SINR; `P2_PDR_CHUNK_AFTER2.log` |
| D4-08 | MEDIUM | `PARTIAL_CPU_PASS` | Direct hop ACK introduces 1us source-listener poll after main TX contenders; no full same-timestamp adversarial parity matrix; `P0_EVENT_PHASES_SECOND.log` |
| D4-09 | MEDIUM | `CPU_PASS` | Packet-owned DIFS backoff selected before DIFS, frozen through interrupts; owner PID separate storage, no new descriptors; `P1_DIFS_BACKOFF_FIRST.log` |
| D4-10 | MEDIUM | `PARTIAL_CPU_PASS` | Stand-alone 8-UAV HELLO codec/V89 telemetry working; full mission actor and some reward kernels still hardcode six UAVs; `P3_D4_TARGETED_A2.log` |
| D4-11 | MEDIUM | `CPU_PASS` | Neighbor RX cache timestamp is successful decode time, TTL equals route TTL, stale pose cannot be reanimated by two-hop route; `P3_TOPOLOGY_ABI_AFTER3.log` |
| D4-12 | MEDIUM | `CPU_PASS` | W>1 dirty marking ignores in-flight-covered generations; avoids false PDR GCS requests; `P3_D4_TARGETED_A2.log` |
| D4-13 | MEDIUM | `CPU_PASS` | CPU reference counts only valid, unexpired E2E ACK with matching pending destination; `D4_CPU_REFERENCE_DIRECT_FIRST.log` |
| D4-14 | MEDIUM | `CPU_PASS` | CPU reference TTL/retry classification, bounded requeue, durable retry, dead TX receiver-lock cleanup, active queue coalescing; `D4_CPU_REFERENCE_DIRECT_FIRST.log` |
| D4-15 | LOW | `CPU_PASS_IN_D3` | Already fixed in D3: exclusion channel when decoded frame is direct ACK, source multichannel tests; `D3 baseline diff inspection` |
| D4-16 | LOW | `CPU_PASS_IN_D3` | Already fixed in D3: integral source overlap excludes desired ACK sidecar power, not fixed default ACK power; `D3 baseline diff inspection` |
| D4-17 | LOW | `CPU_PASS` | Safe Euclidean modulo for born<0 and automatic PDR v308 cohorts for source-compatible mode2 profiles; `P3_D4_TARGETED_A2.log` |
| D4-18 | LOW | `CPU_PASS` | Relay DATA copies keep source PID and do not increment global next_pid; `D4_18_RELAY_PID_DIRECT_FIRST.log` |
| D4-19 | LOW | `CPU_PASS` | Fail-closed event budget, no extra carry airtime after failed lane, chunked experimental path has same global budget; `D4_OVERFLOW_DIRECT_FIRST.log` |
| D4-20 | LOW | `CPU_PASS` | Deprecated V54 MAC: sum interference for CCA, remove active queue slot on ACK instead of head, named fixed-topology constants; `D4_20_LEGACY_MAC_DIRECT_FIRST.log` |

## 3. Bằng chứng kiểm thử và nhận định

- **Red→Green:** `P0_P1_RED_VALID.log` ghi D4-01/D4-05 fail; `P0_P1_GREEN_A2.log` ghi 9 pass, 1 CUDA skipped sau sửa.
- **Full DATA→GCS→E2E ACK Neighbor82 (18 bước)**: `D4_REAL_NEIGHBOR82_18_STEP.log`: 102 DATA đến GCS, 102 E2E ACK, 0 overflow, 51 ô GCS; cài `hello_frame_bytes=82`, `neighbor82_v377=True`, Xue C3 True. Đây chỉ là smoke một cấu hình/seed 44, chưa phải chứng minh 1,000 bước/nhiều seed.
- **Source timeline**: `P0_EVENT_PHASES_SECOND.log` (16 pass), `P1_DIFS_BACKOFF_FIRST.log` (19 pass). Các test V308 trong đó đọc UavNetSim upstream; không khẳng định đồng nhất tuyệt đối toàn bộ sự kiện SimPy.
- **D4 test trực tiếp**: `P1_RETRY_AFTER3.log` (6 pass), `P3_D4_TARGETED_A2.log` (5 pass), `D4_CPU_REFERENCE_DIRECT_FIRST.log` (6 pass), `D4_OVERFLOW_DIRECT_FIRST.log` (2 pass), `D4_18_RELAY_PID_DIRECT_FIRST.log` (1 pass), `D4_20_LEGACY_MAC_DIRECT_FIRST.log` (1 pass).
- **CPU reference rộng**: `P3_CPU_REFERENCE_AFTER2.log` (124 pass, 143 subtests pass). **HELLO TTL/Neighbor82/recipient**: `P3_TOPOLOGY_ABI_AFTER3.log` (53 pass, 1 skipped), sau khi cập nhật hai test cũ để kiểm tra RX-end thay cho TX-start.
- **Hai vấn đề nguyên trạng từ Miền 3** (`D4-15`, `D4-16`) đã được đọc trực tiếp tại commit `f6cf829` và kiểm chứng hồi quy Miền 3, không nhận công sửa trùng lặp.

- **Bộ nghiệm thu cuối Miền 1–4**: `FINAL_D1_D2_D3_D4_CPU_REGRESSIONS.log`: **388 passed, 143 subtests passed, 0 failed** trên CPU. Chạy lại gồm test Domain 1/2/3/4 mới, V308 UavNetSim timeline, V377 Neighbor82, V383/V384 và toàn bộ `research/zhang_xue/tests`. Đây là phạm vi nghiệm thu có chọn lọc; không phải full 3,831 tests.

## 4. Các kiểm thử lịch sử ngoài nghiệm thu và thất bại kế thừa

- Bộ full repo (3,831 test được collect nếu loại hai file V388) dừng sớm tại test `test_v101_energy_conservation.py::...source_enforces...` vì assert tìm chuỗi nguồn `battery[e,u] = wp.max(0.0,t_k)` đã lỗi cả Miền 3. Log `FULL_CPU_REGRESSION_FIRST.log`, chứng cứ đối chiếu `/tmp/d4_v101_baseline_check.log` (nằm trên Sandbox; không cần trong ZIP).
- Bộ V380–V394 dừng ở một test V386 cấu hình UQ8.8 (`test_v386_w5_uq88_count_reward.py`) sau 254 pass; đã xác nhận fail tương tự trên Miền 3, log `V38_V39_RESEARCH_CPU_FIRST.log`.
- Vòng tiếp sau dừng ở `test_v387_x5_c02_discovery_latch.py` (reward discovery, không thuộc Miền 4) sau 274 pass; đối chiếu trực tiếp Miền 3 cũng fail; log `V38_V39_RESEARCH_CPU_SECOND.log`.
- Thêm một test V387 về reward component `test_v387_x5_c03_reward_component.py` cũng fail giống hệt trên Miền 3, log `V38_V39_RESEARCH_CPU_THIRD.log`.
- V388 lịch sử có 6 test lỗi (4 GCS guards + 2 swept collision) đã xác minh ở Miền 3; không tuyên bố chúng pass, không loại chúng ra khỏi thống kê bằng cách giấu log.
- Bất cứ kiểm thử lịch sử nào còn fail không được tự động xem là đã sửa. Suite nghiệm thu Miền 4 phải nêu rõ danh sách và phạm vi.

## 5. Giới hạn, cổng CPU→GPU chưa mở

1. **D4-02:** chưa thực hiện đầy đủ hoán vị node ID đồng thời/CPU↔CUDA ở traffic stress. Đã tách barrier, chạy selected UavNetSim timeline CPU.
2. **D4-06:** DSDV legacy đã bỏ chặn DATA qua visited/hops cho đúng hướng upstream nhưng **chưa chứng minh packet-trace parity đầy đủ**; mã production dùng Neighbor82, không học/khôi phục DSDV.
3. **D4-08:** 1-µs deferred direct-ACK CCA polling đã áp dụng và timeline smoke pass; chưa kiểm đủ tổ hợp đồng thời chống adversarial tại từng µs.
4. **D4-10:** riêng V89, wire codec và recipient helper có cải thiện; **mission V79/motion/reward/actor vẫn hardcode 6 UAV**. Không được tuyên bố cả mission hỗ trợ 8 UAV.
5. Không có CUDA driver để xác minh GPU, OOM, Warp CPU↔CUDA hay throughput/seed parity. Chưa chạy horizon 1,000 / nhiều seed / nhiều mức tải trên kênh chuyển động.

## 6. Tái hiện và nơi tìm mã

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V394_D4_CPU_FIXES_20261211
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v394_domain4*.py
/home/aduy/miniconda3/bin/python audit/domain4/REPRODUCE_NEIGHBOR82_18_STEP.py
```

Mã mới cho barrier ở `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py`; các thay đổi lõi nằm trong `events_v67.py`, `event_queue_v383.py`, `mac_v67.py`, `mac_storage_v383.py`, `routing_v312.py`, `inject_v67.py`, `event_finish_v383.py` và Python CPU reference `communication/`. Tất cả log và biểu trạng thái ở `audit/domain4/`.
