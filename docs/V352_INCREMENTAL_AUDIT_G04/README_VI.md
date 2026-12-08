# V352 — G04: CCA / SINR PHY của HELLO và DATA, công suất latch trên từng frame

**Nhánh:** `experiment/v352-incremental-audit-g04-phy-20261208`, nền V351 commit `ef592bfaf93ed25565b6010d2eeab0aef7770342`. Kiểm toán **duy nhất G04**, không chạy full suite. Warp CPU, chưa có NVIDIA driver CUDA.

## Đầu vào và công thức kiểm tra

- `P_HELLO` độc lập 25–500 mW, `P_DATA` độc lập 25–500 mW; frame lấy *snapshot* power tại TX start (`frame_tx_power`), không thay trong khi đang phát. ACK vẫn 100 mW. Feature này thuộc dự án, không phải UavNetSim nguyên bản.
- Tín hiệu nhận: `S = P_FRAME × channel_gain`. Với giao thoa nhiều frame cùng kênh, `I = Σ(P_other × gain_other)` được tích phân theo thời gian overlap rồi chia cho thời gian frame.
- `SINR = S / (noise + I)`; đối chứng `noise = 4.3895770929e-13 W`, ngưỡng giải mã ≈ `3.981` (6 dB). CCA thử `6.30957344e-12 W` (−82 dBm); chỉ tổng công suất trên **kênh trùng/overlap** mới tạo trạng thái BUSY.
- Kênh nguồn UavNetSim `1`, `6`, `11`: điều kiện overlap là `|ch1−ch2| < 5`. DSDV HELLO90B và HELLO110B là hai profile khác nhau (110B có telemetry ứng dụng).

## Lỗi chứng minh bằng test đỏ–xanh (Root cause)

**Sai phạm:** DSDV source có **mixed FIFO** chứa HELLO và DATA. `events_v67.py` chọn frame theo thứ tự `dsdv_ctrl_arrival` và `q_arrival` (sau khi kiểm tra route, waiting list và ưu tiên E2E ACK), nhưng `mac_v67.py::_busy_v67` cũ luôn ưu tiên **kênh HELLO** khi `hello_pending && retries==0`, bất kể DATA/ACK đã tới trước. Khi một UAV khác đang truyền trên kênh HELLO=1 nhưng DATA hợp lệ đến trước cần kênh 11, CCA báo BUSY sai, khiến lịch MAC bị trễ hoặc dễ đổi thứ tự so với nguồn.

**RED**: 2/3 kiểm thử G04 mới FAIL trước sửa: `(DATA trước HELLO, kênh DATA=11, HELLO=1)` và `(E2E ACK trước HELLO)`; tình huống HELLO thực sự đến trước vẫn PASS.

**Sửa**: chỉ trong `_busy_v67` ở `mac_v67.py`, với `route_mode=2`, `source_multichannel=True`, HELLO chờ và chưa retry: quét *read-only* các packet còn hạn, có route hợp lệ, không nằm waiting list; ưu tiên E2E ACK như selector của `events_v67`; so ticket `q_arrival` với `dsdv_ctrl_arrival`, rồi chọn kênh của **frame sẽ phát trước**. Không sửa queue, packet, DSDV, backoff hoặc frame PHY. Đường `source_multichannel=False` và legacy non-DSDV giữ nguyên. Khi chồng chéo, công suất CCA/SINR tính như cũ nhưng trên đúng channel.

**GREEN**: 5/5 CCA queue case PASS (DATA trước, HELLO trước, ACK trước, không có route, DATA nằm waiting list). Thêm 5/5 bài kiểm số học cho `P_DATA` và `P_HELLO` 25–500 mW cùng/khác kênh, mong đợi `I`, `SINR`, `CCA` theo công thức độc lập — PASS. Không suy diễn hội tụ hay energy model từ test này.

## Kiểm hồi quy từng nhóm nhỏ, tuyệt đối không chạy full suite

| Bài | Kết quả |
|---|---:|
| G04 tests mới `test_v352_g04_phy_fifo_cca.py` | **10 PASS** |
| V323 UavNetSim original channel 1/6/11 → CCA/SINR source math | **9 PASS**, 9 CUDA cases chỉ deselected |
| V343 DATA TX power latch + real source ACK, weak-link decode | **2 PASS** |
| V337 HELLO interference + independent PHY ACK source | **4 PASS** |
| G02 HELLO send, payload, receiver-local cache, TTL, reset | **8 PASS** |
| V339 receiver cache / stale data | **6 PASS** |
| V327 90/110B source compatibility | **1 PASS, 1 CUDA SKIP** |
| G03 actual recipient delivery after MAC change | **9 PASS** |
| V341 recipient mask and injection after MAC change | **6 PASS** |

### Quy tắc khóa có kiểm soát

`mac_v67.py` thuộc **G02**, và giao gói DATA trong **G03 phụ thuộc MAC**; G02/G03 đã được đánh dấu `REOPENED` trước khi thay đổi/kiểm thử. Sau các regression ở trên, cả G02 và G03 được cập nhật fingerprint MAC hiện hành và đóng lại `LOCKED_CPU` theo hợp đồng. G03 bổ sung MAC thành dependency SHA (tránh false-green nếu file giao gói bị sửa). G04 `LOCKED_CPU` giữ SHA của MAC, PHY/events/state và tests toán học/real frame; script `verify_gate_locks_v349.py` sẽ báo `LOCK_VIOLATION` nếu file được khóa bị sửa.

**G01** không thay đổi, fingerprint vẫn VERIFIED. **G05–G12 `PENDING`**. Nếu sau này G05 sửa `mac_v67.py` hoặc `events_v67.py`, phải mở lại G02, G03, G04 (chỗ có phụ thuộc), chạy lại các test gate tương ứng và ghi SHA phiên bản mới trước khi đóng. Không xóa/né test và không sửa SHA để giả PASS.

### Giới hạn

- Chưa kiểm thử CUDA/throughput 1024 env của giải pháp quét queue khi cùng có HELLO và DATA (chi phí O(q_count) chỉ trong trạng thái mixed FIFO); dành G12 benchmark. Không khẳng định parity toàn luồng SimPy.
- Chưa kiểm toán toàn bộ DCF backoff/retransmission/hop ACK (G05), DSDV (G06), energy (G09) hay huấn luyện dài hạn (G12).
- Các phép thử nguồn V323 xác minh kênh/CCA/SINR tại snapshot tĩnh, không chứng minh UavNetSim moving PHY 100ms tương đương Warp 1s.

### Chạy lại G04

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py --gate G04
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v352_g04_phy_fifo_cca.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v352_g04_gate_lock.py
```

**Tiếp theo G05 (chưa thực hiện):** CSMA/CA DCF, DIFS/BO/SIFS, MAC ACK, retransmissions, overflow; kiểm từng trace rất ngắn một lần, không chạy suite cả dự án.
