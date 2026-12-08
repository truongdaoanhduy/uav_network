# V354 — Kiểm toán G05 từng phần: MAC DCF, DIFS/backoff, ACK, retry và CCA

**Nguồn chạy thật:** Sandbox do người dùng chỉ định, thư mục `/home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208` trên nhánh `experiment/v354-incremental-audit-g05-dcf-20261208`, xuất phát từ V353 `b7d79ec3db54a3a8a71cde6c4279923e4a53eafc`.

**Phạm vi G05:** xét đường DSDV 802.11b CPU với CCA đúng kênh của packet đã được bộ chọn MAC ưu tiên; so kết quả với nguồn `third_party/UavNetSim/mac/csma_ca.py` chưa sửa, test DIFS, backoff bị đông cứng, SIFS, ACK theo hop, timeout/retransmit với CW tăng, relay queue-full, collision/hidden terminal; không thay code route/DS hay Actor. **Không kiểm thử CUDA**, không giả định đã chứng minh toàn bộ SimPy parity.

## Kết quả RED → xác định nguyên nhân → sửa đúng một điểm → GREEN

V352 đã chữa CCA sai channel trong tình huống **HELLO pending**, nhưng bỏ sót trường hợp **HELLO không pending**. Trong `_busy_v67`, nếu `source_multichannel=True` và hàng đợi DATA không rỗng, code vẫn dùng `q_order[0]` để chọn kênh cảm nhận; trong khi `events_v67._select_routable_slot_v67` thực sự chọn packet theo các luật khác:

- `PKT_E2E_ACK` trong queue được ưu tiên, kể cả đứng sau DATA, theo chính contract của scheduler hiện hành.
- `DATA` trong waiting list DSDV chưa được phép gửi ngay phải bị bỏ qua khi chọn frame MAC.
- Khi đang retry, packet hiện tại giữ quyền truy cập `active_slot` tới khi ACK hoặc hết retry; không được đổi sang packet mới.

**RED:** `tests/test_v354_g05_dcf_channel.py` 2 FAIL, 2 PASS trước sửa. Trong cả hai FAIL, packet thực thi dự kiến trên kênh 11 nhưng _busy đo nhiễu của một TX bên ngoài trên kênh 1 khiến quyết định sai `BUSY`. Hai trường hợp đúng là DATA FIFO bình thường và retransmit vẫn phải đo kênh 1.

**GREEN:** mở rộng điều kiện nhánh DSDV CCA hiện có của V352 để cũng quét các packet đủ điều kiện khi **không HELLO pending**; chọn kênh theo `E2E_ACK > packet FIFO hợp lệ`, bỏ waiting/expired/unroutable, nhưng vẫn tôn trọng retransmit `active_slot`. Các nhánh không-DSDV và không-multichannel không đổi. Chỉ sửa `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py`, không sửa bản gốc UavNetSim. Test G05 mới **4/4 PASS**, test G04 CCA/SINR trước đó **10/10 PASS**.

## Các nhóm kiểm riêng nguồn UavNetSim (CPU, không chạy pytest cả repo)

| Chặng nhỏ | Thực chứng |
|---|---|
| S1 single-hop ACK, S4 ACK loss + BEB | 3 PASS (`test_v308_upstream_simpy_timeline_parity.py` chọn hai tình huống) |
| S2 hidden terminal, overlap/collision | 3 PASS |
| S3 relay full queue, cấm MAC ACK giả | 1 PASS |
| S5 traffic nhiều sender + S6 capture cùng slot | 3 PASS |
| Frozen backoff 50 seed vs nguồn | 1 PASS, 1 CUDA SKIP |
| Direct ACK nhiều frame | 1 PASS, 1 CUDA SKIP |
| ACK bounded-source capacity | 2 PASS, 2 CUDA SKIP |
| DSDV MAC retries không làm mất route | 2 PASS |
| Packet trace/ACK + source FIFO feed poll | 3 PASS |
| G05 test bao gồm 3 nguồn trực tiếp + 1 probe chọn channel | 4 PASS |

Lưu ý S4 là **test cho đường legacy** và tài liệu nguồn ghi rõ sự khác biệt TTL: test đối chứng chỉ xác nhận số attempt, BEB, ACK loss, không phải kết luận TTL của mọi cấu hình tương đương. Đường DSDV dự án hiện có `q_upstream_ttl` cập nhật theo mỗi lần unicast, nhưng full SimPy trace của mọi traffic chưa được chứng minh. Cơ chế PHY ACK bản GPU chỉ có tối đa 8 sidecar đồng thời/nút và fail-closed khi đầy, không đồng nghĩa Python channel là vô hạn.

## Quy trình bảo vệ các khóa G01–G04 và bắt buộc full-flow khi khóa G05

1. `G02`, `G03`, `G04` dùng chung/phụ thuộc `mac_v67.py`, vì vậy đã được đổi thành `REOPENED` **trước khi sửa**. G01 source không đổi.
2. Đã tìm và sửa một bug của chính `scripts/audit/close_gate_v353.py`: phiên bản cũ ngăn đóng lại G02 nếu G03/G04 còn `REOPENED`; điều đó tạo bế tắc thứ tự khóa. Test RED xác nhận `BLOCKED_BY_REOPENED_GATE G03`; sửa chỉ cho chặn khi gate **phía trước** còn chưa khóa, nên có thể đóng lại theo thứ tự phụ thuộc.
3. Đã chạy lại **từ đầu mỗi lần một world mới** bằng `close_gate_v353.py`:

| Gate | Test riêng | Full-flow từ reset ở tiến trình riêng | Kết quả |
|---|---:|---:|---|
| G01 | 13 PASS | 3 PASS | `LOCKED_CPU` |
| G02 | 8 PASS | 3 PASS | `LOCKED_CPU` |
| G03 | 9 PASS | 3 PASS | `LOCKED_CPU` |
| G04 | 10 PASS | 3 PASS | `LOCKED_CPU` |
| G05 | 4 PASS | 3 PASS | `LOCKED_CPU` |

Mỗi full-flow gồm reset → local observation95D → Actor force XY, P_HELLO/P_DATA và recipient8 → PHY/MAC/DSDV/ACK → DS/ledger → reward, radio RX/IDLE và pin → next observation → selective reset; thêm pilot replay/hybrid MATD3 seed43/44 (4 env × 10 step). Đây là phép kiểm hồi quy tích hợp CPU, không phải 20.000 episode hay CUDA parity.

4. Đã chạy `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py`: không phát hiện SHA sai và **5/5 bằng chứng `PASS_FULLFLOW_CPU` hợp lệ**. Mỗi gate có một `evidence/Gxx.json` mới, SHA `mac_v67.py` ở G02–G05 đồng nhất, các file code khóa khác không đổi.
5. Bộ quản lý lock test V353 được sửa để chọn gate `PENDING` đầu tiên thay vì hard-code G05, nhằm không tự phát FAIL khi G05 được khóa. **11 test PASS**.

## Điểm chưa xác minh

- CUDA driver không khả dụng trên máy khi chạy; còn phải kiểm CPU/CUDA parity và tốc độ/event-loop với 1024 environment.
- Chưa chứng minh full IEEE 802.11 DCF hay UavNetSim event-by-event trong mọi topology, mobility/channel 100ms, race hoặc mọi seed; chỉ những case nguồn đã nêu.
- Không benchmark mức tăng chi phí CCA do quét FIFO chọn eligible packet khi nhiều DATA đang chờ; test lớn thuộc G12.
- Các phần G06–G12 vẫn `PENDING`. Nếu G06/G07 thay `events_v67.py` hoặc `mac_v67.py`, phải REOPEN các gate dùng chúng và làm lại local test **cùng full-flow mới**.

## Cách tái hiện đúng một phần

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v354_g05_dcf_channel.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v354_g05_dcf_source.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Gate kế tiếp: G06 — DSDV route expiry, HELLO, dedup và multi-hop forwarding.** Chưa thực hiện G06 và sẽ không khóa nó nếu test riêng hoặc full-flow từ reset FAIL.
