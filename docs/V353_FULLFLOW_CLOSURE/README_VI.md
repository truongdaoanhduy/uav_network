# V353 — BẮT BUỘC chạy lại nguyên full-flow từ reset trước MỖI LẦN khóa một gate

Nhánh: `experiment/v353-fullflow-gate-closure-20261208`; xuất phát từ V352 `b007b4116858706e4a73b70371f8be6c818eaf80`. Đáp ứng yêu cầu: **kiểm từng phần nhỏ, nhưng cứ đóng một phần mới phải bắt đầu lại từ reset và kiểm tra mọi tầng hoạt động cùng nhau**. Không gọi `pytest tests/` hàng ngàn trường hợp trong mỗi bước, vì sẽ làm mất khả năng tìm nguyên nhân tại từng tầng.

## Quy trình thực thi bắt buộc G05–G12 và những gate phải mở lại

1. Đọc đúng source/contract của một gate nhỏ `Gxx`; viết và chạy **RED/green riêng phần đó**. Sau khi local green, reviewer kiểm tra code, đánh dấu `status="CANDIDATE_CPU"` trong sổ `docs/V349_INCREMENTAL_AUDIT/gates.json` và đặt **SHA256 thực tế** của các file đã xem vào `locked_sha256` — KHÔNG đóng ngay; thêm `closure_test` trỏ tới file test của gate đó.
2. Chạy **duy nhất** `python scripts/audit/close_gate_v353.py --gate Gxx`. Công cụ trước hết kiểm SHA mọi gate đã đóng, rồi chạy `closure_test` trong một tiến trình riêng mới. Chỉ khi test phần nhỏ PASS mới chạy **3 test full-flow** trong tiến trình riêng mới, bắt đầu từ thế giới chưa từng dùng và mạng/agent vừa reset. Không có cache mô phỏng từ bước trước.
3. Full-flow phải kiểm qua các mốc: reset env/network; nhận observation/HELLO decoded; Actor chọn lực XY, P_HELLO, P_DATA, đích DATA; công suất thực thi vào MAC; DSDV/PHY gửi và nhận; local DS sensing/ledger; reward, propulsion/RF battery, RX/IDLE; observation bước sau; selective reset một env giữ nguyên env kia; thêm 2 pilot độc lập seed43/44 từ reset có replay và cập nhật critic/actor, gradient hữu hạn, nhận DATA và không MAC overflow.
4. **Không cho phép nhảy qua gate hoặc bỏ qua regression đang mở:** G06 không được đóng khi G05 còn `PENDING`; G04 không được xác nhận lại khi G02 đang `REOPENED`. Trình đóng gate kiểm tra đúng thứ tự danh sách và trạng thái mọi phần liên quan trước khi chạy.
5. **Bất kỳ bước FAIL**: công cụ exit khác 0, `CANDIDATE_CPU` không được khóa; nếu đang `LOCKED_CPU` cần xác minh lại và FAIL, chuyển sang `REOPENED`; bắt đầu chẩn đoán từ bước FAIL, thêm RED test, sửa đúng nguyên nhân và chạy lại từ đầu. Không tự cập nhật SHA để tránh test.
6. **Chỉ khi test nhỏ và full-flow PASS** thì công cụ chuyển `CANDIDATE_CPU` → `LOCKED_CPU`, tạo `docs/V353_FULLFLOW_CLOSURE/evidence/Gxx.json` với ngày, bản source SHA, kết quả lệnh đã chạy và trạng thái CPU. Sau đó đồng bộ commit GitHub. Các file shared sau này sửa phải REOPEN các gate phụ thuộc và xác minh lại.

### Bằng chứng đã chạy trên V352 trước khi thiết lập quy tắc cho G05+

| Gate đã khóa từ trước | Test riêng chạy mới | Full-flow từ reset chạy mới | Trạng thái |
|---|---:|---:|---|
| G01 — kiểm soát action/power | 13 PASS | 3 PASS | `LOCKED_CPU` |
| G02 — HELLO neighbor | 8 PASS | 3 PASS | `LOCKED_CPU` |
| G03 — DATA recipient | 9 PASS | 3 PASS | `LOCKED_CPU` |
| G04 — PHY CCA/SINR | 10 PASS | 3 PASS | `LOCKED_CPU` |

**Bốn full-flow là bốn lần chạy lại từ môi trường mới**, không tái sử dụng state, không cùng một lần pytest. Mỗi full-flow gồm một bài kiểm mốc thực tế 2env×3 step và selective reset; hai bài pilot riêng có MATD3 training `4env×10step`, seed43 và 44, batch8, cập nhật optimizer. Đủ bắt regression flow cơ bản, **không chứng minh** 1.024 env, 20K episodes, CUDA parity, throughput MAC hay SimPy packet-for-packet parity. Các mục này ở G12.

Bằng chứng mỗi lần chạy nằm trong `evidence/G01.json` ... `G04.json`. Kết quả 4 lần: tất cả **`PASS_FULLFLOW_CPU`**. SHA khóa tại `docs/V349_INCREMENTAL_AUDIT/gates.json` vẫn VERIFIED. Test về quy tắc khóa `tests/test_v353_closure_protocol.py` kiểm sai SHA, gate chưa chuẩn bị, không có gate test, full-flow giả lập FAIL ở gate cũ/mới; đều phải fail-closed.

## Lệnh cho lần kiểm toán G05 kế tiếp

Sau khi sửa xong các lỗi G05 và test DCF nhỏ PASS:

```bash
export PYTHONPATH=research/zhang_xue/src:.
# Mark G05 CANDIDATE_CPU with audited sha256 and closure_test first.
/home/aduy/miniconda3/bin/python scripts/audit/close_gate_v353.py --gate G05
# This necessarily executes: G05 local tests => NEW full-flow from reset => G05 lock.
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
```

### Xác minh bằng chứng khóa (không chạy lại simulation)

```bash
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

Lệnh thứ hai so sánh SHA của bài full-flow, SHA source gate, file bằng chứng JSON riêng, thứ tự hai giai đoạn và exit-code. Nếu một gate chỉ bị sửa dòng `status=LOCKED_CPU` mà **không có bằng chứng full-flow khớp**, báo `INVALID_FULLFLOW_PROOF`; nếu SHA của chính bài full-flow thay đổi sau khi đã kiểm, cũng bắt buộc xác minh lại. Đây là kiểm tra hồ sơ, **không thay thế việc chạy thực tế** bằng `close_gate_v353.py` khi khóa một phần mới.

**Lưu ý:** Chỉ khi sử dụng công cụ khóa này mới có điều kiện tự động; việc người sửa JSON thủ công có thể vượt quy trình, nên trong review cần nhìn `last_fullflow_cpu_attestation` và file `evidence/Gxx.json`, không chỉ nhìn dòng chữ `LOCKED_CPU`.
