# V349 — Sổ kiểm toán từng phần: kiểm một phần, sửa đúng nguyên nhân, khóa trước khi sang phần tiếp

Được phát triển trên nhánh `experiment/v349-incremental-audit-g01-20261208` từ V348 `ba3a35bb4132bd0e7f873d7997b4cc706243072d`.

## Nguyên tắc không chạy hàng loạt

1. **Mỗi lượt chỉ chọn một `Gxx`.** Đọc toàn bộ code của **phạm vi nhỏ đó**, liệt kê hợp đồng đầu vào/đầu ra và cạnh giao tiếp với phần khác. Không chạy `pytest tests/` hoặc các phép thử không liên quan để lấy số PASS lớn.
2. Tái hiện bug bằng bài **RED** có dữ liệu thực tế, log cause; fix đúng nguyên nhân trong phạm vi; chạy **GREEN** cùng test; chạy 1–3 nhóm regression sát cạnh.
3. Đánh dấu **`LOCKED_CPU`** chỉ khi các bài test thực sự chạy trên CPU đã PASS, review diff và lập bản kê `SHA256`. Đánh dấu **`PENDING`** cho phần chưa đụng tới; không ghi nhầm CPU PASS thành CUDA PASS.
4. Nếu phần đã khóa bị sửa trong bất kỳ commit mới: `python scripts/audit/verify_gate_locks_v349.py` phải báo **`LOCK_VIOLATION`**. Tạo chủ ý `REOPENED` kèm nguyên nhân, bổ sung RED test, sửa, chạy lại, cập nhật SHA và khóa phiên bản mới. **Không cập nhật SHA để né test.**
5. Không thay đổi các nhánh baseline V336–V348. Đây là kiểm toán **SELF-REVIEW**, chưa có reviewer độc lập.

### G01 — Action ingress + RF power setting: `LOCKED_CPU`

**Chỉ khóa** `scripts/gpu/data_power_world_v343.py` và test mới `tests/test_v349_g01_action_ingress.py`, cùng các file xác minh khóa. Các kernel PHY/MAC, parent `HelloTelemetryWorldV339`, ngữ nghĩa recipient/route và training loop **chưa khóa**. Sổ SHA chi tiết ở [`gates.json`](gates.json).

**Lỗi mới có bằng chứng RED:** `float16`, `float64`, `bfloat16` của `P_HELLO`/`P_DATA` từng vượt qua kiểm tra chỉ yêu cầu floating; Warp `wp.copy` yêu cầu `float32`. Với `P_HELLO=float16`, API đã ghi `P_DATA` trước khi parent báo `RuntimeError`, trong khi clock không tiến → trạng thái thay đổi sau một bước lỗi. Sáu test RED đều FAIL như dự kiến; trước khi sửa, còn xác minh trực tiếp `data_power_setting` đã đổi ở ca này.

**Fix rất nhỏ, không đổi network/math:** trong `DataPowerWorldV343.step_radio_power`, bắt buộc `dtype==torch.float32` cho cả hai power trước khi `wp.copy`. Với dtype khác, báo `ValueError` và không thay đổi cả công suất, clock, overflow. Cả hai điểm biên `0.025 W`, `0.5 W` vẫn hợp lệ; DATA/HELLO của GCS vẫn mặc định `0.1 W`.

**GREEN chạy theo nhóm nhỏ (không gộp):**

| Nhóm | Kết quả | Phạm vi |
|---|---:|---|
| G01 dtype sai + hành động hợp lệ | 7 PASS | 6 loại dtype không tương thích, một ca FP32 đúng |
| G01 NaN/Inf/ngoài dải | 4 PASS | reject không mutate state |
| G01 công suất min/max | 2 PASS | min/max legal vẫn xử lý |
| V348 action invalid shape, dtype, NaN, ID | 6 PASS | radio settings & clock atomic |
| V348 runtime env flags | 4 PASS | action không commit khi V80 flags sai |
| V343 invalid data power | 1 PASS | chính sách cũ không đổi |
| Lock verifier self-tests | 2 PASS | chính xác SHA và phát hiện SHA sai |

**Giới hạn:** Chỉ kiểm tra action-ingress trên Warp CPU, không chứng minh CUDA, không chứng minh packet/PHY/MAC parity, không chứng minh toàn hệ thống đúng. Logic SHA đóng băng bằng **bản kê + test phát hiện sai lệch**, không phải khóa quyền push GitHub. Phiên bản cần thay đổi sau này phải mở lại G01 trước.

Chạy lại đúng phạm vi:

```bash
export PYTHONPATH=research/zhang_xue/src:.
python scripts/audit/verify_gate_locks_v349.py --gate G01
python -m pytest -q tests/test_v349_g01_action_ingress.py
python -m pytest -q tests/test_v349_gate_locks.py
```

## Các phần tiếp theo — CHƯA KIỂM, chưa khóa

Đọc `gates.json` cho danh sách G02–G12. **Bước kế tiếp G02:** chu kỳ HELLO, dữ liệu HELLO110B nhận thành công, cache receiver-local, TTL, kiểm tra ID sender và xử lý bị mất gói. Chưa chạy bộ test G02 và chưa sửa hay khóa các source file của G02.
