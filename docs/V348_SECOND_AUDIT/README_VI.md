# V348 — Kiểm toán vòng hai: lỗi hành động bất hợp lệ và chính sách dead UAV, đính chính V347

Nhánh `experiment/v348-second-audit-atomicity-20261208`, phát triển từ V347 `63824ff268ec78ee1caf321fbafb940a21f9ba31`. Đây là **SELF-REVIEW** của cùng một trợ lý kết hợp test đỏ/xanh và audit thực thi trên **Warp CPU**, không có reviewer độc lập hay driver CUDA. Tất cả sửa đổi opt-in chỉ thuộc nhánh V348, không viết đè baseline V336–V347.

## Các lỗi V347 đã tái hiện thành test thất bại, xác định nguyên nhân và sửa

| ID | Lỗi thật | Nguyên nhân gốc | Sửa trên V348 & xác minh |
|---|---|---|---|
| A1 | Policy gradient cho `recipient_DATA` vẫn cập nhật Actor của UAV **hết pin** trong khi runtime `act()` ép SILENT | Actor update gọi ST Gumbel Softmax cho mọi trạng thái nhưng chỉ vô hiệu continuous, không vô hiệu categorical. Critic học trên action không thực thi | `hybrid_matd3_v342.py`, `_v344.py`: categorical trong differentiable actor objective được ép one-hot SILENT theo SOC; batch inactive không tạo gradient giả |
| A2 | Actor hết pin vẫn học từ regularizer dù action bị ép SILENT | `0.001 * raw[:,:CONT].square().mean()` không mask theo trạng thái active | Mask regularizer theo từng trạng thái; test gradient toàn output inactive |
| A3 | Dù gradient bằng 0, Adam vẫn đổi trọng số UAV hết pin | Momentum/state `exp_avg`, `exp_avg_sq` từ batch trước khiến `Adam.step()` trên grad zero vẫn thay đổi trọng số | Bỏ qua toàn bộ `Adam.step()` cho Actor i nếu **không có** bất cứ state active nào trong minibatch; reset gradient bằng `zero_grad(set_to_none=True)`; test snapshot toàn bộ params trước/sau 2 bước inactive PASS |
| A4 | Action XY/destination hỏng vẫn thay đổi cả `P_HELLO` và `P_DATA` | `DataPowerWorldV343.step_radio_power` chép power settings trước khi parent `step()` báo lỗi cho shape/NaN/ID 8/dtype | Validate shape (E,6,2)/(E,6), dtype `wp.float32/wp.int32`, device, finite XY, destination 0..7 trước khi ghi bất kỳ power buffer; 6 trường hợp red→green, clock/power không đổi |
| A5 | Runtime V80 flags sai vẫn đổi power trước khi báo lỗi | `UAV_V215_*`/`UAV_V218_ACCEL_MODE` do parent kiểm tra sau `wp.copy` power | Host preflight riêng trong API DATA-power, đối chiếu hợp đồng V80; bốn trường hợp cấu hình sai red→green |
| A6 (hiệu năng) | V347 refresh `dirty_dest` hai lần / bước, không cần thiết | V347 dựa trên bài test **xóa cache thủ công**, bỏ sót `WarpParallelMissionV79._observe()` tính dirty lại **sau** sensing | Bỏ extra `compute_dirty_dest_v67_unfailed` trong `recipient_mask_v341`; test dùng cache thật sau bước, độc lập recompute ra giống 100%, không thêm scan khi đọc mask |

V348 vẫn giữ những sửa đúng của V347: mỗi peer HELLO110 có vị trí cố định theo sender ID trong Actor; projection hành động lực Zhang lên disk nhất quán giữa môi trường/Actor/replay/target/critic; kiểm tra công suất HELLO/DATA. Lưu ý nếu trước đây có checkpoint học từ nearest-first peer observation, schema thông tin V347/V348 đã đổi, không resume mà không retrain.

## Thực chứng đã chạy

- `tests/test_v348_second_audit.py`: **15/15 PASS**, bao gồm 2 trường hợp inactive categorical, 6 invalid action, 4 invalid env flags, 2 test Adam momentum sau khi Actor từng active, và 1 test `dirty_dest` no-double-scan. Các điều kiện lỗi đã FAIL trước sửa, PASS sau sửa (tài liệu không đánh đồng test đỏ là lỗi của source upstream).
- Bộ `tests/test_v3*.py` (V300–V348, loại **hai kiểm thử kiểm toán legacy có kỳ vọng cố định V299/V327**): **438 PASS, 64 SKIP, 2 DESELECTED**; chạy thực thi CPU trong 55s. 64 skipped gồm nhiều CUDA tests không có driver.
- `tests/test_v329_network_source_parity_fixes.py`: **11 PASS**. `route_mode=2` DSDV dùng `_v329_exact_delivered` bitmap 16,384 IDs/nguồn, không đi qua `_dedup_seen_v67` 16-ring legacy. Bài V328 `duplicate_ring16` chỉ test trực tiếp legacy helper, không phải lời kết luận DSDV hiện tại bị lỗi sau packet 17.
- Ruff static `F821,F822,F823`: PASS; `git diff --check`: PASS.
- Pilot học thật trên CPU: seed 43,44,45, mỗi seed `envs=16`, `steps=18`, `15` hybrid TD3 updates, `P_IDLE=.2W`, `P_RX=.25W` đều là **giả định minh họa chưa hiệu chuẩn phần cứng**.

| Seed | GCS DATA received/offered | Peer DATA | HELLO generated | Mean `P_HELLO` | Mean `P_DATA` | Radio all UAV J | MAC overflow |
|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | 246/246 | 1,128 | 4,075 | 284.78 mW | 274.19 mW | 352.4567 | 0 |
| 44 | 237/238 | 1,175 | 4,032 | 259.86 mW | 259.20 mW | 352.3092 | 0 |
| 45 | 152/152 | 1,215 | 4,204 | 265.96 mW | 260.69 mW | 352.2954 | 0 |

1,024 env × 5 step **CPU smoke, 0 optimizer updates**: 3,504/3,504 GCS DATA offered/received, 17,538 peer DATA, 71,723 HELLO generated, 0 MAC overflow. Kết quả pilot không cho thấy policy đã hội tụ hoặc tốt hơn baseline.

## Giới hạn kiểm thử toàn repository (2,631 test được thu thập)

Bộ `pytest tests/` không PASS toàn bộ trên branch mới. Khi chạy thử rộng, 8 FAIL đầu trong đó nhiều test đã khóa **chữ ký / nguồn / số lượng 30 thuật toán / SHA tháng 11 và V299**, hoặc runner cũ không quá 500 dòng (hiện 1125), khiến test fail dù thay đổi mã ở phiên bản sau là chủ đích. Riêng `test_v127_bugfixes_and_consolidation.py::test_c102_mac_v67_updates_gcs_last_rx_us_on_out_of_order_novel_evidence` là **khác biệt ngữ nghĩa cần nghiên cứu**: test cũ đòi có chuỗi literal `if new_info != 0:` trong MAC, còn code hiện tại ghi `gcs_last_rx_us` khi generation mới nhất tăng hoặc generation bằng và novel evidence; điều này đảm bảo AoI nhận của generation mới nhất, nhưng chưa chứng minh yêu cầu C102 cũ vẫn tương đương. Không sửa expected check hoặc nguồn để lấy PASS giả.

### Các điểm khoa học chưa được chứng minh

1. **CPU↔CUDA parity chưa chạy**, host hiện không có NVIDIA CUDA driver; đầy đủ `20,000 episodes × 1,000 steps`, `1024 env`, replay500K, batch2048, U4 chưa được huấn luyện.
2. PHY V345 khi UAV di chuyển đang update cached A2A link gain **theo 1 s window**; UavNetSim source có 100 ms / 1 m dynamic snapshot. V330 dynamic CPU thử nghiệm tồn tại nhưng không cho kết hợp với HELLO learned power V337; không tuyên bố whole SimPy parity hoặc link-PDR motion parity.
3. PDR `offered` current app action-/route-gated không bằng UavNetSim `generated` metric ở trường hợp không có route; phải ghi rõ metric và định nghĩa mẫu số khi đánh giá.
4. RX/IDLE radio energy V345 tính RX thành công theo full frame ở **completion time**: nếu frame đi qua 2 bước, RX có thể bị ghi lệch cửa sổ. `P_IDLE, P_RX, PA efficiency` chưa có datasheet. TX có carry đã test. Không tuyên bố battery calibration từ phần này.
5. Zhang no-shield có thể va chạm vì chỉ có reward penalty, không có hard safety guarantee. MATD3 categorical ST-Gumbel là **hybrid experimental** không phải MATD3 vanilla trong paper.
6. V329 exact DSDV bitmap bị giới hạn `V329_DELIVERED_WORDS=512`, tương đương 16,384 source DATA IDs/episode, fail-closed nếu quá giới hạn; Python set gốc không bị giới hạn tương đương, nên vẫn là khác biệt tài nguyên.

## Lệnh tái chạy

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v348_second_audit.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v3*.py \
  -k 'not test_no_production_kernel_diff_from_frozen_v299_git and not test_audit_differential_counterexamples_are_real_and_logged'
```
