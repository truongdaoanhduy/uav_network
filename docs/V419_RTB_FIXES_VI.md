# V419: xác thực và sửa RTB-01 / RTB-02

Nguồn gốc là V418 commit 37575d0efd6fcb049ba8a0c5027bd9631cfe9936. Hai file kernel được sửa bằng đúng hai patch trong gói kiểm toán ngày 15/12/2026, sau khi tái hiện RED trên bản chưa sửa.

| Mục | Nguyên nhân | Bản sửa | Ý nghĩa |
|---|---|---|---|
| RTB-01 | Start-point phân loại bằng tọa độ quy tâm FP32 nhưng slab dùng tổng biên tuyệt đối, khác phép làm tròn tại cạnh | Tính rx0=x0-cx, ry0=y0-cy trong slab 2D và 3D | Tia đi ra/tiếp tuyến không bị phạt giả; tia xuyên vào vẫn bị phạt |
| RTB-02 | Sau early-return của feed admission, feed_delay luôn 0; retry chưa admitted lại dùng giá trị này làm busy poll delay | Đặt busy poll tại t+slot_us | Bỏ sự kiện dt0 thừa; fresh admission vẫn10us, polling vẫn20us |

Không đổi reward, sensor, DS, action91D/5+8, horizon, công suất, PHY1s hay loss/optimizer MATD3/MASAC.

## Kiểm chứng

Các test mới kiểm tra penalty thực tế -20, tia 2D/3D, các mặt/các chiều và bộ ray tổng hợp; polling có fresh/retry, admitted/unadmitted, idle/busy, ownership và RNG. Probe đối chiếu scene seed44 và toàn bộ mảng trạng thái mạng trước/sau, loại riêng event_count.

Bản vá geometry là đồng nhất phép tính với quy tắc occupancy hiện tại, không tăng epsilon tùy ý để che va chạm. Polling sửa đúng nhánh timer thừa; không tăng event budget4096.

Log RED/GREEN, probe JSON, danh sách hồi quy và kết quả CUDA được đóng gói trong evidence V419. Các số liệu ở báo cáo kiểm toán đầu vào không được tự động coi là kết quả chạy của đợt này.

## Khóa phiên bản

SCENARIO_LOCK_V418.json và SCENARIO_LOCK_V417.json được giữ nguyên từng byte. V419 có SCENARIO_LOCK_V419.json, verifier riêng và SHA256 parent V418. Verifier kiểm tra cả tổ tiên V417. Khóa V418 không được dùng để kiểm tra trực tiếp source V419 đã sửa.

```bash
python scripts/maintenance/verify_scenario_lock_v419.py --check
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/run_baseline_regression_v419.py --output outputs/v419/supported
python scripts/maintenance/run_full_regression_v417.py --output outputs/v419/full_cpu
```

V418 được giữ để tái lập các kết quả/checkpoint cũ. V419 là snapshot mới cho lần chạy mới; không trộn hai phiên bản trong một kết quả thực nghiệm. Không cần chọn lại tham số khoa học cho hai sửa lỗi này.

Báo cáo về subgradient clamp trên PyTorch2.15 được tách khỏi lỗi kịch bản: môi trường được ghim là PyTorch2.7.1 / Warp1.18. Không thay semantics clamp để theo một môi trường ngoài requirements. Kiểm tra RF adapter trên runtime được ghim trước khi kết luận.

Các lượt training ngắn chỉ kiểm chứng luồng thực thi/cập nhật/checkpoint, không chứng minh hội tụ hoặc chất lượng policy, và không chứng minh không bao giờ có lỗi trong mọi input.
