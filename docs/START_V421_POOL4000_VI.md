# V421: luồng chính Eval4000, Test1000 và replay đầy đủ

Chọn theo yêu cầu chủ dự án ngày 17/12/2026. Không tuyên bố mọi bug đã hết.
Các báo cáo V420/8100 cũ là lịch sử; module chạy hiện tại là
`scripts/eval_pool4000/`, backend `pool4000`. Alias CLI 8100 đã bỏ.

## Luồng chạy

- Mỗi GPU cấp phát 4.000 env: checkpoint 1 → env 1–100, checkpoint 40 →
  env 3901–4000. GPU tiếp theo nhận checkpoint 41 trở đi; hết GPU mở wave mới.
- Mỗi checkpoint chạy Val100 trên cùng 100 episode seed riêng.
  Padding ở wave cuối vẫn cấp phát nhưng bị khóa và không tham gia thống kê.
- Chỉ checkpoint được chọn bằng Val mới chạy Test1000, với 1.000 env đồng thời
  và 1.000 seed tách khỏi train/Val. Không dùng Test để chọn checkpoint hoặc norm.
- Không giảm Q=200, số UAV, độ chính xác FP32, số env hay horizon khi thiếu VRAM;
  preflight từ chối trước khi chạy.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements/extras.txt
.venv/bin/python scripts/v421_train_only_utd4.py --algo matd3 \
  --outer-steps 1000 --device cuda:0 --pre-tanh-reg 0.001 \
  --checkpoint-dir /duong/dan/train_moi --compress-logs
.venv/bin/python scripts/v419_deferred_val100_test1000.py \
  --bank-dir /duong/dan/train_moi/actor_bank \
  --output-dir /duong/dan/eval_moi --device cuda:0 \
  --eval-backend pool4000 --gpu-devices auto
```

`--outer-steps` là vector steps, không phải số episode đã hoàn thành.
Preset train: E1024, batch2048, replay1M làm tròn 1.000.448, UTD4, tau0.01,
seed44. V421 entrypoint mặc định phạt cả tiếp xúc mép vật cản; lựa chọn này
đi xuyên checkpoint, actor bank, Val và Test. Cache/trạng thái khác quy tắc bị
từ chối. Preset V419 vẫn chọn vật lý V420 để giữ khả năng tái lập.
V421 closed contact hiện hỗ trợ `single_gpu` train-only và deferred Eval/Test.
CLI và API từ chối inline eval, async eval, dual-seed cho quy tắc V421; các
đường legacy đó chưa mang đầy đủ provenance vật lý và không được âm thầm
quay về V420. Dùng entrypoint V421 ở trên cho luồng đã nối đầy đủ.

## Replay D5-04

Vùng trạng thái cuối có dung lượng bằng toàn bộ T×E transition đang sống.
Số boundary còn sống không thể vượt T×E; vì vậy vòng boundary không thể ghi
đè trạng thái cuối của transition còn sống, kể cả mọi transition đều kết thúc.
Kiểm tra đã đi qua hơn bốn vòng replay, trường hợp terminal/truncated lẫn nhau,
100% boundary, tỷ lệ lấy mẫu 25%, và exact resume trên CPU.

`--boundary-capacity 0` là chế độ tự chọn đủ toàn bộ replay; đây là mặc định
mới và được preset chính truyền tường minh. Giá trị dương là cấu hình vòng
legacy được yêu cầu tường minh, có thể mất boundary nếu đặt quá nhỏ.
Class replay cấp thấp vẫn giữ API legacy; dùng factory/preset để nhận mặc định mới.
Checkpoint có layout nhỏ cũ không được đoán dữ liệu đã mất để chuyển đổi.

Trên RTX3060 12GiB, Warp1.20.1/Torch2.7.1+cu118, cả MATD3 và MASAC đã tạo
E1024, ghi toàn bộ vùng obs và boundary của replay1.000.448, rồi chạy
8 bước world/32 update với batch2048, UTD4. Sau cập nhật còn khoảng 1,83GiB.
Đây là ca đo sẵn sàng chạy; chưa phải bằng chứng hội tụ hay thử mọi mức tải.
Ngân sách preflight tính đúng vùng boundary thực tế, không còn dùng 32.768
cho cấu hình full.

## Bộ nhớ kernel

View inject thu hẹp giữ nguyên địa chỉ buffer và thuật toán. Trên RTX3060,
local memory/thread giảm từ 162.440 về 0 byte; register từ 255 về 176.
AST và byte của toàn bộ 186 buffer đã được đối chiếu cho các ca đã ghi lại.
Train, Val và Test CUDA dùng cùng view. Mã view được đưa vào digest dùng
để từ chối checkpoint khác source. Không suy rộng các ca đã thử thành chứng
minh mọi trạng thái mô phỏng có thể có.

Tái lập ca đo replay, mỗi lệnh là tiến trình riêng:
```bash
.venv/bin/python scripts/maintenance/verify_lossless_replay_cuda_v421.py \
  --algo matd3 --output /duong/dan/matd3_memory.json
.venv/bin/python scripts/maintenance/verify_lossless_replay_cuda_v421.py \
  --algo masac --output /duong/dan/masac_memory.json
```

## Kiểm tra và giới hạn

- Lưu phiên bản Python/NumPy/Torch/Warp trong full checkpoint; runtime khác
  hoặc thiếu metadata bị từ chối trước khi khôi phục trạng thái. Metadata này
  không tự chứng minh kết quả bằng bit trên phần cứng khác nhau.
- Gói bỏ `.git` vẫn xác minh từng file nguồn UavNetSim bằng manifest SHA256
  tạo từ commit c2703f24. Tệp bị sửa, thiếu, hoặc thêm bị từ chối; bytecode cache
  bị loại khỏi gói. Script audit V300 đóng băng được giữ nguyên, bản V421 hỗ trợ ZIP.
- Chỉ có một RTX3060 được đo. Lập lịch nhiều GPU đã có kiểm thử; chưa có kết quả
  chạy vật lý đồng thời hai GPU của bản này.
- XY giữ component Tanh và phép chiếu hiện tại theo lựa chọn chủ dự án.
  Norm trong MLP không loại được zero radial Jacobian của phép chiếu cứng.
- Các lượt norm là chẩn đoán E32/1000 vector steps/seed44, dùng vật lý và
  bank Val V420 gốc để so sánh nhất quán. Không gọi chúng là baseline E1024
  hoặc dùng Test1000 để chọn norm.
- Reward debit/refund và obs/reward normalization vẫn là thử nghiệm opt-in,
  không tự bật trong baseline.
- Chưa có xác minh độc lập hoàn tất cho toàn bộ 104 finding của ZIP đầu vào.
  W&B đã có bằng chứng gửi online/đọc lại. Fixture HF3 bản ghi giả lập đã upload
  bằng browser và restore bằng SDK tại commit5433210, checksum/nested values
  khớp; chưa có bằng chứng upload nền bằng SDK trên Vast. Không suy ra khả năng
  upload nền từ lượt browser. Xem báo cáo tiếp tục và log bằng chứng riêng.
