# V423 — BatchNorm và bản sửa MAC, pre-Tanh vẫn bằng 0

Chủ dự án yêu cầu áp dụng D3-05 và thay model bằng BatchNorm ngày18/12/2026,
thử trên CPU sau khi hủy Vast. Đây là thay đổi được duyệt so với V421.
Giữ nguyên các khóa tổ tiên; không sửa/re-seal V420/V421/V422.

## Cấu hình đang chọn

- MAC: V422 no-route correction; closed contact V421 vẫn áp dụng.
- MATD3 và MASAC shared actor/critic: Linear → BatchNorm → ReLU ở hai lớp ẩn.
- Giữ đầu ra/action mapping của từng thuật toán. Không đồng nhất phân phối
  MASAC với MATD3; không sửa entropy, alpha, Jacobian hoặc objective SAC.
- Pre-Tanh=0 cho cả hai; agent_mean là lựa chọn đã ghi, penalty vẫn tắt.
- Obs/reward normalization và debit/refund vẫn tắt. Reward không đổi.
- BatchNorm rollout/eval/target dùng running statistics đóng băng. Mẫu replay
  không hợp lệ/UAV chết không được cập nhật moments; ít hơn2mẫu hợp lệ dùng
  running statistics. Actor-loss critic cũng không cập nhật moments.
- Checkpoint có kiến trúc/version riêng và chứa running mean/variance/counter;
  nạp nhầm norm phải bị từ chối trước mutation.

Model/factory: baselines_clean/models_v423.py, runtime_v423.py.
Nguồn cấu hình: configs/baselines/selected_v423.yaml. Khóa runtime mới:
configs/baselines/v423_runtime_lock.json, có hash cha V422 và source riêng.

## Thử CPU có đối chứng

CPU không thay thế quyết định production Eval4000/Val100/Test1000.
Cấu hình giảm được ghi riêng ở configs/diagnostics/v423_cpu_comparison.yaml:
E4, B32, replay4096,1000vector step, UTD4, horizon1000; Val8 episode với
8seed/map độc lập chung. Hai thuật toán × MAC cũ/mới × none/BatchNorm =8cell.
Mọi cell cùng khởi tạo Linear và observation trong cùng thuật toán.
Không dùng Test1000 để chọn biến thể; không gọi lượt này là production hay hội tụ.

Entrypoint đang chọn:

```bash
python scripts/run_selected_baseline.py compare --device cpu --cpu-diagnostic --output-dir /path/new_comparison
python scripts/run_selected_baseline.py train --algo matd3 --outer-steps 1000 --device cpu --cpu-diagnostic --checkpoint-dir /path/new_matd3
python scripts/run_selected_baseline.py train --algo masac --outer-steps 1000 --device cpu --cpu-diagnostic --checkpoint-dir /path/new_masac
```

Thêm --dry-run để xem cả cấu hình baseline lẫn ngân sách CPU thực tế.
Train ở đây là một cell BN+MAC, kèm Val8 của diagnostic. Không tạo Actor150
bank/Top20 production và không hỗ trợ exact full-world/replay session resume.
Checkpoint learner đã kiểm exact-update resume; đó là phạm vi khác.

Đường production GPU pool4000/Actor150/Val100/Test1000 cho kiến trúc V423 mới
chưa được nối và chưa kiểm CUDA trong lượt CPU này. Entrypoint từ chối CUDA
và production evaluate, không âm thầm chạy lại model V421 không BatchNorm.
Các entrypoint V421 cũ còn để tái lập lịch sử, không phải model mới đã chọn.

## Bằng chứng CPU

CPU_RESULTS_PENDING

Lượt study chạy trên snapshot source đóng băng; source tree/script digest
được giữ riêng với bằng chứng, không gán lại số đo cũ cho launcher mới.
Một seed train và8case Val chỉ là chẩn đoán; cần báo cả mục tiêu, return,
collision-risk/OOB, bão hòa và overflow, không chỉ chọn chỉ số đẹp hơn.

## Phần còn phải giải quyết

- Chưa chứng minh policy hội tụ hoặc đạt an toàn; xem số đo thực tế của study.
- Phép chiếu XY cứng trong MATD3 vẫn có hướng gradient bằng0. BatchNorm không
  tự loại bỏ giới hạn này. Không áp kết luận projection MATD3 cho density SAC.
- Chưa khép xác minh độc lập mọi finding của bộ104finding.
- Upload HF nền bằng SDK và nhiều GPU vật lý chưa có đủ bằng chứng.
- Native1000 và canonical40×100 lịch sử không được coi tương đương nhiệm vụ.
