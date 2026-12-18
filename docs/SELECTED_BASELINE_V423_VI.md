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

Đã hoàn tất 8 ô so sánh trên Python 3.12.3, Torch 2.7.1+cpu, Warp 1.20.1:
2 thuật toán × MAC V421/V422 × none/BatchNorm. Mỗi ô dùng E4/B32/Replay4096,
1.000 vector step, 3.972 learner update và 8 seed validation chung, khác seed train44.
Khởi tạo Linear và quan sát được ghép cặp trong từng thuật toán; 8 bản đồ validation có hash khác nhau.

Các số sau đều dùng MAC đã sửa, là chẩn đoán CPU, không phải Val100/Test1000:

| Thuật toán / norm | Mục tiêu /15 | Return | UAV hết pin cuối episode /6 |
|---|---:|---:|---:|
| MATD3 / none | 0,125 | −297.488,14 | 0 |
| MATD3 / BatchNorm | 7,875 | −120.978,78 | 4,5 |
| MASAC / none | 4,125 | −224.431,16 | 0,75 |
| MASAC / BatchNorm | 12,25 | −69.069,78 | 4,875 |

Mọi cấu hình đều có cờ rủi ro va chạm và ra biên trong 8/8 episode.
Kiểm tra lại nguyên rollout, tính theo UAV còn sống trước bước:
MATD3 giảm bão hòa XY từ 100% xuống 15,623%; nhưng 64,915% lượt UAV còn sống
vẫn bị chiếu L2 cứng. Số sự kiện OOB/100 UAV-bước còn sống giảm 99,742→93,795
với MATD3 và 98,570→84,282 với MASAC. Vì số UAV hết pin tăng và MASAC/BN
kết thúc sớm hơn (trung bình 892,375 bước), không dùng số đếm thô để kết luận an toàn.
Sự kiện ở đây là cờ rủi ro hình học; các loại cờ có thể chồng nhau, không phải số va đập vật lý.

Bốn cặp cùng norm trước/sau sửa MAC có toàn bộ metrics episode và diagnostic
learner khớp chính xác trong study này. Bản sửa MAC vẫn được xác minh bằng ca
hết route sau backoff: bỏ poll thừa 20 µs, giữ gói trong hàng đợi, overflow=0.
Không quy phần cải thiện chất lượng policy cho bản sửa MAC.

Toàn kho trên snapshot kiến trúc cố định `ad6cff0`: 5.031 PASS, 410 SKIP, 0 FAIL/error
(5.133 node collect, 5.441 mục JUnit gồm subtest, 911 file, đủ 50 nhóm).
408 skip có nhãn thiếu CUDA/GPU/T4x2; 2 ca lịch sử thiếu tiền điều kiện được ghi riêng.
Sau các bản vá provenance/checkpoint, 65 kiểm tra liên quan đạt trên code cuối;
không cộng chồng các lượt kiểm thử thành số test hay số bug đã sửa.

Phát hiện thêm khi review: checkpoint sai kích thước từng ghi đè một phần model
trước khi báo lỗi ở cả MATD3/MASAC. V423 nay kiểm tra payload trên bản sao,
bao gồm tensor/BN/optimizer/counter, rồi mới áp dụng. Thiếu optimizer khi yêu cầu
resume, NaN và phương sai/moment bậc hai âm bị chặn. Kiến trúc/config phải khớp
cả khi chỉ nạp weights; chế độ đó giữ optimizer hiện tại. Test cũng kiểm tra RNG.
Khóa V423 bao phủ module norm tái sử dụng; bộ so sánh ghi phiên bản runtime và
chặn gộp các ô khác source/runtime. Khóa tổ tiên không đổi.

Báo cáo, XML/log, seed/hash, ca RED→GREEN và script đo exposure được giao trong
ZIP evidence riêng bên trong gói source. Các lượt Warp1.18 ban đầu đã dừng để
kiểm lại đúng requirements/cpu.txt; không dùng các lượt đó làm kết quả cuối.
Chưa chứng minh hội tụ, chưa chạy GPU/Val100/Test1000 cho V423, chưa đóng cả 104 finding.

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
