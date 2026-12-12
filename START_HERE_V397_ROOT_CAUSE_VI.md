# V397 — đọc file này trước

**Ngày bàn giao: 12/12/2026 (Asia/Ho_Chi_Minh).** Đây là full-source snapshot tiếp nối V396, có sửa code, thí nghiệm BatchNorm/SafeTanh/regularization, log CPU/CUDA mới và toàn bộ tài liệu lịch sử được giữ lại. Không phải bản đã hội tụ hay đã đóng mọi lỗi.

## Kết quả chính

- Baseline và BatchNorm đơn thuần vẫn saturation trong các lượt chạy mới.
- Cơ chế gần nhất đã đo: feature/logit tăng, gradient Q đẩy ra biên, tanh giảm độ nhạy. Hai replay thật không có lỗi cấu trúc trong các kiểm tra đã chạy; tính đủ của dữ liệu, reward và state vẫn là câu hỏi riêng.
- Pre-tanh L2 100 đạt 0% saturation tại các mốc đo của lượt stress CUDA 10.000 update, cả có và không có BN. Không đổi mặc định baseline; đây là cấu hình thử có thể làm lệch policy và chưa được chứng minh tối ưu.
- MATD3 learner đã chạy trên RTX 3060. Online dùng CPU World + CUDA learner. Xem trạng thái riêng của full CUDA World trong báo cáo, không suy từ learner sang simulator.
- Gate liên quan: 491 passed, 22 skipped; causal contracts mới: 10 passed; output guards: 2 passed. Lượt recheck các lỗi toàn kho còn 264 failure elements. Không có tuyên bố full repository green.

## Nơi đọc bằng chứng

| Cần xem | File |
|---|---|
| Nguyên nhân, paper, code BenchMARL, cách sửa và giới hạn | [Báo cáo tiếng Việt](docs/v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md) |
| Đồ thị từ số đo thật | [Saturation ablations](docs/v397_root_cause/V397_SATURATION_ABLATIONS.png), [feature/logit](docs/v397_root_cause/V397_FEATURE_AND_LOGIT_GROWTH.png) |
| Toàn bộ 36 lượt learner, cấu hình và provenance | [EXPERIMENTS_V397.json](audit/v397_followup/EXPERIMENTS_V397.json), [CSV](audit/v397_followup/EXPERIMENTS_V397.csv) |
| Những testcase vẫn thất bại | [REMAINING_CPU_FAILURES_V397.json](audit/v397_followup/REMAINING_CPU_FAILURES_V397.json), [CSV](audit/v397_followup/REMAINING_CPU_FAILURES_V397.csv) |
| 163 record / 142 issue ID lịch sử | [Bảng kiểm chứng theo record](audit/v397_followup/AUDIT_RECORDS_163_RECHECK_V397.json), [bảng issue](audit/v397_followup/ISSUES_142_V397.csv) |
| Các lần pytest, kể cả RED và lượt sửa chưa đủ | [TEST_EXECUTIONS_V397.json](audit/v397_followup/TEST_EXECUTIONS_V397.json), thư mục `audit/v397_followup/evidence/` |
| Thử compiler CUDA World | [GPU_WORLD_STATUS_V397.md](docs/v397_root_cause/GPU_WORLD_STATUS_V397.md) |
| Sửa source so với V396 | `audit/v397_followup/SOURCE_CHANGES_V397.json` và `SOURCE_CHANGES_V397.patch` |
| Review độc lập của phần thay đổi | `docs/v397_root_cause/INDEPENDENT_REVIEW_V397.md` |

## Môi trường

CPU: dùng `requirements/cpu.txt`. Clore RTX 3060: dùng `requirements/clore-cu126.txt`. `requirements.txt` gốc là profile Vast/cu118, được giữ nguyên để không làm mất hợp đồng lịch sử. ZIP không kèm virtualenv, Git object database hoặc cache compiler lớn. Các replay NPZ cần cho thí nghiệm được kèm đầy đủ.

Các lệnh tái chạy và đường dẫn replay nằm ở mục 10 của báo cáo. Dùng output mới; giữ nguyên kết quả gốc để đối chiếu. Trial BN và SafeTanh không phải production checkpoint architecture. Những file START_HERE/README phiên bản cũ trong gói là tài liệu lịch sử; kết luận V397 nằm ở báo cáo trên.

## Trạng thái kiểm chứng

0% là giá trị quan sát tại các điểm đo trong ngân sách đã chạy. Chưa chứng minh hội tụ, ưu thế nhiều seed, true Q overestimation, toàn bộ correctness của World, hoặc mọi giới hạn audit cũ đã được đóng. Các record thiếu chứng cứ đóng lỗi được ghi riêng, không tự chuyển sang PASS.
