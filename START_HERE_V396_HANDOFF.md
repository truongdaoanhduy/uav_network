# UAV Network V396 — bàn giao source và kết quả ngày 11/12/2026

Đây là **full source snapshot có các thay đổi chưa commit**, kèm bằng chứng nghiên cứu. Không phải bản phát hành đã đóng mọi lỗi.

Đọc `audit/v396_matd3_followup/PROMPT_BAN_GIAO_DAY_DU_V396.md` để tiếp tục công việc. Bản bàn giao V395 gốc và hai PDF người dùng cung cấp nằm ở `audit/v396_matd3_followup/input_documents/`.

## Trạng thái chính

- MATD3 baseline vẫn tanh-saturate. L2 riêng không giữ được saturation thấp ở 1.000 updates.
- Optional unit feature normalization đã cho 0% saturation tại các điểm đo trên ba seed offline và online ngắn; **return seed 45 giảm** trong thử nghiệm CPU World + CUDA learner. Hai tùy chọn vẫn mặc định tắt.
- Fresh relevant CPU regression: **391 passed**. Bốn thuật toán real Neighbor82 CPU smoke và split-resume: **4/4 pass** cho từng gate.
- Clore: real CPU World + CUDA learner chạy thành công với experimental no-AVX compiler guard. **Full CUDA World chưa PASS**.
- Có thêm sửa timing 1 µs trong profile đối chiếu ACK legacy; Neighbor82 trước/sau tám bước khớp bit-exact.
- Static review phát hiện edge case RF range bằng 0 chưa được tái hiện/sửa. Đọc `audit/v396_matd3_followup/HANDOFF_REVIEW.md`.
- Base Git HEAD: `5ac7855d0ea54c669b00ffde9e2da625785af3ed`; các sửa đổi mới **chưa commit, chưa push**.

## Các file cần dùng

- Prompt đầy đủ: `audit/v396_matd3_followup/PROMPT_BAN_GIAO_DAY_DU_V396.md`.
- Kết quả: `audit/v396_matd3_followup/EXPERIMENTS_SUMMARY.csv` và `.json`.
- Bằng chứng thô: `audit/v396_matd3_followup/evidence/` và `evidence/gpu/`.
- Biểu đồ: `audit/v396_matd3_followup/plots/` (PNG và PDF).
- Patch tracked files: `audit/v396_matd3_followup/TRACKED_CHANGES_FROM_V395.patch`; file mới có đầy đủ trong source.
- Requirements GPU đã cài: `requirements/clore-cu126.txt`.
- Fixture: `audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz`.
- Lịch sử: các thư mục audit Domain/Track/V394/V395 vẫn được giữ nguyên.
- Tính toàn vẹn: `SOURCE_SHA256_MANIFEST.json`, `.txt`, và `VERIFY_V396_HANDOFF.py`.

## Giới hạn portable archive

Gói chứa source và lịch sử báo cáo/bằng chứng, không chứa Git object database hay virtual environment. Pointer `.git` không portable của ZIP gốc đã được lưu trong `audit/v396_matd3_followup/baseline_archive_metadata/NONPORTABLE_GIT_POINTER.txt` và bỏ khỏi root. Git thật vẫn ở worktree Sandbox ghi trong prompt.

Root metadata/manifests cũ được lưu dưới `baseline_archive_metadata`; root manifests hiện mô tả snapshot bàn giao mới. `SOURCE_GIT_TRACKED_PATHS.txt` là danh sách index của baseline, không phải danh sách các file mới đã commit.

Không stage toàn bộ audit khi commit: log, hình, fixture, PDF, compiler object và kết quả mới là artifact nằm trong ZIP; AGENTS.md cấm đưa artifact mới vào Git.
