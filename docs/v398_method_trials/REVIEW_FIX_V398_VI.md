# Sửa phát hiện P2 từ review độc lập V398

Ngày 12/12/2026, Asia/Ho_Chi_Minh. [Review vòng đầu](INDEPENDENT_REVIEW_V398_ROUND1.md) được giữ nguyên nội dung. Reviewer phát hiện thiếu đúng phiên bản startup probe dùng ở năm lượt full CUDA World; bản lịch sử đang có phát marker khác launcher.

## Nguyên nhân và thay đổi

Gói nguồn có probe b191, trong khi năm receipt ghi probe f18. Việc chỉ kiểm hash learner đã bỏ sót reference của các lượt chẩn đoán compiler. Nếu dùng nhầm probe b191 để tái dựng, launcher có thể đếm 0 bước dù child in `REAL_WORLD_STEP` thành công.

Đã khôi phục nguyên byte probe f18 từ cây Clore cô lập; SHA256 là `f18d0de6f812aa5a7d339a75a010bc6aa68a2ec193bb178b4c6e58dc367afa6d`. Bản này nằm ở [snapshot riêng](../../audit/v397_followup/before/probe_world_startup_v396_f18d0de6.py). Probe b191 gốc và các log/receipt cũ được giữ nguyên. [Launcher](../../audit/v397_followup/run_cuda_world_warm_trial.py) hiện kiểm đúng hash f18 trước khi tạo child; bộ đọc marker hiện có khớp với phiên bản này. [Hướng dẫn tái dựng](../v397_root_cause/GPU_WORLD_STATUS_V397.md) chỉ rõ chọn file nào.

[Verifier provenance V397](../../audit/v397_followup/verify_evidence_v397.py) được mở rộng để kiểm log, cả năm probe references và ba launcher hashes thực sự được ghi. Hai receipt sớm không có launcher hash vẫn được ghi là thiếu trường đó. Các bản launcher trước sửa và verifier trước sửa được lưu trong `before/` để bảo toàn provenance.

## Kiểm thử và các lượt trung gian

- Verifier mới trước khi thêm snapshot f18: [RED](../../audit/v398_method_trials/evidence/REVIEW_PROBE_PROVENANCE_RED.log), báo đúng `missing executed startup probe`.
- Hai lượt unit test đầu bị thiếu fixture lịch sử trên Sandbox. Lượt tên `REVIEW_PROBE_GREEN_CPU` thực tế **1 failed/2 passed**, không được coi là GREEN.
- Hai thao tác ghi lại snapshot/launcher ở đường dẫn chính bị automatic approval review từ chối vì nguy cơ ghi đè nguồn lịch sử và tạm gỡ bản vá. Các thao tác bị từ chối không được thực hiện. Lượt `REVIEW_PROBE_RED_V2_CPU` sau đó vẫn dùng launcher đã vá, thiếu fixture và wrapper không ghi được receipt; log/XML được giữ, không dùng nó làm RED cho bản cũ.
- [Ghi chú lượt không có completion receipt](../../audit/v398_method_trials/evidence/REVIEW_PROBE_RED_V2_CPU_NOTE.json) phân biệt dữ liệu đọc được từ log/XML với trường không được ghi lúc chạy; không dựng lại một receipt thành công hồi tố.
- Cách sửa an toàn: thêm fixture b191 ở đường dẫn snapshot mới, chạy launcher cũ **chỉ trong một thư mục tạm mới**, không rollback cây đang dùng. [RED cô lập](../../audit/v398_method_trials/evidence/REVIEW_PROBE_ISOLATED_RED_CPU.log) có **2 failed/1 passed**: cả probe lịch sử sai marker và probe f18 đã sửa byte đều lọt tới `Popen` dưới launcher cũ.
- [GREEN cuối trên CPU Sandbox](../../audit/v398_method_trials/evidence/REVIEW_PROBE_GREEN_V2_CPU.log): **3 passed**. Phiên bản sai bị từ chối trước khi launch; output fixture theo đúng marker f18 được đếm đủ tám bước và pass record.
- Verifier sau khôi phục source: [GREEN provenance](../../audit/v398_method_trials/evidence/REVIEW_PROBE_PROVENANCE_GREEN.log), kiểm đủ năm probe hashes và ba launcher hashes đã ghi.

[Test source](../../tests/test_v398_cuda_probe_provenance.py) dùng child giả lập, không biên dịch hay chạy World CUDA. Tám bước trong fixture unit test không được cộng vào evidence CUDA World. Không có learner experiment mới; tổng V398 vẫn **47 lượt**.

Input của review vòng đầu được lưu tại `audit/v398_method_trials/before/review_round1_inputs/`. Patch và inventory ở đó giữ scope 50 file đã review lúc đầu. Inventory hiện tại thêm test mới và cập nhật các file kiểm provenance. [Follow-up của reviewer](INDEPENDENT_REVIEW_V398.md) đã kiểm toàn bộ delta sau vòng đầu, xác nhận hash, marker, log/XML/receipt và kết luận P2 được giải quyết. Không phát sinh learner trial hoặc CUDA World pass mới từ bước review này.
