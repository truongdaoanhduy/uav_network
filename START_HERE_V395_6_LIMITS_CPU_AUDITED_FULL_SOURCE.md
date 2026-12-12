# V395 — CPU-first V394 FULL SOURCE + thẩm định đúng 6 lỗi T3

**Bắt đầu bằng:** `audit/v395_six_limits/BAO_CAO_6_LIMITS_RED_GREEN_NGUYEN_NHAN_VI.md` và `audit/v395_six_limits/V395_6_LIMITS_STATUS_ROOT_CAUSE_EVIDENCE.json`.

**Nguồn gốc:** V394 full source + đủ hồ sơ lịch sử D1–D5 / Track1 / Track3 / Track2. V395 zip gốc 27 file được chèn patch trong worktree tách biệt; từ đó CPU tái hiện các lỗi bị bỏ sót, sửa, hồi quy.

**CPU PASS:** V395 31/31, Track1–3 + V386 + new real-world 68/68, baseline harness 5/5, AST 1377/1377. Các tập chồng lấn, KHÔNG cộng để tạo tổng số test duy nhất.

**6 mục:** 03 fast path fixed (CUDA zero sync chưa chứng minh), 04 matured-PDR thật fixed (GCS AoI đầy đủ & va chạm thật còn mở), 05 telemetry fixed nhưng lossless ring còn mở, 06 CPU World+synthetic exact resume fixed (GPU chưa xác minh), 07 radial math và runner warmup fixed CPU (GPU/convergence chưa đo), 10 V386 test fixture corrected, guard production giữ nguyên.

**Không sử dụng GPU/Clore**, không push GitHub, không có claim paper đã chứng minh 4 thuật toán vượt baseline. **Neighbor82 production**, không DSDV production.

**Cài môi trường:** xem `requirements.txt` root, `requirements/cpu.txt` nếu chỉ CPU, và báo cáo thẩm định 6 lỗi trước khi training. Đừng chuyển công suất 100mW hoặc scenario reference bằng thay chuỗi tự do.

**Xác minh ZIP:** `python audit/v395_six_limits/VERIFY_V395_6_LIMITS_FULL_ZIP.py /path/to/final.zip`.
