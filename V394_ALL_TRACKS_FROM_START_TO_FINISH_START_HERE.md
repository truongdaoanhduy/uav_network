# V394 — Một gói FULL SOURCE / FULL AUDIT (KHÔNG BỎ SÓT)

> Đọc đầu tiên: `audit/end_to_end/BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md`.

- **163 lượt đánh giá** = 111 domain lịch sử + 21 tái thẩm định Track1 (cùng ID) + 31 Track2; **142 mã vấn đề duy nhất**. **Track3** kèm 14 hàng sửa đổi và 10 mục chưa nghiệm thu, không tính vào mã 142.
- Toàn bộ **source code** mới nhất ở `uav_network/`, `scripts/`, `research/`, `baselines_clean/`, `tests/`, `third_party/UavNetSim/` (upstream pinned), 13-cell Kaggle T4 notebook và nhiều thư mục chức năng khác; đọc danh sách đầy đủ trong `SOURCE_GIT_TRACKED_PATHS.txt`.
- Từ lúc kiểm toán Miền 1–5 đến Track1, Track3, Track2 đều có **patches, logs, nguyên nhân, lý do chưa fix, bằng chứng**. File manifest `SOURCE_SHA256_MANIFEST.txt` xác nhận từng byte.
- **501 CPU PASS + 144 subtests PASS trên bộ hồi quy chọn**; không khẳng định all-suite/GPU PASS. Không có CUDA driver trên Sandbox. Một test V386 eta0 fail ở wide suite lịch sử đã được nêu trong báo cáo.
- **Production là Neighbor82, KHÔNG DSDV**. DSDV chỉ giữ để tham chiếu lịch sử.
- Canonical MATD3/MASAC Track2 ở `baselines_clean/`; trainer V365 cổ điển vẫn dùng `HybridMATD3V344`, không đồng nhất hai pipeline.
- **Điều chưa sửa**: phải đọc cả `why_unfixed_partial_or_rejected` ở JSON 163 records và Track3 10 limits. Các quyết định `REJECTED` và `NOT_REPRODUCED` không phải code bug đã chứng minh.

## Bố cục chính

1. `audit/end_to_end/BAO_CAO_DAY_DU_TU_DAU_DEN_CUOI_111_21_31_TRACK3_10_VI.md` — báo cáo **từng mục** bằng tiếng Việt.
2. `audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json` / `.csv` — bảng đầy đủ **163** bản ghi.
3. `audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json` — **142** ID, hiển thị kết luận mới nhất cho D*.
4. `audit/end_to_end/TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json` — **10** giới hạn Track3, và `TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json` — **14** hàng sửa đổi Track3.
5. `audit/master_domains_1_to_5/` và `audit/domain1..domain5/` — lần kiểm toán Miền 1–5, 111 kết luận và bằng chứng.
6. `audit/track1/` — 21 kết luận 2+1, full CPU pass / GPU deferred gate.
7. `audit/track3/` — FP32 1M replay, 2×T4, Kaggle notebook, CPU smoke và memory estimator.
8. `audit/track2/` — MATD3/MASAC, test toán học và lý do legacy chưa migrate.
9. `audit/end_to_end/VERIFY_CONSOLIDATED_ZIP.py` — tự kiểm 142/163 + hash ZIP.
10. `audit/end_to_end/ENVIRONMENT_GPU_GATE_EVIDENCE.json` — 0 NVIDIA GPU ở thời điểm đóng gói.

## Phạm vi và quyết định

Phiên bản kết hợp kế thừa commit Track1 `72147009...`, Track3 `03adab89...`, Track2 `693c23a9...`, trên branch `audit/v394-track2-matd3-masac-cpu-20261211`. Gói này thêm **báo cáo hợp nhất**, không thay đổi logic học/PHY/MAC so với Track2 đã pass CPU.

Không chứa `.git` object database/checkpoints `.pt` và training media (giữ ZIP <45 MiB). Có `GIT_HISTORY_TRACK1_TO_TRACK2.txt`, full current Git-tracked files, original adjudication markdown, test logs và patches để phục hồi/đọc từng bước.
