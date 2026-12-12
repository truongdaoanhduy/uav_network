# V394 — Track 1 (21 mục sau Miền 1–5): nguồn đầy đủ + vá + bằng chứng CPU

File mở đầu sau giải nén ZIP:

1. `audit/track1/TRACK1_21_ADJUDICATED_REPORT_VI.md`: đủ 21 ID, lỗi gốc, cách xác minh, bản sửa, còn gì, tại sao, đường dẫn bằng chứng.
2. `audit/track1/TRACK1_21_STATUS_AFTER_CPU.csv` / `.json`: bảng 21 mục tra lọc, chưa tự nâng GPU PASS.
3. `audit/track1/RED_ACTUAL_CPU_FAIL.log`: 4/4 red trước vá; `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`: **424 PASS + 144 subtests PASS** sau vá.
4. `audit/track1/D5_10_NO_WARP_IMPORT_NEGATIVE.log`, `audit/track1/D5_10_NO_WARP_IMPORT_AFTER_GUARDS.log`: 5/5 import trước fail sau pass.
5. `audit/track1/NUMPY_READBACKS_NEW.log`: vẫn có WarpArray.numpy trong hot path; **D5-02 chưa zero-sync**.
6. `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` và `audit/track1/kaggle_2xt4_parity_gate_v395.py`: GPU gate sẽ không nói PASS khi chưa có driver.
7. `audit/track1/CLORE_GPU_SETUP_AFTER_CPU.md`: hướng dẫn cài bằng `requirements.txt` khi chuyển sang Clore.
8. `audit/domain1/` ... `audit/domain5/`, `audit/master_domains_1_to_5/`: toàn bộ 111 phát hiện cũ và bản sửa đã tích lũy; source full Warp, Actor, Neighbor82, test, upstream UavNetSim.

Đường chạy active = **Neighbor82**. Không khôi phục production DSDV. Hậu nghiệm chỉ CPU, **chưa CUDA parity hay training 2×T4**.

Nén ZIP gồm **mọi tệp Git-tracked** + UavNetSim pinned upstream. Bỏ `.git/` object database, checkpoint/model `.pt/.pth` nặng, training logs ngoài repo; giữ nguyên log kiểm toán.
