# V394 Track3 Kaggle 2×T4 FP32 — START HERE

Bản sửa **Track3 trên nền Track1**. Toàn bộ code Miền1–5, 111 lỗi, 21 mục Track1, source UavNetSim pinned, các bản vá mới, notebook, test RED→GREEN đều nằm trong ZIP.

**Đọc trước:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md` — cấu hình, nguồn, lỗi trước/sau, bằng chứng, 10 giới hạn chưa xác minh.

- `baselines_clean/` — mô hình FP32 MATD3/MASAC từ ZIP tham chiếu và ring replay đã sửa (không thay production HybridMATD3 cũ).
- `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json` — đúng E1024 × T977=1,000,448, replay 2.186958GiB, radio SoA q200 1.438845GiB, số đo layout không phải GPU peak.
- `audit/track3/FINAL_TRACK1_PLUS_TRACK3_SELECTED_CPU_REGRESSION.log` — **458 PASSED + 144 subtests PASS**.
- `audit/track3/REAL_NEIGHBOR82_MATD3_CPU_SMOKE_FINAL.log` và `REAL_NEIGHBOR82_MASAC_CPU_CHECKPOINT.log` — chạy World thật CPU, 4 updates mỗi thuật toán.
- `audit/track3/RED_REFERENCE_REPLAY_CPU.log`, `RED_RUNNER_CPU.log`, `RED_REWARD_SEMANTICS_CPU.log` và các log `GREEN_*.log` — chứng minh lỗi phát hiện trước và test sau sửa.
- `scripts/gpu/evaluate_terminal_pdr_v394.py` — evaluator controlled PDR đã sửa, before/after 24/24 đúng, **không dùng làm held-out policy PDR**.
- `notebooks/V394_KAGGLE_2XT4_FP32_E1024_REPLAY1M_B2048_TRACK3.ipynb` — notebook 13 cell, test CPU → memory gate → CUDA parity gate → 2 seed mode A.
- `audit/track3/reference_input/` — ZIP và báo cáo/nguồn gốc nguyên thủy do người dùng cung cấp.

Không có NVIDIA driver trên Sandbox; **chưa GPU PASS**, không kết luận throughput, VRAM thực tế hay policy convergence. Routing production **Neighbor82**, DSDV chỉ legacy.
