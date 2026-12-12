# V394 Track2 MATD3/MASAC — FULL SOURCE RELEASE

Đọc **`audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md`** (31/31 nguyên nhân, sửa, vì sao chưa xong); máy đọc `TRACK2_31_STATUS_AFTER_CPU.json`/`.csv`. Nguồn gốc không sửa: `reference_input/track2_adjudicated.md`.

**Quan trọng**: Production networking **Neighbor82 không DSDV**, old V365 trainer vẫn dùng HybridMATD3V344; canonical baseline MATD3/MASAC `baselines_clean` là Track3 launcher đã được audit bổ sung Track2. Test CPU selected suite **501 passed, 144 subtests**; Kaggle T4 GPU *chưa đo/chưa chạy*.

**Mục mấu chốt**: `baselines_clean/zero_drift_adam_fp32.py` momentum mask; `matd3_benchmarl_fp32.py`, `masac_benchmarl_fp32.py` và `fast_train_eval_2xt4.py` đã sửa; V344 legacy patch T2-13 and T2-24; fixed RF head MASAC entropy.

**Chưa xong**: 2×T4 CUDA PHY/MAC parity, real GPU VRAM/speed, upstream exact parity, exact K-enumeration, learned-policy matured PDR, full World+replay resume. Đọc báo cáo, không suy từ CPU PASS sang GPU PASS.
