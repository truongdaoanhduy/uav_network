# V394 — Track1 độc lập: điều tra + vá + CPU regression + CUDA parity gate

Bắt đầu đọc `TRACK1_21_ADJUDICATED_REPORT_VI.md` để thấy chi tiết 21/21 vấn đề.

- Trạng thái máy: `TRACK1_21_STATUS_AFTER_CPU.csv` và `.json`.
- Test tái hiện: `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `tests/test_v395_track1_red_green.py`.
- Test sau sửa: `FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` (424 pass, 144 subtests), `GREEN_EXTENDED_CPU_CASES.log` (11 pass), `LEGACY_FLAG_COMPAT_CPU.log` (42 pass, 12 skip).
- Lỗi legacy có từ trước: `SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log` (164 pass, 12 skip + V386 UQ8.8 eta=0 fail).
- Import thiếu Warp: negative và green logs `D5_10_NO_WARP_IMPORT_*.log` (5 modules).
- GPU gate cho sau khi có driver: `kaggle_2xt4_parity_gate_v395.py` với `--device cuda:0 --expected-gpus 2`.
- Thử đo `.numpy`: `measure_hotpath_numpy_v395.py` (chỉ CPU) và `NUMPY_READBACKS_NEW.log`.
- Full source V394 D1–D5 trước đó: `audit/domain1` ... `audit/domain5`, `audit/master_domains_1_to_5`, và upstream UavNetSim gitlink pinned c2703f24.

**Giới hạn:** gói này chỉ hoàn thành CPU validation Track1; NVIDIA CUDA parity và zero-sync profiling chưa được chứng minh. Giữ sản xuất Neighbor82.
