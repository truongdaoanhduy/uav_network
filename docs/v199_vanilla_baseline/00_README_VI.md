# V199 — Baseline MATD3 / MASAC gốc, độc lập, tối ưu thực thi và kiểm toán số học

**Scope:** 01/12/2026. Từ branch/commit V198 `4903a3cd...`. V199 là bản **LOCAL** cho tải về; không thay đổi scenario V157, reward, network, 2 continuous XY actions, thuật toán loss gốc. Không push ZIP lên GitHub.

## Thư mục bằng chứng

| Đường dẫn | Nội dung / ý nghĩa |
|---|---|
| `uav_network/algorithms/baselines/canonical_continuous.py` | **Gốc**, 6 independent actors, 6 độc lập cặp Q1/Q2, target networks, MSE, target smoothing, policy delay, MASAC log-prob và entropy; được giữ nguyên |
| `scripts/gpu/v192_shared_actor.py`, `v196_batched_critics.py` | V192/V196 là **nhánh shared actor**; KHÔNG dùng để tuyên bố là vanilla independent |
| `scripts/gpu/v199_independent_bmm.py` | **Mới, opt-in**: batched GEMM 6 actor/12 critic độc lập, lưu riêng weights/optimizers, không thay loss/reward, không shared |
| `tests/test_v199_original_independent_bmm.py` | Kiểm thử khác biệt với gốc: 2 consecutive updates, các trọng số/alpha, counterfactual, checkpoint, GPU topology, BF16 |
| `reports/v199_vanilla_baseline/independent_actor_precision_rtx3060.json` | Benchmark microseconds/milliseconds trên CUDA thật, cố định B2048, 4 modes, 2 algorithms |
| `reports/v199_vanilla_baseline/warp_real_e8_smoke.json` | Warp thực E8/B16/R256 x 5 bước, 4 gradient updates cho từng thuật toán |
| `reports/v199_vanilla_baseline/*e1024_probe.json` | E1024/B2048/R524288 ×132 bước thực, 20 updates. **FAIL chỉ vì intentional early stop**, không đầy đủ Train11k |
| `audits/v199_vanilla_baseline/` | Logs stdout, forensic optimizer, pytest, project policy, manifest; ghi nhận lỗi/điểm không kiểm chứng |
| `docs/v199_vanilla_baseline/01_VERDICT_KIEN_DINH.md` | Các nhận định đúng/sai/chưa chứng minh, nguyên nhân và nguồn |
| `docs/v199_vanilla_baseline/02_LENH_CHAY_GPU_VA_ABLATION.md` | Lệnh Vast 1GPU / Kaggle 2GPU và VRAM, A/B testing thực tế |

**Hai loại baseline:** (A) `CanonicalContinuousMATD3/MASAC`: canonical nguyên dạng, FP32 `highest`; (B) `IndependentBMM...` — *same algorithms, optimized kernel schedule*, đã so sánh 2 update với (A). Khi công bố paper, nên trình bày (A) để đối chiếu chuẩn và (B) là phiên bản tăng tốc hệ thống, không gọi shared actor là gốc.

**Định nghĩa tính chính xác:** `float32` weights/optimizers/Bellman / actor / alpha + `highest` = đường tham chiếu FP32 trên GEMM. `high` (TF32) không bảo đảm số học tương đương IEEE-754; BF16 GEMM cũng không. **Replay compact** lưu observation **FP16** ngay cả với compute FP32: *không được gọi đường chạy compact này là full end-to-end FP32*.

**Chưa hoàn tất:** không có 11.000 episode/Val100/Test1000, không có trung bình nhiều seed hoặc CI, không có bằng chứng return tăng, chưa chạy Kaggle T4×2 thật. Launcher end-to-end theo cấu hình tracking gặp `WANDB_API_KEY missing`; source và các probe độc lập đã chạy trên Vast không yêu cầu token đó. Không ghi nhận kết quả nào chưa chạy là PASS.

## Kiểm thử release trên Vast RTX3060

Sau cùng, `.venv/bin/python -m pytest -q tests` trả **exit 0; 1.262 passed, 8 skipped, 7 warnings, 125 subtests passed trong 72.56 giây**, log `audits/v199_vanilla_baseline/full_pytest_pass.log`. Chạy `verify_source_manifests.py --check`: full SHA256 PASS, scenario SHA256 PASS (144 files); `check_project_policy.py --scope full`: PASS 0 violations. Những phép thử này xác nhận giới hạn được kiểm tra, **không thay thế Train11000, Val100, Test1000**.
