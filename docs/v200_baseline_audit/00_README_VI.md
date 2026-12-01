# V200: Báo cáo thẩm định lại V199 theo 6 bước + full source + bằng chứng Vast

Ngày 02-12-2026 | Lập theo source V199 commit `2df882b2ff6e74281ec033fab331994ad2275c49` | branch V200 chỉ tồn tại cục bộ trên Vast khi release, **không push** | `experiment/v200-baseline-fair-sweep-eval-20261202`

**Mục đích:** giữ baseline *thuật toán gốc* cho CTDE MATD3/MASAC (6 independent actor, mỗi agent twin centralized critics) và kiểm tra *biến thể parameter sharing* (1 actor dùng chung, 6 twin centralized critics), cùng điều kiện số học/training/evaluation. Đây là công việc thử nghiệm một seed, **không phải paper đã có kết quả**.

## Bằng chứng có trong ZIP (không chỉ summary)

- `uav_network/algorithms/baselines/canonical_continuous.py`: **đúng file chuẩn V157 gốc, byte-identical**, không sửa, 2 actions XY.
- `scripts/gpu/v192_shared_actor.py`: shared actor chuẩn trước khi BMM; không bị sửa.
- `scripts/gpu/v196_batched_critics.py`: shared BMM V196 có **alive mask** trong actor/alpha loss, KHÔNG phải cùng loss với independent canonical.
- `scripts/gpu/v199_independent_bmm.py`: độc lập BMM 6 actor, sửa stochastic MATD3 action RNG layout và batched `act_batch()`, giữ cùng output theo seed.
- `scripts/gpu/v200_shared_bmm_vanilla.py`: **mới**, shared BMM nhưng actor loss, alpha loss, counterfactual action giống `v192_shared_actor.py`, so weights/updates. Chỉ dùng khi `--v200-flex-baseline`, V199 strict không thay.
- `scripts/gpu/v200_flexible_config.py`: whitelist E/B/U/R, tách helper để launcher <=500 lines; tính hiệu quả U/E, U×B/E, số snapshot.
- `scripts/gpu/v176_deferred_launch.py`, `v176_deferred_eval.py`, `v176_actor_bank.py`, `v155_cli/v151.py`: sửa CLI mới, Val100/Test1000, meta E/stride, offline flag minh bạch.
- `tests/test_v200_flex_baseline_and_eval.py`: 20k/11k, E2048/B1024/U2, shared vs independent LR, action deterministic/stochastic cùng seed, gamma/loss, paired weights 2 iterations với dead-UAV, eval resume/immutable Test1000.
- `reports/v200_baseline_audit/`: JSON kết quả benchmark actor CUDA; 4 pilot Warp→Replay→MATD3/MASAC x PS/IP; cấu hình replay/VRAM; summary khoa học.
- `audits/v200_baseline_audit/`: raw logs/pytest/policy/manifest; các pilot cố tình dừng sớm, trạng thái `FAIL` trong JSON **không bị sửa thành PASS**.
- `docs/v200_baseline_audit/01..05`: bảng nhận định đúng/sai/chưa xác minh, hướng dẫn train/eval/test, config, nguồn paper, giới hạn, lỗi và cách tái lập.

## Bảo vệ tính công bằng

Các yếu tố chung trong so sánh PS/IP: V157 frozen 6 UAV/15 mục tiêu/H1000/2XY; cùng seed, observation553, replay FP16, FP32 `highest`, constant `lr=3e-4`, Adam bình thường, `gamma`, `tau`, reward, mạng, shield, UTD, E/B/U/R và Val100/Test1000 cùng bank seeds/stride. Khác biệt nghiên cứu: **1 shared actor vs 6 independent actors**; đây là hyperparameter/architecture ablation, không phải 2 thuật toán gốc giống nhau. Không gắn thêm agent-ID ở baseline vì thay observation/scope; agent ID cần nhánh PS+ID ablation riêng. Không bật BF16, Huber, LayerNorm, `raw_penalized`, fused Adam/Graph/overlap vào dòng baseline.

**Giới hạn:** chỉ NVIDIA RTX3060 12GB đã thử GPU; chưa có T4 x2 session runtime thật; chưa có đủ 11k/20k completed episodes; không có hiệu quả Return/Discovery/Delivery đo đủ và do vậy không khẳng định nhanh hơn 100× hoặc chính xác hơn 100×.

## Gate release cuối

V200 toàn bộ pytest: **1.277 PASS, 8 SKIP, 0 FAIL**, 7 warnings, 125 subtests, RTX3060; log audits/v200_baseline_audit/full_pytest_FINAL.log. Source SHA256 manifest 949/949 PASS, scenario 144/144 PASS, project policy PASS. Đối chiếu cặp PS V192↔V200 và IP Canonical↔V200 passed; 4 real Warp pilot status FAIL chính xác vì intentional limit 66 steps < 20000 episodes, không phải numerical divergence. Regression lịch sử EXPECTED_FAILURE_BEFORE_FIX có lưu để giải thích vì sao cần sửa, **không phải trạng thái release hiện hành**. Không có kết quả Return full run. Định tuyến dual Kaggle child worker được dryrun test trên Vast; chưa có máy T4 thật.
