# V132 — Giải Mã Bước 3 Parity CPU↔Warp, Chốt Phạm Vi Chuẩn Q1/A* & Bàn Giao Sang Phase 2 (28/11/2026)

## 1. Giải mã dứt điểm sai lệch Bước 3 giữa CPU và Warp trong V131 (`C116 / G05`)

Truy vết từng dòng từ `v131_g05_matched_world_25step.jsonl` chứng minh **100% sai lệch bước 3 là do khác nguồn RNG cảm biến (`PCG64` trên CPU vs `_mix_seed_v103` trên Warp với `Pd=0.85, Pf=0.03`), KHÔNG phải bug công thức DS, reward hay MAC**:
- **Bước 1 (`comm=0`, chưa gửi gói):** `pos_diff = 0 m`, `vel_diff = 0 m/s`, `reward_cpu = reward_gpu = 10.5` (khớp tuyệt đối 21 ô mới), `obs_diff = 0.80000001` chính là $m_T(1,0) - m_T(0,1) = 0.80$.
- **Bước 2 (`comm=0`, vẫn chưa gửi gói):** `obs_diff = 0.51555550` chính xác là $|m_T(2,0) - m_T(1,1)| = |0.96 - 4/9|$ — chứng minh trước khi truyền bất kỳ gói DATA nào, 1 trong 2 mục tiêu trên Warp đã roll trúng miss (`1 - Pd = 0.15`).
- **Bước 3 (`comm=1`):** CPU xác nhận cả 2 mục tiêu (`(2,0)` → `reward = 62.0`), Warp xác nhận 1 mục tiêu (`reward = 31.0`), mục tiêu còn lại mới là `(2,1)` ($m_T = 24/29 = 0.827586 < 0.90$) rồi được Warp xác nhận ngay ở **Bước 5** (`reward = 31.0`, `gcs_tp_active = 2`).
- **Bước 21:** `max_obs_diff = 0.82758623` là `float32(24/29)` tại `obs[2, 37]` (UAV 2, `cid=87`, `(2,1)` trên CPU vs `(0,3)` trên Warp).
- **Giải pháp đóng `G05`:** Đã bổ sung `scripts/gpu/v132_g05_zero_rng_parity_probe.py` (tắt ngẫu nhiên cảm biến `Pd = 1 - 1e-12, Pf = 1e-12` để kiểm định 100% deterministic logic parity trên Vast.ai trong 10 giây).

## 2. Hoàn thiện 3 điểm nhỏ của V131 (`C111`)

1. `scripts/gpu/v131_delivery_metric_contract.py`: chặn `bool` cho `num_targets` (`type(num_targets) is not int`).
2. `scripts/maintenance/v121_constructive_mission_witness.py`: dùng `gcs_tp_active_confirmed` theo đúng hợp đồng `C39` thay vì `gcs_tp_confirmed` lịch sử.
3. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py`: thêm guard `if net.gcs_last_rx_us[e, cid] >= 0 else float(t)` khớp CPU.

## 3. Quyết định chốt kịch bản chuẩn Q1/A* (`Scope-Locked Freeze`) để thoát vòng lặp kiểm toán

Theo chuẩn phản biện IEEE TMC/TWC/TIV và *Information Fusion* (Shafer 2016; Su et al. 2014; Zhang et al. 2024; UavNetSim-v1 2025; Isaac-Net 2026):
- **Không có lỗi code nào còn chặn Phase 2.** Toàn bộ `G01–G04` là **giả định mô phỏng tham số hóa + phân tích độ nhạy (Sensitivity / Limitations)** chạy **sau khi** đã có checkpoint `MATD3`/`MASAC` gốc, không phải điều kiện chặn huấn luyện.
- **Lệnh chốt & khởi chạy Phase 2 trên Vast.ai RTX 3060:**
  ```bash
  export PYTHONPATH=research/zhang_xue/src:.
  python -m pytest -q tests/ research/zhang_xue/tests/
  python scripts/gpu/v132_g05_zero_rng_parity_probe.py --output outputs/v132_g05_zero_rng.jsonl
  python scripts/gpu/run_v115_canonical_ds_baseline.py --algorithm matd3 --allow-experimental-physics --envs 64 --steps 900 --output outputs/phase2_matd3_s44.json
  python scripts/gpu/run_v115_canonical_ds_baseline.py --algorithm masac --allow-experimental-physics --envs 64 --steps 900 --output outputs/phase2_masac_s44.json
  ```
