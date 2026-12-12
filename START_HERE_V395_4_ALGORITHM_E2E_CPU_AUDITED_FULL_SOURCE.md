# V395 — Full code + strict-FP32 four-algorithm CPU first adjudication

Bản nguồn **đầy đủ**, không phải patch: giữ toàn bộ V394/V395 lịch sử, 163 audit records (142 unique), 136 UavNetSim upstream, ZIP gốc do người dùng gửi, đủ `requirements.txt`, notebook Kaggle và các test.

**Bắt đầu:**
`audit/v395_four_algo/BAO_CAO_4_THUAT_TOAN_E2E_FP32_RED_GREEN_VI.md`

**Kết quả thật:** 125/125 CPU regression, 26/26 new adversarial tests, 5/5 baseline groups, tất cả 4 thuật toán chạy 6 updates trên World Neighbor82 Warp CPU E2, và tất cả 4 real-world complete-session split-resume PASS. Flash C51/HL-Gauss đều có smoke. Không đủ bằng chứng để nói bất cứ thuật toán nào *hội tụ tốt nhất*.

**Các lỗi đã vá:** Các critic dùng replay validity nhưng thiếu liveness mask (MATD3/MASAC/Fast/Flash), momentum drift của Fast/Flash trong replay invalid/dead UAV, layer normalization/target Polyak drift, reward normalizer xuyên episode, runner CLI `--replay-capacity` chưa có.

**Còn mở:** CUDA 2×T4/Clore chưa chạy, `gpu_replay=1M/batch2048/E1024` mới là thiết kế+preflight, chưa đo VRAM/runtime, T3-LIMIT-05 replay không lossless under overflow, checkpoint cũ Adam không bit-exact migrate, paper/production parity và long-run multi-seed performance chưa chứng minh. Không có DSDV production.

```bash
# Sandbox CPU micro smoke (không dùng GPU):
export PYTHONPATH=.:research/zhang_xue/src
python audit/v395_four_algo/RUN_REAL_NEIGHBOR82_FOUR_ALGO_CPU_SMOKES.py
python -m pytest -q tests/test_v395_four_algo_deep_contracts.py

# Kaggle/Clore DÀNH CHO BƯỚC SAU khi GPU setup/preflight:
python3 baselines_clean/unified_e2e_train_eval_2xt4.py \
  --algo flash_masac_dist --dist-loss hl_gauss --xy-geometry radial_disk \
  --mode dual_seed --seed 44 --seed2 45 --num-envs 1024 \
  --replay-capacity 1000000 --batch-size 2048 --outer-steps 20000 \
  --save-full-checkpoint --checkpoint-interval 500 --checkpoint-dir ./checkpoints/v395_four_algo
```

`--replay-capacity 1000000 --num-envs 1024` tạo `T=977` hàng và **1,000,448 transition slots**. Không hàm ý có sẵn GPU hay allocation đã PASS; phải chạy `requirements.txt` trên máy GPU phù hợp và xác minh đủ VRAM.

Để xác minh release archive dùng script:
`python audit/v395_four_algo/VERIFY_V395_FOUR_ALGO_FULL_ZIP.py /path/to/archive.zip`
