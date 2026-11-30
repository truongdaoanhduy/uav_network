# V181 — Replay 1.000.000, Kaggle T4 × 2 (2026-12-01)

Nhánh độc lập từ V180 (`20ac02d635af5010b20c078d728a44783112e617`):
`experiment/v181-e4096-b8192-r1m-kaggle-account1-20261201`.
Không chạm sáu source/config đã pin, không thay thuật toán, actor/critic, reward, safety, radio, DS, horizon hay action.

## Ngân sách chính

- Environments = 4.096, batch = 8.192, **CPU FP32 compact replay = 1.000.000 transitions**.
- Train 20.000 completed episodes, Val100 cho mỗi Actor checkpoint, Best bằng validation, Test1000 held-out; update 4/vector-step, seed 44, learning starts 131.072; MATD3 uniform warmup 131.072.
- V173 standalone vẫn mặc định replay 500.000, hỗ trợ explicit `--replay-capacity 1000000`. `v176_deferred_launch.py` mới trên nhánh V181 ép profile R1M khi chạy full flow.
- Runtime learner config dùng CLI override, frozen `configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml` vẫn còn 500.000 (đúng SHA); không sửa YAML vì đây là frozen pin.
- Mã tạo `CPUOnlyReplay` phân bổ đúng `args.replay_capacity` ở CPU và kiểm tra storage invariants. Deferred tracking dùng cùng dung lượng; post-training recovery từ cũ R500k bị chặn.

## Khả thi RAM Kaggle

Công thức replay compact cho 6 UAV, obs_dim=553, FP32 + destination int64:

```
bytes = 1_000_000 * (((2*6*553 + 6*2 + 2)*4) + 6*8)
      = 26,648,000,000 bytes ~= 24.818 GiB
```

Hàm `replay_preflight` cộng thêm 4 GiB headroom, vì vậy yêu cầu tối thiểu **28.818 GiB RAM khả dụng tại thời điểm bắt đầu** (không phải tổng RAM). GPU T4 x2 có hai vùng VRAM riêng, không giúp mở rộng RAM cho replay. Mức RAM thường gặp trên Kaggle GPU vào khoảng 29–30 GB; dung lượng khả dụng thực tế sẽ thấp hơn tổng RAM, do đó **R1M có nguy cơ cao bị chặn hợp lý**. Không tự giảm precision thành FP16, không mmap/replay trên đĩa hoặc chia model thành 2 trainer nếu chưa có thử nghiệm khoa học.

Tham khảo: https://www.kaggle.com/docs/notebooks

## Cách kiểm tra an toàn, không chạy Train20k

```bash
python scripts/maintenance/export_v181_kaggle_notebook.py
python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --offline-ok \
  --world-device cuda:0 --learner-device cuda:1 --runs-dir outputs/v181_dry
```

Notebook export tại `outputs/UAV_V181_E4096_B8192_R1M_KAGGLE_UI.ipynb`; source tracked tại `notebooks/UAV_V181_E4096_B8192_R1M_KAGGLE_UI.ipynb.json`.

Trong Kaggle Settings bật **GPU T4 × 2** và Internet; import notebook; `GPU_LAYOUT="split"`, `RUN_FULL_FLOW=False` mặc định. Notebook kiểm tra GPU0/GPU1, copy liên GPU và RAM; kiểm tra file SHA sau clone. Khi `RUN_FULL_FLOW=True`, CPU replay preflight bắt buộc PASS trước khi launch. API keys cần đặt qua Kaggle Secrets, không đưa `key.txt` vào source/notebook hoặc log.

Tài khoản Kaggle số 1 được chỉ định bởi người dùng thông qua kho khóa cục bộ. Tuyệt đối không upload hoặc commit bất kỳ tập tin chứa khóa truy cập nào. Việc xác thực API trực tiếp đã bị chặn bởi cơ chế an toàn của công cụ trong lượt này, nên **không có Kaggle job remote được submit và không có GPU benchmark từ Kaggle**.

## Còn mở

- Phải xác minh `MemAvailable`, cgroup limits, số lượng T4 thực tế và disk quota trong session Kaggle account 1.
- Chưa chạy GPU Warp↔PyTorch E4096/B8192/R1M full flow thật; chưa xác nhận convergence hoặc upload W&B/HF thực.
- Nếu RAM < 28.82 GiB khả dụng, cần máy host RAM ≥ 32–64 GiB (ưu tiên Vast) hoặc nghiên cứu cải tiến lossless replay trong nhánh nghiên cứu khác. Không tắt guard tránh OOM.
