# Cài đặt và chạy baseline V418

Chạy tại root repository trong virtualenv riêng. Hợp đồng hiện hành ở `docs/V418_SCENARIO_FREEZE_VI.md`; không chạy checker V417 trên source V418 rồi tự đóng dấu lại khóa cũ.

| Máy | Cài runtime |
|---|---|
| Vast GPU, Linux x86_64 | `python -m pip install -r requirements.txt` |
| CPU/CI, Linux x86_64 | `python -m pip install -r requirements/cpu.txt` |
| Tracking/đồ thị tùy chọn | `python -m pip install -r requirements/extras.txt` sau runtime |

Môi trường thực kiểm chứng: GPU Python3.12.3/Torch2.7.1+cu118/Warp1.18.0+cu12 trên RTX3060 12GB; Warp biên dịch bằng CUDA12.9, driver13.2. CPU dùng venv có sẵn Python3.13.2/Torch2.7.1+cu126 nhưng không có CUDA. Đây không phải tuyên bố đã cài mới mọi dependency; CI khai báo Python3.12 với requirementsCPU. Không trộn các wheel TorchCPU/CUDA trong cùng venv.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, warp; assert torch.cuda.is_available() and warp.is_cuda_available()"
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/verify_scenario_lock_v418.py --check
python scripts/maintenance/run_baseline_regression_v418.py --output outputs/supported_cuda
```

Trên CPU, dùng requirementsCPU, bỏ assertCUDA và chạy:

```bash
python scripts/maintenance/run_full_regression_v417.py --output outputs/full_cpu
```

Runner toàn repository giữ tên V417 để tương thích; nội dung thu thập mới, không bỏ các test V418. Runner baselineV418 bổ sung các guard mới và tách test VRAM lớn thành tiến trình riêng. Lệnh training/eval/checkpoint/resume nằm ở README và runbookV418; không ép SILENT tail trong đánh giá thật.

Hai package source được cài editable từ root và `research/zhang_xue`. Nếu cloneGit, chạy `git submodule update --init --recursive`; gói bàn giao đã kèm source/config/text UavNetSim đúng pin để chạy baseline không cần ảnh minh họa/bytecode upstream. ZIP không chứa venv, cache, token hay trọng số model.

Đổi source/thuật toán có thể làm checkpoint cũ bị từ chối exact-resume; không xóa guard để ép nạp một thực nghiệm khác. WheelWarp được ghim cho Linuxx86_64; GPU/toolchain khác cần bằng chứng riêng.
