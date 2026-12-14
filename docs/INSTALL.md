# Cài đặt và chạy baseline V417

Dùng virtualenv riêng và chạy tại root repository. Profile môi trường đã khóa được mô tả ở `docs/V417_SCENARIO_FREEZE_VI.md`; không dùng launcher/README của các bản lịch sử để chạy thí nghiệm mới.

| Môi trường | Cài runtime |
|---|---|
| Vast GPU, Linux x86_64 | `python -m pip install -r requirements.txt` |
| CPU/CI, Linux x86_64 | `python -m pip install -r requirements/cpu.txt` |
| Tracking/đồ thị tùy chọn | `python -m pip install -r requirements/extras.txt` sau runtime |

V417 được kiểm chứng GPU bằng Python 3.12.3, Torch 2.7.1+cu118, Warp 1.18.0+cu12 trên RTX3060 12GB. CPU dùng venv có sẵn Python 3.13.2/Torch 2.7.1+cu126 nhưng CUDA không khả dụng. Đây không phải bằng chứng đã cài mới toàn bộ dependency pin; CI khai báo Python 3.12 và requirements CPU. Không trộn wheel Torch CPU/CUDA trong cùng venv.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, warp; assert torch.cuda.is_available() and warp.is_cuda_available()"
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/verify_scenario_lock_v417.py --check
python scripts/maintenance/run_baseline_regression_v415.py --junitxml=outputs/supported_cuda.xml
```

Tên runner/inventory V415 được giữ để tương thích, nội dung là inventory V417. Trên CPU, thay file requirements bằng `requirements/cpu.txt`, bỏ lệnh assert CUDA và dùng:

```bash
python scripts/maintenance/run_full_regression_v417.py --output outputs/full_cpu
```

Lệnh training/eval/resume hiện hành nằm trong runbook V417. Wheel Warp được pin cho Linux x86_64; các GPU/hệ điều hành khác cần kiểm chứng riêng. Gói ZIP không chứa venv, cache, token hoặc trọng số; source của UavNetSim được kèm đúng pin của submodule để dùng ngoài Git. Nếu clone Git thì chạy `git submodule update --init --recursive` trước khi chạy test.
