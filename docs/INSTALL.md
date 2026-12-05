# Cài đặt — V254/V255 (nhánh cleanup)

Ở thư mục gốc Git, chỉ chọn **một** môi trường nền. Giữ nguyên các phiên bản PyTorch, Warp, NumPy và các thư viện mô phỏng đã kiểm tra trên V255.

| Trường hợp | Lệnh |
|---|---|
| **Vast GPU** (mặc định, Python 3.10) | `python -m pip install -r requirements.txt` |
| **Sandbox/CI CPU** (Python 3.10–3.12) | `python -m pip install -r requirements/cpu.txt` |
| **W&B, Hugging Face, notebook và biểu đồ** (tùy chọn) | `python -m pip install -r requirements/extras.txt` |

Chỉ có **một file requirements ở root**. Hai profile phụ nằm trong thư mục `requirements/` để danh sách file GitHub gọn hơn. Không cần `plots.txt` riêng; Matplotlib đã nằm trong `extras.txt`. Khi chỉ muốn vẽ biểu đồ, có thể cài `matplotlib==3.10.9` trực tiếp.

## Vast GPU

```bash
# Python 3.10 trong virtualenv riêng, chạy tại root repository
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, warp; assert torch.cuda.is_available() and warp.is_cuda_available()"
PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests/test_v255_matd3_actor_hidden_bn.py
```

Nếu cần W&B/Hugging Face thì cài extras **sau** runtime GPU:

```bash
python -m pip install -r requirements/extras.txt
```

## CPU / GitHub Actions

Dùng virtualenv **khác**, không trộn PyTorch +cpu và +cu118.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cpu.txt
python -m pip check
PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests
```

Cả hai profile vẫn cài hai package source bằng `-e .` và `-e ./research/zhang_xue` nên cần chạy từ thư mục gốc Git. Wheel Warp dành cho Linux x86_64; máy khác phải xác minh riêng.

**Lưu ý:** `requirements.txt` trên nhánh cleanup là runtime **Vast GPU tối thiểu**. File all-in-one cho Kaggle/W&B cũ vẫn nằm trên nhánh `main` và các nhánh lịch sử. Không sửa MATD3, DS, PHY/MAC hoặc Safety Shield trong lần dọn này.
