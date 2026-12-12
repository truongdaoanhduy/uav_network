# GPU stage sau CPU — chưa chạy trên Clore hay Kaggle trong phiên này

Khi có NVIDIA driver và bạn muốn nghiệm thu CUDA:

```bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch,warp as wp;print(torch.__version__,torch.cuda.is_available(),wp.is_cuda_available())"
export PYTHONPATH=.:src:research/zhang_xue/src
python audit/track1/kaggle_2xt4_parity_gate_v395.py --device cuda:0 --expected-gpus 2 --json-out parity_gate.json
```

Phải dùng image Python/CUDA phù hợp requirements và PyTorch, kiểm tra chính xác thông số `nvidia-smi`/VRAM. `--expected-gpus 2` là cho Kaggle 2×T4; nếu Clore chỉ có 1 GPU dùng `--expected-gpus 1`. Đây là hướng dẫn, **không phải log đã chạy GPU**.
