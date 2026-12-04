# Chọn môi trường cho V245 (Linux x86_64)

| Bạn muốn làm gì? | Profile | Môi trường |
|---|---|---|
| Vast: chạy CUDA, CUDA Graph hoặc train trên GPU | `requirements-vast.txt` | Python 3.10, PyTorch 2.7.1+cu118, Warp 1.18.0 +cu12 |
| Sandbox/laptop: kiểm tra mã, smoke và Warp CPU | `requirements-sandbox.txt` | Python 3.10 tới 3.12, PyTorch 2.7.1+cpu, Warp 1.18.0 +cu12 |
| Thêm W&B, Hugging Face, matplotlib và notebook tools | `requirements-tracking.txt` | Tùy chọn sau khi đã cài một profile; đã có sẵn trên Vast |

Cài từ thư mục gốc có `pyproject.toml`. **Mỗi profile một venv, không trộn hai bản Torch.** `requirements.txt` giữ nguyên cho launcher/Kaggle cũ và vẫn đồng nghĩa cấu hình Vast.

## Sandbox / máy yếu

```bash
python3 -m venv .venv-sandbox
source .venv-sandbox/bin/activate
python -m pip install --no-cache-dir -r requirements-sandbox.txt
python -m pip check
```

Nếu còn ít dung lượng, đặt venv trên phân vùng còn trống (truyền đường dẫn tuyệt đối vào `python3 -m venv` rồi source đúng `bin/activate`). `--no-cache-dir` tránh giữ bản sao wheel ở cache, nhưng vẫn cần chỗ cho file tạm và môi trường đã cài. Sandbox nhận Torch `+cpu`, không kéo các gói `nvidia-*-cu*` từ Torch. Wheel Warp chung vẫn chứa thành phần CUDA nhưng không yêu cầu thấy GPU khi chạy CPU. Tắt W&B/HF bằng cách chưa cài phần tùy chọn, và dùng các test không yêu cầu tracker.

Chạy smoke nhẹ trước, không dùng cấu hình train lớn:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/test_v245_failed_lane.py -k cpu
```

Test này chạy với 1–2 world. Nếu host thiếu AVX và Warp CPU báo `Illegal instruction`, đừng dùng đường Warp CPU trên host đó. Môi trường CPU không tự chuyển `cuda:0` thành `cpu`; hãy chọn CPU rõ ràng trong runner nào có hỗ trợ. Nếu tự thử train trên CPU, bắt đầu từ 1–2 env và replay nhỏ; không bê cấu hình E1024/replay 1M qua máy yếu. Giới hạn luồng không phải giới hạn cứng RAM. Nếu từng dùng GPU, dung lượng replay và batch phải chọn theo VRAM; venv không tự chỉnh các thông số này.

## Vast GPU

```bash
uv venv --python 3.10 --seed .venv-vast
source .venv-vast/bin/activate
python -m pip install --no-cache-dir -r requirements-vast.txt
python -m pip check
python -m pytest -q tests/test_v245_failed_lane.py -k cuda
```

Chọn `cuda:0` trên máy Vast mới. Pentium G5420 của host không có AVX: nếu chạy test hỗn hợp CPU/CUDA sẽ gặp lỗi ở Warp CPU dù GPU vẫn chạy. Có thể dùng venv Vast đã cài, không cần tạo thêm nếu máy hiện tại đã sẵn sàng. Không chuyển venv/cache sang máy khác; cài lại từ profile.

Thêm tracker/plot trên Sandbox khi cần: `python -m pip install --no-cache-dir -r requirements-tracking.txt`. Cài thư viện không thực hiện login hoặc upload.
