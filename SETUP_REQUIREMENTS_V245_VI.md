# Requirements V257 — profile gọn cho V254/V255 (Linux x86_64)

Chọn duy nhất một profile nền; không trộn Torch CPU và CUDA vào cùng một venv.
Các pin Torch 2.7.1, Warp 1.18.0+cu12, NumPy 2.2.6 và PyYAML 6.0.4 được giữ nguyên để bảo toàn môi trường V255 đã chạy trên Vast.

| Mục đích | File cài | Nội dung |
|---|---|---|
| **Vast GPU / MATD3 Actor-BN** | requirements-vast.txt | Torch +cu118, Warp +cu12, thư viện kịch bản và hai source package |
| **Sandbox/CI CPU** | requirements-sandbox.txt | Giống GPU, nhưng Torch +cpu |
| W&B/Hugging Face, notebook và biểu đồ | requirements-tracking.txt | **Tùy chọn**, cài sau profile chính |
| Chỉ vẽ biểu đồ | requirements-plots.txt | **Tùy chọn**, matplotlib |
| Notebook/Kaggle cũ cần một lệnh cài toàn bộ | requirements.txt | File tương thích: Vast + tracking |

requirements.txt được rút còn hai lệnh -r tham chiếu, **không phải profile tối thiểu**. Các script lịch sử V206/V208/V226 vẫn cần toàn bộ observability stack từ entrypoint này. Đừng thay phiên bản pin hay dùng lẫn PyTorch +cu118 và +cpu.

## Vast GPU — Python 3.10, RTX CUDA

Từ thư mục gốc repository:

    python3.10 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-vast.txt
    python -m pip check
    python -c "import torch, warp; assert torch.cuda.is_available() and warp.is_cuda_available()"

Để chạy thêm tracking:

    python -m pip install -r requirements-tracking.txt

Sau đó có thể chạy bài kiểm tra V255:

    PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests/test_v255_matd3_actor_hidden_bn.py

## Sandbox/CI CPU — Python 3.10–3.12

Tạo **venv khác**, không dùng lại venv GPU:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-sandbox.txt
    python -m pip check
    PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests/test_v254_40_targets.py tests/test_v255_matd3_actor_hidden_bn.py

Các lệnh phải được chạy từ root Git vì -e . và -e ./research/zhang_xue.
Warp Linux x86_64 +cu12 có thể chạy trên CPU với device=cpu, nhưng không tự chuyển các lời gọi cuda:0 sang cpu. Các máy GPU/driver khác cần preflight và test riêng.

Dọn danh sách dependency không thay đổi MATD3, DS, PHY/MAC, safety shield, kịch bản 40 targets hay giới hạn replay. Kết quả train ngắn V255 không phải bằng chứng hội tụ.
