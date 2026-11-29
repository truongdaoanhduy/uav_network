# V169 — Cài đặt môi trường GPU Vast chỉ với requirements.txt

**Mục tiêu:** Linux x86_64, Python 3.10.22, GPU RTX 3060, driver NVIDIA 550.120 (đã thử). Đây là phiên bản dependency cho V157/V168; không thay đổi source của baseline frozen.

## Tạo Vast mới

Chọn image Vast có Python 3.10 và NVIDIA driver hỗ trợ CUDA 12, sau đó:

~~~bash
git clone --branch experiment/v168-independent-v167-conflict-audit-20261130 https://github.com/truongdaoanhduy/uav_network.git
cd uav_network
python -m pip install -r requirements.txt
~~~

**Lệnh pip duy nhất** cài cùng lúc Torch cu118, NVIDIA Warp cu12, NumPy, YAML, SimPy, pytest, wandb, Hugging Face Hub, matplotlib, hai package của chính dự án (uav_network và zhang_xue, qua -e editable).

## Xác minh sau khi cài — không tự chạy training

~~~bash
python -m pip check
python -c "import torch,warp,numpy,yaml,simpy,wandb,huggingface_hub,matplotlib,uav_network,zhang_xue; assert torch.cuda.is_available(); print('CUDA OK',torch.__version__,warp.__version__)"
python scripts/maintenance/verify_source_manifests.py --check
python scripts/gpu/v157_launch.py --algorithm both --episodes 2000 --steps 1000 --seed 44 --offline-ok
~~~

Lệnh launcher cuối chỉ dry-run; muốn chủ động chạy training mới thêm cờ --execute.

**Giới hạn:** requirements.txt không cài NVIDIA driver hệ thống, không tự cung cấp token W&B/HF, không tự mang checkpoint từ Vast cũ. GPU Blackwell/driver khác cần preflight tương thích riêng, không mặc định được chứng minh. Không chạy setup.sh --gpu sau lệnh này vì setup.sh có thể tạo môi trường mới với dải phiên bản rộng, làm mất lợi ích của package pins.

Bộ 6 file khóa V157/baselines không sửa đổi. Checkpoint .pt từ Vast cũ đã lưu riêng tại thư mục laptop VAST_RESCUE_20261130; clone GitHub không có checkpoint này.
