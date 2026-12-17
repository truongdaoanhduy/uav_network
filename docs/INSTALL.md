# Cài đặt baseline V420

Dùng Python 3.11–3.12, Linux x86_64 và virtualenv riêng cho từng runtime.
Khóa hiện hành là V420; các khóa V419/V418/V417 chỉ dùng kiểm tra nguồn gốc.
Không chạy checker cũ trên source V420 hoặc tự đóng dấu lại khóa lịch sử.

| Mục đích | Lệnh tại root repository |
|---|---|
| Vast/NVIDIA GPU | `python -m pip install -r requirements.txt` |
| CPU/CI | `python -m pip install -r requirements/cpu.txt` |
| W&B/HF, nén log, đồ thị | `python -m pip install -r requirements/extras.txt` sau runtime |

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements/extras.txt
python -m pip check
bash setup.sh --check-only
python scripts/maintenance/verify_scenario_lock_v420.py --check
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/run_baseline_regression_v420.py --output outputs/supported_cuda
```

Toàn kho gồm cả scene/API của UavNetSim cần cài thêm
`python -m pip install -r requirements/test_full.txt` sau runtime và extras.
Các dependency này không bắt buộc cho train GPU hiện hành.

CPU dùng profile CPU và chạy
`python scripts/maintenance/run_full_regression_v417.py --output outputs/full_cpu`.
Tên runner toàn kho được giữ để tương thích; nó collect lại mọi test hiện có.
`setup.sh --install` tạo `.venv` và cài runtime CPU; thêm `--gpu` để chọn GPU.
Dùng `bash setup.sh --gpu --with-extras` để cài GPU và logging/tracking cùng lượt;
`--with-extras` cũng dùng được với profile CPU. Extras vẫn là tùy chọn.

Preflight kiểm tra hợp đồng V420: 15 mục tiêu, 10 tòa nhà, 3 blackout, cao 100 m,
Actor91D và action5+8. Nó kiểm tra import/config trên CPU, không thay cho test GPU.

Hai package source được cài editable từ root và `research/zhang_xue`. Nếu clone
Git, chạy `git submodule update --init --recursive`. ZIP chứa source/config/text
UavNetSim tại pin đã công bố; không cần bytecode/ảnh minh họa upstream.

Training, checkpoint/resume và deferred evaluation ở README. Source hoặc tham số
khác làm checkpoint cũ bị từ chối exact-resume; không xóa guard để ép nạp.
Không trộn wheel Torch CPU/CUDA trong cùng venv. Khóa dịch vụ, trọng số và log
thực nghiệm đặt ngoài Git.

Warp được ghim ở bản 1.20.1 `+cu12` chính thức, có SHA-256 trong cả hai profile.
Python tối thiểu 3.11. Giữ Torch 2.7.1 (+cu118 GPU / +cpu CPU); bản CUDA12 này đã
qua kiểm tra Torch/Warp, stream, world ghép pool và exact resume MATD3/MASAC
E1024/R1M trên RTX3060, driver580.196.07. Không suy ra tương thích mọi driver/GPU
chỉ từ những kiểm tra này. Bộ regression CPU toàn kho được ghi riêng trong báo cáo.
`install_warp_compat.py` chọn cùng binary +cu12 đã kiểm tra, kể cả driver R580.
Gate dependency V226 là lịch sử, vẫn giữ hợp đồng 1.18.0; không dùng nó để chứng
nhận runtime V421. Wheel ghim hiện dành cho Linux x86_64.
