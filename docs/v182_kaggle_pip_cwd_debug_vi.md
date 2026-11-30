# V182 — Sửa lỗi pip editable trên Kaggle (2026-12-01)

## Lỗi người dùng cung cấp

```
Cloning into '/kaggle/working/uav_network_v180'...
SOURCE_COMMIT 20ac02d635af5010b20c078d728a44783112e617
ERROR: ./research/zhang_xue is not a valid editable requirement
CalledProcessError: pip install -q -r /kaggle/working/uav_network_v180/requirements.txt
```

Lệnh gốc đã truyền **đường dẫn tuyệt đối tới requirements.txt**, nhưng Kaggle notebook làm việc trong `/kaggle/working` và pip resolve hai dòng `-e .`, `-e ./research/zhang_xue` theo CWD. Package thực sự có ở `<repo>/research/zhang_xue/pyproject.toml`; không phải repo thiếu file hay GitHub clone lỗi.

## Fix tối thiểu (căn nguyên)

Trong notebook V182, sau khi clone GitHub branch V182:

```python
install_cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT/"requirements.txt")]
with INSTALL_LOG.open("w", encoding="utf-8") as install_log:
    install_result = subprocess.run(
        install_cmd, cwd=ROOT, stdout=install_log,
        stderr=subprocess.STDOUT, text=True)
```

`cwd=ROOT` giúp resolve `-e .` và `-e ./research/zhang_xue` đúng repo. Không sửa `requirements.txt` hoặc cài package bằng cách bỏ editable. Notebook có bảo vệ thiếu W&B/HF secrets trước training, lưu pip log vào `/kaggle/working/uav_v180_install.log`, launcher log dưới `/kaggle/working/uav_v182_runs/kaggle_v180_launcher.log`, error summary `kaggle_v180_error.json`.

## Không thay đổi thiết lập khoa học

V157 frozen: 6 UAV, 15 targets, 2 actions XY, E4096/B8192, CPU replay 500.000 FP32, train MATD3 mặc định, GPU0 Warp và GPU1 learner, Train20k/Val100/Test1000. Source scenario, network, reward, actor, critic không đổi. Sáu pin frozen được xác minh bằng hash.

## Kiểm tra và giới hạn

- Kiểm thử lỗi cũ (red) và fix (green) với pytest `tests/test_v182_kaggle_pip_cwd.py`.
- Pip `--dry-run --no-deps --no-index --no-build-isolation -e ./research/zhang_xue` từ repo root PASS trên host, xác nhận editable metadata.
- Chưa khẳng định cài **toàn bộ** `requirements.txt` trên Kaggle Python 3.13, và **chưa** benchmark training T4 × 2; nếu phát sinh lỗi tiếp theo, lấy file `uav_v180_install.log` trong Output của Kaggle.
- Notebook `.ipynb` chạy thật được xuất sang `/home/aduy/Downloads/UAV_V182_E4096_B8192_R500K_T4X2_FIXED.ipynb`, có `RUN_FULL_FLOW=True`. Template GitHub giữ `RUN_FULL_FLOW=False` để tránh tự khởi chạy khi chỉ mở/kiểm tra.

**Sử dụng:** Import notebook mới lên Kaggle, bật T4 × 2, Internet, Kaggle Secrets `WANDB_API_KEY` và `HF_TOKEN`, rồi `Save & Run All`. Nếu notebook phiên cũ đã clone thì notebook mới dùng thư mục `uav_network_v182` riêng để không đụng repo cũ.
