# V275 — UAV Network full source, horizon 1.000 bước

Ngày đóng gói: 2026-12-05.

## Phạm vi thay đổi

Bản V275 được tạo từ nguồn dự án V271 (commit gốc `fdde6c1becd4ae852967cd2ac4b46b295aef1455`). Đây là **phiên bản cấu hình mới**, không ghi đè scenario V267 lịch sử.

- Config mới: `research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml`.
- Khác biệt duy nhất giữa giá trị YAML V267 và V275: `safety_horizon_s: 1200 → 1000`.
- Giữ: 6 UAV, 40 static targets, 1.000×1.000m, FoV `R=50*tan(45°)=50m`, UAV h50m, 20 rectangular buildings h110m, 7 outage circles, 2D XY actions, DS raw counter fusion sum, không DS AoI decay, `rooftop_knife_edge`, `HELLO-DV`, 100mW TX và pin 220kJ.
- Hai lệnh training độc lập có trong `scripts/experiments/v275_horizon1000/`: MATD3 Hidden-BN và MASAC canonical; **không đổi code thuật toán**.
- Budget Kaggle T4×2: 1.024 environments, batch 2.048, U=4, exact-FP32 compact replay 524.288, warmup 131.072 transitions; `--steps 20000 --target-episodes 20000 --horizon 1000`. Điều kiện ngân sách: `20000×1024 ≥ 20000×1000`.
- Không bao gồm checkpoint, replay, outputs, dataset sinh ra khi train, cache hoặc thông tin đăng nhập.

## Cách kiểm tra không training

Tại thư mục gốc:

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
python scripts/audits/v275_pretrain_gate.py
python -m pytest -q tests/test_v275_h1000_release_contract.py
V275_DRY_RUN=1 V275_SEEDS=44 bash scripts/experiments/v275_horizon1000/train_matd3_20k.sh
V275_DRY_RUN=1 V275_SEEDS=44 bash scripts/experiments/v275_horizon1000/train_masac_20k.sh
```

## Cách chạy thật trên Kaggle T4×2

```bash
# Chỉ chạy sau khi đã cài môi trường theo requirements và kiểm tra T4x2.
python scripts/audits/v275_pretrain_gate.py --require-two-t4 --gpu-smoke --envs 1024 --steps 12
V275_SEEDS=44 bash scripts/experiments/v275_horizon1000/train_matd3_20k.sh
# Lệnh MASAC là một run riêng; phải dùng output riêng:
V275_SEEDS=44 bash scripts/experiments/v275_horizon1000/train_masac_20k.sh
```

Với `V275_DRY_RUN=1` launcher chỉ in command, không train. Output training nằm dưới thư mục `outputs/` và sẽ không được đưa vào ZIP.

## Những giới hạn chưa chứng minh

- Pretrain CUDA trên Kaggle T4×2, train full20k, năng lực đạt 40/40 target và sự hội tụ của MATD3/MASAC **chưa được xác nhận chỉ bằng các test nguồn này**.
- Vấn đề rooftop approximation/HELLO-DV được đánh dấu như ở V274; **không được sửa trong thay đổi horizon**.
- Dùng `--target-episodes` để đếm completed episodes. Một episode có thể kết thúc trước 1.000 khi hoàn thành nhiệm vụ, mất an toàn hoặc cạn năng lượng. Horizon 1.000 là **giới hạn tối đa**, không phải đảm bảo UAV phải sống 1.000 bước.
- Các launcher cũ V157–V269 trong ZIP là mã lịch sử, không phải entrypoint chuẩn của V275.
