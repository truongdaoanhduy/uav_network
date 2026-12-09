# V368 — So sánh HELLO công suất học và HELLO công suất cố định

**Trạng thái:** Thử nghiệm tùy chọn, không thay thế baseline V364/V367. Môi trường Warp/PHY/MAC hiện chạy CPU, có thể học MATD3 trên CUDA. Không tuyên bố full GPU-network parity hay hội tụ 20k episodes.

## Hai chính sách

Cả hai chế độ duy trì **HELLO định kỳ 0,5 s + jitter 1–2 ms** trong DSDV, khi radio hoạt động; cùng gói 110 B, neighbor cache, route mask, ACK, PHY/MAC, DS fusion, reward và kịch bản.

- **learned_both** (đã có từ V365): Actor học XY2, P_HELLO1, P_DATA1, recipient8. Công suất 0,025–0,5 W.
- **fixed_hello_learn_data** (mới V368): Actor học XY2, P_DATA1, recipient8. Mọi HELLO phát với công suất cố định 0,1 W. **Không có output P_HELLO trong Actor**, không có gradient hoặc target-policy smoothing trên P_HELLO. Chính sách vẫn nhận 95D và Critic nhận action đã thực thi 4D, với P_HELLO cố định, tương thích ABI baseline.
- **fixed_100mw**: chỉ để đánh giá không cập nhật; không phải đối thủ training.

HELLO không bị tắt khi Actor chọn recipient=0 (SILENT DATA). Radio chết hoặc không thể phát là ngoại lệ vật lý.

## Chạy

Từ thư mục gốc repo, sử dụng Python trong venv đã cài dependencies:

~~~bash
# A: học P_HELLO và P_DATA, một-hop DATA recipient
python scripts/gpu/train_one_hop_power_v365.py --power-mode learned_both \
  --envs 4 --steps 20 --batch 8 --learning-starts 2 \
  --learner-device cuda:0 --output /tmp/v368_both.json

# B: HELLO luôn phát theo timer, P_HELLO=100mW; Actor học P_DATA/recipient
python scripts/gpu/train_one_hop_power_v365.py --power-mode fixed_hello_learn_data \
  --envs 4 --steps 20 --batch 8 --learning-starts 2 \
  --learner-device cuda:0 --output /tmp/v368_fixed.json

# Paired-seed pilot
python scripts/gpu/compare_hello_modes_v368.py \
  --learner-device cuda:0 --seeds 44 55 66 77 --envs 4 --steps 20 \
  --output /tmp/v368_comparison.json
~~~

Config tùy chọn: **configs/v368_compare_hello_powers.json**, mặc định enabled=false để bảo vệ baseline. Đặt enabled=true, chọn power_mode, dùng --config; hoặc chọn mode trực tiếp CLI.

## Bằng chứng pilot ngày 2026-12-09

File: **reports/v368_compare_4seeds_gpu_learner_20261209.json**

4 seed 44/55/66/77, 4 world mỗi seed, 20 step, 72 updates cộng qua 4 seed cho mỗi phương án, không phải training đầy đủ.

- **learned_both**: GCS packets=207; GCS MAX gain=4210; retry=338; radio energy=391,02 J; reward=-8067,41; mean HELLO power=0,258 W.
- **fixed_hello_learn_data**: GCS packets=214; GCS MAX gain=4067; retry=231; radio energy=389,46 J; reward=-14327,96; HELLO power=0,100 W.

**Không có mode thống trị tất cả metric.** Các kết quả chỉ dùng kiểm tra hai chính sách chạy thực tế, không chứng minh hiệu năng hoặc hội tụ. Chính sách chọn trajectory khác nhau dù cùng seed và thế giới ban đầu. Cần training đủ horizon, nhiều seed, deterministic evaluation trên cùng test worlds, fixed offered load, PDR/latency, AoI, energy và error bars để kết luận.

## Rủi ro còn tồn tại

1. PHY/HELLO pose vẫn có hạn chế stale trong bước 1 giây; V330 motion/PHY dynamic chưa tích hợp với học HELLO/DATA.
2. DSDV vẫn là control plane cho neighbor/route; Actor chọn trực tiếp một-hop DATA recipient; không phải RL routing thuần.
3. HELLO 110B là mở rộng telemetry, khác HELLO DSDV 90B gốc UavNetSim.
4. Critic fixed mode vẫn có P_HELLO (hằng số, hoặc 0 với radio inactive). Actor 95D cũng có previous P_HELLO (hằng số). Không có dead trainable HELLO head.
5. P_DATA chỉ có tác dụng khi radio truyền DATA; MAC ACK giữ baseline 0,1W.
6. Thử nghiệm hiện xác minh hành vi, gradient và kết quả pilot ngắn; không chứng minh tối ưu sau training dài.
