# V292 — Thử gia tốc 10 m/s², giữ V291 5 m/s² làm đối chứng

- Từ nhánh V291, tạo **YAML mới** `scenario_v292_zhang_amax10_vmax50_confirm95.yaml`; chỉ đổi `a_max_mps2: 5.0` → `10.0` (test có kiểm tra so sánh mọi dòng cấu hình không-comment).
- `v_max_mps=50`, `dt_s=1`, độ cao 50 m, sensing FOV, DS, target ngưỡng m(F)≥0,95, 6 UAV, 40 target, 20 building, 7 blackout, pin 220.000J, horizon 1000, reward Zhang-inspired và safety shield OFF **không đổi**.
- **Không phải giá trị gia tốc được xác nhận từ Zhang**: paper Zhang nêu vận tốc tối đa 50 m/s nhưng không đủ bằng chứng xác định Fmax/m thành 10 m/s². Đây là ablation cơ học riêng của kịch bản.
- Đường dữ liệu: `a_max_mps2` trong YAML → `GPUWorldV80Params` → Warp `_candidate_v80` nhánh force động học V283 (action XY × a_max × dt) → accepted velocity clip theo `v_max_mps`. Normalization telemetry vẫn chia vận tốc theo `v_max_mps=50`, không được chia theo 10.
- Khi bắt đầu từ nghỉ và action (1,0): `v_x = 10,20,30,40,50` m/s ở bước 1–5, đi 150 m sau 5 bước. 50 bước liên tục cùng hướng được 2.400 m về mặt chuyển động (không phải 2.400 m coverage). 5 bước phanh ngược từ 50 xuống 0; quãng phanh tích phân Euler theo vận tốc sau mỗi bước là 100 m, khác ước lượng liên tục `v²/(2a)=125m`. Cả hai lớn hơn FOV obstacle 50m. Đây là nguy cơ khi không có safety shield.
- Mô hình pin dùng tốc độ thực tế (`v_t`) và delta vận tốc; thay a_max có thể ảnh hưởng năng lượng tăng tốc. `steady_full_step_reserve_j` dựa trên vmax50, không tự đổi theo a_max; các test cần xác minh không phát sinh âm pin sai.
- Lớp learner checkpoint `ZhangV292Acceleration10MATD3` có format riêng, không cho load nhầm V291 MDP dù Actor vẫn là hidden BatchNorm 95D.

## Chạy MATD3

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v292_zhang_amax10 \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 1024 --steps 100 --horizon 1000 \
  --batch-size 2048 --learning-starts 4096 \
  --replay-capacity 500000 --updates-per-step 4 \
  --seed 44 --eval-episodes 8 --eval-seed 55 --log-interval 20 \
  --output /workspace/v292_amax10_e1024_s100.json
```

Lệnh ví dụ; chỉ được gọi là đã chạy khi có log và JSON GPU thực tế.
