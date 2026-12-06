# V292 — Thử gia tốc 10 m/s², giữ V291 5 m/s² làm đối chứng

- Từ nhánh V291, tạo **YAML mới** `scenario_v292_zhang_amax10_vmax50_confirm95.yaml`; chỉ đổi `a_max_mps2: 5.0` → `10.0` (test có kiểm tra so sánh mọi dòng cấu hình không-comment).
- `v_max_mps=50`, `dt_s=1`, độ cao 50 m, sensing FOV, DS, target ngưỡng m(F)≥0,95, 6 UAV, 40 target, 20 building, 7 blackout, pin 220.000J, horizon 1000, reward Zhang-inspired và safety shield OFF **không đổi**.
- **Không phải giá trị gia tốc được xác nhận từ Zhang**: paper Zhang nêu vận tốc tối đa 50 m/s nhưng không đủ bằng chứng xác định Fmax/m thành 10 m/s². Đây là ablation cơ học riêng của kịch bản.
- Đường dữ liệu: `a_max_mps2` trong YAML → `GPUWorldV80Params` → Warp `_candidate_v80` nhánh force động học V283 (action XY × a_max × dt) → accepted velocity clip theo `v_max_mps`. Normalization telemetry vẫn chia vận tốc theo `v_max_mps=50`, không được chia theo 10.
- Khi bắt đầu từ nghỉ và action (1,0): `v_x = 10,20,30,40,50` m/s ở bước 1–5, đi 150 m sau 5 bước. 50 bước liên tục cùng hướng được 2.400 m về mặt chuyển động (không phải 2.400 m coverage). 5 bước phanh ngược từ 50 xuống 0; quãng phanh tích phân Euler theo vận tốc sau mỗi bước là 100 m, khác ước lượng liên tục `v²/(2a)=125m`. Cả hai lớn hơn FOV obstacle 50m. Đây là nguy cơ khi không có safety shield.
- Ở chế độ **Zhang reward/no-shield** đang chạy (`_move_nominal_force_v284`), kernel pin dùng **công suất bay ổn định theo tốc độ thực tế**, không cộng riêng công suất do gia tốc/Δkinetic energy. Tăng a_max chỉ làm quỹ đạo đạt tốc độ cao sớm hơn nên đổi năng lượng tiêu thụ gián tiếp; cần ghi rõ giả định vật lý này. `zeng_propulsion_power_with_accel_w()` tồn tại ở helper CPU nhưng **không được gọi trong kernel V292 no-shield**. `steady_full_step_reserve_j` dựa trên vmax50, không tự đổi theo a_max; các test cần xác minh không phát sinh âm pin sai.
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

## Bằng chứng GPU: thử nghiệm cùng seed sau triển khai

- 69 CPU regression PASS, 21 CUDA-only skipped; Vast GPU targeted 15/15 PASS; self-review 3/3 gates PASS.
- MATD3 CUDA: 1.024 môi trường × 100 bước, 388 learner updates, batch 2048, FP32 replay500k, seed44, 8 held-out seed55. V291 a5 so V292 a10: ngoài AoI 465.432 → 457.022 UAV-ticks, building-entry 9.072 → 14.773, UAV pair-violations 77.198 → 63.328, tanh saturation 77,05% → 83,31%, 0 completed training episodes ở cả hai (horizon 1000). GCS delivery held-out 0% ở cả hai. Một seed ngắn không chứng minh convergence.
- 50-step script: 128 môi trường × 6 UAV, seed44. East constant force: 2.275 → 2.400m, vượt x=1000 ở median step24 →21, số cell evidence 61,64 → 62,14/400. Random action: đường bay 812,83→1.404,27m, ever-out-of-bounds 82,42% →94,40% UAV, coverage 45,90→58,41/400. Waypoint stripes: 134,42→132,75/400 cell; **controller waypoint được điều chỉnh công thức braking theo a_max** chứ không phải cùng một chuỗi hành động XY bất biến. Kết quả chỉ mô tả kinematics/observation, không phải policy train.
- Đo pin GPU: 8 env ×6 UAV, action SILENT, seed44, horizon thử tăng lên 1999 (không sửa V291/V292 YAML). Tắt máy theo quy tắc reserve: bay max50 176→173 giây; bay đều10 m/s 1551→1552; đều15 m/s 1425→1425; hover1193→1193; random median389→329. Ở thử nghiệm cruise15, controller ban đầu overshoot 20m/s do step10 và đã sửa thành proportional action chính xác `((target-vel)/a_max).clamp(-1,1)` rồi đo lại; chỉ kết quả sau sửa mới được lưu.
- Động học phanh liên tục 50²/(2×10)=125m, nhưng code tích phân Euler post-step từ 50→0 theo 5 bước có độ dời 40+30+20+10+0=100m. So với FOV obstacle50m vẫn quá dài, cần giữ safety caveat.

**JSON và script:** `v292_amax10_gpu_e1024s100.json`, `v292_horizon50_probe.json`, `v292_battery_{max50,cruise10,cruise15,hover,random}.json`, các file `v291_*.json` đối chứng và `v292_*probe.py`. Tất cả bằng chứng này được giữ trên nhánh V292, không sửa `main` hoặc V291.
