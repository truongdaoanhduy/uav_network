# V334: giữ ∥v(t+1)-v(t)∥ ≤ 8 m/s (mỗi step = 1 s), vmax = 40 m/s

## Mục tiêu thay đổi theo yêu cầu

**Giữ nguyên công thức ràng buộc vector vận tốc** của V333; **chỉ nâng độ thay đổi vận tốc tối đa mỗi step từ 5 m/s lên 8 m/s**:

```
|v(t+1)| <= 40 m/s
||v(t+1) - v(t)||_2 <= 8 m/s/step
Delta t = 1 second
```

Vì `dt_s=1.0 s`, giới hạn gia tốc tương đương `a_max_mps2=8.0 m/s²`.
Trong điều kiện action XY liên tục kiểu Zhang đang dùng:

```
action = clip_to_unit_disc((a_x,a_y))
raw_v_next = current_v + 8.0 * action * 1.0
v_next = project_to_speed_disc(raw_v_next, radius=40.0)
pos_next = pos + v_next * 1.0
```

**Không nhầm lẫn**: 8 m/s là mức thay đổi vận tốc sau mỗi lần quyết định, **không phải giới hạn 8 m quãng đường trong một step**. Với lực tăng tốc tối đa liên tục, vận tốc từ trạng thái đứng yên lần lượt là `8,16,24,32,40,40... m/s`. UAV có thể đi xa đến 40 m trong step 1 s khi đã đạt vận tốc cực đại.

## Những gì giữ nguyên từ V333

- 6 UAV, 15 mục tiêu, 10 building, 3 blackout, cao độ cố định 50 m, target/obstacle FoV và reward Zhang V288, không hard safety shield.
- **Actor65D** = 17D tự thân+DS+GCS+network, 30D building, 15D peer, 3D route mask; Centralized Critic 390D.
- Peer FoV **200 m**, building FoV **50 m**. Các peer ngoài FoV trả về `(0,0,0)`, không nhận vị trí từ HELLO.
- UavNetSim pinned analytic A2A PHY + MAC + DSDV + HELLO 90 B, queue=200, GCS-only application traffic, network config, dt, seed, MATD3 algorithm/hyperparams giữ nguyên.
- **Không chỉnh V333/V332/V331**, dùng profile/branch scientific mới `--canonical-v334` và checkpoint provenance riêng.
- Kiểm thử trực tiếp sự khác biệt effective world params giữa V333 và V334: `{a_max_mps2: (5.0, 8.0)}` và **không có tham số nào khác thay đổi**.

## Hạn chế vật lý và FoV — chưa bảo đảm tránh va chạm

Giảm tốc từ 40m/s với giới hạn 8m/s mỗi step: `32,24,16,8,0` sau 5 step. Quãng đường phanh *theo công thức Euler cập nhật vận tốc trước của V334*: `32+24+16+8+0 = 80m`. Trong mô hình vật lý liên tục gia tốc không đổi, quãng đường phanh là `40²/(2×8)=100m`, không dùng 100m để tuyên bố số liệu mô phỏng chính xác tuyệt đối.

Hai UAV bay đối đầu ở 40m/s, cùng phanh đúng lúc, mỗi chiếc theo tích phân hiện tại đi 80m, nên cách nhau cần ít nhất `2*80+50 = 210m` trước khi phanh để giữ ngưỡng an toàn 50m. Peer FoV chỉ 200m: **không bảo đảm** phanh đủ sớm trong kịch bản đối đầu trực diện; với các độ trễ thực, có thể còn thiếu hơn. Không bổ sung safety shield theo yêu cầu reward-only.

## Bằng chứng CPU tại ngày 2026-12-08

- `tests/test_v334_delta8_cpu.py`: **5 PASS**, bao gồm test tăng tốc `[8,16,24,32,40,40,40]`, phanh `[32,24,16,8,0]`, giới hạn vector delta-v <=8 trong **full world step**, giữ eval/train 65D, exact scenario difference vs V333.
- Regression targeted V334/V333/V332/V331, Zhang observation, MATD3, networking: **72 PASS, 8 SKIP**.
- Smoke CPU: **1024 env × 5 steps, 5120 transitions, 5 updates**; `integration_pass=True`, `actor_observation_dim=65`, `v334_max_speed_mps=40.0`, `v334_max_delta_velocity_mps_per_step=8.0`, `overflow_checked_steps=5`.
- `safety_gate_pass=False` trong smoke, còn các sự kiện vi phạm do policy chưa được huấn luyện; **không được tuyên bố đã học né va chạm**.
- Chưa chạy CUDA parity/full 20k episode hoặc chứng minh sự kiện SimPy-UavNetSim trùng tuyệt đối.

## Đường dẫn quan trọng

- Scenario: `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v334_peer65_vmax40_amax8.yaml`
- Single flow launcher: `scripts/gpu/train_fullflow_v334.py`
- CPU smoke: `scripts/gpu/audit_v334_amax8_cpu.py`
- Differential and behavior tests: `tests/test_v334_delta8_cpu.py`
- Core 2D force integration (không cần sửa kernel): `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py`

Thực thi CPU khi có Sandbox:

```bash
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v334_delta8_cpu.py
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python scripts/gpu/audit_v334_amax8_cpu.py --envs 1024 --steps 5 --output /tmp/v334-cpu-new.json
```

Không tự chạy training GPU trả phí hoặc full 20k episodes.
