# V333 — Zhang local peer 65D, vmax 40 m/s, Δv ≤ 5 m/s/step

## Giải thích yêu cầu (đính chính 2026-12-08)

**Không phải** `v_max=5 m/s` và **không phải** `peer FoV=40 m`.

- Vận tốc tối đa tuyệt đối: **`v_max_mps=40.0`**.
- Thời gian điều khiển/mô phỏng mỗi bước: **`dt_s=1.0`**.
- Độ thay đổi vận tốc (vector Euclid) tối đa mỗi bước: **5 m/s**; tương ứng gia tốc **`a_max_mps2=5.0`**.
- Action vẫn là **hai thành phần lực điều khiển liên tục XY theo Zhang**. `force action` có chuẩn hoá vector, nhân `a_max`, và clip tốc độ cuối cùng về `v_max`. Không dùng safety shield.
- Nếu UAV khởi đầu với `v=0`, liên tục tăng tốc hết cỡ trên một hướng, vận tốc các bước: `5,10,15,20,25,30,35,40,40,...` m/s.
- **Quãng đường mỗi step không bị giới hạn 5 mét.** Với `dt=1s`, sau khi UAV đã đạt `v=40m/s`, nó có thể đi đến ~40m ở bước tiếp theo. Đừng nhầm độ thay đổi vận tốc với quãng đường.
- Các cờ CLI lịch sử `--zhang-vmax50-v290` và `--zhang-amax10-v292` chỉ còn là lineage/algorithm gates. Runner V333 **bỏ xác nhận tốc độ 50 cũ chỉ trong `--canonical-v333`**, rồi khóa thông số hiệu lực từ YAML theo SHA; V331/V332 giữ nguyên.

## Observation mới: 65D, kế thừa V332 không đổi network

| Thành phần mỗi UAV | Số chiều |
| --- | ---: |
| Own kinematics/SoC/routing | 14 |
| Native DS cell F/U | 2 |
| GCS distance | 1 |
| 10 rectangular buildings × (d_to_rectangle_edge, Δx, Δy) | 30 |
| 5 UAV hàng xóm × (Euclidean distance, Δx, Δy) | **15** |
| GCS/SILENT/PEER communication mask | 3 |
| **Actor local** | **65** |
| **Central Critic joint observation** | **390** |

Peer perception lấy ý tưởng từ Boquan Zhang et al., *Multiple Unmanned Aerial Vehicle (multi-UAV) Reconnaissance and Search with Limited Communication Range Using Semantic Episodic Memory in Reinforcement Learning*, **Drones** 8(8):393, 2024, Section 4.2, doi:10.3390/drones8080393.

- **FoV peer: vòng tròn bán kính 200 m** (tỷ lệ 4× ngưỡng an toàn 50 m, đề xuất chuyển đổi từ Zhang; **không phải giá trị có sẵn trong bài**). Riêng obstacle building vẫn FoV **50 m** như V332; FoV target và reward không đổi.
- Cho mỗi UAV `i`, năm slot theo **ID tăng dần của 5 UAV còn lại**, bỏ ID của chính UAV `i`.
- Với UAV `j` cách `i` không quá 200 m, `(d_ij, x_i-x_j, y_i-y_j) / 1000`; ra khỏi FoV thì **cả ba giá trị ngay lập tức bằng 0**.
- Không sử dụng HELLO-telemetry hoặc trạng thái GCS làm lối tắt; không chia sẻ ứng dụng peer. Mạng giữ **UavNetSim pinned PHY/MAC A2A + DSDV + HELLO 90 B**.
- **Giả định nghiên cứu rõ ràng:** local idealized peer sensor truy cập vị trí XY thật **chỉ với UAV đang trong FoV**, không giả lập camera/radar nhận dạng, không mô hình LoS-occlusion hoặc sensor noise. Vị trí thực của UAV ngoài FoV không lọt vào Actor.

## Giới hạn an toàn (đặc biệt quan trọng)

- Vẫn phạt va chạm theo reward Zhang; **không có hard shield** và **không tuyên bố policy an toàn**.
- Ngưỡng tránh va chạm 50 m giữ nguyên từ kịch bản V332.
- Phanh lý tưởng một UAV đang 40 m/s với giảm tốc 5m/s² tốn `40²/(2×5)=160m`; muốn giữ cách nhau 50m với một đối tượng đứng yên sẽ cần khoảng `210m` (bỏ qua delay).
- Hai UAV bay đối đầu 40m/s, nếu cả hai phanh đối xứng với giảm tốc 5m/s², quãng khép khoảng cách khi phanh đạt ~320m, tức cần ~`370m` để vẫn giữ ngưỡng 50m. **FoV peer 200m không bảo đảm kịp phanh** trong trường hợp này. Cần đánh giá qua ablation/vận tốc quan sát; không tự ý thêm shield.
- V333 thay đổi **hai trục so với V332**: Actor peer 15D và động học 50/10→40/5, nên không được xem riêng hiệu quả của 15D bằng cách so return trực tiếp hai bản. Muốn quy kết nhân quả phải có ablation đối chứng cùng động học.

## Nguồn và kiểm thử trên Sandbox (CPU)

Files:
- `research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py`: Warp local peer sensor, 5x3.
- `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py`: mode `zhang_obstacle_peer65` NumPy/Torch.
- `scripts/gpu/run_v81_real_rollout.py`, `scripts/gpu/episode_metrics_v87.py`: Trainer/held-out same 65D.
- `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v333_peer65_vmax40_amax5.yaml`: vật lý, nhiệm vụ, mạng, speed40/amax5.
- `scripts/gpu/train_fullflow_v333.py`, `scripts/gpu/audit_v333_peer65_vmax40_amax5_cpu.py`: frozen profile và CPU check.
- `uav_network/algorithms/baselines/benchmarl_matd3_peer65_v333.py`: MATD3 65D/390D, kiến trúc/hyperparam từ V295.
- `tests/test_v333_zhang_peer65_vmax40_amax5_cpu.py`: test FoV boundary 200m, zero-mask, Torch/NumPy parity, randomized geometry oracle, dt/speed bound, 10-step accelerating 5→40, held-out.

Chạy với `PYTHONPATH=research/zhang_xue/src:.` và `/home/aduy/miniconda3/bin/python`:

```bash
python -m pytest -q tests/test_v333_zhang_peer65_vmax40_amax5_cpu.py
python scripts/gpu/audit_v333_peer65_vmax40_amax5_cpu.py --envs 1024 --steps 5 --output /tmp/v333-new-cpu.json
python scripts/gpu/train_fullflow_v333.py --dry-run --output /tmp/v333-new-dryrun.json
```

Kết quả đã chạy: **7/7 test V333 PASS**; bộ hồi quy V333/V332/V331 + PHY/MAC/DSDV targeted: **67 PASS, 8 SKIP**; CPU smoke **1024 env × 5 steps, Actor65, 5120 transitions, 5 MATD3 updates**, không Warp-overflow được báo. `safety_gate_pass=false` trong smoke, policy chưa học an toàn.

**Chưa chứng minh**: CUDA CPU/GPU parity, full training 20k episodes, tanh saturation, thành công né va chạm hoặc SimPy↔Warp packet-level exact parity. V331/V332 vẫn giữ branch riêng, chưa sửa.
