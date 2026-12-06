# V290 — Đưa tốc độ tối đa UAV lên 50 m/s như Zhang (2024)

## Dẫn nguồn, thay đổi

- Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles 9(2), 2024, DOI: https://doi.org/10.1109/TIV.2024.3352581. **Table II**: `maximum speed of UAV` = **50 m/s**.
- V289 cũ: `v_max_mps=15.0` theo nguồn từ V275 YAML. **V290: `v_max_mps=50.0`.** Sao chép YAML sang `scenario_v290_zhang_vmax50_h1000_h50_b20_t40.yaml` để không thay dữ liệu đối chứng 15 m/s. So sánh từng dòng không-comment xác nhận **chỉ đúng một tham số khác**.
- Launcher `scripts/gpu/run_v290_zhang_vmax50_bn.py` khóa đường dẫn YAML V290 và gắn `--zhang-vmax50-v290`, đảm bảo train/eval và artifact provenance đều dùng v_max 50, thay vì lặng lẽ chạy YAML 15.
- Cơ chế truyền giá trị `v_max_mps` từ YAML vào `GPUWorldV80Params` -> `mission_v80.py` -> `_candidate_v80_lane` (Zhang force acceleration, giới hạn speed) -> `zhang_no_shield_v284.py` movement -> `mission_v79_reset_obs.py` / `mission_v89_hello_peer.py` quan sát vận tốc/GCS/peer chuẩn hóa -> năng lượng `steady_full_step_reserve_j` (tính động theo 50 m/s). Không đổi `15.0` hardcode trong các file v78 đã bị thay thế hoặc hằng công suất điện tử `15W` thành giới hạn vận tốc; chúng là đại lượng khác.
- Learner V290 kế thừa V289 Actor `Linear→BatchNorm→ReLU×2→Linear`, 2D force/tanh và learned communication, 95D input. Checkpoint format riêng `v290_zhang_vmax50_95d_hidden_bn_matd3_reward_fp32` (ngữ nghĩa observation `vx/v_max` và transition đã thay đổi, không load nhầm policy v289).

## Các thông số KHÔNG thay đổi

- `a_max_mps2=5`, `dt_s=1`, h=50m, FOV radius50m, 6 UAV, 40 target, 20 building, 7 blackout, GCS (0,0), map1km×1km, 20×20 cell, 1.000 step horizon, FP32, reward Eq27/Eq28 analog + GCS/AoI, Safety Shield OFF.
- **Tăng tốc tối đa ≠ tăng gia tốc.** Với a_max5 m/s² và start0, phải mất **10 bước/10 s** để đạt 50m/s nếu liên tục kéo cùng hướng. Tại 50m/s, quãng đường phanh lý tưởng (v^2/(2a)=250m) (giả sử gia tốc ngược đủ 5m/s², không tính rời rạc hoặc định hướng). Bán kính cảm nhận building 50m, nên cơ chế penalty-only có nguy cơ va chạm nghiêm trọng nếu UAV tới gần building ở tốc độ cao. Không khẳng định Zhang công bố F_max=5 — đây là giới hạn kỹ thuật riêng của V290.
- Tăng v_max sẽ tăng năng lượng cực đại/giây và thay đổi tốc độ bay so với các run V289; cần retrain, không dùng lại checkpoint cũ như cùng MDP. V288/V289 remain unchanged.

## Lệnh chạy MATD3 trên GPU

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v290_zhang_vmax50_bn \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 1024 --steps 1000 --horizon 1000 --batch-size 2048 \
  --learning-starts 4096 --replay-capacity 500000 --updates-per-step 4 \
  --seed 44 --eval-episodes 32 --eval-seed 55 \
  --log-interval 100 --output /workspace/v290_vmax50_matd3.json
```

Lưu ý: chỉ gọi là “đã train đủ horizon” khi có bằng chứng GPU JSON thực tế. Không đồng nhất 1.024 episode với 20.000 episodes. Kiểm tra: `PYTHONPATH=research/zhang_xue/src:. python -m pytest -q tests/test_v290_zhang_vmax50.py`.
