# V286 — Quan sát vị trí tâm vùng cấm theo Zhang Eq. (26)

## Nguồn và phạm vi

Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles, DOI: https://doi.org/10.1109/TIV.2024.3352581.

- Trang 3830: mô tả NFZ hình tròn với tâm `z_j` và bán kính `d_Z`.
- Trang 3833, **Eq. (26)**: các vùng cấm được nhận biết nằm trong FOV cung cấp **`u_i - z_j`**, theo sau bởi các giá trị lớn cố định `R` cho những vùng chưa phát hiện.
- Zhang **không công bố quy tắc giao FOV–NFZ** chi tiết để nói chắc rằng chỉ cần giao biên thì vùng cấm được nhận dạng; V286 chọn **tâm NFZ nằm trong FOV** làm quy tắc minh bạch.
- Trong thử nghiệm Zhang có **hai NFZ hình tròn** (4 UAV/6 target/10×10), nhưng ở đây kịch bản V284 vẫn dùng **20 building hình chữ nhật**. Vì vậy V286 là **chuyển thể Eq. (26)**, KHÔNG là tái lập nguyên môi trường Zhang.

## Hợp đồng quan sát

- Kích thước Actor mới: **95D = 55D cũ + 40D (20×2 relative XY)**.
- Thứ tự: `obs[0:52]` giữ nguyên 52 chiều V284 (telemetry, DS F/U ô hiện tại, HELLO peer, GCS); `obs[52:92]` là 20 cặp `(uav_x-center_x)/1000, (uav_y-center_y)/1000` theo **khoảng cách tâm từ gần tới xa**, và `obs[92:95]` là network mask `[SILENT,GCS,PEER]`.
- Chỉ cho xuất hiện building có **khoảng cách tâm tới UAV ≤ 50 m**, là `fov_radius_m` V284. **Tầm đo obstacle của Zhang không được xác nhận bằng con số 50 m** từ Eq. (26). Không nên lẫn với bán kính NFZ 50 m của Zhang.
- Sau M building được phát hiện, tất cả slot còn lại được điền `(1,1)` (padding lớn nhất của normalized XY), không tiết lộ tọa độ, ID, kích thước, hình dạng, hay cờ visibility của building không nhận diện.
- Kích thước building trong world không thay đổi; collision và radio vẫn tính từ footprint thật. Dữ liệu geometry vẫn có thể được dùng bên trong simulator để thực thi vật lý, nhưng **không được đưa vào policy**.
- V286 không mô phỏng camera depth, LiDAR raycasting hoặc 3D occlusion cho obstacle. Nếu muốn mô hình thật hơn, cần nhánh thí nghiệm riêng.

## Rủi ro khoa học cần báo cáo

**Quan sát tâm-only có thể quá muộn khi building lớn**: building rộng 120 m có nửa bề rộng 60 m, nhưng FOV 50 m. UAV có thể *đang ở bên trong building* mà tâm vẫn cách 55 m và observation của building vẫn là `(1,1)`. Đây là hệ quả của chuyển thể NFZ tâm hình tròn sang building lớn hình chữ nhật, không phải bug số học. Test `test_eq26_large_building_center_gate_limitation_is_explicit` chứng minh đúng sự hạn chế này.

V286 vì vậy **không được coi là đã chứng minh collision avoidance tốt**, cần đo tỷ lệ va chạm trong so sánh V285↔V286. Không tự mở lại Safety Shield hoặc đổi reward Zhang.

## Những gì *không* đổi

- Giữ 6 UAV, 40 target, 20 building, 7 network blackout, GCS, horizon, h=50 m, DS grid 20×20, Pd/Pf, truyền thông, mạng MAC/PHY.
- Giữ V284 2D force, penalty Eq.(29)–(32), no safety shield; không sửa reward khám phá, dữ liệu mục tiêu hoặc DS fusion. **Do đó V286 chưa phải tái lập đầy đủ toàn bộ Zhang**, chỉ phần observation vùng cấm theo Eq.(26).
- V285 155D gốc không bị xóa; có thể chạy so sánh công bằng V285/V286.
- Checkpoint ABI V286 mới `v286_zhang_eq26_nfz_center95_hybrid_matd3_comm3_fp32`. Không dùng lại checkpoint 55D/155D.

## Lệnh chạy smoke trên GPU

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v286_zhang_eq26_obstacles \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 8 --steps 8 --horizon 20 \
  --batch-size 16 --learning-starts 16 --replay-capacity 128 \
  --updates-per-step 1 --seed 44 --eval-episodes 3 --eval-seed 55 \
  --output /tmp/v286_gpu_smoke.json
```

Tests CPU/GPU: `PYTHONPATH=research/zhang_xue/src:. python -m pytest -q tests/test_v286_zhang_eq26_obstacles.py`.

## Bằng chứng đã thực thi ngày 2026-12-06

- Sandbox CPU: **30 passed, 4 skipped** khi chạy các test của V280/V284/V285/V286; 4 test CUDA bị skip vì Sandbox không có GPU.
- Vast RTX 3060: **11 passed, 0 skipped**, bao gồm Warp kernel CPU và GPU, sentinel case, thử nghiệm giới hạn center-only, MATD3 train + held-out CPU.
- Vast RTX 3060 end-to-end GPU: **8 env × 8 vector steps**, 7 learner updates, 3 held-out episodes; `actor_observation_dim=95`, `zhang_eq26_center_observation=true`, `shield_mode=DISABLED_ZHANG_REWARD_PENALTY`, `integration_pass=true`. Output gốc và thông số môi trường được lưu tại `v286_gpu_e8s8_smoke.json`.
- Self-review: `100x-solo-audit --profile train` **PASS 3 gates** (`git_diff_check`, unit, smoke). Đây là cùng một AI tự kiểm tra, **không phải kiểm toán độc lập**.
- Chưa chạy 20.000 episodes, chưa chứng minh MATD3 hội tụ, giảm tanh saturation hoặc giảm collision. Rủi ro center-only đối với building lớn vẫn tồn tại.
