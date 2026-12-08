# V336: chung một bán kính quan sát phụ thuộc độ cao, KHÔNG hệ số 4x

## Một tham số `uav_alt_m` -> ba FoV bằng nhau

- **h=100m** trong YAML V336. Giá trị duy nhất được thay đổi trong các tham số YAML so với V334 là `uav_alt_m: 50.0 -> 100.0`; các comment tên phiên bản không có hiệu lực động học.
- `sensor_fov_half_angle_deg=45` (góc toàn phần 90 độ) đã có sẵn trong V334.
- `R(h)=h*tan(sensor_fov_half_angle_deg)` là giá trị `EnvConfigV54.fov_radius_m` tính tự động từ h; **không có `peer_range=4*R` hoặc bán kính FoV hardcode trong V336**.
- V336 sử dụng đúng **một số R** cho ba bộ lọc quan sát 2D: target (`_sense_visible_radius_v267`), building (`obstacle3_from_world_v332`) và peer (`peer_fov_from_world_v336`). Độ cao được giữ cố định trong một episode, nhưng mọi thí nghiệm mới chỉ đổi YAML `uav_alt_m` mà không cần sửa code bán kính.

| h (m) | FoV target (m) | FoV building (m) | FoV peer (m) |
|---:|---:|---:|---:|
| 50 | 50 | 50 | 50 |
| 75 | 75 | 75 | 75 |
| 100 | 100 | 100 | 100 |

## Cảnh báo khoa học quan trọng về peer FoV

**Bộ lọc peer trong mô phỏng là cảm biến vị trí đồng cấp trừu tượng trên mặt phẳng XY.** Một camera nadir hướng thẳng xuống KHÔNG thể tự động quan sát một UAV đang bay cùng độ cao chỉ vì nó có bán kính footprint 100m trên mặt đất. Đây là một phép xấp xỉ cho ablation MARL; khi viết paper phải công bố là idealized planar local awareness/observation, không được gán là camera vật lý chung trong 3D. Để hiện thực hóa nhận biết peer trong đời thật cần kênh riêng, ví dụ định vị tương đối, radar, stereo, hoặc gói telemetries (vốn thay đổi assumptions và networking). V336 không khẳng định sensor đang hiện thực hóa hardware nào như thế.

**Cùng FoV không đồng nghĩa khả năng né an toàn.** Với `vmax=40m/s`, `amax=8m/s²`, `dt=1s`, mô hình rời rạc cần ít nhất 210m ở hai UAV đối đầu cùng phanh giữ safe 50m; FoV peer100m chỉ là FoV giả định được yêu cầu, không đủ. Tương tự building FoV100m có dự trữ phanh rất mỏng. `safety_gate_pass=false` với smoke policy chưa huấn luyện. Không thêm Safety Shield hay đổi vận tốc nếu người dùng không yêu cầu.

## Giữ các baseline nguyên vẹn

- V333/V334 **vẫn** dùng peer FoV 200m độc lập theo file `zhang_peer_fov_v333.py` được giữ nguyên như Git commit V334.
- V336 dùng hàm riêng `zhang_peer_fov_v336.py`, tái sử dụng Warp kernel nhưng cấp bán kính trực tiếp từ `world.params.fov_radius_m`.
- `actor_adapter.py` validate dữ liệu dựa vào radius truyền từ runner; mặc định legacy 200m để không đổi V333/V334.
- Training và evaluation truyền cùng cờ `shared_height_fov_v336` và gọi cùng một source geometry trong cả hai path. Không thay đổi observation dimension (65D), reward, MATD3, UavNetSim PHY/MAC, DSDV, HELLO90B, QoS, target count, kinematics, Pd=0.90/Pf=0.10.
- `uav_alt_m=100m` thấp hơn `rect_building_height_m=110m` nên va chạm building vẫn xét XY footprint.

## Chạy kiểm tra CPU

```bash
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v336_alt100_dynamic_fov_cpu.py
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python scripts/gpu/audit_v336_alt100_autofov_cpu.py --envs 1024 --steps 5 --output /tmp/v336_shared_fov.json
```

Đã chạy smoke CPU 1024 env x 5 steps; Actor65D, target/building/peer radius100m, no integration errors. Chưa chạy GPU parity hoặc training 20.000 episodes; **chưa chứng minh an toàn né obstacle/peer**.
