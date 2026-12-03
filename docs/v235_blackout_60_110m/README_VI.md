# V235 – Random no-network bán kính 60–110 m

Nhánh V235 phát triển từ V234 để **chỉ thay đổi bán kính blackout**, từ 2–4 ô × 50m = 100–200m thành **bán kính nguyên tính bằng mét, chọn ngẫu nhiên 60–110 m (bao gồm hai đầu), mỗi vùng độc lập tại mỗi reset**.

## Cấu hình

Chạy YAML `research/zhang_xue/configs/scenario_v235_rect_building_blackout_60_110m.yaml`:

```yaml
obstacle_shape: rectangle
blackout_shape: circle_m
blackout_radius_min_m: 60
blackout_radius_max_m: 110
num_buildings: 10
num_blackouts: 5
num_targets: 25
```

Các thành phần khác giữ V234: 6 UAV tại độ cao 50m, random XY trong vùng 200m quanh GCS (0,0,0), cách nhau >50m, 10 tòa nhà hình hộp chữ nhật kích thước ngẫu nhiên 60–120m × 50–110m, cao 75m; 25 target tĩnh, Pd=0.90, Pf=0.10; các thuật toán MATD3/MASAC và 2 action XY không thay đổi.

**Lưu ý đơn vị:** `circle_m` là một mode mới dùng **cột thứ ba của blackout buffer là bán kính mét** (ví dụ 65,71,88); `circle` kiểu V234 vẫn dùng **số ô** (2,3,4). Cả PHY Warp, PHY NumPy, PHY CPU, observation radio, spawn exclusion, plot đều kiểm tra đúng đơn vị. Cách random tâm blackout vẫn là chọn các cell nội vùng trên lưới 20×20; tâm là giữa ô cell 50m. Để so sánh công bằng, các YAML V157–V234 giữ nguyên, việc thay mode là opt-in.

## Ảnh từ RESET Warp thực

![V235 actual Warp CPU resets with 60–110m blackout](actual_warp_reset_v235_seed44.png)

Tạo lại bằng:

```bash
PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" python scripts/gpu/visualize_v235_blackout_60_110m.py --seed 44
```

Ảnh/JSON mô tả 2 episode cùng seed 44, reset trên chính `WarpParallelMissionV80` CPU; không dùng AI hình ảnh.

| Chỉ tiêu | V234 100–200 m | V235 60–110 m |
|---|---:|---:|
| Episode 1, vùng blackout phủ bản đồ | 37.51% | 8.51% |
| Episode 2, vùng blackout phủ bản đồ | 20.93% | 11.41% |

Tỷ lệ được tính bằng raster 5m sau khi gộp vùng chồng lấn và cắt biên, **chỉ là tỷ lệ diện tích no-network**, không phải tỷ lệ packet delivery hay hiệu suất học. Cấu trúc random hình học khác nhau giữa hai mode nên không được diễn giải đây là so sánh hiệu quả trên những bản đồ hoàn toàn giống nhau.

## Kiểm thử thực tế

- Unit và integrated tests `tests/test_v235_blackout_metric.py`: 6 test, gồm biên 80m ở vị trí (525,525), radio gain Warp vs NumPy/CPU, 16 world reset V235, kiểm tra vùng no-network không phủ spawn, cấu hình V234 cũ không bị đổi.
- Regression V157–V235: **140 passed, 7 skipped, 75 subtests passed** (Sandbox Warp CPU).
- Stress trực tiếp Warp CPU: `scripts/gpu/stress_v235_metric_blackout.py --count 65536 --chunk 1024`; **65.536 lần khởi tạo**, **327.680 vùng blackout**, thấy cả 60m lẫn 110m, 0 bán kính ngoài dải, 0 world đặt UAV trong blackout hoặc vật cản, 0 đội hình UAV sai biên/khoảng cách. Bằng chứng ở `warp_cpu_geometry_65536.json`.
- MATD3 và MASAC smoke test (8 env × 3 world steps) với YAML V235: PASS, **chưa có learner update**.

**Giới hạn:** không có CUDA driver trong Sandbox, chưa xác minh CUDA training, chưa chạy trọn episode, chưa đánh giá Delivery/Coverage/return sau học. Mô hình blackout đặt gain vô tuyến bằng 0 bên trong vòng tròn là giả định mô phỏng, không phải radio map theo SINR có tính thực nghiệm.
