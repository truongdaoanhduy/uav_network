# V232 — Random 6 UAV trong cung tròn 90° bán kính 200 m quanh GCS

**Nhánh V232 riêng**, kế thừa V231 (commit `87ebdda2`); V157/V230/V231 YAML giữ chế độ khởi tạo cũ, không bị thay đổi.

## Cấu hình V232 mới

`research/zhang_xue/configs/scenario_v232_random_gcs_quarter_disk_200m.yaml`

```yaml
uav_initialization: gcs_quarter_disk
launch_radius_m: 200.0
uav_safe_distance_m: 50.0
blackout_shape: circle
```

GCS **cố định tại (0,0,0)**. 6 UAV **đều bay ở z=50 m**, xuất phát ngẫu nhiên mỗi episode trong góc phần tư thứ nhất: vùng **1/4 hình tròn được lấp đầy** (quarter disk), **không phải chỉ trên cung tròn biên R=200 m**.

Với mỗi đề xuất cho UAV thứ i:

1. `U,V ~ Uniform(0,1)` độc lập; `rho = 200*sqrt(U)`, `theta = (pi/2)*V`, `x=rho*cos(theta)`, `y=rho*sin(theta)` (phân bố đều theo diện tích của phần tư hình tròn).
2. Bác bỏ nếu `x<10` hoặc `y<10` (Safety Shield có tường bảo vệ 10 m), hay ra ngoài bản đồ.
3. Bác bỏ nếu khoảng cách giữa UAV đề xuất và bất kỳ UAV đã chấp nhận **không lớn hơn 50 m**. So sánh toạ độ FP32 thực tế trước khi chấp nhận để tránh trùng vị trí sau lượng tử hóa.
4. Lấy mẫu lại tối đa 4096 lần/UAV. Nếu vẫn không đặt được, **báo lỗi fail-closed**, tuyệt đối không tự thêm vị trí giả hoặc quay lại đội hình cố định.

**Không dùng 141,4 m của dự án `uav_search` cũ**. Khoảng cách 50 m chính là `uav_safe_distance_m` của môi trường V231 hiện hành.

Chính sách từ chối ứng viên gần nhau khiến phân bố *sau khi đặt đủ 6 UAV* không còn là sáu mẫu độc lập uniform thuần túy; phân bố gốc ứng viên là uniform trong quarter disk.

Kịch bản sau sinh UAV tiếp tục sinh **10 công trình** (r=30–60m, cao=75m), **5 no-network circle** (r=2–4 ô x50m), và **25 target**. Công trình tránh vị trí UAV mới bằng `d>=r_building+70m`; blackout được bác bỏ nếu che phủ vị trí bất kỳ UAV lúc t=0. Target không nằm trong footprint công trình. Các vùng và vị trí được random riêng khi episode reset; GCS luôn đứng yên, không phải UAV thứ bảy.

## Bằng chứng kiểm tra

- `launch_1048576_montecarlo.json`: **1,048,576** lần thử NumPy vectorized theo đúng quy tắc chấp nhận/bác bỏ; mỗi lần 6 UAV, kiểm tra 15 cặp. 0 vi phạm, 0 lần hết số lần thử. Có khoảng 9,9 triệu ứng viên bị bác vì gần UAV khác, 2,3 triệu do quá sát tường.
- `warp_cpu_scene_1048576_stress.json`: **1.048.576 world/episode bằng đúng Warp CPU kernel**, mỗi lần sinh đủ 6 UAV + 10 building + 5 blackout. Kết quả: **0 UAV vi phạm, 0 lần không tạo đủ world, 0 building đè UAV, 0 blackout phủ UAV, 0 đội hình sáu UAV lặp y nguyên**. Kiểm tra toàn bộ 12 giá trị FP32 từ `launch_xy` của mỗi world bằng so sánh byte-to-byte.
- Kiểm toán RNG: cách kết hợp seed V231 cũ có 70 seed-key trùng trên lưới 1.024 world x 1.024 episode; ngay cả khi sửa seed-key tuần tự, `wp.rand_init` có thể hội tụ luồng và sinh 40 layout lặp trong 1 triệu lần. V232 dùng **counter-keyed hash độc lập từng `(world,episode,uav,attempt,coordinate)`**, nên hai luồng bác bỏ ứng viên không hợp thành một chuỗi. Không thay đổi luồng RNG V231 khi dùng cấu hình cũ. Seed-key V232 không trùng trong 1.048.576 trường hợp kiểm tra; 0 layout trùng khi kiểm tra dữ liệu thực Warp CPU.
- `tests/test_v232_random_launch_sector.py`: 1.000 seed kiểm tra CPU sampler, 64 lần reset trên CPU environment, 32 world Warp reset chọn lọc, step, kiểm định fail-closed, và kiểm tra báo cáo triệu lần.
- Smoke test MATD3 và MASAC (8 env, 3 steps, CPU, **không cập nhật mô hình**) đều chạy hoàn chỉnh. Regression gồm cả V157–V231.

### Bản đồ reset thật

![Hai episode V232 trên Warp CPU](actual_warp_v232_two_resets_seed44.png)

Script tái lập: `scripts/gpu/visualize_v232_random_launch.py`. JSON dưới cùng thư mục cung cấp số liệu toạ độ thực trong `world.buffers['positions']`, `truth`, `build_wp`, `blackout_wp` sau reset.

**Giới hạn:** Sandbox chỉ có Warp CPU, **chưa kiểm tra CUDA GPU, 1 triệu episode có PHY/MAC và learner, hoặc xác suất hoàn tất nhiệm vụ 25/25 trên nhiều seed**. Phép thử một triệu lần bằng kernel giới hạn ở giai đoạn sinh hình học, không phải mô phỏng episode đầy đủ. Cần tiếp tục đo độ khó và hiệu năng training trên GPU trước khi dùng kết quả trong paper. V232 thay đổi phân bố vị trí UAV ban đầu, nên không so sánh return trực tiếp với V231 như cùng MDP.
