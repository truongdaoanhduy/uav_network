# V234: 10 công trình hình hộp chữ nhật + 5 radio blackout hình tròn

Branch `experiment/v234-rect-buildings-circular-blackout-20261204`, kế thừa V233, không sửa YAML của V157–V233.

Cấu hình mới: `research/zhang_xue/configs/scenario_v234_rect_building_circle_blackout.yaml`:

- Bản đồ 1.000 × 1.000m, 20 × 20 ô 50m; GCS cố định (0,0,0).
- 6 UAV cao 50m, mỗi reset sinh trực tiếp X/Y trong phần tư hình tròn bán kính 200m quanh GCS, từ chối khoảng cách giữa UAV ≤50m hoặc <10m tới tường. Không có action độ cao, giữ đúng 2 XY action.
- 25 target tĩnh random hợp lệ, không nằm tại tâm ô thuộc footprint công trình; Pd=.90, Pf=.10.
- 10 **axis-aligned rectangular cuboids** cao cố định 75m. Tâm trên lưới (tọa độ vật lý). *Chiều rộng* random độc lập 60–120m (half-width 30–60m) và *chiều dài* 50–110m (half-length 25–55m), integer increments 2m. Không cố định tất cả tòa nhà cùng kích thước. Từ chối nếu sát bất kỳ UAV lúc spawn dưới 70m tới hình chữ nhật, hoặc khiến hai footprint công trình cách nhau <35m theo AABB.
- 5 **blackout hình tròn**: tâm ngẫu nhiên trên lưới 20 × 20, bán kính độc lập 2–4 ô = 100–200m, ngắt radio nếu một nút nằm trong vùng, cho phép chồng lấn giữa vùng, không phủ spawn. Đây là giả định kịch bản, không phải mô hình hiện tượng sóng vô tuyến hiệu chuẩn. Blackout là một vùng địa lý radio và không chặn chuyển động.
- PHY: suy hao mặc định 12dB/công trình xuyên ray LOS/NLOS khi dùng `multi_obstacle`; kiểm tra giao 3D với hình hộp ở 0–75m thay vì hình trụ. Safety Shield/backup, target-legal map, camera ray 3D, CPU environment and Warp V80 runtime đều dùng đúng footprint hình chữ nhật, không chỉ vẽ hình trong plot.

## Packed geometry contract

4 cột Warp float32 từ các phiên bản trước được tái sử dụng có phân biệt kiểu:
- Legacy cylinder `(cx,cy,radius,positive_height)`.
- V234 rectangle `(cx,cy,half_width,negative_half_length)`, chiều cao thật 75m xác định riêng theo mode.

Ký hiệu negative 4th field chỉ là chi tiết triển khai để giữ các interface Warp cũ và không đổi obs/action dims. Nó **không có nghĩa là chiều cao âm**. Hàm xử lý bắt buộc nhận dạng kiểu trước khi dùng; không truyền hình học V234 cho legacy V78 kernel mà không qua lớp V80 hoặc các helper mới. JSON snapshot cung cấp tên trường thân thiện của công trình.

## Vì sao chọn rectangle/cuboid?

- *Multi-UAV Cooperative Search in Partially Observable Low-Altitude Environments Based on Deep Reinforcement Learning*, Drones 2025, 9(12), 825: công trình/obstacles dạng cuboid kích thước khác nhau trong mô phỏng. https://www.mdpi.com/2504-446X/9/12/825
- *Dynamic Adaptive UAV Path Planning Based on Three-Dimensional Environments*, Aerospace 2025, 12(11), 1000: mô hình kết hợp prism và cylinder trong môi trường 3D. https://www.mdpi.com/2226-4310/12/11/1000
- *Distributed Cooperative Avoidance Control for Multi-Unmanned Aerial Vehicles*, Actuators 2019, 8(1), 1: có thí nghiệm với vật cản hình tròn và đa giác/chữ nhật. https://www.mdpi.com/2076-0825/8/1/1

Kích thước 60–120m × 50–110m, số 10 công trình và bán kính blackout **là lựa chọn thiết kế V234**, không khẳng định chép y hệt kích thước vật cản của các paper trên. Hình chữ nhật được giữ thẳng trục X/Y cho phép kiểm toán giao ray, va chạm và an toàn chính xác, không ngụ ý mô phỏng bản đồ thành phố thực tế.

## Bản đồ plot sau RESET THẬT

![V234 actual Warp CPU reset episodes 1 and 2](actual_warp_reset_v234_seed44.png)

Tái lập: `PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" python scripts/gpu/visualize_v234_rect_actual_reset.py --seed 44`.

JSON: `docs/v234_rect_building_circle_blackout/actual_warp_reset_v234_seed44.json` lấy từ `WarpParallelMissionV80.reset()` chứa tọa độ chính xác, diện tích blackout ước lượng bằng raster 5m, số ô đặt target hợp lệ.

- Episode 1: tổng footprint 68.404m²; blackout union ~37,51% map.
- Episode 2: tổng footprint 74.736m²; blackout union ~20,93% map.

## Kiểm thử và giới hạn

`PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" python -m pytest -q tests/test_v234_rect_obstacles.py` kiểm geometic AABB vs cylinder, ray 3D, collision shield, legal target mask, selective reset, 8-world Warp CPU PHY numeric parity với numpy, và CPU environment 25 lần reset. Smoke MATD3/MASAC 8 env × 3 steps CPU, không learner updates, đều PASS. Regression cho V157–V233 đi kèm. Không có CUDA driver trên Sandbox; chưa xác minh GPU throughput, chưa chứng minh policy đạt 25/25 target. V234 thay đổi MDP so với V233 nên không được so sánh return cùng nền mà không giữ các điều kiện khác.
