# V231 — Random bán kính công trình và blackout (không thay đổi V157/V230 YAML)

Nhánh thí nghiệm: `experiment/v231-random-building-blackout-radii-20261203`; kế thừa V230 commit `a9a1a86e`.
File YAML mới (mặc định circle): `research/zhang_xue/configs/scenario_v231_random_building_blackout_radii.yaml`.
V231 là một MDP khác V230, không gộp/chồng checkpoint hay so sánh return trực tiếp giữa hai kịch bản.

## Quy tắc khởi tạo mỗi episode

- Bản đồ 1,000 × 1,000 m; 6 UAV ở 50m và vị trí cố định `(90,110)`, `(210,140)`, `(330,110)`, `(450,140)`, `(570,110)`, `(690,140)`; GCS cố định tại `(0,0,0)`.
- 25 mục tiêu tĩnh: random ô đặt target khác nhau mỗi episode, không đặt trong footprint building.
- **10 công trình vật lý hình trụ**: tâm ngẫu nhiên tại grid tâm-ô 50m với kiểm tra bố trí; bán kính **ngẫu nhiên độc lập theo công trình, integer uniform [30,60] m**; chiều cao **cố định 75 m**. Tránh UAV spawn bằng `distance >= radius + 70m`, cách nhau `distance >= max(120m, radius_i + radius_j + 50m)` và footprint nằm trong bản đồ. Các công trình là physical obstacles / effective obstacle no-go, không phải độc lập regulatory NFZ.
- **5 radio blackout**: tâm random với chỉ số ô `[3,16]`, bán kính **ngẫu nhiên độc lập cho từng vùng uniform integer [2,4] ô**; V231 mặc định hình tròn Euclidean, có thể chọn lại Manhattan bằng YAML. Không chồng các điểm khởi tạo UAV; tâm blackout không trùng nhau, **vùng ảnh hưởng có thể chồng nhau**. Blackout không phải vật cản bay.
- Bán kính Manhattan r=2,3,4 tương ứng 13/25/41 ô trên lưới vô hạn; bị cắt ở biên bản đồ nếu chạm biên. Mỗi ô 50m × 50m.
- Pd=0.90; Pf=0.10; DS thresholds giữ nguyên; 2 action XY; camera hướng xuống, không learned altitude, zoom hay gimbal.
- Seed + env index + episode index tạo lại bản đồ V231 khi reset, V157 không random geometry; V230 vẫn radius building=45 m, height random 70–80 m, blackout radius=3 ô.

## Vì sao cố định chiều cao?

UAV luôn z=50 m; GCS ở z=0 m; camera nhìn xuống mặt đất. Trong các ray cần kiểm tra, z nằm trong `[0,50]`. Với vật cản hình trụ cùng footprint có chiều cao 70 m, 75 m hay 80 m thì va chạm ngang và phép kiểm tra giao tia cho kết quả như nhau. Random chiều cao 70–80 m không tạo đa dạng MDP vật lý đáng kể trừ khi sau này thay đổi altitude hoặc LOS đến các node cao hơn 70m.

## Thay đổi kỹ thuật

- `randomize_sizes: true` trong YAML là flag **opt-in**. Nếu không đặt, code sinh V230 giữ nguyên hình học và random logic trước đó.
- CPU generator và Warp generator chọn radius, height, blackout radius theo cùng miền phân bố nhưng không có bảo đảm bitwise scene parity do các RNG độc lập.
- CPU `is_in_blackout` nhận danh sách trung tâm 2 giá trị (legacy, radius chung) hoặc 3 giá trị (V231, radius riêng).
- Warp per-world blackout storage giờ có 3 cột `[cx,cy,r]` cho random geometry, trong khi fixed legacy V157 vẫn 2 cột `[cx,cy]` và radius chung. `_in_blackout_v67`, PHY, và Actor radio observation đều dùng radius của đúng world và từng vùng; kiểm tra trực tiếp threshold radio r=2 vs r=3 đã PASS.
- Building radius đi vào collision shield, ground sensor occlusion, RF path attenuation, legal target placement và reward/coverage reset.

## Verification và giới hạn

- `PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v231_variable_radii.py tests/test_v230_randomized_scenario.py`
- 500 random CPU scenes, 2-world Warp CPU reset+step, masked reset, PHY numerical reference, radio-observation r=2 vs r=3, legacy V157 & V230 invariants và baseline pipeline smoke MATD3 CPU.
- Phân bố [30,60] m và Manhattan [2,4] ô là **lựa chọn kịch bản**, chưa được hiệu chuẩn từ dữ liệu đô thị hoặc khảo sát RF. Thêm sensitivity analysis khi viết paper.
- Môi trường Sandbox chưa có GPU CUDA driver; chưa chạy GPU validation/training, chưa chứng minh 25 targets hoàn thành được trên nhiều seed.

## Cập nhật: hai chế độ blackout chọn bằng YAML

- **V231 mặc định** `blackout_shape: circle`: hình tròn Euclidean liên tục trong XY vật lý. Vùng thứ i có tâm tại `((cx_i + 0.5) * 50, (cy_i + 0.5) * 50)` mét và bán kính `R_i * 50` mét, R_i random 2..4 ô. Điểm UAV mất radio khi `(x-x_center)^2 + (y-y_center)^2 <= (R_i*50)^2`. Biên thực hình tròn, KHÔNG raster theo tâm ô.
- **V231 so sánh** `blackout_shape: manhattan`, file YAML `research/zhang_xue/configs/scenario_v231_manhattan_comparison.yaml`: vùng lưới Manhattan theo `abs(ix-cx)+abs(iy-cy)<=R_i`, với ix=floor(x/50), iy=floor(y/50).
- Cả hai chế độ dùng 10 building, 25 targets, 5 blackout, UAV/GCS, cảm biến, DS và shield y hệt. Ngẫu nhiên khác nhau một phần vì quy tắc từ chối spawn khác nhau. V157 và V230 giữ mặc định Manhattan.
- CPU + Warp sử dụng *cùng hình học được chọn* trong kiểm tra truyền thông (PHY và quan sát), không phải chỉ đổi nét vẽ. Mỗi episode sinh lại; hình học trên ảnh xuất từ **trạng thái thực tế của world.reset**.

## Ảnh từ reset thực tế

![So sánh actual Warp CPU reset Episode 1/2 và cả hai blackout shape](actual_warp_v231_reset_modes_seed44.png)

- Script: `scripts/gpu/visualize_v231_blackout_resets.py`.
- Snapshot JSON: `docs/v231_random_sizes/actual_warp_v231_reset_modes_seed44.json` chứa `world.buffers["truth"]`, `positions`, `build_wp` và `blackout_wp` đã chụp từ mỗi lần reset trên Warp CPU.
- Seed=44, 2 lần reset/shape (episode 1/2); bản đồ có 1 km × 1 km. Trong cùng episode, hai chế độ dùng cùng công trình và target; riêng vùng radio được xét theo công thức circle/Manhattan. Sau reset có thể sinh blackout khác nhau vì quy tắc chọn vùng hợp lệ khác nhau.
