# V233: random X/Y trực tiếp trong phạm vi 200 m quanh GCS

V233 là nhánh riêng kế thừa V232 commit `b6518799`; không thay đổi cấu hình của V157/V230/V231/V232 trong nhánh trước. Dùng YAML:

`research/zhang_xue/configs/scenario_v233_direct_xy_gcs_200m.yaml`

## Khởi tạo UAV

- GCS cố định `(0,0,0)`, sáu UAV cao `z=50m`, bản đồ 1000 x 1000m.
- Đề xuất **X và Y ngẫu nhiên độc lập** trong `[0,200]` (mét). Nếu điểm ở ngoài vùng tròn bán kính `200m` quanh GCS, **random lại**. Không dùng góc `theta`, `sqrt`, `sin` hoặc `cos` để khởi tạo vị trí.
- Loại điểm gần tường `<10m` hoặc cách bất kỳ UAV đã chọn `<=50m`. Lặp đến tối đa 4096 lần/UAV; nếu thất bại, báo lỗi thay vì chấp nhận vị trí không hợp lệ.
- Vì GCS nằm ở góc (0,0) nên vùng hợp lệ là **phần tư hình tròn được lấp đầy**, không phải đường cung. Sau rejection spacing, phân bố team khác một phép lấy mẫu độc lập sáu điểm.
- So sánh bán kính dựa trên tọa độ FP32 sau lượng tử hóa bằng phép tính FP64; đã kiểm tra trường hợp rất sát r=200m để không chấp nhận vượt ra ngoài hình tròn.
- Reset World Warp sinh UAV trước; tiếp theo 10 công trình hình trụ bán kính 30–60m cao 75m, 5 vùng blackout hình tròn radio bán kính 2–4 ô (`100–200m`), 25 target random. Điểm xuất phát không được nằm trong vật cản hoặc vùng mất sóng. GCS đứng yên.

## Màu trên bản đồ

- **Xanh dương**: 5 vùng no-network (blackout) tròn, **r=100–200m**, UAV có thể bay vào nhưng khi ở trong vùng sẽ mất radio. Chúng có thể chồng nhau, khiến vùng xanh gộp nhìn rộng. Đây là **lựa chọn bán kính cũ được giữ nguyên**, không phải kích thước công trình.
- **Cam**: 10 công trình/vật cản hình trụ, bán kính **30–60m**, UAV tránh va chạm; có thể gây che khuất cảm biến và suy hao RF.
- Dấu X đỏ: 25 target tĩnh, random vị trí. Tam giác xanh lá: UAV. Ngôi sao đen ở (0,0): GCS.

## Ảnh reset thật từ Warp CPU

![V233 actual Warp reset episodes 1 and 2](real_warp_reset_v233_seed44.png)

Tệp `real_warp_reset_v233_seed44.json` xuất chính xác vị trí/bản đồ từ buffer Warp, seed 44; có hai episode cho cùng một world.

## Kết quả kiểm toán

- `numpy_1048576_direct_xy.json`: NumPy vectorized 1,048,576 team samples. 0 đội hình vi phạm khoảng cách hoặc tường, 0 lần hết số vòng thử. Các ứng viên ngoài vòng tròn, quá sát nhau hoặc quá sát biên được loại và random lại.
- `warp_cpu_1048576_direct_xy.json`: chạy chính kernel sinh bản đồ Warp trên CPU 1,048,576 lần. **0 lỗi khoảng cách trong team; 0 lỗi vượt bán kính; 0 trùng cả đội 6 UAV; 0 lỗi xếp công trình và blackout; 0 lần không xếp được**. Đây **không phải 1 triệu episode đầy đủ MATD3/MASAC**.
- `tests/test_v233_direct_xy_launch.py` kiểm tra trực tiếp chỉ gọi `rng.uniform` (không cần phương trình cực), strict radius sau lượng tử hóa và reset Warp. Regression của V157–V232 tiếp tục pass.
- MATD3 và MASAC smoke test với YAML V233, 8 environment x 3 bước, CPU **không cập nhật trọng số**: PASS.

**Giới hạn:** Sandbox không có CUDA driver, chưa kiểm thử GPU/training; chưa có số liệu học chính sách đạt 25 target. Ảnh minh họa là dữ liệu reset thật nhưng không phải mô phỏng hành trình UAV.
