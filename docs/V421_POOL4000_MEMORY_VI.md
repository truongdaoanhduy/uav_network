# V421: pool 4.000 env trên RTX 3060

Giữ nguyên 4.000 world, 6 UAV/world, Q=200, Val100 và horizon 1.000. Padding không đóng góp episode hay metric. Tên thư mục `eval_pool8100` giữ để tương thích import; backend mặc định là `pool4000`, alias cũ cũng cấp phát 4.000.

Hai lỗi chỉ xuất hiện khi chạy GPU thật:

1. Tạo thêm world tham chiếu sau pool không đủ VRAM. Bank chuẩn vẫn được tạo bằng reset GPU, nhưng trong tiến trình con thoát trước khi cấp phát pool. Snapshot CPU được kiểm tra checksum, source digest, seed protocol rồi copy nguyên buffer về GPU. Không thay GPU RNG bằng CPU RNG.
2. `inject_v67_unfailed` nhận struct 186 descriptor, compiler tạo 162.440 byte local memory/thread và 255 register. Cấp phát pool thành công nhưng tick đầu OOM; giới hạn grid không giải quyết được.

`scripts/eval_pool8100/narrow_inject_v421.py` tạo view 48 descriptor trỏ cùng buffer. Chỉ đổi tên hàm và annotation struct; không đổi biểu thức hay thứ tự thuật toán. Trên Warp 1.20.1, RTX 3060, kernel mới dùng 176 register, local memory 0. Không giảm Q, số cell, số UAV, số env hay độ chính xác.

Kiểm tra gồm AST tương đương của sáu hàm; cùng địa chỉ buffer; so sánh từng byte toàn bộ 186 buffer sau sparse/dense packet, queue đầy, failed/silent lane, benchmark reject; rollout đối chiếu obs/reward/done/RNG trên CPU và CUDA. SHA của ba nguồn gốc được kiểm tra khi tạo wrapper để từ chối ABI cũ đã thay đổi. Đây là bằng chứng trên các ca đã kiểm tra, không phải chứng minh mọi trạng thái có thể xảy ra.

Lượt thực tế đã chạy đủ 1.000 tick với 4.000 env cấp phát, 200 env hoạt động (hai checkpoint chẩn đoán có thật), 3.800 padding. Không gọi đó là 40 checkpoint đã huấn luyện. Val không overflow; còn khoảng 1,59 GiB VRAM trống sau rollout. Hai checkpoint đều full15 rate = 0 và nhiều va chạm, nên kết quả thực thi không chứng minh policy tốt. Kiểm tra 4.000 lane cùng hoạt động được lưu riêng, phải ghi đúng horizon và số checkpoint thực của nó.

Giao thức contact V421 là thay đổi vật lý được chọn riêng. Không trộn nó vào bank V419/V420 đang chạy; xem `V421_CLOSED_CONTACT_VI.md`.
