# Khôi phục cache eval bị hỏng

D6-08 còn tồn tại trong coordinator pool4000 ở ee59dc6: đọc lại file
.result.json bị cắt dở, rỗng hoặc không phải UTF-8 sẽ làm resume dừng.
Ba trường hợp đã tái hiện RED; cache hợp lệ và lỗi identity có test riêng.

Coordinator mới chỉ cách ly lỗi giải mã JSON/UTF-8 sang tên .corrupt-*
duy nhất, giữ nguyên bytes và phát RuntimeWarning có đường dẫn bằng chứng.
Sau đó worker được chạy lại với cùng request. Cache hợp lệ được dùng lại.
Nếu JSON đọc được nhưng sai schema/checkpoint/seed/source/metrics thì bộ
xác minh vẫn báo lỗi. Lỗi I/O không bị nuốt; output mới của worker bị hỏng
cũng làm lượt chạy dừng, không tự retry vô hạn.

Không thay seed, bản đồ, reward, checkpoint hay kernel. Source digest eval
đổi theo mã điều phối; kết quả có provenance cũ không được trộn vào lượt mới.
Dùng output mới khi gate resume yêu cầu implementation digest khác.

Đã kiểm 22 ca focused về cache, pool, cleanup và so sánh FP32. Kết quả
full-suite/GPU và commit chính xác được ghi trong báo cáo bàn giao; không
gán các kết quả GPU ee59dc6 cho code mới một cách ngầm định.
