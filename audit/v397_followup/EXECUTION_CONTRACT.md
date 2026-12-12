# V397 — phạm vi và trình tự đã được người dùng cho phép

Ngày bàn giao: 12/12/2026 (Asia/Ho_Chi_Minh).

Nguồn bắt đầu là snapshot V396 có SHA256 ZIP
`b8ba5ca4cde72266b2cf962f21761c237b628f94c5a0277cf7e9191b68ac0d40`.
Worktree thật trên Sandbox được kiểm tra trước khi sửa; các thay đổi V396 chưa
commit được giữ nguyên. Không reset, không push, không thuê GPU mới.

## Trình tự

1. Đọc toàn bộ bàn giao, đối chiếu hash source thật, xem các lỗi chưa đóng.
2. Tái hiện RF range bằng 0; kiểm tra cả MATD3, MASAC và Flash MASAC.
3. Sửa nguyên nhân tại adapter dùng chung; chạy GREEN và regression CPU.
4. Chạy kiểm tra rộng để phát hiện vấn đề ngoài bộ gate mới; phân biệt test
   lịch sử, fixture sai, hợp đồng hiện hành và lỗi hành vi thực tế.
5. Đo lại tanh saturation trên CPU với cùng replay, seed và ngân sách update.
6. Sau CPU, kiểm tra Clore hiện có; chỉ dùng requirements/clore-cu126.txt nếu
   môi trường thực tế cần cài. Chạy MATD3 CUDA và điều tra CUDA World riêng.
7. Một lượt reviewer độc lập có ngữ cảnh mới sau khi dừng các thí nghiệm.
8. Đóng gói full source, mọi log RED/FAIL/GREEN, kết quả và các giới hạn còn mở.

Mỗi thời điểm chỉ chạy một thí nghiệm. Không có nhiều agent chạy song song.
Việc đọc tài liệu khi chờ một tiến trình kiểm thử không tạo thí nghiệm thứ hai.

## Điều kiện kết luận

- Tanh saturation được đo bằng tỷ lệ `abs(tanh(z)) > 0.99`, chỉ trên các chiều
  continuous alive/valid/learned. 0% tại điểm đo không chứng minh cho mọi trạng
  thái, mọi bước huấn luyện hay thời gian dài.
- Pre-tanh L2 và feature normalization tiếp tục là lựa chọn tường minh; giữ
  nguyên giá trị mặc định của baseline. Mọi so sánh ghi lại effective config.
- CPU World + CUDA learner không được ghi thành full CUDA World.
- Không biến lỗi checksum lịch sử thành PASS bằng cách đổi hash mong đợi.
- Không đổi hành vi khoa học chỉ để thỏa kiểm tra chuỗi mã nguồn đã cũ.
- Không thay đổi scenario 15/10/3 của probe một cách âm thầm thành 40/20/7.
  Kết quả probe chỉ áp dụng cho cấu hình được ghi trong JSON của chính nó.
- Báo cáo giữ nguyên cả kết quả không hiệu quả và giới hạn chưa kiểm chứng.

## Công cụ và cách kiểm chứng

Áp dụng Superpowers systematic-debugging, test-driven-development và
verification-before-completion; EGM-lite cho lượt review độc lập. Hướng dẫn
NVIDIA Warp compile-time optimizer được dùng để tách biên dịch, load và chạy
kernel, không để suy diễn rằng tăng timeout đồng nghĩa sửa lỗi.

Người dùng đã trực tiếp yêu cầu sửa và chạy kiểm thử; đây là phạm vi được cho
phép của phiên làm việc, không phải yêu cầu xin phê duyệt mới.
