# W&B: gửi bù sau lỗi SDK tạm thời

Sau lỗi `run.log()`, giữ handle SDK hiện có và offset chưa được xác nhận.
Trước điểm mới, đọc lại các scalar còn thiếu theo thứ tự từ journal cục bộ;
dừng lượt gửi bù ngay nếu lại lỗi. Không cho điểm mới vượt qua backlog.
Close thử gửi bù lần cuối; `finish()` trả về không làm mất trạng thái pending
khi còn điểm chưa gửi. Lỗi summary Test giữ `test_published=False` để thử lại.

Outbox giữ cả scalar null (ví dụ PDR chưa có cohort hợp lệ), phân biệt phase
và step, không thêm trùng cùng phase/step khi SDK chưa khởi tạo được. Test
scalar có journal để khôi phục sau restart. SDK object như histogram được giữ
nguyên trong bộ nhớ cho lần retry còn sống; sau crash cần dựng lại từ nguồn
Test1000 gốc. Không mã hóa hoặc suy đoán histogram từ một aggregate.

Đây là ngữ nghĩa at-least-once ở biên SDK. Nếu server đã nhận nhưng client
ném lỗi trước acknowledgement, retry có thể tạo hai dòng cùng phase/step.
Không tuyên bố exactly-once hoặc coi SDK acceptance là bằng chứng server đã
lưu bền. Các ca lỗi mạng/summary dùng fake SDK có điều khiển; ca online bình
thường của dự án được đọc lại từ server trong hồ sơ riêng.

Nếu `wandb.init()` thất bại và không có handle SDK, điểm vẫn được giữ cục bộ.
Bản này không tự tạo lại phiên xác thực hoặc chuyển project/team; restart
reporter sau khi khôi phục kết nối vẫn dùng protocol resume hiện có.
