# Thử nghiệm thưởng tái xác nhận V421

Chủ dự án chọn thử ngày 17/12/2026. Đây là tùy chọn `--ds-reward live_delta_v421`
trong `scripts/experiments/v421_hidden_norm_trials.py`; mặc định vẫn là `v420`.
Vật lý, DS fusion, ngưỡng 0.95, mạng và cách Actor tạo XY giữ nguyên.

Với C là số true target đang được GCS xác nhận, r2 mới là
`omega2 * (C[t] - C[t-1])`. Omega2 giữ giá trị hiện tại 10. Lần xác nhận đầu
vẫn nhận +10; mất xác nhận bị trừ 10; khôi phục nhận lại 10. Điều chỉnh không
cộng trùng khoản +10 đã trả bởi kernel V420. r1 nhận thức giữ nguyên quy tắc
chống nhận thưởng lặp của V420.

Khi C bắt đầu bằng 0, tổng r2 không chiết khấu là `10*C[T]`, tối đa 150
cho 15 mục tiêu. Với gamma trong [0,1], lợi tức r2 hữu hạn cũng không vượt
ngân sách xác nhận đầu 150; một mục tiêu bị mất rồi tái xác nhận không tạo
thêm ngân sách. Kiểm thử chu kỳ riêng từng mục tiêu với gamma 0, 0.5, 0.99, 1.
Đây là giới hạn của thành phần r2, không phải tuyên bố toàn bộ reward hết lỗ hổng.

Module gắn tường minh trước rollout, điều chỉnh reward trước khi adapter đọc
và trước auto-reset. Reset có mask chỉ xóa state của world được chọn. State
đã áp dụng theo bước chống gọi trùng. Checkpoint world chứa buffers và contract
gồm version, omega2, SHA-256 source; nạp thiếu/sai contract bị từ chối trước copy.

Các test dùng kernel DS thật đã tái hiện false negative rồi tái xác nhận, kiểm
tra tổng reward/components, chu kỳ thưởng, reset chọn lọc, lưu/nạp và lỗi cấp
phát. Vòng train/eval nhỏ trên CPU Warp 1.20.1 đã chạy để kiểm tra nối dây.
Chưa suy ra lợi ích học hay hội tụ từ các kiểm tra đó. Cần so sánh Val100 có
cùng seed trước khi đề nghị chọn reward này làm baseline; Test1000 chỉ dùng cho
policy được chọn theo validation.
