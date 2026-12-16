# Thực nghiệm MATD3 chống bão hòa trên world V420

Người dùng đã chọn tách nhánh và kiểm chứng regularizer trước tanh `1e-3`. Baseline hệ số 0 cùng checkpoint và log đối chứng được giữ nguyên. Đây là thay đổi loss trong một thực nghiệm riêng, chưa phải bằng chứng hội tụ.

Lệnh vào mới là `python scripts/v420_train_antisaturation.py --outer-steps 1000 --device cuda:0 --checkpoint-dir /duong/dan/run_moi --compress-logs --checkpoint-interval 150 --save-full-checkpoint`. Profile giữ E1024, B2048, replay yêu cầu 1M (cấp 1.000.448), UTD4, tau0.01, horizon1000, seed44, Actor150, Top20; chỉ thêm hệ số loss đã duyệt. Profile `scripts/v419_train_only_utd4.py` vẫn mặc định hệ số0.

Penalty bình phương raw logit của các đầu liên tục đang được học, lấy trung bình trên đầu học được và mẫu/agent còn sống. Loại mẫu không hợp lệ, UAV chết và RF cố định trước khi bình phương. Actor dùng tham số độc lập cộng trung bình theo từng agent, tránh chia hụt theo số đồng đội. Không regularize logits đích rời rạc. Delayed policy update và mask optimizer được giữ nguyên.

Log tách actor_rl_loss, actor_pre_tanh_penalty, actor_pre_tanh_regularization, raw XY abs mean/max và phần tanh có đạo hàm đúng bằng0 trong FP32. Các thống kê là trung bình trên những lần actor thực sự cập nhật trong cửa sổ log.

Full checkpoint, actor bank, Top20 và eval cùng ghi/kiểm tra hệ số. Resume khác hệ số phải bị từ chối trước khi thay model, optimizer hoặc lịch sử. Nạp chỉ trọng số cho inference/transfer là thao tác riêng.

World V420 và toàn bộ khóa tổ tiên giữ nguyên. Không thay reward, warmup, learning rate, kiến trúc hoặc ngân hàng seed để làm đẹp kết quả. Kết quả GPU, paired Val100 và giới hạn thực nghiệm sẽ được ghi vào báo cáo bằng chứng riêng sau khi đo xong.

Quyết định kiểm chứng tiếp: giữ phép tạo XY hiện tại và train ít nhất1.000 vector step. Không áp dụng radial-tanh mới. 150 bước đầu chưa đi hết một horizon; số đo Val100 hiện chỉ cho thấy hết đạo hàm tanh bằng0 trong probe, chưa cho thấy chất lượng tìm kiếm tốt hơn.

Kiểm chứng replay1M phát hiện CUDA resume giữ cache tạm của PyTorch khiến Warp thiếu bộ nhớ launch kernel. Cuối restore CUDA, mã giải phóng cache không còn dùng trên đúng thiết bị; không thay tensor sống hoặc RNG. Script `scripts/maintenance/verify_cuda_resume_v420.py --output /duong/dan/trong` kiểm tra hai thuật toán trên1.024world, replay1M và horizon1000 bằng chạy8 so với6 rồi resume8, gồm world, optimizer, RNG, replay hợp lệ và lịch sử cũ.
