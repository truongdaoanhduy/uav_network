# V398 — đối chứng tuần tự theo yêu cầu ngày 12/12/2026

## Phạm vi và thứ tự

Tiếp nối toàn bộ bằng chứng V397. Không chạy song song các thí nghiệm. CPU Sandbox trước; CUDA learner chỉ trên Clore hiện có. Bản gốc, mặc định learner và các bằng chứng thất bại đều được giữ.

1. Kiểm chứng công thức: nested tanh, bias của head, SOP từng chiều, radial gradient, IG đúng dấu loss và đường clamp; kiểm tra mask/target/warmup.
2. Canonical baseline mới với lịch minibatch cố định riêng, sau đó từng đối chứng: L2 nhỏ, deadzone, centering, observation normalization, return scaling, LayerNorm, activation, small head, critic warmup, learning rate, Adam epsilon, split trunk, SOP, soft bound và radial tanh, IG.
3. FastMATD3SimbaV2 baseline mới, sau đó head AdamW decay, row norm projection, projection có tính bias, warmup và small head, từng cái riêng.
4. Chỉ sau các đối chứng riêng mới thử tổ hợp đã mô tả; stress test phương pháp có dấu hiệu chỉ trì hoãn; thử online trên World thật cho ứng viên có ích.
5. Review độc lập sau khi mọi thí nghiệm đã dừng, đóng gói full source, kết quả và giới hạn.

## Quy ước so sánh

- Dữ liệu mặc định: replay Neighbor82 thật 64×8, SHA256 `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`.
- Seed learner 44, minibatch 128, 1000 critic updates, policy delay 2. Warmup phải báo riêng số actor updates.
- V398 dùng generator minibatch riêng để việc bỏ actor update không đổi dữ liệu lấy mẫu. Do đó phải dùng baseline V398, không thay số của baseline V397 vào bảng này.
- Normalizer offline được fit một lần theo thứ tự thời gian thực của replay rồi đóng băng. Không cập nhật discounted-return statistics trên minibatch xáo trộn. Raw replay và mask lấy từ raw observation giữ nguyên.
- Telemetry đo action thực, raw logits, Jacobian cả mapping, feature/head norms, entropy nhánh discrete. Số `sat99=0` do thiết kế chặn action không được hiểu là gradient còn tốt hoặc policy tốt hơn.
- Các adapter thử nghiệm nằm trong audit, từ chối checkpoint production. Không tuyên bố zero-sync cho harness đo; telemetry chỉ chuyển số ra host tại checkpoint.
- Mọi kết quả chỉ chứng minh trong budget/seed/dataset đã chạy, không chứng minh hội tụ hay optimality.

## Các khẳng định cần sửa trước khi thử

- `tanh(c*tanh(z/c))` có đạo hàm tích hai sech², không có cận dưới dương toàn cục theo z.
- Với head có bias, cận đúng là `|z_k| <= ||w_k||*||h|| + |b_k|`.
- SOP mean-absolute normalization khống chế trung bình, không bảo đảm từng chiều dưới ngưỡng sat99.
- C51 có support hữu hạn khống chế giá trị Q, không tự khống chế đạo hàm Q theo action.
- Radial tanh vẫn có radial derivative tiến về 0; tangential gain giảm như 1/r ở r lớn.
- IG là surrogate gradient, không phải đạo hàm thật của một mapping clipping. Port này giữ action hợp lệ qua clamp và ghi rõ khác biệt với critic nhận raw unbounded action của repo SOP-IG.

## Mở rộng thích ứng sau kết quả ngắn

Fast baseline CPU 1000 updates cũng sat99=0, nên các head remedies bằng 0 ở cùng budget chưa phân biệt được tác dụng dài hạn. GPU baseline 10000 cho 51,4648% sat99 và head norm 15,3191. Vì vậy tiếp tục tuần tự row cap 2,5, hệ số head decay mạnh nhất đã đề xuất (0,01), rồi cận có bias 2,5 tới cùng 10000 updates. Đây là đối chứng bổ sung để kiểm tra khả năng chỉ trì hoãn; không sweep mọi hyperparameter hoặc tăng ngân sách tùy kết quả mong muốn.

Hai lượt online CUDA 1000 updates đều sat99=0 nhưng return/coverage khác lớn, trong khi max cận head ở mốc đo đều dưới 2,5. Vì vậy thêm đúng một lượt lặp **Fast baseline, cùng seed 44 và cùng lệnh** để kiểm tra độ lặp lại, chạy sau khi lượt có cận kết thúc. Đây không phải một training seed độc lập mới hay một bằng chứng về ưu thế thống kê. Giữ cả kết quả bất lợi của bản có cận, không thay thế bằng lượt lặp thuận lợi hơn.
