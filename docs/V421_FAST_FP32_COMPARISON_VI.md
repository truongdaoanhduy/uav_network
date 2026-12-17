# So sánh eval FP32 nhanh

Chủ dự án chọn phương án1: giữ4000 env/GPU, giữ Actor và world FP32 song song.
So sánh cùng actor/bank qua scripts/experiments/compare_eval_fp32_v421.py
--left a.json --right b.json --output comparison.json. Exit1 khi có khác biệt
nghiệp vụ, sai identity, missing episode/field hoặc sai số vượt ngân sách.

Seed/map và các trường nhiệm vụ, event, packet counter giữ exact. Chỉ5 trường
energy trong diagnostics có atol0.001J, rtol0; mọi sai khác kể cả trong ngưỡng
đều ghi numeric_differences. Trường khác mặc định exact, không có allclose chung.
Ngưỡng xuất phát từ ca CPU3tick đo chênh0.000244140625J, khoảng4 lần số đo.
Đây là ngân sách phát hiện bảo thủ, chưa chứng minh bound cho1000tick/GPU;
nếu sai khác vượt ngưỡng phải báo và điều tra, không tự tăng ngưỡng.

Trace cho thấy obs bước0 giống byte, Actor action lệch tới5.96e-8 ngay bước0,
tối đa8.94e-8 qua3tick; battery_comp sau đó lệch1.5259e-5. Không làm tròn log
để che state drift. PyTorch2.7 không bảo đảm batch/slice bitwise equality:
https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html

Không thay test byte-parity kernel inject với cùng input. Không thay RNG,
reward, vật lý, MLP hay mặc định4000. Comparison là công cụ kiểm chứng offline;
phải lưu comparison.json cùng bằng chứng khi đối chiếu hai lượt eval.

Bộ kiểm tra bắt buộc đủ metadata actor/bank/source, số episode, seed/map/case-id
và toàn bộ diagnostics baseline. Ba trường live-confirmation hook là tùy chọn.
Aggregate được tính lại từ episode records để kiểm tính nhất quán, rồi so sánh
cả aggregate và records giữa hai lượt. Khác biệt chunks/eval_batch_envs nằm
trong execution_differences; không gộp chúng vào khác biệt nhiệm vụ.

Report version2 và cách dùng đúng Actor40×100 giữa các backend được mô tả
trong docs/V421_CANONICAL_EVAL_NUMERICS_VI.md. Ngưỡng vẫn0,001J; lỗi số học
và khác biệt nhiệm vụ được tách riêng nhưng đều làm gate không đạt.
