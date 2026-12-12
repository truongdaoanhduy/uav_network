# Rà soát độc lập trước bàn giao — 11/12/2026

Một reviewer mới đã đọc source và bằng chứng theo lượt riêng, không chạy đồng thời với thí nghiệm. Review chỉ đọc; không chạy test hoặc sửa file. Kết luận: không tìm thấy blocker đối với cấu hình đã đo và việc bàn giao snapshot nghiên cứu này. Đây không phải chứng nhận toàn repository hoặc full CUDA World.

## Các điểm đã đối chiếu

- Hai tùy chọn MATD3 mặc định tắt; chuẩn hóa đặc trưng được áp dụng cho actor và target actor, giữ tên tham số, tác động lên đặc trưng dùng chung của cả continuous và discrete heads.
- L2 dùng logits thật trước tanh, mặt nạ alive/valid và RF được fixed rõ ràng; chỉ chạy ở bước cập nhật actor theo policy delay.
- `CanonicalMATD3FP32.load()` kiểm tra cấu hình trước khi thay đổi state; full-session loader kiểm tra cả hai tùy chọn trong experiment contract.
- Log cuối và JUnit cùng ghi 391 passed, 0 failures, 0 errors, 0 skips. Có log RED 4 failed / 387 passed và GREEN MAC 101 passed.
- Cả bốn thuật toán có smoke World CPU thật và kiểm tra split-resume. Tám bước Neighbor82 trước/sau sửa timing legacy khớp bit-exact.
- Ba seed offline 1.000 updates và chín lượt online CPU World/CUDA learner 288 updates hỗ trợ các con số báo cáo. Seed 45 có return giảm sau chuẩn hóa đặc trưng.

## Phát hiện còn mở: RF range bằng 0

`Neighbor82ActionAdapter` cho phép `power_cap_w == p_min_w`. Khi đó `power_scale == 0` khiến hành động RF vật lý là hằng số, nhưng `learned_cont_mask` vẫn coi RF chưa có explicit fixed override là chiều được học. Với L2 > 0, regularizer vẫn phạt các logits RF không còn ảnh hưởng tới hành động vật lý.

Đây là phát hiện từ static review, **chưa có RED/GREEN và chưa sửa**. Nó không ảnh hưởng các lượt đã đo với cap=.1 W và minimum=.025 W. Hướng kiểm chứng: tạo test cap==minimum, kiểm tra penalty/gradient của các RF axes; cân nhắc điều kiện `power_scale > 0` trong mask sau khi rà ảnh hưởng tới các thuật toán dùng chung adapter. Không đánh dấu đã đóng trước khi thử.

## Giới hạn loader

Chuẩn hóa đặc trưng cố ý giữ parameter keys. Vì vậy `load_state_dict()` trực tiếp không phát hiện được khác biệt kiến trúc này. Cần lưu config và dùng `CanonicalMATD3FP32.load()` hoặc `load_full_checkpoint()` để có guard. Không tuyên bố mọi cách nạp tensor đều được bảo vệ.

## Giới hạn thực nghiệm

0% saturation chỉ đúng tại các điểm đã lưu, trên các đầu ra continuous alive/valid/learned. Offline đo trên replay cố định; online đo trên minibatch replay tại điểm báo cáo. Không chứng minh mọi trạng thái đều không bão hòa, hội tụ hoặc cải thiện nhiệm vụ.

Bridge CPU/CUDA và compiler guard no-AVX vẫn là công cụ audit có opt-in. Guard cần cache riêng. Full CUDA World chưa PASS. Không blanket-stage audit khi commit: AGENTS.md cấm artifact mới như log, hình, dữ liệu và object compiler vào Git.
