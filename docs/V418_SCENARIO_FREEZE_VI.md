# Kịch bản V418: phạm vi khóa và cách sử dụng

Snapshot này kế thừa V417. Khóa V417 được giữ nguyên từng byte; V418 có khóa và lịch sử thay đổi riêng. Trước/sau công việc thuật toán, chạy:

```bash
python scripts/maintenance/verify_scenario_lock_v418.py --check
python scripts/maintenance/verify_source_manifests.py --check
```

Không có lệnh tự tái niêm phong. Nếu thay đổi vật lý, reward hoặc giao thức đánh giá thì tạo phiên bản kịch bản mới.

## Hợp đồng đã được người dùng chốt

- MATD3/MASAC, seed 44, Neighbor82 91 chiều; 5 action liên tục XY + HELLO/DATA/ACK và 8 lựa chọn định tuyến.
- PHY giữ vị trí trong bước 1 giây. Tín hiệu mong muốn tại giải mã = công suất chụp lúc bắt đầu frame × gain tại giải mã. Nhiễu vẫn tích lũy theo thời gian. Blackout trong frame là hủy gói có hiệu lực đến cuối frame.
- Cho DATA/ACK của cùng radio chồng nhau như mã UavNetSim đã ghim. Đây là giới hạn mô hình đã chấp thuận; không tuyên bố một transceiver half-duplex vật lý hoàn hảo.
- Reward Zhang/C3 thuần. Không cộng phạt radio/retry ngoài hợp đồng; radio vẫn trừ pin và xuất KPI.
- Đánh giá chạy policy đủ horizon và dừng tại terminal của từng world. Không ép im lặng 12 bước cuối, không di chuyển tiếp sau terminal để làm chín TTL.
- Báo PDR tại cutoff và số packet chưa ngã ngũ. Chỉ báo matured PDR cho cohort thực sự đủ tuổi; thiếu dữ liệu lịch sử dùng null, không tự điền 0.
- Giữ MAX fusion, eta=0, không AoI reward, không shield, dự phòng năng lượng đủ bước, credit xác nhận một lần mỗi ô.
- Mặc định gộp ACK ứng dụng trùng src/dst/seq trong Neighbor82. Adapter baseline từ chối tắt cờ này. Những ablation cũ có override được ghi lại, không phải baseline hỗ trợ.

Các kích thước chính: 6 UAV + GCS; 15 target / 10 tòa nhà cao 110m / 3 vùng blackout; altitude 100m; vmax 40m/s, amax 8m/s²; dt=1s; horizon chuẩn 1000. Công suất mỗi RF head 0.025–0.1W.

## Những thay đổi quan trọng

Reset thực hiện dọn khóa trước khi xóa done bị alias. Observation lấy RF prior từ trạng thái mạng đã commit; dead action được mask. Categorical dùng -inf cho nhánh cấm và xử lý log-prob tránh 0×-inf. Liên thông stream có event đồng bộ hai chiều.

Đã loại toàn bộ 16 tham chiếu wp.ref[NetworkBuffersV67] còn lại, thay bằng nhóm descriptor mảng có tối đa 18 trường. Bằng chứng gồm tái hiện invalid local read, hai control ABI không lỗi, kiểm tra hồi quy CPU/CUDA và memcheck. Có trace trạng thái sau chuyển đổi; không suy ra parity từng byte trước/sau chỉ từ trace này.

Sửa custody ACK grace bị kéo dài bởi blackout; sửa nhận gói 10us trước DIFS; RX billing bao phủ tín hiệu giải mã được dưới ngưỡng CCA; sửa xuyên góc khi bắt đầu ở biên hình chữ nhật và từ chối scalar NaN/Inf.

## Nguồn và giới hạn

Paper Zhang được cung cấp là IEEE Transactions on Intelligent Vehicles 9(2), 2024, DOI 10.1109/TIV.2024.3352581; nhãn “Drones” trong kiểm toán là sai. Xue: DOI 10.3390/electronics15091875. UavNetSim được ghim tại c2703f24eb58cdb557a5f67ded5c7b0368a964ed.

Không thay MAX thành SUM, không thêm cooldown cảm biến hay thưởng refutation, không đổi mô hình A2A/GCS, không tự bật moving PHY. Những thay đổi đó làm đổi bài toán khoa học. Các chế độ legacy không được tái đưa vào baseline.

“Khóa” nghĩa là xác định phiên bản, hợp đồng và phát hiện drift; không phải bằng chứng không bao giờ có lỗi trong mọi tình huống. Kết quả chạy cuối, lỗi tái hiện, đề xuất bị bác bỏ và giới hạn kiểm chứng nằm trong báo cáo bàn giao V418 và log gốc. Hội tụ/chất lượng policy là công việc riêng.
