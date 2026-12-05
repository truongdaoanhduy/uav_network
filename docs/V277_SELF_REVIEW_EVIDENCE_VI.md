# V277 SELF-REVIEW (không dùng subagent/reviewer độc lập)

**Phạm vi:** 553/353 Actor encoder, CPU learner, replay, evaluation; FoV/GCS không oracle; không chỉnh các kernel PHY/MAC/Safety hoặc kịch bản V275/V276 gốc. **53 PASS, 11 SKIP** trong 8 file test chọn lọc. `100x-solo-audit` cho ba gate thực tế (`git diff --check`, encoder tests, smoke learner) PASS trong lần chạy trước; sau đó có bổ sung tests/điều chỉnh hàm kích thước -> tiếp tục chạy suite chọn lọc trên cùng code.

## Những rủi ro được chủ động chất vấn

1. *Raw map bị sửa/xóa?* Không: chỉ tạo tensor đầu vào mới; raw 549 vẫn thuộc network. Test so sánh slice byte-for-byte và verify raw shape.
2. *GCS nhìn target thật không nhận gói?* Test trực tiếp target corner399 ngoài FoV: source ledger không sinh dữ liệu, GCS ledger không thay khi NO_SEND, GCS không TP/FP. Test packet nhận GCS đã có sẵn trong `test_v248_network_aoi_phy.py`.
3. *Policy communication heuristic bị lệch index?* Index 9 `alive`, index 10 `valid_gcs_route`, ba mask cuối vẫn nguyên; test exact equality; xem thêm hành động trong CPU smoke.
4. *Tập train 353 nhưng eval vẫn 553?* Đã thêm argument vào `evaluate_policy_heldout()`, smoke eval 1env×3steps PASS. Config ghi `actor_observation_mode` rõ trong output.
5. *MASAC hoặc BatchNorm MATD3 bị lỗi gradients?* Hai smoke E2×3steps với `learning_starts=2` đã có `learning_updates_executed=true` và PASS. **Không chứng minh học hiệu quả trong 20k episodes.**
6. *Khởi chạy historical V275 có bị đổi?* Default `full553`, các shell launcher V275 không sửa; branch thử tách biệt, scenario YAML không sửa.
7. *Các biến AoI và blackout bị thay đổi ngữ nghĩa?* Không: age map vẫn tính trong environment, chỉ loại khỏi actor tensor; blackout radio từ PHY, `own_radio` giữ nguyên. Không tự bật cơ chế Xue decay hay peer share.
8. *GPU parity, latency, replay compact thật?* **CHƯA KIỂM CHỨNG** CUDA; Sandbox hiện `torch.cuda.is_available()==False`. Các kết quả CPU không tương đương GPU E1024 hay dual T4.
9. *Hiểu nhầm MAC E2E ACK là xác nhận target?* Báo cáo phân biệt rõ. Để UAV được GCS gửi trạng thái nhận diện về, phải thiết kế thêm packet ứng dụng; không có trong V277.
10. *UavNetSim source chạy nguyên vẹn?* Không, adapter mô phỏng kiểu surrogate; chưa chạy comparative on-wire behavior giữa UavNetSim và Warp dưới cùng scenario.

## Chấp nhận/không chấp nhận

- **PASS tại CPU:** encode chính xác, no-oracle distant cell, GCS no DATA ⇒ no confirmation, PHY/AoI regressions có sẵn, train/eval smoke và real gradients.
- **OPEN:** đánh giá bão hòa Tanh/learning quality, multi-seed hội tụ, ảnh hưởng bỏ age+location, GPU parity, mạng vật lý theo dữ liệu đo, GCS semantic feedback.
- **Không tích hợp vào baseline production:** Không được dùng kết quả smoke làm căn cứ chọn 353 thay cho 553 khi viết paper.
