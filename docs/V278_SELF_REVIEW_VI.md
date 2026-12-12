# V278 SELF-REVIEW (một AI, không dùng reviewer độc lập)

Scope: bổ sung **script phân tích**, không sửa simulator, actor/critic algorithm, scenario YAML, PHY, MAC, reward, GCS hoặc V276/V277 source. 3 seed ×64 env / FoV+pooling và pilot điều khiển A* vs direct, FP32 replay/model metrics. Các kiểm thử logic nhỏ và suite 57 PASS / 11 SKIP trên CPU được thực hiện thực tế.

**Các nghi vấn và cách kiểm tra:**

1. Ground-truth target là `uint8`, phép `coarse_target - 1` lúc đầu gây underflow 2^64. Phát hiện qua output sai, sửa bằng `.astype(np.int32)` trước khi trừ, chạy lại cả 3 seed; thêm unit test `test_target_pool_alias_counter_cast_prevents_uint8_underflow`.
2. Rectangle V234 encode chiều dài bằng giá trị **âm**: đúng. Hàm `rects_from_world` assert 5 cột và `row[3]<0`; dùng hình học generated scene thật, không dùng 5 rectangle placeholder.
3. A* 8-neighbor có thể cắt góc tòa nhà: mỗi cạnh kiểm tra Liang–Barsky AABB với margin7m. Unit test buộc path quanh building không cắt rectangle. **Chưa chứng minh mọi waypoint trong native rollout là tối ưu**, và 44/192 map không có route theo graph: tính toán chỉ dùng 148 paired.
4. Sensor không có full-map oracle: bộ dò đếm only evidence `ledger_gen[e,u,u,cid]>=0` sau `world.step` với NO_SEND; GCS ledger không sinh DATA, GCS vẫn zero ở tick1/5/25. Có thêm test V277 về target ngoài FoV.
5. Chỉ số 10.184 known cells/25 bước là với 6 hướng bay cố định; không phải hành vi Actor đã học hoặc bao phủ 1000 bước. Kết luận 'không nhìn toàn map' đúng phạm vi này.
6. 6.088 target-cell aliases tính offline bằng ground truth để đánh giá độ phân giải: không đồng nghĩa bỏ sót target ở GCS. GCS native DS grid vẫn 400 cells.
7. A* privileged map prior chỉ là cận trên khả năng lập kế hoạch: không đưa building map vào Actor, không nói UAV tự quan sát được vật cản. A* giảm shield interventions nhưng final goal distance trung bình kém hơn trực tiếp nên **không được ghi A* chiến thắng**.
8. `compact_bytes` là FP32 memory estimate R524288,E1024,final_capacity65536, không phải `max_memory_allocated` peak. Tổng param bao gồm online+target, không tính Adam moments hoặc runtime activations.
9. 353 vs 553 chỉ thay features mà policy input và joint critic size, không đại diện cho 2 chính sách cùng weight; không có đủ multi-seed training để kết luận 353 tốt hơn hoặc tệ hơn.
10. CPU Suite PASS không tương đương GPU E1024. Thử nghiệm trên Vast sẽ ghi log riêng và công khai lỗi Warp version nếu có; không gán thành PASS cho đến khi observed complete result.

**Result:** Source freezes untouched; CPU analytical claims supported and reproducible. **Open:** large GPU training, multi-seed heldout generalization, target-confirmed GCS feedback packet, map-prior protocol for obstacles.


## GPU pilot final tự đánh giá

- Thực chạy 8 kết quả: 2 thuật toán (MASAC, MATD3 Hidden-BN) × 2 training seeds (44,45) × 2 input dims (553,353), đánh giá 8 episode đầy đủ H1000 mỗi kết quả, 353 learner updates/kết quả.
- Đây là pilot ngắn, không đủ để tuyên bố hội tụ hoặc chọn neural input; đặc biệt MASAC seed44 353 tốt hơn nhưng MASAC seed45 **553 tốt hơn**. Hai seed MATD3 nghiêng về 353, nhưng BN variant làm khác canonical vanilla.
- Không có lỗi safety tại eval8 cho mọi phiên bản; không hoàn thành hết 40 target tại bất kỳ eval run. GCS/comm/physics giữ nguyên, `enable_peer_dissemination=false` nên không tuyên bố có học peer evidence dissemination.
- Không chỉnh sửa repo gốc V276 và worktree V277; chỉ V278 chứa scripts và dữ liệu. Report `docs/V278_OBSERVATION_FOV_OBSTACLE_EXPERIMENTS_VI.md` bảo lưu mọi kết luận có phạm vi cụ thể.
