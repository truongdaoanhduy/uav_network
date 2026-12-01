# V209 — MATD3 VANILLA, thử đổi actor-only LR và policy_delay (KHÔNG ĐỔI ALGORITHM)

**V208 kế thừa; source actor/critic MATD3 canonical và scenario V157 không sửa.** Tất cả phép thử có E1024, B2048, U4, seed44, FP32 highest, replay R262144 trên RTX3060 12 GB, train smoke 240 vector steps (452 optimizer updates), checkpoint actor step200 rồi **Val100 full 1000-step** trên đúng seed144044. D4 có 113 actor updates, D2 có 226. Cùng critic LR 3e-4, gradient actor và critic đo từ JSONL thật.

**Kết luận:** Cả 4 cấu hình đều không tạo full15_success tại step200; LR 1e-4 D2 chỉ cải thiện return +1.61 điểm nhưng vẫn 100% bão hòa. Delay4 với LR1e-4 giảm bão hòa còn 83.3%, Return Val100 *xấu hơn* baseline. Không thể kết luận phương án nào hiệu quả để hội tụ sau 20k chỉ từ smoke. Tiếp tục giữ baseline V208 original và báo cáo V209 hyperparam sweep riêng.

Source flags thử đúng `--v209-matd3-actor-lr 0.0001` (chỉ actor Adam param_groups; critic giữ 3e-4) và `--v209-matd3-policy-delay 4` (cập nhật cfg trước khi tạo learner; checkpoint ghi delay). Chỉ cho MATD3 canonical, fresh run, FP32, U4, constant schedule, không resume. Không thay đổi công thức loss, không có BN hay reg.

| Variant | pre-tanh step200 | saturation % | actor grad L2 step240 | Val100 return | delivery % | coverage % |
|---|---:|---:|---:|---:|---:|---:|
|control|7.0339|100.00|2.0543e-05|-159.7374|32.73|38.25|
|LR1e-4 D2|5.0177|100.00|0.00032349|-158.1315|33.07|38.25|
|LR5e-5 D2|3.5921|91.67|0.0042681|-173.5312|30.33|36.72|
|LR1e-4 D4|3.5720|83.33|0.0022249|-174.0756|30.40|36.74|
|LR3e-4 D4|6.8217|100.00|2.3928e-05|-159.8096|32.73|38.25|

**Confounders/giới hạn:** One seed, one checkpoint step200, chưa thử multi-seed hoặc train đầy đủ, kết quả không phải bài toán thống kê. Threshold `|a|>0.99` là chẩn đoán độ bão hòa, không đại diện Return. Safety shield effect chưa được cô lập. Bản V210 thử `pre_tanh_reg` (nếu có) là **modified algorithm** không thuộc baseline nguyên gốc.
