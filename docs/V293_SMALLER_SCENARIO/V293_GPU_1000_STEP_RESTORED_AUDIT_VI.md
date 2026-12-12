# V293 — Bằng chứng GPU đã phục hồi từ Vast về Sandbox (06/12/2026)

**Phạm vi:** MATD3 FP32, Actor 95D BatchNorm, 6 UAV, **15 target / 10 building / 3 blackout**, v_max 50 m/s, a_max 10 m/s², FOV 50 m, reward Zhang-inspired, Safety Shield OFF. Nhánh nguồn `experiment/v293-t15-b10-blackout3-zhang-matd3-20261206`, commit gốc `c444b7d`.

## Chứng cứ tính toàn vẹn

- GPU raw: `v293_gpu_e1024s1000.json`, SHA256 `00b00793d36e405ce805fd04ee1a78ed3a95c48dbb8e5e077464f9a74af99232` — xác minh khớp nguồn trên Vast.
- Bundle `v293_proof_gpu_1000_steps.tar.gz`, SHA256 `a473a6eb0509eab6836dcc6c7e9f94670b78bc8fc49220f6d3a00e73d70c1997`.
- `v293_gpu_e1024s1000.progress.jsonl`, `v293_gpu_e1024s1000.log`, `v293_gpu_e1024s100.json`, `v293_training1000_verified_summary.json` lưu cùng thư mục.
- Sau khi khôi phục Sandbox: pytest V292+V293 **11 passed, 4 skipped** (CUDA skipped do Sandbox CPU). Bài kiểm thử GPU có log riêng trên Vast từ lượt trước; báo cáo này chỉ dùng số test CPU được chạy lại sau khi khôi phục kết nối.

## Kết quả run thực tế

| Chỉ số | Kết quả |
|---|---:|
| GPU / số môi trường | RTX 3060 / 1.024 |
| Vector steps | 1.000 |
| True transitions | 1,024,000 |
| Learner updates | 3,988 |
| Episode train kết thúc | 5,120 |
| Episode train hết pin | 5,120 |
| Episode train hoàn thành 15 target | 0 |
| Episode length train trung bình | 183.13 bước |
| Lượt UAV-step bên trong building (endpoint occupancy) | 47,082 / 6,144,000 = 0.766% |
| Lượt UAV-step ngoài AoI (endpoint occupancy) | 5,339,719 / 6,144,000 = 86.91% |
| Chỉ số vi phạm cặp UAV | 673,062 |
| Tanh saturation cuối | 94.48% |
| Heldout episode | 32 |
| Heldout GCS delivery trung bình | 11.04% |
| Heldout team coverage trung bình | 25.79% |
| Heldout full15_success | 0% |
| Integration pass | True |
| Safety gate pass | False |

## Bối cảnh nghiên cứu và giới hạn

- Run 1.000 **vector steps** với nhiều môi trường song song và nhiều lần tự reset **không phải 20.000 episode training**; kết quả hội tụ còn chưa được chứng minh. Vì pin hết sau ~183 bước, horizon 1.000 không đồng nghĩa một episode bay được 1.000 bước.
- `building_entry` hiện là **số UAV-step có vị trí cuối nằm trong hình chữ nhật**, không phải số lần va chạm vật lý chính xác; kernel chưa kiểm tra swept line segment, có thể bỏ sót tình huống bay xuyên tường trong một bước.
- 50 m/s, FOV 50 m và phanh 10m/s²: không đủ khoảng cách cho UAV ở max-speed dừng an toàn bằng điều khiển phanh thuần túy; Safety Shield OFF, reward không tự chặn va chạm.
- GCS ở góc AoI, Actor tanh saturation 94.48%; tình trạng ngoài biên 86.91% vẫn rất cao. `outside_AoI` không có nghĩa đang trong blackout.
- Thử nghiệm V292→V293 đổi đồng thời **ba số lượng**; run 100 steps cùng seed ghi `building_entry` 14,773→7,942, không thể kết luận tăng khả năng tránh tường do học chính sách tốt hơn. Không có matched V292 1.000-step run nên không suy diễn causal ở thời gian dài.
- Chỉ số heldout return và delivery có tăng khi train từ 100 lên 1.000 vector steps, nhưng tỉ lệ hoàn thành toàn bộ 15 target vẫn 0; cần nhiều seeds và hành vi an toàn trước training dài.

**Trạng thái sao lưu:** bản raw, log, JSON và bundle đã được lưu tại Sandbox và được chuẩn bị để commit vào nhánh V293; thư mục `docs/V283_FULLFLOW_MATD3_EVIDENCE/` không liên quan, không được chỉnh sửa.
