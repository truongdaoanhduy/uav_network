# V268 — Kiểm toán khả năng tiếp cận 40 targets với UAV h=50m, building h=110m

**Phạm vi:** source và YAML của V267, không sửa môi trường, thuật toán MATD3/MASAC, Pd/Pf, DS, 20 buildings, 7 blackouts, horizon1200, mạng hoặc safety shield. Chỉ thêm hai công cụ kiểm toán và các test. Đây là *bằng chứng khả thi có giới hạn*, không phải khả năng học của policy.

## 1. Điều kiện kiểm toán

- Map 1000×1000m; 20 rectangles cao110m, UAV độ cao cố định50m nên **không bay vượt mái nhà**; phải né footprint XY và sensing LoS.
- 6 UAV spawn ngẫu nhiên trong quarter-disk bán kính150m quanh GCS(0,0,0); 40 static targets nằm ngoài buildings và cách GCS≥201m; targets có thể ở blackout.
- Camera nadir góc nửa FoV45°, bán kính50m; Pd0.9/Pf0.1, DS mf/me0.8, không AoI discount.
- Shield GPU đảm bảo UAV–UAV 50m, building footprint +2m, tăng khoảng lùi dựa vận tốc. Phép quét offline chạy với khoảng đệm riêng 2/15/25m nhằm phân biệt hình học vật lý với việc chạy nhanh mà vẫn phanh an toàn.

## 2. Quét reachability trên 256 bản đồ (CPU Warp reset, seed44)

Script `scripts/audits/v268_target_reachability.py` tạo lưới 10m (99×99 cell centers), 4-connected (bảo thủ, không cắt chéo góc), che kín building hình chữ nhật mở rộng thêm clearance2/15/25m. Với mỗi target, tìm vantage point trong bán kính FoV50m có đoạn nhìn từ h50 xuống cell center không giao building110m; kiểm tra vantage nằm trong cùng thành phần liên thông với ít nhất một trong sáu điểm launch. `target_los_vantages` dùng ngưỡng 49.99m bảo thủ để tránh biên FP.

| Clearance với building | Số target reachable trên lưới | Maps đạt 40/40 | No visible vantage | Disconnected after visibility |
|---|---:|---:|---:|---:|
| 2m | **10.240 / 10.240 (100%)** | **256/256** | 0 | 0 |
| 15m | **10.222 / 10.240 (99,824%)** | 239/256 | 14 | 4 |
| 25m | **9.943 / 10.240 (97,100%)** | 105/256 | 184 | 113 |

=> Ở clearance 2m, **không tìm thấy target bất khả tiếp cận về mặt hình học trên lưới** trong 256 map seed44. Điều này KHÔNG phải chứng minh liên tục cho mọi random seed, KHÔNG tính thời gian động lực học/collision giữa UAV và KHÔNG khẳng định policy hoàn thành40/40.

## 3. Bay tuyến oracle trên CUDA, so sánh giao bằng chứng

Script `scripts/audits/v268_oracle_route_gpu.py` **được phép biết ground truth** để chia 40 targets thành 6 khu, A* trên lưới10m có clearance15m, tránh corner cutting, nối waypoint theo segment-trực-tiếp không cắt building, đứng10 ticks ở target vantage để lấy evidence. Bộ điều khiển ra 2 XY actions đúng schema V267, giới hạn tốc độ mong muốn 7m/s, sử dụng **chính safety shield/PHY/MAC/sensing/DS** trên Warp RTX3060 12GB. Không phải learned MATD3, không phải fair baseline, không được dùng làm kết quả hiệu năng thuật toán.

- GPU: RTX3060 12GiB, Warp1.18, seed44, **16 worlds ×6 UAV ×1200 steps**.
- Plan trên cả hai thí nghiệm: **640/640 target có waypoint dự kiến**, zero planning failures; đường khảo sát tổng trung bình khoảng1.276m/UAV ở bản không quay về; biến thể quay về khoảng2.052m/UAV (đường dài hơn).
- Hai biến thể chỉ khác giai đoạn **sau khi một UAV hoàn tất tập mục tiêu của nó**: ở lại điểm cuối vs quay về vị trí spawn gần GCS để giao bằng chứng. Vì UAV khác còn di chuyển, các quỹ đạo về có thể gây kẹt; đây không phải tối ưu MAPF.

| 16 worlds, 1200 steps | Không quay về | Thêm quay về gần GCS |
|---|---:|---:|
| Target cell có local accepted sample | 638/640 (39.875/map) | 638/640 (39.875/map) |
| Local DS xác nhận cuối | Chưa instrument ở run đối chứng cũ | 638/640 |
| GCS confirmed true target | **416/640 (26/map)** | **638/640 (39.875/map)** |
| Bản đồ GCS đạt 40/40 | 0/16 | **14/16** |
| failed, geometry_error, network overflow | 0 | 0 |
| Số UAV hoàn tất mọi waypoint (kể cả quay về) | 92/96 | 53/96 (một số quay về bị kẹt, nhưng vẫn giao bằng chứng) |

**Tại tick600** của bài quay về, 638/640 targets đã được camera lấy mẫu, local DS đủ confirm, GCS nhận đúng lượng bằng chứng để confirm638/640. Số GCS không tăng sau tick600. **Đây là bằng chứng khả năng giao bằng chứng tùy thuộc mobility/link availability**: khi các UAV kết thúc xa GCS và đứng yên, GCS plateau ở26/40; quay lại gần GCS cải thiện đến39.875/40. Không có bằng chứng cần thay DS/Pd/Pf để giải thích khoảng cách này.

## 4. Phân tích 2 mục tiêu bị bỏ sót (không phải do nằm trong building)

Tái lập trên GPU 16 worlds seed44, biến thể quay về 600 steps, `outputs/v268_reachability_evidence/v268_oracle_return_diag_16x600.json`:

- **World index 10, target cell167**, tâm (375m,425m), chưa được lấy mẫu. UAV0 tại (216.59,349.13), UAV1 tại (173.91,323.01); cách nhau **~50.04m**, sát mức tối thiểu 50m; hai agent còn waypoint chưa tới.
- **World index 12, target cell111**, tâm (575m,275m), chưa được lấy mẫu. UAV0 tại (366.19,127.53), UAV1 tại (412.14,147.38); cách nhau **~50.05m**, sát mức tối thiểu 50m; còn waypoint chưa tới.
- Audit hình học độc lập xác nhận cả hai target **reachable ở clearance 2m và 15m**. **6/96 UAV** còn waypoint khảo sát chưa xong ở tick600, dù pin còn hơn 110kJ cho bốn UAV bị kẹt trên hai bản đồ trên. Kết luận: có dấu hiệu **kẹt lẫn nhau/multi-agent deadlock của bộ lập kế hoạch độc lập A* cộng safety shield**, không phải target không có đường tiếp cận. Chưa chứng minh deadlock là bug kernel; shield bảo vệ separation đúng theo mục tiêu.

**Không được “fix” bằng giảm building từ110m hoặc giảm safe_distance50m**. Để xác nhận các trường hợp còn thiếu, nên thử oracle MAPF có reservation theo thời gian / thứ tự ưu tiên/yield trong đoạn đường hẹp, hoặc policy được train; mỗi ablation phải giữ cùng map/seed và bằng chứng thiết bị.

## 5. Kết luận và giới hạn

- **Có bằng chứng 40/40 target reachable theo hình học tại 2m clearance trong 256 random maps**, nhưng không khẳng định hoàn thành được 40/40 trong 1200s với mọi policy.
- **Có thực nghiệm bay trên GPU với 14/16 maps đạt 40/40 xác nhận GCS** khi UAV quay về gần GCS; 2 map còn thiếu do tương tác đường bay, không phải target nằm trong building.
- **Building 110m vẫn có thể giữ**, nhưng các chỉ số NLOS/PDR còn cần hiệu chuẩn; không dùng kịch bản đơn giản hơn để che tác động RF.
- Phần tối ưu MATD3 20K, 553d obs, sensor camera empirical Pd/Pf, packet route QoS, learned-policy success, Kaggle T4×2 vẫn **chưa được xác thực** trong đợt này.
- Đây là **self-review của cùng một AI** kèm unit tests và GPU runtime thật, không có subagent/reviewer độc lập.

## 6. Cách chạy lại / bằng chứng

```bash
# Sandbox CPU (Python có numpy/warp; SciPy tùy chọn để tăng tốc)
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v268_target_reachability.py --envs 256 --seed 44 --device cpu

# Vast (Python có numpy/warp/CUDA), không cần scipy để chạy oracle
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v268_oracle_route_gpu.py --envs 16 --seed 44 --steps 1200 --device cuda:0 --output oracle_no_return.json
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v268_oracle_route_gpu.py --envs 16 --seed 44 --steps 1200 --device cuda:0 --return-home --output oracle_return.json
```

Evidence artifacts lưu **ngoài tracked Git** tại `outputs/v268_reachability_evidence/`: CPU geometry log và 3 cặp GPU JSON/log, bao gồm diagnostic world10/world12. Thí nghiệm **không** sửa các kịch bản gốc hay learner.

```bash
# Xác thực lại các JSON GPU đã chép về Sandbox; raw results không được commit.
python scripts/audits/v268_verify_evidence.py --evidence-dir outputs/v268_reachability_evidence
```
