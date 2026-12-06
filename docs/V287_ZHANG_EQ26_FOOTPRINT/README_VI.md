# V287 — Zhang Eq. (26) + FOV giao footprint building hình chữ nhật

## 0. Phạm vi xác nhận

- Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles, vol. 9, no. 2, February 2024; https://doi.org/10.1109/TIV.2024.3352581
- Paper gốc: trang IEEE 3830 (mô hình môi trường/UAV), 3831 (Eq. 16), 3832 (ràng buộc), 3833 (Eq. 26–33), 3834 (kiến trúc DCDDPG), 3835–3837 (thí nghiệm).
- **Eq. (26) là định nghĩa observation của NFZ ĐÃ được nhận biết**: vị trí tương đối `u_i-z_k` và padding cố định cho NFZ chưa nhìn thấy. **Paper KHÔNG đưa phép thử phát hiện NFZ khi FOV chỉ giao biên, cũng không quy định bán kính FOV cụ thể.**
- V287 định nghĩa thêm **phát hiện khi vòng FOV chiếu bằng giao với footprint building**. Đây là **giả định kịch bản** cho 20 building hình chữ nhật thay vì vùng cấm hình tròn của Zhang, KHÔNG được trình bày là thuật toán cảm biến đã được Zhang chứng minh.
- Giả định còn mạnh: vừa thấy mép thì nhận dạng chính xác tâm building. Đây không phải cách mô phỏng camera/LiDAR có occlusion, không phải reconstruction từ point cloud.

## 1. Hợp đồng toán học/cảm biến

Với UAV `(u_x,u_y)`, building tâm `(b_x,b_y)`, nửa kích thước `(a,b)`:

```
qx = clamp(u_x, b_x-a, b_x+a)
qy = clamp(u_y, b_y-b, b_y+b)
d_footprint = hypot(u_x-qx, u_y-qy)
detected = (d_footprint <= R_fov)
```

V287 dùng `R_fov=50m`, do preset kịch bản `h=50m`, `sensor_fov_half_angle=45°`, `R=h*tan(45°)`. Đây **không phải** FOV được công bố trong Zhang (bán kính NFZ 50m trong paper cũng không phải bán kính FOV).

Khi detected, output `(u_x-b_x, u_y-b_y)/1000`. Tất cả detected được sắp xếp theo khoảng cách **tới tâm** từ gần đến xa (tie theo index), sau đó padding `(1,1)` cho đủ 20 slot. Mỗi UAV Actor: 55D nền + `20×2` = **95D**. No size, no visible flag, no building ID, no global obstacle map.

Ví dụ: building `(200,200)` kích thước 80×100 m, UAV `(110,200)`, FOV=50m: tâm cách 90m nhưng mép cách 50m => **detected**, output `(-0.09,0)`. V286 (center-only) không phát hiện. Collision vẫn dựa trên footprint thực và reward, không bật lại shield.

## 2. Đối chiếu với Zhang (đã kiểm tra mã và paper)

| Nội dung | Zhang (2024) | V287 hiện tại | Mức độ |
|---|---|---|---|
| Không gian 2D, UAV cùng độ cao | Có, fixed altitude | Có, 50 m | Giống nguyên lý |
| Action chuyển động | 2D force theo Eq.(1), m=1 | 2D force theo V283, m=1, v≤15m/s, a≤5m/s² | Gần, thông số riêng |
| Sensor target | Một cell dưới hình chiếu UAV tại một bước, trang 3830 Eq.(2) | Có thể cảm biến nhiều cell có tâm trong nadir FOV 50m, có 3D occlusion, Pd=.9 Pf=.1 | **Khác đáng kể** |
| DS belief | Mass `m(F),m(U)` cell hiện tại | 2D local DS mass cell hiện tại | Giống cấu trúc |
| DS fusion Eq.(16) | `max` số lần dương/âm giữa UAV | YAML `ds_fusion_mode: sum` | **Khác đáng kể** |
| NFZ/obstacle geometry | NFZ tròn, radius 50m | 20 building chữ nhật 70–120×80–140m, cao 110m | Mở rộng |
| NFZ detection predicate | Trình bày circular FOV nhưng không rõ giao biên/tâm | FOV giao footprint, giả định nhận biết tâm hoàn chỉnh | **Giả định mới** |
| Obstacle observation Eq.(26) | Relative center `u_i-z_k`, unseen padding | Relative center `u_i-z_k` /1000, padding `(1,1)` | Giống schema, mới chuẩn hóa/sắp thứ tự |
| Occlusion của obstacle-observation | Không mô tả | **Không kiểm tra** building che building; chỉ footprint distance | Hạn chế khoa học |
| Map geometry memory | Không chỉ rõ memory của NFZ | Chỉ nhìn hiện tại, khi ra FOV bị padding lại | Chưa có bản đồ obstacle tích lũy |
| Reward khám phá Eq.(27) | Δ tổng `m(U)` giảm | `exploration_reward_mode: first_visit` | **Khác đáng kể** |
| Target reward Eq.(28) | Qua ngưỡng `m(F)≥τ` từ dưới ngưỡng | Thưởng confirmed/delivered tại GCS với AoI, phạt FP, và reward khác | **Khác đáng kể** |
| Threshold τ | 0.95 thí nghiệm Zhang | `confirm_th: 0.90`, thêm `m(U)≤0.20` | Thông số/ràng buộc khác |
| Collision/no-fly reward Eq.(29)–(32) | Phạt vào NFZ, cặp UAV quá gần, out of AoI | V284 phạt vào building footprint, quá gần và out of AoI, ω3=30 ω4=20 | Giống mục đích, hình học và đếm khác |
| Safety Shield | Không mô tả dùng shield | OFF | Giống khuynh hướng penalty |
| Thuật toán | **DCDDPG** dùng centralized + local critic | MATD3 2 centralized Q và **learned communication** | **Không phải Zhang DCDDPG** |
| Mạng | Giả định fully connected, ít hạn chế | MAC/PHY, GCS (0,0), 7 blackout, packet loss/AoI/energy, communication decision | Mở rộng lớn |
| Bài test tham khảo | 4 UAV, 6 target, 2 NFZ, 10×10, T=50; có kịch bản khác 8 UAV | 6 UAV, 40 target, 20 building, 20×20, T=1000 | MDP khác |
| Replay và training | DCDDPG + Noise Net | FP32 MATD3 learned comm, replay và batch riêng | Mô hình/hyperparameters khác |

## 3. Những vấn đề còn tồn tại (sau đổi sensor)

1. **Cao / giả định vật lý:** FOV giao footprint không phải ray casting / 3D LoS. Với building cao 110m và UAV cao 50m, thấy mép không có nghĩa camera biết tâm chính xác; thậm chí building phía trước có thể che building phía sau. V287 không mô phỏng che khuất trong **sensor obstacle** (target sensor có 3D LoS riêng).
2. **Cao / rủi ro tránh va chạm:** Reward được tính sau khi UAV đã thực hiện bước chuyển động. Shield OFF nghĩa UAV có thể đi vào footprint, bị phạt nhưng không bị cản vật lý. Không có guarantee không collision; phải đo số collision trong long test.
3. **Cao / tính tương đương Zhang:** `first_visit` khác Eq.(27); thưởng GCS/delivery không giống Eq.(28); fusion `sum` khác Eq.(16); không được viết rằng toàn bộ reward và DS fusion giống gốc.
4. **Cao / thông tin thiếu so với NFZ của Zhang:** Trong Zhang, vùng cấm hình tròn có bán kính cố định 50m, còn building chữ nhật hiện có chiều rộng/dài ngẫu nhiên. Actor V287 chỉ biết tâm, không biết kích thước chính xác của building nên không thể suy ra ranh giới an toàn từ một lần phát hiện; reward phạt chỉ cung cấp phản hồi sau khi đã di chuyển. Không được khẳng định việc biết tâm là đủ để tránh building kích thước biến đổi.
5. **Trung bình / giới hạn mô hình:** Một phần mép được phát hiện dẫn tới chính xác tâm; có thể khiến Actor được lợi hơn cảm biến thực, phụ thuộc giả định phân loại vật cản hoàn hảo. V287 được xem là `abstract semantic recognition`, không phải camera-only.
6. **Trung bình / temporal:** Không lưu lịch sử obstacle riêng; object rời FOV trở về padding. Trong Zhang, Eq.(26) cũng chỉ mô tả những NFZ hiện thấy, không chỉ rõ bộ nhớ.
7. **Trung bình / hiệu suất:** Warp sensor V287 thực hiện scan tối đa 20 building cho mỗi slot detection, O(20²×6×envs) trường hợp xấu. Kiểm tra benchmark env1024 khi có GPU.
8. **Chưa chứng minh:** 8-step smoke hoặc unit tests không chứng minh policy hội tụ, tanh saturation đã hết, tránh va chạm an toàn, hoặc thành tích hơn V285/286. Chỉ kiểm chứng input/output và khả năng chạy.

## 4. Khác biệt có chủ ý, không tự sửa

Không đổi số UAV/target/building/blackout, scenario YAML, pin, MAC/PHY, DS rules, reward, mission physics. Giữ V285/V286 để ablation. Không đánh đồng 20 building với 2 NFZ tròn của Zhang. V287 sử dụng tên checkpoint mới để không tải nhầm policy V286 95D giống kích thước nhưng khác ý nghĩa cảm biến.

## 5. Cách chạy

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v287_zhang_eq26_footprint \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 8 --steps 8 --horizon 20 \
  --batch-size 16 --learning-starts 16 --replay-capacity 128 \
  --updates-per-step 1 --seed 44 --eval-episodes 3 --eval-seed 55 \
  --output /tmp/v287_gpu_e8s8.json
```

Test: `PYTHONPATH=research/zhang_xue/src:. python -m pytest -q tests/test_v287_zhang_eq26_footprint.py tests/test_v286_zhang_eq26_obstacles.py tests/test_v285_zhang_building_fov.py`.

## 6. Bằng chứng GPU thực tế ngày 2026-12-06 (RTX 3060)

**Bộ kiểm tra:** Sandbox 37 passed / 7 skipped vì không có CUDA; Vast CUDA **10/10 passed** trên toàn bộ V287 targeted tests, gồm so sánh Warp CUDA với NumPy geometry oracle. 100x-solo-audit critical/warp: 4 gate PASS, **self-review cùng AI**, không phải independent audit.

**MATD3 GPU smoke:** `v287_footprint_gpu_e8s8.json` ghi 8 env × 8 vector steps, 7 updates, 3 held-out episodes, input95D, `integration_pass=true`, `DISABLED_ZHANG_REWARD_PENALTY`, `CONVERGENCE_AND_MISSION_SUCCESS_UNPROVEN`.

**MATD3 1,024 env GPU:** `v287_footprint_gpu_e1024s5.json` ghi 1,024 env × 5 vector steps, 5 updates, FP32 và không phát sinh lỗi tích hợp hoặc overflow. Đây không phải full-horizon training (horizon=20 chỉ trong smoke, YAML chuẩn horizon=1000).

**Kiểm thử biên có kiểm soát (không phải natural mission):** `v287_footprint_edge_1024.json` đặt riêng UAV số 0 ở vị trí 49,9m ngoài mép trái rectangle số 0 trên 1.024 random environments, tâm rectangle vẫn nằm ngoài FOV 50m. V287 phát hiện cạnh trong **1.024/1.024** trường hợp; V286 center-only không nhận biết rectangle này. Tổng *lượt nhận dạng* (6 UAV / 1024 scene) V286=90, V287=1453, thêm 1363. Không diễn giải thành 1363 building duy nhất hoặc cải thiện mission success.

**Kiểm thử spawn bình thường:** `v287_footprint_detection_1024.json` cho biết cả hai cảm biến thấy 0 building ngay tại spawn GCS quarter-disk trên 1.024 scene seed44. Đây không chứng minh một policy khám phá sẽ nhìn thấy building sau khi bay. Việc spawn xa building và chỉ chạy 5/8 vector steps là hạn chế rõ của smoke.

**Cảnh báo an toàn chưa đạt:** Trong `v287_footprint_gpu_e1024s5.json`, V284 penalty logger ghi 7.680 `pair_agent_violations`, 73 `outside_AoI`, 0 `building_entry` trên 1.024×5 bước (vi phạm có thể lặp nhiều tick/pair, không phải số lần tai nạn độc lập). 8×8 smoke ghi 194 `pair_agent_violations`, 10 `outside_AoI`. Vì không bật shield nên vẫn có các hành động không an toàn. Đây là **rủi ro đã quan sát**, chứ không phải kết quả tránh va chạm đạt yêu cầu. `episodes_ended_total=0` trong 5–8 bước không chứng minh an toàn hoặc hội tụ.

**Chưa đo:** Hàng nghìn/hàng chục nghìn episode hội tụ; xác suất tấn công building dưới policy được huấn luyện, tanh saturation, tác động thực nghiệm giữa V285/286/287 khi cùng budget; độ trễ sensor 1.024 env ổn định theo nhiều bước; sensor occlusion vật cản; recall sau khi rời FOV.
