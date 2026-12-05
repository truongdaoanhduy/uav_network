# V264: Kiểm toán nguồn khoa học, geometry, PHY/MAC, Safety Shield, và replay

Trạng thái: Bản nghiên cứu kỹ thuật trên branch audit/v264-scenario-deep-review-20261205, phát triển từ main V263 commit 91961f026be27456adb0afb14d5abc33338ca922. Không tự động cập nhật main. Kết quả PASS chỉ có giá trị trong phạm vi test đã chạy; không thể chứng minh tuyệt đối không còn lỗi.

## 1. Kịch bản chốt, kiểm tra từ YAML V254 và GPU runtime

| Thành phần | Cấu hình thực tế |
|---|---|
| Map | 1000 x 1000 m, DS grid 20 x 20 (50m/cell), GCS ở (0,0,0) |
| UAV | 6, bay ở 100m, spawn trong quarter-disk bán kính 150m gần GCS, cách nhau hơn 50m |
| Targets | 40 static, tại 40 ô hợp lệ duy nhất, tâm ô cách GCS ít nhất 201m, không nằm trong building |
| Buildings | 20 AABB không giao nhau, rộng 70-120m, dài 80-140m, cao 110m |
| Blackouts | 7 vòng tròn không giao nhau, bán kính 100-140m; tâm lưu chỉ số ô 20x20, bán kính là mét |
| Horizon | 1200 environment steps cho mỗi episode, dt 1s |
| Motion | vmax 15m/s, accel 5m/s², shield safe distance 50m, 66-candidate fail-closed |
| Sensor/DS | Bernoulli Pd=0.90 và Pf=0.10, threshold m(target)>=0.90 và uncertainty<=0.20 |
| Network | UavNetSim-inspired CSMA/CA, CWmin31, TX 0.1W, noise approx 4.3896e-13 W, GCS HELLO_DV |
| RF model | rooftop_knife_edge (đơn giản hóa trên max roof diffraction loss), không phải full ray tracer |
| Network policy | Tắt peer application dissemination và data mule, không tắt HELLO_DV và GCS relay |
| Energy | 220000 J, rotary-wing propulsion model, full-tick energy preflight |
| Training goal | V263: >=20000 completed episodes; 1024 env, batch 2048, tối đa 1200 steps/episode |

Quan trọng: builder mã hóa bề rộng X bằng halfwidth dương và nửa chiều dài Y âm để đánh dấu rectangle; không phải chiều dài vật lý âm. Blackout XY nằm ở GRID indices nên phải chuyển (index+0.5)*50m. Targets CÓ THỂ nằm trong blackout; cấm chúng nằm trong building, không đánh đồng blackout với no-fly zone.

Blackout PHY trên code hiện hành cắt một link nếu một trong hai radio đầu cuối nằm bên trong vùng tròn; đường truyền xuyên qua một vùng blackout nhưng hai đầu ở ngoài không tự bị cắt. Đây là chọn lựa mô phỏng node-local outage, không phải vật cản điện từ chặn mọi tia.

### Một sai khác quan trọng với yêu cầu cũ về không chồng lấn

Code V254 hiện hành **chỉ cấm overlap trong cùng nhóm** building-building và blackout-blackout; ngoài ra target-building bị cấm. **Không cấm** target-blackout hoặc building-blackout. Hai loại giao nhau này có mặt phổ biến, không phải lỗi do đọc buffer.

Đo độc lập bằng reset GPUWorldV80 CPU, 128 môi trường mỗi seed:

| Seed | Targets nằm trong ít nhất một blackout (trên 5120 targets) | Cặp building-blackout giao nhau | Bản đồ có ít nhất một giao nhau của mỗi loại |
|---|---:|---:|---:|
| 44 | 1705 | 2202 | 128/128 |
| 45 | 1589 | 2198 | 128/128 |
| 11224 | 1653 | 2179 | 128/128 |

Vì blackout là **mất liên lạc theo vùng**, target bên trong blackout và blackout phủ trên building có thể là *một lựa chọn môi trường có ý nghĩa*. Nhưng nếu ràng buộc người dùng thực sự đòi **mọi loại đối tượng không giao nhau**, kịch bản hiện tại KHÔNG thỏa. Không tự động thay đổi vì cấm giao nhau liên loại làm đổi phân phối geometry và có thể khiến bài toán placement 20 buildings + 7 circles khó/không khả thi; phải thiết kế lại và so sánh tái lập trước.

## 2. Root causes thực sự được tái hiện (test RED trước khi FIX)

NET-1: mac_v67.py Warp / communication/delivery.py CPU HELLO routing giữ một route cũ qua cùng next-hop khi HELLO mới báo path có hop count vượt max_hops. Bài test tái hiện route 2-hop cũ, peer quảng bá 6 hops, receiver cần 7 hops > max6; code giữ route đến khi hết TTL (RED). Vá: route qua chính peer đang quảng bá tuyến không hợp lệ phải bị thu hồi lập tức; route qua peer khác giữ nguyên. Kịch bản V254 thực sự dùng HELLO_DV.

NET-2: mac_v67.py Warp / communication/delivery.py CPU nhận E2E ACK với sequence trùng pending DATA nhưng ACK src khác DATA dst; mã cũ xóa pending và cập nhật ack_origin_gen (RED). Vá: ngoài sequence còn phải so khớp ACK source với pending destination để giải phóng custody.

REPLAY-1: V252 energy preflight có thể nghỉ UAV bằng battery=0 giữa observation trước và lệnh motor; replay_v84.py dùng old observation alive=1 để đếm khác biệt nominal-safe thành shield_cost. Trường hợp test giả lập xe có nominal (5,0)m/s, safe (0,0), battery=0 bị tính sai 1/9. Vá: chỉ khi bật full-step energy preflight, loại UAV battery cuối step <=0 khỏi geometric correction; khi preflight tắt, giữ cost cho trường hợp UAV thực sự di chuyển rồi hết pin. Đã kiểm tra reserve full step ~219.427J, max thực tế theo steady-energy+1s RF ~184.49J (margin ~34.94J). UAV còn pin vẫn bị tính đúng. Mode raw đang dùng ở V255 không bị trừ reward, nhưng shield_cost_mean bị sai; các mode raw_penalized/dual cũng bị ảnh hưởng reward hoặc extra tuple.

Test có thể tái lập: tests/test_v264_hello_dv_route_and_ack.py, tests/test_v264_cpu_network_parity.py, tests/test_v264_retired_uav_replay.py. Kiểm tra kịch bản rooftop mới: tests/test_v264_rooftop_scene_invariants.py. Old replay unit-test fixture được bổ sung battery hợp lệ.

## 3. Kiểm tra execution thực tế

GPU Vast RTX 3060 12GB, NVIDIA Warp 1.18, code V254/V263:
- 512 env, seed44, 120 steps: 61440 transitions, 512 unique geometries, 0 failed/overflow.
- 512 env, seed44, 1200 steps: 614400 transitions, 512 episodes hoàn thành, 0 failed/overflow.
- 512 env, seed45, 1200 steps: 614400 transitions, 512 episodes hoàn thành, 0 failed/overflow.
- 512 env, seed11224, 1220 steps: 624640 transitions, 512 episodes hoàn thành ở 1200 rồi auto-reset chạy 20 steps mới, 0 failed/overflow.
- GPU patch NET-1/NET-2: 4/4 targeted tests PASS trên commit 7eae7eef088bc732f38aa534ea5600e30d9543fa; GPU 512 x 1200 hai seed cũng PASS trên cùng commit.
- CPU regression active + MAC: 242 passed, 62 skipped, 7 subtests passed khi mới áp dụng NET-1/NET-2. Sau bổ sung CPU parity, replay preflight guard và kiểm tra rooftop, regression cuối: 259 passed, 62 skipped, 7 subtests passed.
- Replay + energy targeted CPU: 27 passed, 1 skipped sau vá và cập nhật fixture. Review phản biện phát hiện phải phân biệt preflight on/off; thêm test RED→GREEN cho profile legacy không bật preflight.
- CPU network reference được kiểm tra độc lập sau GPU patch: 2 tests RED trên cả stale-route và cross-destination ACK, sau khi vá 9 passed/3 skipped ở nhóm CPU/Warp.

GPU logs ngoài Git ở /workspace/v264_stress_512_s44_h1200.log, /workspace/v264_stress_512_s45_h1200.log, /workspace/v264_stress_512_seed11224_reset.log và /workspace/v264_PATCHED_seed44_512_h1200.log, /workspace/v264_PATCHED_seed45_512_h1200.log. Những log sau cùng chỉ được coi là bằng chứng code đã vá khi đối chiếu commit và kết quả thực.

Các stress tests dùng random XY action để soi geometry/PHY/MAC/safety. KHÔNG chứng minh MATD3 hội tụ hoặc chạy đủ 20000 episodes. 3 subagent đã đánh giá bản sao mã nguồn có đánh số dòng; mọi kết luận lỗi đều phải tái hiện bằng test, không lấy ý kiến AI làm bằng chứng.

## 4. Provenance — đã mở bài gốc hoặc mã nguồn, không tin snippet

| Thành phần | Nguồn thực sự hỗ trợ | Phần tự thiết kế/không được nguồn xác nhận |
|---|---|---|
| Radio, MAC, routing, energy | UavNetSim-v1, code CSMA/CA DIFS/backoff/SIFS/ACK, CWmin31, packet and analytical channels, rotary-wing energy | 6/40/20/7, 802.11 DCF chuẩn đầy đủ, HELLO_DV/special ACK custody chính dự án, 20 công trình |
| DS belief map cho static-target search | Zhang et al., IEEE TIV 2024, Double Critic DDPG with DS belief maps, Dec-POMDP | Cấu hình số đếm/độ cao, network PHY, 7 blackouts, Actor-BN và reward weights |
| AoI + DS, blocked zones | Xue et al., Electronics 2026: static Manhattan blocked neighborhoods, DS fusion, AoI freshness, discount, 20x20 grid | V254 7 circles radius100-140, 6 UAV, 40 targets, 20 buildings, horizon1200, mode chuyển động XY liên tục |
| Pd/Pf sensing | Niu et al., Sensors 2026: Neyman-Pearson distance-dependent detection and Bayesian update; Xue có Bernoulli sensor với xác suất suy giảm theo range | Cặp hằng số Pd=.90/Pf=.10 không được các nguồn đó chứng minh là default; DS của V254 không phải Niu Bayesian |
| Rooftop diffraction | ITU-R P.526-16 và peer-reviewed IET Communications 2019: knife-edge and multi-edge diffraction là kỹ thuật hợp lệ | Dùng max loss theo 20 AABB là approximation riêng, chưa đo đạc/hiệu chỉnh theo urban channel thực tế |
| Rotary-wing propulsion | Zeng, Xu, Zhang, IEEE Transactions on Wireless Communications (2019) | Battery220kJ và giới hạn E/step, RF pa coefficients là cấu hình/thực thi riêng |

Nguồn trực tiếp:
- https://github.com/Zihao-Felix-Zhou/UavNetSim (redirect từ UavNetSim-v1), commit gốc được clone: c2703f24eb58cdb557a5f67ded5c7b0368a964ed
- https://github.com/Zihao-Felix-Zhou/UavNetSim/blob/master/mac/csma_ca.py
- https://github.com/Zihao-Felix-Zhou/UavNetSim/blob/master/utils/config.py
- https://ieeexplore.ieee.org/abstract/document/10388472/authors (Zhang, IEEE TIV 2024, DOI 10.1109/TIV.2024.3352581)
- https://www.mdpi.com/2079-9292/15/9/1875 (Xue 2026, DOI 10.3390/electronics15091875; full-text sections 3.1, 4.2, 5.1)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC13517377/ (Niu 2026, DOI 10.3390/s26165189; Bayesian, NOT DS)
- https://www.itu.int/rec/R-REC-P.526-16-202511-I (ITU-R P.526-16, 2025)
- https://ieeexplore.ieee.org/abstract/document/8663615/ (Zeng 2019, DOI 10.1109/TWC.2019.2902559)
- https://arxiv.org/abs/2507.09852 (UavNetSim-v1 paper)

Xue Table 3 mặc định 3 UAV, 15 targets, 2 blocked zones, horizon300, confidence m(target)>=0.80, uncertainty<=0.20, movement 5 discrete actions; V254 hiện tại **khác rõ rệt**, là tổ hợp/điều chỉnh theo nghiên cứu người dùng. Xue có AoI-weighted decayed DS, trong khi cấu hình V254 ds_aoi_eta=0: **không bật AoI-decay trong DS**. Không tuyên bố code sao chép đúng từng phương trình.

Các hằng số 6 UAV, 40 targets, 20 buildings, 7 blackouts, Pd/Pf fixed, pin220kJ, alt100/110 và weights phải được mô tả là lựa chọn thí nghiệm. ITU lưu ý flat-roof thực có thể cần double-edge và roof reflection; current model KHÔNG phải full ITU solution. Không tự nhận paper Q1/A* nếu chưa đối chiếu đúng năm JCR/SCImago và bộ phân loại.

## 5. Hạn chế, test chưa bao phủ và risk cần tiếp tục

1. Bản MATD3 V255 có bằng chứng policy/tanh saturation từ checkpoint vector-step10k lịch sử; đổi sang 20000 episodes không tự giải quyết. Cần đánh giá learned policy và baseline cùng điều kiện.
2. Replay cap16384, updates_per_step1 và full-state Actor-BN resume chưa hỗ trợ, là giới hạn của baseline training hiện tại.
3. Các tham số PHY roof, sensor Pd/Pf và energy chưa calibrated ngoài hiện trường; paper chỉ xác nhận mô hình khái niệm chứ không xác nhận kết quả độ chính xác mô phỏng cụ thể.
4. Rare geometry placement-exhaustion có thể làm fail-closed sau retry; đã có lỗi trạng thái khi kernel viết dở nhưng chưa chứng minh public runtime lộ partial map. Cần fault-injection test riêng.
5. Bài test random actions ở 512 env mới bao phủ một phần state/action space, chưa chứng nhận không có bất kỳ bug nào.
5a. **Quy tắc cross-type overlaps** giữa blackout và building/target trái với ràng buộc không chồng lấn *giữa mọi loại* trong yêu cầu V240 ban đầu; giữ nguyên như V254 hiện hành để không âm thầm biến đổi kịch bản khi chưa thiết kế lại.
6. Archived tests có các test khóa checksum/API lịch sử không còn tương thích: phân biệt với active regression chứ không xóa test để làm bộ kiểm thử có vẻ xanh.

Quy trình release: RED test -> tiny patch -> GPU 512 world -> active regression -> source checksum/provenance -> CI -> chỉ cập nhật main nếu tất cả đạt và thống nhất đổi phiên bản khoa học. Không ghi đè checkpoint V255/V263 cũ.

## 6. Trạng thái phát hành

Đã push riêng nhánh audit V264. Trước khi merge phải xác minh trên đúng commit cuối: CI source-policy+cpu-regression, GPU regression có CUDA, 512 env x 1200 steps và MATD3 GPU preflight. Main không bị sửa bởi thao tác audit. Bằng chứng chỉ xác nhận đường thực thi đã kiểm tra, không chứng nhận mọi logic và mọi paper parameter.
