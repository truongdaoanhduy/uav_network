# V377 — Neighbor HELLO 82 B, học relay và công suất: kiểm toán và kết quả

**Ngày:** 10/12/2026. **Gốc:** V376, commit 6f2caf86. **Nhánh mới:** experiment/v377-neighbor82-rf-ablation-20261210. Thử nghiệm thực thi CPU Warp; không có GPU hoặc radio thật.

## 1. Chính xác còn gì trong HELLO 82 B?

| Thành phần | HELLO 110 B gốc | HELLO 82 B V377 |
|---|---:|---:|
| IP + MAC + PHY | 20 + 14 + 24 = 58 B | Giữ 58 B |
| DSDV routing payload | 32 B | Bỏ 32 B |
| Control Neighbor mới | 0 B | Thêm 4 B: type1, sender1, sequence uint16 2 |
| Peer x,y,vx,vy | 16 B | Giữ |
| Sender timestamp | 4 B | Giữ |
| **Tổng** | **110 B** | **82 B** |

Cắt 28 B (~25,45%). Ở tốc độ PHY 2 Mbps, gói HELLO 110 B là 440 microsecond, còn 82 B là 328 microsecond (không tính DIFS/backoff).

**Điểm thay đổi về thuật toán:** V377 không quảng bá distance-vector trong HELLO, không tạo tuyến hai hoặc nhiều hop từ quảng bá, không gửi triggered-DV flood khi tuyến hỏng. PHY nhận thành công HELLO mới cập nhật đúng neighbor trực tiếp, neighbor TTL, decoded pose/timestamp và sequence. HELLO trùng hoặc sai thứ tự không được gia hạn TTL; sequence 65535->0 và rejoin sau hết hạn được xử lý. Actor vẫn chọn SILENT/UAV1-6/GCS một hop, quyết định lại trên từng UAV ở bước tiếp theo; giữ dữ liệu DS ledger và watermark để tránh DATA trùng.

**Tương thích không đồng nghĩa xóa mọi dấu vết DSDV:** V377 vẫn dùng cấu trúc route_hop, route_dist, route_expiry, route_seq làm bảng hàng xóm một hop và route_mode=2 để tái sử dụng MAC/PHY/ACK source-compatible, FIFO/CCA/CSMA. Thuật toán định tuyến quảng bá bảng DV của DSDV không còn chạy; không được mô tả là "đã loại mọi code DSDV".

**Wire protocol:** File neighbor_hello_v377.py hiện là codec Python chứng minh 24 B payload (4 B control +20 B pose). Warp mô phỏng chính xác airtime 82 B và cập nhật snapshot SoA sau PHY decoding nhưng **không serialize/deserialize raw byte-buffer** trên đường Warp. Byte-perfect on-wire implementation chưa được chứng minh và cần làm trước khi ra sản phẩm thật.

## 2. Action MATD3 và power boundaries

Actor HELLO82 giữ peer pose, nên observation học cả hai power là 90D như HELLO110. Actor outputs = XY2 + P_HELLO1 + P_DATA1 +8 lựa chọn (SILENT/UAV1–6/GCS) =12. Pmin=25 mW; Pmax dùng để học lần lượt 50,75,100,200,500 mW. Nhánh học giữ hop ACK/E2E ACK và GCS HELLO=100 mW cố định. Nhánh đối chứng công suất cố định thì HELLO/DATA/ACK/GCS HELLO sử dụng **cùng** mức 25...500mW để đo toàn bộ mạng. Không trộn lẫn hai thiết kế.

### Bài 1: Matched trajectory, 4 seeds ×160 giây

Bốn seed 44,55,66,77; sáu UAV; cùng SHA lệnh và quỹ đạo trong 7 phương án; lựa chọn gcs_else_peer: GCS nếu có khả năng gửi, nếu không chia sẻ peer. GCS PDR = unique delivered / network-offered, KHÔNG phải received / total app request.

| Protocol / power tất cả loại | DATA GCS | DATA peer | GCS offered | PDR | MAC retry | MAC drop | Tổng energy J |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSDV110/100mW | 2796 | 556 | 2816 | 99,290% | 2350 | 51 | 663389,4 |
| Neighbor82/25mW | 2864 | 483 | 2880 | 99,444% | 2288 | 54 | 663384,9 |
| Neighbor82/50mW | 2836 | 504 | 2855 | 99,335% | 2272 | 57 | 663385,8 |
| Neighbor82/75mW | **2894** | 526 | 2907 | 99,553% | 2619 | 46 | 663386,8 |
| Neighbor82/100mW | 2892 | 527 | 2906 | 99,518% | 2579 | 47 | 663387,7 |
| Neighbor82/200mW | 2885 | 528 | 2898 | 99,551% | 2457 | 45 | 663391,2 |
| Neighbor82/500mW | 2832 | **589** | 2851 | 99,334% | 2412 | 54 | 663402,3 |

**Chú ý:** Mặc dù quỹ đạo trùng, số DATA thật sự vào mạng và lựa chọn GCS/peer phụ thuộc discovery và radio. 75mW hơn100mW chỉ 2 DATA trong 4 seed, chưa có ý nghĩa thống kê. Trong fixed GCS requests (3840 requested), DATA nhận được: DSDV110=2859; Neighbor82 25/50/75/100/200/500mW lần lượt 2902/2888/2911/2895/2872/2874. Từ đó không thể chọn duy nhất một Pmax "tối ưu".

Tổng UAV HELLO airtime ở 4 seed adaptive: DSDV110 = 4.368.320 microsecond, Neighbor82 = 2.511.168 microsecond; khác nhau do **kích thước và số frame control**, không thể nói tất cả là tiết kiệm 28 B.

### Bài 2: MATD3 học cả hai công suất (4 seed ×4env ×40 step)

Cùng kiến trúc Actor90D/action12, cùng số 152 gradient update calls / nhánh. ACK/GCS HELLO giữ 100mW. Đường bay và quyết định Actor giữa các cap khác nhau nên không suy ra hiệu quả thuần RF.

| Học Pmax | Mean HELLO W | Mean DATA W | GCS DATA | Peer DATA | Retry | GCS MAX info gain | Radio energy J |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSDV110 cap100mW | 0,06243 | 0,06245 | 574 | 1908 | 1515 | 9278 | 775,756 |
| Neighbor82 cap50mW | 0,03745 | 0,03741 | 550 | 1874 | 1713 | 8875 | 773,584 |
| Neighbor82 cap75mW | 0,04991 | 0,04994 | 562 | 1916 | 1672 | 8578 | 774,087 |
| Neighbor82 cap100mW | 0,06228 | 0,06254 | 546 | 1893 | 1513 | 8967 | 774,436 |
| Neighbor82 cap200mW | 0,11211 | 0,11271 | 553 | 1906 | 1150 | 8809 | 775,827 |
| Neighbor82 cap500mW | 0,25864 | 0,26142 | 576 | 1947 | 1103 | 9070 | **780,767** |

500mW giảm retry trong pilot, nhưng radio energy cao hơn, GCS unique MAX gain không hơn baseline DSDV110. Total battery giữa các nhóm không đo tác dụng thuần radio, vì tác nhân tạo quỹ đạo khác nhau. Không có convergence proof từ 40 step pilot.

### Bài 3: PHY/MAC ngưỡng NLoS, 20 seeds ×2 DATA

Hai UAV phát cùng kênh đến một GCS, cùng gain cho các nhánh, 40 DATA queued mỗi arm, đo delivered BY 10ms; đây là synthetic PHY/MAC stress, không phải quỹ đạo đang bay.

| Tình huống | 25mW | 50mW | 75mW | 100mW | 200mW | 500mW |
|---|---:|---:|---:|---:|---:|---:|
| Liên kết mạnh | 37/40 | 38/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| CCA threshold | 37/40 | 38/40 | 38/40 | 40/40 | 40/40 | 40/40 |
| Hidden terminals | 38/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| NLoS 100m | 0 | 0 | 0 | 0 | 0 | **37/40** |
| NLoS 120m | 0 | 0 | 0 | 0 | 0 | **36/40** |
| NLoS 150/200m | 0 | 0 | 0 | 0 | 0 | 0 |

Không nhận trong vòng 10ms ≠ gói vĩnh viễn mất. Test NLoS cố định cho thấy 500mW có thể cứu liên kết nặng, nhưng không phải mọi liên kết; tăng đồng loạt công suất có thể tăng interference/CCA.

## 3. Research paper Q1 gần với action và công suất

### A. Li et al., 2024 — Reinforcement Learning Based Energy-Efficient Fast Routing for FANETs
IEEE Transactions on Communications 72(11), 7063–7076. DOI https://doi.org/10.1109/TCOMM.2024.3409561. Q1 SCImago 2025: https://www.scimagojr.com/journalsearch.php?q=18931&tip=sid

- Gần nhất action **RL học relay/forwarding + transmit power**, với observation one-hop neighbors, battery, channel.
- Simulation của paper **Pmax100 mW, power levels 0/25/50/75/100 mW**, tác giả làm thử nghiệm UAV thực với Pmax10mW thuộc điều kiện khác.
- Không học HELLO power riêng, không học XY bằng MATD3.
- PDF tác giả: https://yongjinliu.github.io/files/2024_Reinforcement_Learning_based_Energy-Efficient_Fast_Routing_for_FANETs.pdf

### B. Li et al., 2025 — Learning-Based Energy-Efficient Anti-Jamming FANET Routing With QoS Guarantee
IEEE Transactions on Communications 73(11), 11418–11431, DOI https://doi.org/10.1109/TCOMM.2025.3593615. Q1. RL học transmit power và **chu kỳ phát control originator** để khám phá tuyến, chọn next-hop từ local routing table; có anti-jamming. Tương đồng ý tưởng học network/control, KHÔNG học hai P_HELLO/P_DATA độc lập. Không xác minh được Pmax exact nên không gán con số.

### C. Joint Trajectory Control, Frequency Allocation, and Routing for UAV Swarm Networks (2024)
IEEE Transactions on Mobile Computing 23(12), DOI https://doi.org/10.1109/TMC.2024.3403890, Q1. Multi-agent DRL học **trajectory + frequency allocation + routing**, không phải P_HELLO và P_DATA.

### D. Trajectory Optimization and Power Allocation for Multi-UAV Wireless Networks (2025)
IEEE Transactions on Computers 74(10), DOI https://doi.org/10.1109/TC.2025.3587976. Multi-agent DRL học **flight trajectory + power allocation**, không có action routing relay như V377; không bịa trần Pmax khi không truy cập bảng thông số.

**Không thấy paper Q1 được xác minh** đồng thời học XY2, relay8, HELLO TX power, DATA TX power y hệt V377. Những paper trên là từng phần tương đồng, không phải bản sao thiết kế.

## 4. Khuyến nghị Pmax

**Giữ Pmin=25 mW, Pmax=100 mW (20 dBm)** để làm nghiên cứu baseline chính, vì:

- UavNetSim gốc dùng 0,1W, dễ đối chiếu và có Q1 2024 joint next-hop/power mô phỏng Pmax100mW.
- Matched-motion power test 75mW và100mW đạt DATA GCS cao nhất nhưng khác biệt ít, không chứng minh Pmax500 tốt hơn.
- MATD3 cap500 giảm retry nhưng tiêu tốn năng lượng radio nhiều hơn và quỹ đạo khác nhau. 40step không đủ chứng minh convergence.
- Vẫn **giữ Pmax500mW làm ablation stress**, vì NLoS yếu100–120m trong model này 100/200mW không giải mã còn500mW giải mã.
- Có thể nghiên cứu 75mW để tối ưu tiết kiệm, nhưng không đổi baseline sang75mW khi thiếu held-out training và confidence interval.

Main experimental design: Neighbor82/learn HELLO+DATA [0,025,0,1] W, ACK=GCS HELLO0,1W. Comparison DSDV110 with same cap, plus Neighbor82 50,75,200,500mW ablation.

## 5. Verification and limits

- **232 PASS, 7 SKIP** targeted wide regressions V316–V377; V377-specific **23 PASS**, including actual PHY/MAC four-node linear chain only one hop and no distance vectors, 82/110 byte airtime, TTL expiry, sequence stale/reorder/wrap, real 6-UAV MATD3 + power bounding.
- **256 numerical parity checks** V377 legacy DSDV110 vs frozen V376, 0 mismatches.
- 100x SOLO critical network gate **4 PASS**, same-AI SELF-REVIEW, not independent.
- Ubuntu lacks CUDA driver, Clore connector failed. No CUDA parity, 1024 GPU env, full20k episodes, Matd3 convergence, formal PHY bit-perfect UavNetSim equivalence.
- The project currently runs one 2.4GHz channel for this experiment; source UavNetSim multichannel1/6/11 is a separate future parity task.
- Source code remains separate from V376. Do not confuse experiment cap500 with default Pmax100.

## 6. Reproduce

Source directory: /home/aduy/Downloads/UAV_NETWORK_V377_NEIGHBOR82_POWER_ABLATION_20261210

Commands:

    cd /home/aduy/Downloads/UAV_NETWORK_V377_NEIGHBOR82_POWER_ABLATION_20261210
    P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python

    $P scripts/gpu/train_one_hop_power_v365.py --envs 4 --steps 40 --batch 8 --learning-starts 2 --hello-frame-bytes 82 --neighbor82-v377 --actor-obs-mode compact90 --power-mode learned_both --max-learned-power-w 0.1 --ack-power-w 0.1 --gcs-hello-power-w 0.1 --output /tmp/v377_learner82_example.json

    $P scripts/gpu/compare_neighbor82_power_v377.py --kind controlled --seeds 44 55 66 77 --steps 160 --motion radial --selections gcs_only gcs_else_peer --output /tmp/v377_controlled_repeat.json

    $P scripts/gpu/compare_neighbor82_power_v377.py --kind learned --seeds 44 55 66 77 --steps 40 --envs 4 --output /tmp/v377_learned_repeat.json

Raw evidence: reports/v377_controlled_neighbor82_4seed_160steps.json, reports/v377_learned_pmax_4seed_4env_40steps.json, reports/v377_phy_mac_power_stress_20seeds_6levels.json, 3 CSV summary, 100x audit JSON.
