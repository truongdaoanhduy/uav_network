# V376 — Local Actor Observation: học công suất và không học công suất

Ngày 10/12/2026. Dự án được tách nhánh từ V375 commit 38c5a10. CPU Warp đã thực thi đầy đủ luồng mô phỏng và MATD3; CUDA/GPU không được kiểm chứng trong lượt này.

## 1. Actor có bao nhiêu chiều? Cắt chính xác những gì?

V375 (sau nén V370) có thứ tự tính năng:

- Local UAV, sensing và vật cản: 47D = 14D trạng thái cục bộ, 2D DS F/U tại ô hiện tại, 1D khoảng cách GCS cục bộ, 30D vật cản (10×3).
- HELLO 90B: không có telemetry các UAV khác, nên phần peer pose được loại bỏ (0D). HELLO 110B: có 30D từ năm UAV khác, mỗi UAV gồm relative x/y, relative vx/vy, present, age; đã bỏ năm khoảng cách peer dẫn xuất.
- Mission/action mask: 3D.
- Hai chiều previous P_HELLO và previous P_DATA: 2D nếu cần.
- Một-hop recipient mask DSDV: 8D, bao gồm SILENT, sáu mã UAV ID và GCS.

| HELLO | Trường hợp | Local+Obstacle | Peer | Mission mask | Previous powers | Recipient mask | Actor Local Obs |
|---|---|---:|---:|---:|---:|---:|---:|
| 90B | Học cả HELLO và DATA | 47 | 0 | 3 | 2 | 8 | **60D** |
| 90B | Không học hai công suất | 47 | 0 | 3 | 0 | 8 | **58D** |
| 110B | Học cả HELLO và DATA | 47 | 30 | 3 | 2 | 8 | **90D** |
| 110B | Không học hai công suất | 47 | 30 | 3 | 0 | 8 | **88D** |

Chế độ giữa HELLO cố định + DATA học sẽ còn 59D/89D. Khi bỏ, xóa duy nhất previous P_HELLO = feature [-10] và previous P_DATA = feature [-9] (ngay trước recipient mask [-8:]). Trường hợp học thì hai chiều vẫn cần để Actor thấy công suất vừa thực thi. Không được xóa local alive [9], DS, obstacle hay 8D mask mạng.

## 2. Action và Critic ABI

Khi radio cố định: Actor học 2 hành động liên tục XY và 8 logits chọn người nhận, tổng 10 đầu ra. Khi radio học: Actor học XY2 + P_HELLO1 + P_DATA1 và 8 logits, tổng 12 đầu ra. HELLO và DATA học trong khoảng 0,025–0,1 W; nhóm cố định dùng đúng 0,1 W. ACK từng hop, app E2E ACK, HELLO GCS giữ 0,1 W.

Để không phá ABI replay/PHY đã kiểm chứng, centralized Critic trong cả hai nhóm vẫn nhận executed action 4D [XY, P_HELLO, P_DATA] + recipient one-hot 8D trên mỗi UAV. Do đó:
- 90B fixed 58D -> Critic joint input 420D. 90B learned 60D -> 432D.
- 110B fixed 88D -> Critic joint input 600D. 110B learned 90D -> 612D.
- Ở mỗi UAV có hai centralized Critic Q1/Q2, target actor, target critics, delayed policy update.

Việc cắt fixed action trong Critic là ablation khác, chưa thực hiện tại V376.

## 3. Kết quả hai chế độ, cùng seed, 4 seed x4 env x40 bước

Mỗi nhánh: 4 seed 44/55/66/77, 4 môi trường mỗi seed, 40 bước và 152 MATD3 updates tổng cộng. Actual Warp CPU networking, sensor, Zhang DS, one-hop DSDV, HELLO, DATA, ACK, app E2E ACK, reward, replay, actor/critic gradient/target.

| HELLO | Mode | Actor | Critic | HELLO TB W | DATA TB W | GCS DATA | Peer DATA | Retry | GCS MAX gain | Energy tổng J |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 90B | Fixed | 58D | 420D | 0,100000 | 0,100000 | 386 | 1920 | 1380 | 9661 | 1579815,33 |
| 90B | Learned | 60D | 432D | 0,062546 | 0,062651 | 599 | 1818 | 1306 | 9049 | 1522060,73 |
| 110B | Fixed | 88D | 600D | 0,100000 | 0,100000 | 411 | 1595 | 979 | 9340 | 1563261,62 |
| 110B | Learned | 90D | 612D | 0,062432 | 0,062447 | 574 | 1908 | 1515 | 9278 | 1585809,36 |

Chưa thể dùng các số trên để khẳng định chế độ học công suất là tối ưu: Actor có kích thước và chính sách khác nhau, quỹ đạo, số gói được đưa vào mạng cũng thay đổi.

## 4. Kiểm tra quy mô 128 môi trường x5 bước (HELLO90)

| Số đo | Fixed 58D | Learned 60D |
|---|---:|---:|
| MATD3 updates | 4 | 4 |
| Replay transitions | 640 | 640 |
| DATA tới GCS | 112 | 899 |
| DATA tới peer | 1775 | 1696 |
| Retry | 286 | 436 |
| MAC overflow | 0 | 0 |
| Actor loss cuối | -0,003737 | -0,205184 |

Hai nhánh đều có tensor shape hợp lệ, actor loss và critic loss hữu hạn, không vượt trần 0,1W. Không kết luận ưu thế từ số DATA trên pilot ngắn này.

## 5. Kiểm toán và nguyên nhân lỗi đã xử lý

- Source V375 có obs95 [47 local, 35 peer, 3 mission, 2 previous powers, 8 recipient mask]. V376 chỉ bỏ previous powers của các RF head cố định. Quan trọng: thực hiện đồng thời trên observation và next_observation trước khi replay.
- Input Actor, hai Critic, target Actor và target Critic cùng dùng schema mới; PHY vẫn nhận executed 4D action để giữ đúng packet/energy accounting.
- Khi power fixed không phải 0,1W, initial previous power tại reset là 0,1W, không còn là hằng số bằng mức công suất fixed. Do đó nhánh V376 bật pruning từ chối cấu hình RF 0,5W để tránh mất state quan trọng.
- Test chức năng dạng đại số: copy weights Actor/Critic từ 60D/90D sang 58D/88D, cộng phần đóng góp của hai feature hằng số vào bias. Deterministic action, target action (cùng RNG) và Q khớp trong sai số float32.
- Chế độ học công suất trong V376 so với V375 khớp chính xác 244 giá trị số học mỗi profile HELLO90/HELLO110, tổng 488.
- Bài regression rộng mới nhất: **209 PASS, 7 SKIP (CUDA-dependent)**; 100x SOLO selected gates **3 PASS**; tất cả test full-flow LocalObs V376 riêng: **46 PASS**. Kiểm toán 100x là SELF-REVIEW, không phải reviewer độc lập.
- Không MAC overflow ở các bài pilot/128env. Cấu hình JSON nghiêm ngặt từ chối sai 90B/110B, obs_dim, power 0,5 W hoặc mode không được hỗ trợ.

## 6. Cấu hình và cách chạy

Thư mục mã nguồn trên Ubuntu:
  /home/aduy/Downloads/UAV_NETWORK_V376_ADAPTIVE_OBS_POWER_20261210

Có 4 file JSON độc lập:
- configs/v376_hello90_fixed_actor58.json
- configs/v376_hello90_learned_actor60.json
- configs/v376_hello110_fixed_actor88.json
- configs/v376_hello110_learned_actor90.json

Ví dụ:

    cd /home/aduy/Downloads/UAV_NETWORK_V376_ADAPTIVE_OBS_POWER_20261210
    P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
    $P scripts/gpu/train_localobs_v376.py --config configs/v376_hello90_fixed_actor58.json --output /tmp/v376_fixed.json
    $P scripts/gpu/train_localobs_v376.py --config configs/v376_hello90_learned_actor60.json --output /tmp/v376_learned.json

Script chạy so sánh nhiều seed: scripts/gpu/compare_localobs_radio_learning_v376.py.

## 7. Giới hạn chưa khẳng định

- Chưa huấn luyện đủ 20.000 episodes/1024 môi trường hay replay 500k/1M, chưa chứng minh hội tụ. Pilot dùng replay 4096 và updates_per_step 1.
- Clore MCP trả lỗi connection failed khi kiểm tra; máy Ubuntu không có NVIDIA CUDA driver khả dụng, nên không có kết quả CUDA parity.
- Không khẳng định UavNetSim SimPy/moving PHY/DSDV 90B serialization hoàn toàn tương đương theo byte và event.
- HELLO90 không có peer pose trong observation; HELLO110 có peer telemetry decoded. Không thể quy mọi chênh lệch giữa hai loại gói cho chiều dài khung.
