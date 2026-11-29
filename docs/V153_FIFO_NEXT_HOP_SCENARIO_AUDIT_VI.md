# V153 — FIFO so với UavNetSim gốc; Learned Packet Next-hop; conflict có chứng cứ

Ngày kiểm toán: 2026-11-29. Nguồn kiểm toán là source V152 nhánh experiment/v152-optional-tx-power-relay-profile-20261129 và upstream UavNetSim master tại commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed. Báo cáo này không coi 48 findings của V150 là 48 lỗi còn mở trên V151/V152.

## Quy tắc bảo vệ baseline

- Không sửa scenario_v103_ds_only_1km.yaml; SHA256 phải là 3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5.
- Không sửa canonical_continuous.py; SHA256 phải là b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.
- V151 đang chạy trên Vast trong cây source khác; V153 không sửa tiến trình đó.
- V153 chỉ gắn CPU routing policy qua install_policy(env_or_net, callable). Mặc định OFF. Không hỗ trợ Warp, không đổi action XY2, không chỉnh TX power hay MAC.

## UavNetSim FIFO: bằng chứng trực tiếp

UPSTREAM (UavNetSim): entities/drone.py:106 buffer SimPy.Resource(capacity=1); :108 transmitting_queue=queue.Queue(); :109 waiting_list=[]; :313-355 feed_packet() lấy head FIFO, nếu DATA không route thì đưa waiting_list; MAC ACK xin buffer trực tiếp không nằm trong transmitting_queue. utils/config.py:45 MAX_QUEUE_SIZE=200. Upstream README phần Core logic xác nhận ACK bypass queue.

V152/V153 CPU: communication/ledger.py:185-191 nhận packet vào deque FIFO, giới hạn queue_cap; communication/scheduler.py:13-27 MAC_ACK trước, HELLO coalesced ở slot riêng; :28-64 loại gói hết hạn, ưu tiên E2E_ACK có route, rồi DATA có route đầu tiên (route-eligible FIFO); gói chưa có route được giữ trong queue thay vì chuyển waiting_list riêng. communication/common.py:48 QUEUE_CAP_PKTS=64; environment/configuration.py:91 mac_queue_capacity default 64; V103 loaded effective 64. GPU: gpu/kernels/events_v67.py _select_routable_slot_v67 quét q_order từ đầu, ưu tiên E2E_ACK, lấy DATA hợp lệ sớm nhất. ACK vật lý ở trạng thái SIFS, không là E2E_ACK.

Kết luận: FIFO trong V103 = FIFO theo thứ tự đến trong tập DATA có tuyến khả dụng, có ngoại lệ E2E_ACK/HELLO/MAC_ACK. KHÔNG bit-identical UavNetSim gốc; upstream Q=200, V103 Q=64. Không ép đổi thành FIFO tuyệt đối vì sẽ làm lệch baseline đang training.

## Learned Packet Next-hop V153 (đã có mã nguồn CPU, mặc định OFF)

- Chính xác điểm nối: communication/scheduler.py dùng _resolve_packet_next_hop khi lấy packet và khi chọn lại route sau timeout.
- Đối với DATA có app_dst=GCS: gọi policy theo MỖI PACKET tại NÚT chuyển tiếp; không đổi app_dst, không phải học peer dữ liệu kiểu V152.
- Mask chỉ cho phép láng giềng 1-hop có route HELLO còn hạn, node khác self, không nằm trong packet.visited_mask; không đi thêm relay ở hop cuối. Không dùng chan_gain ma trận thật của toàn thế giới để làm observation.
- Quan sát gồm thông tin packet, tuyến HELLO cục bộ, vị trí bản thân, toạ độ peer nhận được từ HELLO hoặc vị trí GCS cấu hình cố định. Không đọc belief map của UAV khác.
- Không có hop khả dụng: HOLD packet cho tới khi có tuyến hoặc hết TTL. Actor ra illegal hop: fallback distance-vector nếu next-hop hợp lệ, và đếm số rejected.
- Actor torch.nn có sampling categorical trên mask và REINFORCE update với per-hop returns ngoài cung cấp. CHƯA tích hợp xử lý credit assignment E2E, replay CTDE, MASAC/MATD3 joint training, Warp kernels hoặc benchmark convergence. Không gắn nhãn training READY.

## Conflict hiện tại: chỉ ghi những gì đã đối chiếu

| Mã | Loại | Bằng chứng | Kết luận |
| --- | --- | --- | --- |
| S01 | Đã xác nhận: sai khác scope | V103 YAML safety_horizon_s:900; scripts/gpu/v151_launch.py default --episode-steps 1000, scripts/gpu/run_v151_episode_rollout.py gán args.horizon=args.episode_steps. Lệnh Vast MASAC cũng đang mang --episode-steps 1000. | Runtime ghi đè horizon =1000. Không gọi là bug: cần ghi rõ run thực tế H1000 khác tài liệu V103 H900. |
| S02 | Đã xác nhận: sai khác UavNetSim | Upstream queue.Queue FIFO + waiting_list và SimPy buffer 1; code V152 dùng deque route-eligible, ưu tiên E2E_ACK. | Không phải FIFO giống hệt upstream; là thiết kế surrogate. |
| S03 | Đã xác nhận: tham số khác | Upstream MAX_QUEUE_SIZE=200, V103 mac_queue_capacity=64 (mặc định EnvConfigV54). | So sánh PDR/throughput với upstream phải thống nhất queue size; không tự nhận bug. |
| S04 | Giới hạn đã xác nhận | V152 learned_peer_destination là chọn đích chia sẻ thông tin, không phải route packet tới GCS; V153 CPU mới có packet-level next-hop, Warp chưa hỗ trợ. | V151 GPU baseline không thể tự dùng V153 chỉ bằng bật cờ; cần GPU kernel và RL trainer riêng sau baseline. |
| S05 | Giới hạn chứng minh | MAC V103 là DCF CSMA/CA surrogate CPU/Warp; UavNetSim dùng SimPy và giao thức/hàng đợi/event riêng. | CHƯA chứng minh parity chính xác với UavNetSim; không được mô tả là cùng implementation. |
| S06 | Sai khác khoa học nhưng hợp lệ | scenario_v103: PEER false, data_mule false, tx_power fixed 0.1 W, w_p2p=0. GCS delivery HELLO/DV vẫn bật. | Không có learned peer/routing/power trong XY baseline là ĐÚNG scope, không phải missing bug. |
| S07 | Sai khác RF đã xác nhận | V103 mac_noise_power_w=4.38957709293155e-13, rf_per_building_loss_db=12.0, rf_obstacle_model=multi_obstacle. | Noise có công thức PSD + bandwidth + NF trong configuration.py; 12 dB/building là giả định parametric, không tự coi là đo thực nghiệm. |
| S08 | Kết luận về metric có điều kiện | transition.py báo first-visit exploration và delivered_cell_coverage_pct dựa GCS ledger. | Các metric không đồng nhất; cần báo riêng coverage quan sát, được xác nhận ở GCS, packet delivery. Không tự kết luận chúng bị tính sai. |
| S09 | Cần xác minh thực nghiệm | Raw policy action trong replay so với executed movement sau safety shield là hai khái niệm khác nhau; runner V151 chọn --replay-action-mode raw. | Mismatch nghiên cứu cần báo rõ, chưa đủ bằng chứng để kết luận huấn luyện bị sai. |
| S10 | Cần xác minh thực nghiệm | Các cổng parity CPU/Warp và đánh giá multi-seed không được chứng minh chỉ từ 12 unittest V153. | CHƯA PASS full CUDA rollout, policy training hội tụ hay so sánh học routing với DV. |
| S11 | Methodological variant | V151 MASAC Vast đang bật --v149-per-agent-alpha theo lệnh thực tế. | Cần báo đây là biến thể per-agent entropy temperature, không tự gán bit-identical SAC gốc. |
| S12 | Không phải conflict | 2D XY cố định z=50 m trong khi bật 3D ray occlusion; GCS đứng yên z=15 m. | Cảm biến/LOS 3D vẫn hợp lý với chuyển động 2D; không được gọi là lỗi nếu không có bằng chứng. |

## Đối chiếu source

- UavNetSim upstream: https://github.com/Zihao-Felix-Zhou/UavNetSim/tree/c2703f24eb58cdb557a5f67ded5c7b0368a964ed
- UavNetSim FIFO thực: https://github.com/Zihao-Felix-Zhou/UavNetSim/blob/c2703f24eb58cdb557a5f67ded5c7b0368a964ed/entities/drone.py#L313-L351
- UavNetSim buffer/queue: https://github.com/Zihao-Felix-Zhou/UavNetSim/blob/c2703f24eb58cdb557a5f67ded5c7b0368a964ed/entities/drone.py#L100-L111
- UavNetSim queue capacity: https://github.com/Zihao-Felix-Zhou/UavNetSim/blob/c2703f24eb58cdb557a5f67ded5c7b0368a964ed/utils/config.py#L45
- Local current implementation: research/zhang_xue/src/zhang_xue/communication/scheduler.py, ledger.py, common.py, delivery.py; research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py; scripts/gpu/v151_launch.py; scripts/gpu/run_v151_episode_rollout.py.

## CPU kiểm thử hồi quy

Dùng:
python -m unittest discover -s tests -p test_v153_fifo_and_packet_next_hop.py -v

Đã chạy: 12/12 PASS (nhánh CPU mock-real network; không phải full GPU/Warp validation).
Không sửa V103 YAML hoặc canonical source. Cần test thêm trên Vast bản sao và GPU integration trước khi đưa routing vào paper hoặc benchmark.
