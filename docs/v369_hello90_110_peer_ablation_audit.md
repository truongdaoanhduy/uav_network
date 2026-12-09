# V369 — HELLO 90/110 B + peer observation: sửa và kiểm toán

**Ngày 2026-12-09.** Thử nghiệm riêng, giữ baseline V368 và scenario không thay đổi. CPU Warp network; learner CUDA RTX3060.

## Các chế độ và nguồn thông tin

- A: **90_unknown**. HELLO airtime 360 µs (90 B), DSDV routing một-hop, Actor không có vị trí/vận tốc các UAV khác qua HELLO.
- B: **110_unknown**. HELLO airtime 440 µs (110 B), gói vẫn có telemetry 20 B, nhưng Actor và replay đều nhận peer slots UNKNOWN.
- C: **110_decoded**. HELLO 110 B, Actor nhận 35D từ HELLO được giải mã thật.

Cả ba nhóm: HELLO 0,5 s + jitter, 100 mW RF cố định, Actor học XY2 + DATA power + 8-way next-hop, cùng DSDV/MAC/PHY, reward và 95D actor ABI. UNKNOWN 7D = (0,0,0,0,0,1,1), lặp 5 peer. A chỉ cho next-hop khi route DSDV 1-hop còn hiệu lực và dirty evidence hợp lệ; B/C kiểm tra thêm timestamp từ decoded 110B HELLO. **A so với B vẫn có khác biệt nhỏ ở quy tắc xác nhận liveness**, nên không phải thí nghiệm tách riêng airtime ở cấp nhân quả tuyệt đối.

UavNetSim 90 B = 20 B IP + 14 B MAC + 24 B PHY + 32 B HELLO payload. V368 110 B thêm 4 float32 (x,y,vx,vy) và 1 timestamp int32 = 20 B. Đây là airtime theo mô hình; source Python DSDV routing table chưa có wire codec chứng minh mọi route entry nằm trong 32 B.

## Các vấn đề đã sửa

1. V365 90B trước đó không chọn được peer vì mask yêu cầu HELLO timestamp chỉ có trong 110B. V369 dùng trực tiếp DSDV một-hop hợp lệ cho 90B. Không thay đổi routing_v312 nguồn: giữ nguyên hành vi UavNetSim/đường dữ liệu cũ.
2. Nhánh 90B không được lấy oracle peer pose và không bịa timestamp; peer35 luôn UNKNOWN.
3. Không reset lần hai sau khi world được tạo. Chọn chế độ 90 B qua GPUWorldV80Params.hello90_only_v369 trước lần reset đầu tiên. Kiểm thử xác nhận cùng seed cho episode ID 1 và positions/velocities/target truth giống hệt 110B.
4. Thêm nhóm 110_unknown để phân biệt chi phí truyền 20 B (A so với B) khỏi giá trị của peer information (B so với C).
5. Giữ các cấu hình cũ mặc định 110B, chỉ bật 90B khi yêu cầu rõ. Cấu hình configs/v369_hello_frame_ablation.json mặc định enabled=false.

## Chạy trên Clore

    cd /workspace/uav_gpu_audit/repo
    /workspace/uav_gpu_audit/.venv/bin/python scripts/gpu/compare_hello_frames_v369.py --seeds 44 55 66 77 --envs 4 --steps 20 --learner-device cuda:0 --output /tmp/another_v369_comparison.json

Chạy riêng qua scripts/gpu/train_one_hop_power_v365.py với các flag:
- A: --hello-frame-bytes 90 --peer-observation-mode unknown --power-mode fixed_hello_learn_data
- B: --hello-frame-bytes 110 --peer-observation-mode unknown --power-mode fixed_hello_learn_data
- C: --hello-frame-bytes 110 --peer-observation-mode decoded --power-mode fixed_hello_learn_data

## Kết quả pilot matched initial scene

Bằng chứng: reports/v369_threearm_hello_peer_ablation_20261209.json.
4 seed (44,55,66,77), 4 world/seed, 20 step, 72 gradient updates tổng cộng mỗi nhóm.

| Metric | 90_unknown | 110_unknown | 110_decoded |
| --- | ---: | ---: | ---: |
| HELLO control generated (không phải số gói RX thành công) | 4870 | 4870 | 4977 |
| DATA peer delivered | 1045 | 1039 | 1134 |
| DATA GCS delivered | 340 | 346 | 214 |
| GCS MAX gain | 4673 | 4706 | 4067 |
| MAC retry | 261 | 264 | 231 |
| Radio energy (J) | 389.133 | 389.481 | 389.460 |
| Reward sum | -12346.59 | -12331.12 | -14327.96 |

Không kết luận 90B tốt hơn 110B. B/C cùng radio frame nhưng Actor state khác, policy/trajectory học khác. A/B cùng mask nhưng MAC airtime/PHY khác, trajectory có thể lệch. Cần evaluation deterministic sau full training, nhiều seed, error bars, fixed-offered-load và PDR/AoI/delay/energy.

## SELF-REVIEW: việc chưa được giải quyết và giới hạn

- **DSDV HELLO wire codec**: không được chứng minh routing_table được serialize vừa 32B payload. Với giả thiết entry ID1 + metric1 + seq32/4 B, 7 entry cần 42B chưa tính header; có thể nén khác nhưng cần xác định schema, test serializer, overflow và rollover. Đây là giới hạn khoa học của mã nguồn gốc, không phải fix bằng đổi con số 90/110.
- **Moving PHY**: networking giữ vị trí/hệ số gain trong cửa sổ MAC 1 giây của world; gói HELLO snapshotted từ offer pose, chưa có động học liên tục/refresh 100ms/1m khi học P_HELLO và P_DATA. V330 moving PHY hiện không tương thích với nhánh learned powers.
- **95D ở nhánh 90**: 35D UNKNOWN cố định; giảm actor về 60D/40D là thí nghiệm khác.
- **Route TTL cũ**: route DSDV một-hop hợp lệ là thông tin đã biết, không đảm bảo peer còn trong vùng phủ sóng trong tương lai.
- **Submodule UavNetSim trên Clore chưa checkout đầy đủ**: các test source-pin V331 không thể chứng minh parity; không thay đổi pin nguồn để lách.
- **Training chưa hội tụ**: replay hiện cap 4096, CUDA dùng cho learner nhưng CPU cho network. Không có full GPU-network parity hoặc full training 20k episodes.

Những giới hạn trên phải được sửa và kiểm chứng riêng trước khi tuyên bố tương đương cấp byte/PHY với UavNetSim hoặc kết luận cải tiến routing.
