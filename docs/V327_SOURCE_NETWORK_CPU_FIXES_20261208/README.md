# V327 — Source-grounded CPU fixes: ACK, HELLO, FIFO, waiting list, RNG

**Ngày:** 08/12/2026. **Nhánh:** `experiment/v327-network-cpu-source-rng-fifo-waiting-20261208`. **Base V326:** `888aec2d500c2282dfb7a14337f58df231b88b57`. **Original UavNetSim pinned:** `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, không thay đổi submodule.

**Chỉ chạy CPU trên Sandbox.** Không thuê GPU/Vast, không chạy CUDA, không tạo checkpoint. Mục tiêu: RED→nguyên nhân source→sửa→GREEN→regression. Không gọi mọi trạng thái mạng SimPy và Warp là tương đương tuyệt đối.

## 1. Hop ACK PHY: tại sao có 8 vị trí, có cần tăng không?

- Source `routing/dsdv/dsdv.py::packet_reception` tạo `AckPacket` và trực tiếp `Phy.unicast` sau SIFS10µs; `phy/channel.py` giữ các frame trong Python list, không phải ACK8.
- Warp `events_v67.py::_v324_enqueue_source_phy_ack` có 8 slot ACK/radio, mỗi ACK chiếm tối đa SIFS10 + ACK120 = 130µs; test `test_v324_source_phy_ack_capacity.py` chứng minh ACK thứ 9 *nhân tạo* báo overflow=4, không xóa các ACK đang giữ.
- Trong kịch bản **6 UAV + 1 GCS**: tại một radio nhận, tối đa **6** radio khác có thể đồng thời kết thúc DATA; mỗi radio chỉ phát một DATA MAC tại một thời điểm, và DATA nhỏ nhất cũng có header nguồn tối thiểu 232µs, dài hơn ACK occupancy130µs. Trong contract MAC được mô phỏng, một sender không thể hoàn thành hai DATA tới một receiver trong cùng ACK occupancy. Do đó **ACK8 đủ cho 6 UAV**, không cần tăng để giải quyết một lỗi chưa xảy ra.
- **Fix fail-closed V327**: runtime từ chối ngay `source_multichannel=True` và `num_uavs>8` bằng ValueError, vì lúc ấy ACK8 có thể không đủ. Không giả nhận cấu hình UAV 9..30 được hỗ trợ tương đương source. Test `test_v327_phy_ack_six_uav_bound.py`. Để chạy >8 UAV trong tương lai cần nâng ACK sidecar capacity, đo VRAM/compile/performance và kiểm tra GPU riêng; không bỏ guard.
- Chưa chứng minh bằng kiểm tra exhaustive mọi PHY frame schedule (nhất là các trường hợp vượt MAC giả định). Kết luận chỉ áp dụng trong DATA MAC source contract đang dùng, không áp dụng cho một mô hình có nhiều DATA TX đồng thời trên cùng node.

## 2. DSDV HELLO 90B → 110B, thêm 20B để làm gì?

- UavNetSim HELLO có routing table/seq/hop nhưng không cung cấp 4 trị **peer x,y,vx,vy** cho Actor. Cấu trúc thêm `4 float32 (16B) + 1 int32 timestamp (4B)`.
- Với source bit rate2Mbps, HELLO90B/360µs → HELLO110B/440µs: **+80µs**, **+22.22% airtime cho mỗi HELLO**. Việc này làm thay đổi contention/CCA/PDR/delay so với packet gốc, cần công bố rõ.
- Test CPU `test_v327_hello_telemetry_actor_ablation.py` dùng cùng một HELLO decode với `enable_peer_telemetry=True/False`. Routing DSDV cập nhật như nhau. Không có thêm20B, receiver-local peer pose cache vẫn trống, Actor 95D đánh dấu peer chưa biết và đặt staleness/distance=1.0; không được đọc vị trí thật toàn cục để lấp thông tin. Có20B thì Actor nhận relative x/y/vx/vy và age từ HELLO giải mã.
- Có thể loại bỏ extension chỉ khi **thay observation** hoặc đưa peer pose/velocity qua một packet RF khác. Không thể vừa giữ observation dựa trên peer pose hợp lệ vừa bỏ mọi nguồn dữ liệu pose.

## 3. DSDV control FIFO 32 → 200 — lỗi và sửa

- UavNetSim `entities/drone.py` dùng `transmitting_queue=queue.Queue()` (unbounded); `max_queue_size=200` chủ yếu áp dụng cho DATA admission, không phải hard cap cho các HELLO.
- V326 dùng FIFO riêng32 để tránh cấp phát Python dynamic per GPU world. CPU RED `test_v327_dsdv_fifo_source_capacity.py`: UavNetSim queue chấp nhận 33 control HELLO trong một đợt; Warp V326 chỉ giữ32, báo `overflow=1` và `dsdv_control_lost=1`.
- **V327 FIX:** nâng `DSDV_CTRL_CAP=200` và sửa layout, reset, FIFO ring index, tests và nguồn báo cáo metric `control_fifo_capacity_per_radio`. CPU GREEN: nhận đủ200 HELLO, HELLO201 fail-closed và thống kê mất1, không ghi đè packet cũ. Số lượng 200 là giới hạn kỹ thuật hữu hạn, **không có nghĩa đã thành queue.Queue() vô hạn**.
- Chi phí tăng **9,408 B/env**, tương đương **9.1875MiB /1024env** cho 6 UAV + GCS. Trên CPU, 64env×250 bước không có bất kỳ DSDV control packet bị drop; 64env×20 bước có metric mới cap200, lost0, max pending backlog0 tại thời điểm lấy mẫu.
- Đối với workload rất lớn, 201 HELLO tạo trước khi dequeue vẫn gây overflow và sẽ dừng kiểm toán: đó là giới hạn **còn lại**; không tuyên bố đã xóa triệt để mọi sai khác với source unlimited Python queue.

## 4. DSDV waiting list 600ms, expiry strict + tie-order

- Source `routing/dsdv/dsdv.py::check_waiting_list` chỉ xóa khi `env.now > creation_time + deadline`. Warp V326 nhầm dùng `expiry <= now`; tại đúng thời điểm hết hạn đã loại DATA sớm.
- CPU RED `test_v327_dsdv_waiting_deadline_source_parity.py`: packet sinh 0.2s, expiry10.2s, route sẵn ở thời điểm10.2s: source SimPy đưa vào transmitting queue, Warp xóa mất. V327 sửa waiting poll và packet admission ở **DSDV mode** sang so sánh **strict <**; không thay đổi semantics legacy. Test GREEN với DSDV source.
- CPU test `test_v327_waiting_same_timestamp_order.py`: waiting poll đã schedule từ t=0 cho t=600000us, PHY HELLO kết thúc tại t=600000us nhưng callback mới được schedule khi t=599640us. Original SimPy thực hiện waiting poll **trước** HELLO callback; Warp cũng poll trước PHY finish. Không được gửi tại600ms; sau đó ở1.2s mới promote nếu route có.
- Đây là **hai trường hợp biên cụ thể**, không phải chứng minh mọi thứ tự sự kiện SimPy có thể xảy ra.

## 5. Random MT19937 vs SplitMix64, nguồn gốc 2 sai lệch

Source Python:
- CsmaCa MAC backoff: `random.Random(seed + node_id + 5)`.
- Channel choices1/6/11: `random.Random(seed + node_id + 66)`.
- DSDV HELLO jitter1000..2000us: `random.Random(seed + node_id + 10)`.

Warp dùng SplitMix64; cùng seed **không sinh cùng dãy**, đúng như kỳ vọng do hai PRNG khác thuật toán. CPU test `test_v327_rng_common_random_simpy_parity.py` còn so trực tiếp 64 source channel draws với Warp draws để xác minh khác.

**Common random tape experiment**: dùng **giá trị backoff thật từ MT19937 nguồn**, dựng Warp RNG preimage cho đúng các giá trị backoff đó; nguồn DSDV/HELLO không phát để cô lập MAC/PHY; cùng route, gain, packet, time window; chạy original SimPy và Warp cho **150 seed 150..299**. Hai lỗi ban đầu ở seed222 và240 đều là frame bắt đầu đúng t=810µs: `SimPy.env.run(until=810)` lấy **[0,810)**, Warp trace lấy **[0,810]**. Rerun SimPy until811 thì cùng xuất hiện frame t=810; sửa test so khoảng **[0,810)**. Cuối cùng **150/150 PASS DATA airtime, starts, hop ACK starts và GCS-delivery trong cửa sổ này**.

Đây không phải full stochastic parity: chưa cấp cùng channel draws và jitter tới mọi step DSDV trong runner production. Kênh đã có parity kiểm tra 9 cặp1/6/11 và lifecycle relay. Nếu so cùng seed production mà khác KPI thì **chưa được kết luận là do RNG hay do code** trước khi có controlled full-DSDV stream.

## 6. Verified CPU evidence

- `tests/test_v327*.py` + toàn bộ các test V300–V327: **291 PASS, 64 SKIP, 2 DESELECT, 0 FAIL trong test được chọn**.
- Original source commit SHA, original source numeric30 và 12 nhóm thành phần audit: PASS.
- 64 env ×250 vector steps MATD3/DSDV/A2A: 16,000 replay transitions, 249 learner updates, 250 overflow-checked, integration PASS, control_lost0.
- 64 env ×20 steps với metric FIFO đã sửa: 1,280 replay transitions,19 updates, FIFO200, control_lost0, integration PASS.
- V327 GPU runner `scripts/gpu/audit_v327_gpu_final.py` có fail-closed preflight: thử trên Sandbox không có CUDA trả NO_GPU trước khi tạo output; không thuê Vast. Lúc có GPU thật, yêu cầu mọi module GPU testcase được ghi nhận PASSED.

## 7. Khi có GPU (không chạy bây giờ)

~~~bash
git clone -b experiment/v327-network-cpu-source-rng-fifo-waiting-20261208 \
  https://github.com/truongdaoanhduy/uav_network.git
cd uav_network
git submodule update --init --recursive
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python scripts/gpu/audit_v327_gpu_final.py \
  --output-dir /tmp/v327_gpu_smoke --smoke \
  --world-device cuda:0 --learner-device cuda:0
~~~

**Chưa có GPU parity/VRAM verification V327.** Không được coi CPU PASS là CUDA PASS hoặc hội tụ 20,000 episode.

## 8. Nguy cơ chưa giải quyết hoàn toàn

ACK topology >8 UAV bị fail-closed; FIFO source HELLO unbounded nhưng Warp chỉ200; DSDV seen1024 và retry map512 vẫn hữu hạn; channel/jitter/MT19937 không bit-exact; event tie-order chưa chứng minh exhaustive; extension HELLO+20B thay đổi tải kênh. Các giới hạn này phải công bố trong công trình và kiểm thử GPU sau, không nói tương đương 100%.
