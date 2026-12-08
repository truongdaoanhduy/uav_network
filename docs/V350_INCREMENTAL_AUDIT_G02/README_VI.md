# V350 — G02: HELLO110B, receiver-local telemetry, TTL, selective reset

**Dự án:** `truongdaoanhduy/uav_network`, nhánh `experiment/v350-incremental-audit-g02-hello-20261208`, kế thừa nhánh V349. Đây là **gate 2 trên 12**. Không thay file G01 đã `LOCKED_CPU`, không chạy full suite. Những phần G03–G12 vẫn `PENDING`.

## Hợp đồng G02 đã kiểm tra trên CPU

1. Lịch phát HELLO trong DSDV: t=0, chu kỳ 500.000 µs, jitter cộng 1.000–2.000 µs ở cấu hình nguồn (`upstream_hello_jitter=True`). Mỗi gói HELLO khi bật peer telemetry có 110 byte tương đương **440 µs airtime** ở PHY giả định 2 Mb/s; bản nguồn UavNetSim 90 byte tương đương 360 µs. Đây là **mở rộng ứng dụng**, không phải cùng packet format với nguồn.
2. Mỗi UAV có `P_HELLO` riêng, được chốt ở **thời điểm bắt đầu frame**. Đổi `hello_power_setting` và `hello_offer_pose` giữa khi frame đang phát **không sửa** công suất và payload frame đó. A2A receiver cache chỉ cập nhật tại **kết thúc frame được PHY giải mã thành công**, và chỉ cập nhật receiver thật sự nhận (`hello_rx_at_us[e,receiver,sender]`, `hello_rx_pose`), không phải oracle toàn cục.
3. Kênh đối chứng giả định `gain = 2e-11`, `noise = 4.3895770929e-13W`, ngưỡng SINR ~3.981: HELLO 25 mW **không giải mã** và không tạo neighbor cache; 100/500 mW **giải mã** và cache có đúng `(x,y,vx,vy)` đã chốt vào frame. Đây là test PHY theo *một* cấu hình, không chứng minh PDR toàn topology.
4. Hết TTL `2.000.000 µs` thì peer không còn hiện trong observation; selective reset environment xóa cache của env được reset, **không** xóa cache env khác.

## Lỗi phát hiện bằng RED test và sửa

- **Trước:** `observe_hello_peers_v89` bỏ qua timestamp âm và timestamp quá cũ, nhưng **không chặn `hello_rx_at_us > now`**. Khi clock/cached state bất thường, một timestamp ở tương lai bị coi là peer hợp lệ với tuổi 0, dù packet chưa thể tồn tại.
- **RED:** `tests/test_v350_g02_hello.py::test_future_hello_timestamp_cannot_become_valid_peer` FAIL thật trước sửa; 7 bài kiểm thử G02 còn lại PASS.
- **Sửa nhỏ duy nhất ở source:** thêm `sent_at > now` vào điều kiện bỏ peer trong `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v89_hello_peer.py`, phù hợp với bộ adapter theo ID V347 vốn đã có guard này. Không đổi PHY/SINR, scheduling, HELLO transmit power, routing hay decoder khác.
- **GREEN:** 8/8 bài G02 PASS trên Warp CPU sau sửa. Chạy thêm riêng 3 nhóm lịch sử liên quan: test HELLO90/110 opt-in V327 `1 PASS / 1 CUDA SKIP`, V339 receiver cache/TTL `6 PASS`, V347 receiver-local ID `1 PASS`.
- Kiểm tra SHA G01 sau khi sửa: **VERIFIED**, G01 vẫn `LOCKED_CPU`.

## Khóa (seal) G02

Trong `docs/V349_INCREMENTAL_AUDIT/gates.json`, G02 được ghi `LOCKED_CPU` với SHA256 của HELLO kernel, nhóm file dùng chung MAC/event/reset/state/runtime và test G02; `scripts/audit/verify_gate_locks_v349.py --gate G02` phát hiện bất kỳ thay đổi nào. Có bài test giả lập fingerprint MAC sai để khẳng định fail-closed. **Khóa SHA là kiểm tra thay đổi, không phải chmod hoặc quyền push.**

**Ranh giới với phần khác:** MAC/events/state/mission là file dùng chung với G03–G09. Nếu một gate sau cần sửa file dùng chung đã khóa, phải đánh dấu G02 `REOPENED`, kiểm tra lại các test G02 và cập nhật SHA riêng, không được coi G02 vẫn PASS theo SHA cũ. G02 chỉ chứng minh các bất biến HELLO đã test; không tuyên bố toàn bộ MAC/DSDV/PHY trong các file này là đúng.

## Hạn chế chưa kiểm chứng

- **Không chạy CUDA** (host không có NVIDIA driver), không chứng minh CPU/GPU parity.
- Không kiểm tra đường truyền peer bằng lưu lượng DATA đồng thời (G03/G05), multi-hop routing (G06), lặp 20.000 episodes, hoặc dữ liệu/energy hardware thật.
- Telemetry HELLO110 được biểu diễn qua vùng nhớ frame snapshot + airtime, chưa phải mô hình serialize/parse bit-level của gói UDP trên thiết bị.

## Chạy lại G02 (không chạy full suite)

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py --gate G01
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py --gate G02
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v350_g02_hello.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v350_g02_gate_lock.py
```

**Kế tiếp (CHƯA làm): G03** — action DATA recipient 0..7, mask DSDV/dirty/decoded HELLO, inject/queue, và test khi peer mất HELLO. Đóng G02 xong mới mở G03.
