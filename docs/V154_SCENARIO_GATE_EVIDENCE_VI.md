# V154 — Kiểm toán kịch bản V103 end-to-end, 29/11/2026

## Kết luận trung gian

Kịch bản **đã vượt qua các cổng mô phỏng CPU và NVIDIA Warp được nêu dưới đây, nhưng CHƯA được chứng nhận SCENARIO_FROZEN cho nghiên cứu Q1**. Không sửa YAML V103 hay learner canonical. Tính năng Learned Packet Next-hop ở V153 vẫn OFF và CPU-only.

Thông số canonical: 6 UAV, 1 GCS cố định (50,50,15m), bản đồ 1000×1000m, 15 static targets, DS grid 20×20, UAV chỉ điều khiển XY, z=50m, horizon H900, TX power=0.1W, PEER OFF, DS raw_u16_count, MAC/PHY Warp surrogate. Scenario SHA256: 3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5. Original MATD3/MASAC canonical source SHA256: b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.

## Test runtime có log thực

- CPU E2E H900: seed44 patrol PASS (8 GCS TP, 37% visited cell coverage), seed45 stationary PASS (0 GCS TP, 5.5% coverage), seed46 patrol PASS (6 GCS TP), seed47 patrol PASS (9 GCS TP). Các seed này ghi nhận 0 false confirmations ever, 0 CPU queue-full drops, 0 safety violation. Không suy rộng 4 seed thành chứng minh xác suất FP bằng 0.
- Warp E16×900 mission environment gate PASS; real HELLO and data delivery được đo. Warp E128×900 stationary PASS, E1024×900 patrol PASS và E4096×900 patrol PASS (3,686,400 transitions, ~79 giây). Không thấy NaN, buffer overflow, safety failed, reward ledger error tại các checkpoints đã chọn.
- G05 CPU↔Warp, 25-step near deterministic sensor: tier A motion/DS and tier B battery, tier C GCS TP đều PASS; khác biệt phần MAC/HELLO không bằng 0, và không đủ để tuyên bố full packet-event parity.
- Clean-room continuous-time DES vs Warp surrogate: gate thử ngắn E16/chunks10 FAIL vì node2 chỉ 2487 attempts, dưới điều kiện bắt buộc >5000. Gate xác nhận đủ mẫu E64/chunks60 DES24s PASS cho 2,4,6 UAV, **không phải** so trực tiếp với upstream SimPy UavNetSim.
- Counterfactual V103 H1000 CPU seed45 stationary: all 6 UAV hết pin ở step981, terminated bởi battery (termination reason 2), không phải truncated H1000. **Run MASAC V151 trên Vast mang H1000, khác YAML V103 H900**. Kết quả này không chứng minh MASAC trained policy cũng hết pin ở981.

## Root cause phát hiện và xử lý trên nhánh thử nghiệm V154

1. Audit clock FAIL giả: CPU env reset đã khởi động HELLO 600ms, nên net.sim_time_us phải trừ env.epoch_us. Đã sửa **audit harness** và thêm test epoch.
2. Audit queue PASS giả: CPU không có stats key queue_overflow, nên dùng dict.get mặc định 0 che giấu lỗi. Đã sửa harness dùng stats[drop_qfull] thật và giới hạn chiều dài queue; test chủ động nhét quá 64 packet xác nhận bộ đếm tăng.
3. 5 tests cũ lỗi do yêu cầu đúng 30 file algorithm, thực có 35 gồm 5 biến thể opt-in. Đã cập nhật explicit allowlist và **vẫn kiểm tra checksum/fingerprint nguyên bản đúng 30 file**.
4. 2 tests V60 lỗi do configs/actions của V152 mới được thêm. Đã cập nhật allowlist chính xác, vẫn cấm root scenario YAML.
5. H900/H1000 drift: đã có standalone preflight fail-closed trước khi chạy nghiên cứu MỚI; H900 PASS, H1000 và tham số scenario override bị BLOCK. Các launcher cũ chưa bị vá và training V151 hiện tại không bị thay đổi.

## Các blocker chưa thể gắn nhãn FIXED

- Source tests V128 yêu cầu hai file bằng chứng V127 không còn trên disk; V137 yêu cầu lineage V136 bị thiếu. Không bịa kết quả thực nghiệm hay SHA lịch sử.
- Chính sách 500 dòng: 7 file source/runner/audit archive còn vượt; cần refactor có test trước khi policy toàn-tree PASS.
- UavNetSim gốc: dùng SimPy FIFO head + waiting_list, queue 200; bản hiện tại dùng route-eligible FIFO, E2E_ACK ưu tiên, queue 64; MAC timing/CW khác. Đây là khác biệt thiết kế thực tế. Chưa có bit parity với toàn bộ upstream SimPy.
- DS evidence independence, urban RF building loss=12dB và giới hạn cảm biến là assumptions cần trình bày, không thể nhận là đã được field-calibrated.
- Baseline đào tạo trên Vast H1000 không có thể được gộp vào H900 paper run mà không ghi đè/chuẩn hóa rõ ràng.
- 33 pytest skipped không có nghĩa GPU chưa được test: GPU gates phía trên là chạy riêng; nhưng cũng không đồng nghĩa mọi optional CUDA gate đã PASS.
- Test full suite và sự khác biệt provenance xem báo cáo/nhật ký được đóng gói cùng mã nguồn trong ZIP.

## Dùng cổng preflight H900 sau khi baseline kết thúc

python scripts/maintenance/v154_scenario_lock_preflight.py --algorithm masac --episode-steps 900

Lệnh tương tự với --episode-steps 1000 trả exit code 2 và ghi BLOCKED_NOT_FROZEN_V103. Preflight hiện độc lập; chỉ có tác dụng khi được gọi. V151 supervisor đang chạy trên Vast vẫn nguyên trạng.

Tất cả log gốc, command, kết quả JSON, traceback 14 test đầu, conflict triage, cả V150 historical 48 findings đều đi kèm ZIP V154.
