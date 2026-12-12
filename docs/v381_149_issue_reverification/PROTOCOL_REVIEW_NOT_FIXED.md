# V381: lý do KHÔNG sửa mù quáng 140 phát hiện chưa được kiểm chứng độc lập

**Phạm vi**: 149 mã trong ZIP kiểm toán do người dùng cung cấp. **Đã có test RED/GREEN và bản vá** cho 9 mã / 7 nguyên nhân (hai cặp là mã trùng). **Còn 140 mã chưa được chứng minh riêng trong lượt này**. `NOT_INDEPENDENTLY_TESTED` không có nghĩa `FALSE_POSITIVE` và cũng không đồng nghĩa `WONT_FIX`.

## Cần phân biệt từng loại

| Loại | Nếu đổi mù quáng | Quyết định hiện tại | Test cần trước khi sửa |
|---|---|---|---|
| Huấn luyện `D1-C03,C06,C17`, replay/checkpoint | Mất trạng thái optimizer/DS/ACK, lệch lịch warmup/training | Chưa thay pilot bằng production trainer tự phát | Save/resume parity, replay diversity, episode counter, train >1000 steps |
| Core MATD3/MASAC `D2-C01…C30` | Lệch discrete actor/critic gradient, gradient estimator, FP16 scale và baseline khác | Không thay thuật toán chỉ theo nhận xét trên giấy | Targeted differentiable oracle, numeric gradient, actor loss/critic target, hard-vs-soft distribution, AMP tests khi có GPU |
| PHY/MAC `D3-C02,C03,C11,C20…` | Thay event order ACK, backoff, SINR, airtime hoặc route mask | Không sửa lỗi mạng chưa tái hiện; giữ UavNetSim pinned | Matched packet trace, ACK capacity stress, CCA/SIFS/in-flight tests với cùng topology |
| Movement/energy `D4-C01,C02,C10,C11…` | Có thể gây pin âm hoặc hồi sinh UAV, thay mô hình Zhang/Zeng | Đánh dấu chưa chứng minh từng failure | Battery energy conservation, stationary/moving PHY parity, Kahan reset test, 40m/s trajectory |
| DS/reward `D5-C01,C02…` | Reward scale và threshold confidence đổi => checkpoint/paper comparison mất ý nghĩa | Không clamp reward hoặc đổi MAX SUM | Anti-spam, repeated hover/peer gossip seed tests, TP/FP and confirmation count, reward component invariants |
| GPU & metrics `D6-C04…` | Tham số producer/consumer mismatch, CUDA OOM hoặc metric invalid | CPU tests không thay cho CUDA tests | CPU↔CUDA parity on actual GPU, event overflow, packet cohort over TTL and reset |

## Kiểm tra điều kiện của các P0 có nguy cơ chỉ tồn tại ngoài flow hiện tại

- `D3-C02` nói 82B HELLO bị rơi khi `enable_peer_telemetry==0`. Source có nhánh telemetry và cấu hình bất biến: World Neighbor82 thực tế được khởi tạo với `enable_peer_telemetry=1`, `neighbor82_v377=1`, `routing_profile='neighbor82'` (đã quan sát trên CPU). Cấu hình `0` có thể bộc lộ lỗi tương tác phụ thuộc điều kiện nhưng **không chứng minh hiện tại 100% HELLO bị drop**. Không tắt telemetry/đổi kernel khi chưa có test cho cấu hình đó và xác định nó có được hỗ trợ hay không.
- `D2-C17` cảnh báo `P_DATA` không bằng 0 khi Actor chọn `SILENT`. Code của Actor có continuous 4D cùng destination one-hot nhưng điểm truyền thực tế phụ thuộc destination. `P_DATA` chuẩn hóa `-1` **không phải** công suất 0W (min TX=25mW); cắt bằng 0 không đồng nghĩa tắt TX. Cần đo `tx_airtime`/battery và critic consistency trước khi thay output.
- `D3-C20` source `events_v67.py` có `maximum=1` khi `source_multichannel==0` và `overflow=4` khi PHY ACK slots đầy. Đây là một giới hạn có thể gây lỗi dưới concurrency; **chưa có lần tái hiện overflow4 trong flow thực tế**, phải stress same-receiver simultaneous ACK trước, đồng thời giữ invariant không làm mất ACK đã admitted.
- `D4-C10` opt-in moving PHY V330 khác đường chạy tĩnh trong V379/V381; không bật lại chỉ vì muốn đủ 100ms/1m khi chưa hợp nhất với hai learned powers và energy accounting.
- `D5-C01` reward farming và `D5-C02` unlatched reward: nguy cơ nghiêm trọng nhưng chưa chứng minh trên cùng seed/clock/target. Giữ MAX provenance và reward baseline cho tới khi stress test thành công; nếu có hack phải sửa tại *first unique evidence / terminal latch*, không xóa reward tùy tiện.
- `D2-C18`, `D2-C19`, `D2-C20`, `D2-C25` có thể là import/AMP/baseline logic trong module khác với active `HybridMATD3V344`. Mỗi trường hợp cần kiểm source import graph và kiểm đúng execution path trước khi gắn nhãn `active V379 blocker`.

## Các bản vá đã thực sự chứng minh

1. `D1-C16/D6-C02` — Python pre-3.12 f-string, commit `f4d98b3`, 142 selected tests tại bước đó.
2. `D1-C01` — reject science CLI/JSON conflict, commit `11b9853`, 154 selected tests tại bước đó.
3. `D1-C02` — explicit warmup transitions preserving legacy, commit `34ef9f3`, 171 selected tests.
4. `D1-C04` — strict Neighbor82 JSON profiles, commit `6c64f9c`, 192 selected tests.
5. `D3-C01` — count valid GCS action requests, commit `3e4f53b`, 42 relevant tests + 100x critical property gates pass.
6. `D6-C01` — pending cohort only when seq>0, commit `71bad63`, 17 passed / 2 skipped.
7. `D3-C04/D6-C03` — protocol-scoped Neighbor82 metrics reader, commit `4495143`, 20 passed / 2 skipped; cross-domain 187 passed / 7 skipped.

## Checkpoint khoa học

- Bản V379 `76dd49e` được giữ nguyên; V381 là chuỗi commit riêng, có thể đọc từng diff và khôi phục bằng `git show SHA:path`.
- 149/149 file nguồn được trích dẫn đã được tra đường dẫn (có một shorthand được resolve); **đường dẫn tồn tại không chứng minh cáo buộc đúng**.
- Không chạy toàn bộ 149 test giả định, full training 20.000 episode, test CUDA thật, hoặc exhaustive packet event parity. Không tuyên bố các bước này đã thực hiện.
- Muốn kết luận mỗi mã còn mở: cần kiểm logic runtime *đúng version*, tạo test RED tái hiện, tự phản biện nguyên nhân, sửa một lỗi và chạy GREEN, rồi mới cập nhật cột `verdict` và `fix_commit`.
