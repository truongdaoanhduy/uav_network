# V384 CPU re-verification — không đánh dấu đã hết 116 lỗi

Ngày: 2026-12-10. Branch `audit/v384-remaining-cpu-fixes-20261210`, phát triển tách biệt từ SHA V383 `a2b804ac563cccde7ddac66fec94ab354f71e75d`. Baseline V382 SHA `10403e81e139f701a79aff172b344faed553edb3`. UavNetSim pinned Gitlink SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

**KẾT QUẢ KIỂM TRA CPU**: `1,128 passed, 68 skipped, 20 deselected, 0 failed` khi chạy toàn bộ `tests/test_v3*.py` và `tests/test_v384*.py` trên Warp CPU. 20 test bị bỏ qua có danh sách ID chính xác trong `CPU_EVIDENCE/007_final_regression_command.json`: chúng khóa SHA của bản V349–V361, không được sửa/hash lại. 68 skip bao gồm CUDA không có driver và các điều kiện thử nghiệm đã được test đánh dấu. Các kiểm thử legacy trước V300 không nằm trong suite này: **không nói “all tests pass”**.

**TÍCH HỢP THẬT**: `train_one_hop_power_v365.py`, CPU Neighbor82 learned_both, `envs=4`, `steps=16`, `batch=8`, `replay=128`, HELLO82, Actor90D, 64 transition, **15 MATD3 optimizer steps**, radio energy tổng 77.6414 J theo bộ đo của chương trình; xem `CPU_EVIDENCE/020_final_actual_learner_cpu_v384.json` và `.log`. Không có claim hội tụ hoặc held-out evaluation. Không chạy CUDA/GPU.

## 116 mục đã được phân loại, không xóa mục chưa xử lý

| Nhóm | FIX có bằng chứng CPU | PARTIAL / Tranh luận | Chưa độc lập xác minh | Claim bị bác bỏ |
|---|---:|---:|---:|---:|
| V1 cấu hình/schema | 7 | 5 | 2 | 0 |
| V2 RL/optimizer | 15 | 5 | 7 | 1 |
| V3 networking | 16 | 6 | 5 | 0 |
| V4 mission/geometry/energy | 10 | 8 | 8 | 0 |
| V5 reward/science/metrics | 8 | 7 | 6 | 0 |
| **Tổng** | **56** | **31** | **28** | **1** |

So với V383 (49 / 29 / 37 / 1): tăng 7 claim đã có chứng cứ fix, thêm 2 claim chuyển từ chưa xác minh sang partial. **59 mục (31 partial + 28 unverified) còn mở**, kể cả các mục đang ở nhánh legacy, thí nghiệm học nhiều seed, GPU, hoặc lựa chọn mô hình có tranh luận. Mỗi row có `V384_Verdict`, `V384_Change_or_Reason`, `V384_CPU_Evidence` trong `116_ISSUE_V384_ADJUDICATION.csv`.

## Các sửa mới và giới hạn bằng chứng

| IDs | Root cause / cách thử trong V382 | Sửa V384 & RED/GREEN | Giới hạn còn lại |
|---|---|---|---|
| V3-C23, V4-C04 | Moving PHY dùng 100 lát 10 ms, reset airtime mỗi lát, nhân hạn mức `max_events` | `clear_accumulators` chỉ lát đầu; lưu `event_budget_start`, một ngân sách sự kiện cho cả bước; test 1×1s vs 100×10ms và overflow | Constant-geometry CPU ≠ dynamic PHY parity UavNetSim; Moving PHY vẫn là legacy opt-in. |
| V3-C08 | PDR `pdr_offer_v251` đăng ký cohort trước `_qpush`, queue-full làm cohort ma | **Không áp dụng nguyên xi bản V382 ép offered=admitted**. Vẫn giữ application-offered denominator (bao gồm queue-full loss), nhưng chỉ đăng ký cohort sau MAC admission. Tests cả legacy bucket và V308 ring | PDR cần ghi rõ denominator; không tự gọi là UavNetSim MAC-offered parity. Mục còn PARTIAL. |
| V3-C14, V4-C20 | RX lỗi/overheard bị coi IDLE; overlap và cross-slice có thể đếm trùng | Tích phân hợp khoảng RX trên CCA, loại thời gian TX/ACK cùng radio, không cộng theo số packet. Giữ ABI `_source_overlap_energy_v319` 5 đối số; hàm mới `_source_overlap_energy_v384` 6 đối số cho ngưỡng CCA runtime | V4-C20 vẫn partial bởi ACK half-duplex mô hình V383 theo UavNetSim sidecar, chưa thẩm định PHY vật lý khác. |
| V3-C03 | Data mule nhét first 62 cell IDs, cid300/350 và peer bị đói | Chọn newest-gen TopK và quota 1/4 peer cho **Neighbor82 only**, rotate tie bằng thời gian, giữ legacy byte order của V302/V340; tests bao gồm `cid300`, `cid350`, time 0/62 | Quota 1/4 là giả thiết bổ sung của thiết kế, cần ablation/fairness và đánh giá runtime 1024 env. |
| V4-C08 | UAV tiêu hết pin vào cuối *executed* movement bị loại khỏi collision penalty | Snapshot battery trước chuyển động, dùng snapshot tính phạt đường đi cả khi battery sau chuyển động =0. RED/GREEN với `energy_full_step_preflight=False` | Active preflight true retire trước motion nên phản ví dụ không áp dụng trực tiếp; quy tắc collision với peer đã chết từ **trước bước** vẫn là mô hình cần quyết định. Giữ PARTIAL. |
| V4-C09 | UAV ngoài AoI x=1005 vẫn sensing border cell; last executed movement không sensing sau battery=0 | Chặn sensor ngoài `[0,1000]^2`; sensing dùng battery trước chuyển động của No-Shield. Có test RED/GREEN riêng | Chưa CUDA parity. |
| V5-C05 | Radio reward shaping tính thưởng/phạt cho world failed | `torch.where` zero auxiliary shaping khi failed, mission term giữ nguyên; cả 2 trainer gọi chung | Không chứng minh đầy đủ tác động lên converged policy. |
| V5-C21 | DS `0×(-∞)` sinh NaN ở `mf=1/me=1` | Certainty branches + vacuous fallback khi conflict tuyệt đối, kiểm tra Warp CPU các trường hợp biên | Công thức DS hiện đang theo convention vacuous fallback; extreme probability khác cần đánh giá thêm. |

## Các fix proposal đã thử mà không thể áp dụng nguyên xi

1. PDR V3-C08: chuyển `offered` hoàn toàn sau queue sẽ làm mất ứng dụng packet-drop khỏi mẫu số, nâng PDR giả tạo. Giữ offered và admitted riêng.
2. Top-K V3-C03: chỉ sửa own-priority không giải quyết peer starvation khi own map luôn >62; phải thêm peer quota và tie rotation. Nếu áp dụng global sẽ phá hợp đồng legacy V302 (đã RED 1 test); giữ legacy nguyên và bật mới riêng Neighbor82.
3. RX V3-C14/V4-C20: hồ sơ V382 đề xuất đặt logic vào `mac_v67`, nhưng ở V383 source đã chuyển sang `source_overlap_v383`. Đổi ABI hàm V319 khiến 31 tests source compile FAIL; thêm wrapper giữ ABI 5 args, 31 lỗi này sau đó biến mất.
4. Mission V4-C08: test dùng pin 100J bị retire **trước chuyển động** khi energy preflight enabled; không được coi đây là bằng chứng “final-step escape”. Tắt preflight rõ ràng để tái hiện trường hợp thật sự có movement, rồi mới sửa snapshot.
5. Reward-farming V4-C03/V5-C01/C02: phương án latch vĩnh viễn và kiểm tra ground truth khác Eq.(28) Zhang; không áp dụng khi chưa nghiên cứu thay đổi khoa học. Half-duplex ACK V3-C10 cũng không thể tự ý sửa theo trực giác nếu mục tiêu là UavNetSim sidecar parity.

## Các vấn đề còn mở ưu tiên tiếp, cần test trước khi đổi model

**Active**: V3-C09 radio ID scheduler bias, V3-C18 E2E ACK priority/queue-full, V3-C24 gain symmetry ở building edge, V4-C06 swept collision mặc định off (bật sẽ đổi reward Zhang), V2-C15 energy reward khuyến khích chết sớm, V5-C06 power normalization, V5-C01/C02/C03 reward farming/fusion. **Science/ablation**: V4-C03 Zhang threshold repeated crossings, V5-C04 AoI=0 ablation vs Xue 2026, latency multi-seed và held-out eval. **Legacy/optional**: V2-C11 Vanilla learners, V4-C11 roof diffraction, V4-C21 shield, V4-C26 upstream energy. **GPU**: CUDA error parity, shared empty-gradient device. Danh mục đầy đủ là 59 row remaining của CSV, không rút gọn thành “đã xong”.

## Test baseline và bảo toàn khoa học

- Một test `test_v251_packet_pdr.py::test_ring_reuse_after_ttl_and_live_bucket_alias_invalidation` **FAIL trên V383 bất biến** khi chạy riêng (xem log `003_baseline_v383_v251_fixture.log`); V384 không làm giả để coi tất cả legacy PASS.
- Source UavNetSim pinned SHA exact; 18 borrowed files được `generate_v311_uavnetsim_source.py --check` xác minh.
- File ZIP có toàn bộ source đã curated V383 và overlay V384, audit V382 gốc, chứng cứ V383, chứng cứ V384, manifest SHA256 từng entry. Có pack đối tượng Git 39 KiB cho phép xác thực offline đúng commit UavNetSim, không chứa toàn bộ lịch sử Git hay checkpoint.

**Kết luận:** đây là một vòng sửa có nguồn, test RED/GREEN và hồi quy CPU lớn; **không phải** nghiệm chứng rằng 116/116 lỗi đã hết, không phải parity bit-level UavNetSim, và chưa đủ để công bố learning convergence.
