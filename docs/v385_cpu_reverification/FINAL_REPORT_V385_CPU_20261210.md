# V385 CPU root-cause repairs — verified scope, full source and remaining gates

**Ngày:** 2026-12-10. **Source nền V384:** `56a1c547b4b8a95712bc6b9314d7ab70f43f529a`, giữ bất biến ở worktree cũ. Nhánh V385: `audit/v385-remaining-audit-fixes-20261210`. UavNetSim submodule cố định `c2703f24eb58cdb557a5f67ded5c7b0368a964ed` (18 tệp upstream kiểm chứng SHA). V385 vẫn CPU-first; không chạy CUDA vì sandbox hiện không có CUDA driver. Không khẳng định bit-level parity với UavNetSim hay hội tụ sau 20.000 episode.

**KẾT QUẢ HỒI QUY CUỐI:** `1140 passed, 68 skipped, 20 deselected, 0 failed` trong 242,12 giây trên CPU Warp, kiểm tra toàn bộ `tests/test_v3*.py` + `tests/test_v384*.py` + `tests/test_v385*.py` (trừ đúng 20 SHA-lock lịch sử liệt kê tại `015_final_regression_command.json`). Không claim all historic test suites pass.

**ACTUAL CPU TRAINING SMOKE:** 4 world ×16 bước, **64 transition**, **15 gradient updates**, 14 gói đến GCS, 35 retransmission, tổng năng lượng radio 77,598 J (đơn vị J), baseline IDLE exempt khỏi auxiliary reward 76,800 J nhưng vẫn debit pin. Chỉ chứng minh luồng học thực sự chạy, không phải hội tụ.

## Đầu ra độc lập có thể kiểm tra

- `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`: đủ 116 dòng với các cột về bằng chứng lịch sử và V385, giữ V382/V383/V384 status và bằng chứng gốc; thêm V385 status, cách sửa/bị chặn, nguồn trong ZIP V382, trích cách sửa và lý do chưa xác nhận.
- `OPEN_ISSUES_V385_ROOT_CAUSE_AND_FIX_PROPOSALS.md`: **57 mục chưa đóng**, một mục một section, có ID, cáo buộc/nguyên nhân từ V382, file source, phương án sửa trong V382, bằng chứng còn thiếu và lý do chưa vá bừa.
- `CPU_EVIDENCE/001...008`: log RED/GREEN, test tự chạy chứ không mô tả suông.
- `CPU_EVIDENCE/010_full_regression.log`: lần chạy V385 đầu còn 2 FAIL; hai lỗi do bản vá kiểm tra đầu vào sai thứ tự và file vượt giới hạn 500 LOC, không che đậy hay sửa test.
- `CPU_EVIDENCE/013_regression_repair_GREEN.log`: 12/12 CPU tests liên quan 2 lỗi sau sửa, kiểm tra cả Neighbor82 priority ACK vs legacy DSDV.
- `CPU_EVIDENCE/016_final_filtered_v3xx_regression.log`: kiểm thử hồi quy rộng cuối; lệnh và 20 trường hợp SHA-locked được loại minh bạch tại `015_final_regression_command.json`.
- `CPU_EVIDENCE/011_actual_matd3_cpu_smoke.log` và `012_actual_matd3_cpu_smoke_metrics.json`: actual 4-world CPU MATD3 updates, không dùng fake gradients.
- `CPU_EVIDENCE/018_ISOLATED_V384_4_RED_2_control.log`: chạy chính 7 case ACK/chướng ngại với **source V384 bất biến** và module paths xác nhận, `4 failed, 3 passed` trước patch. Bản V385 37/37 obstacle source tests và final regression đều PASS.
- ZIP chứa source, UavNetSim được pin, V382 audit ZIP gốc, V383/V384 evidence, V385 reports/test logs và SHA256 manifest từng entry. Không giữ model weights/checkpoint/render nặng.

## Các sửa trong V385 và đối chiếu bản đề xuất V382

| ID | Nguyên nhân tái hiện được | V385 thay đổi | Bằng chứng, giới hạn |
|---|---|---|---|
| **V1-C09** | V345 chấp nhận batch > min(4096, env×steps), pilot không thể có batch cập nhật phù hợp | Chặn cấu hình không thể cập nhật trước khi tạo world; kiểm tra RX/IDLE radio input trước batch để giữ fail-fast đúng lỗi | `test_v385_wave1_red.py`, `test_v345_joint_radio_energy.py`. Các V338/vệ tinh và metadata warmup chưa đồng bộ nên **PARTIAL**, dù test V345 PASS. |
| **V2-C24** | `MATD3.update_targets()` sao chép cứng BN `running_mean/var`, không tương ứng Polyak các tham số Q | `lerp_(source,tau)` cho floating BN buffers của actor và critic target, `copy_` cho `num_batches_tracked` integer | `test_v385_reward_and_bn_red.py`; batch_norm CPU one-step proof, chưa GPU parity. |
| **V5-C06** | Power Actor observations cũ chuẩn hóa [0.025,0.5] W trong khi Neighbor82 dùng trần thực [0.025,0.1] W | `_normalize_prior_power_v385`, truyền `max_learned_power_w` vào current/next actor obs và resume; giữ mặc định 0.5 cho legacy | `test_v385_wave1_red.py`, V365 regressions; đổi đặc trưng Actor nên không dùng checkpoint cũ không theo source contract. |
| **V2-C15** | Reward phạt năng lượng IDLE không kiểm soát được, tạo động cơ chết sớm | Chỉ **auxiliary reward** trừ `max(0, radio_energy - alive_pre_step*idle_power*dt)`; battery debit vẫn tính đầy đủ; log exemption | `test_v385_reward_and_bn_red.py`; đây chỉ sửa một phần động cơ, chưa chứng minh policy tốt hơn bằng multi-seed hoặc không có reward exploit khác → **PARTIAL**. |
| **V3-C18** | Full queue chỉ có DATA chưa TX cũng drop custom E2E_ACK, có thể kẹt watermark W=1 | Chỉ Neighbor82 ACK ứng dụng được đẩy một DATA chưa active khỏi FIFO (ưu tiên victim mới nhất); gói đang TX được bảo vệ; queue chỉ có active thì ACK drop có đếm; giữ DSDV legacy, giữ hop PHY ACK sidecar | `test_v385_ack_full_queue.py` (bao gồm DSDV frozen), V384 PDR; hardcode `6/r == 6`, GCS AoI timestamp chưa giải quyết → **PARTIAL**. |
| **V4-C10** | Obstacle `(0,0,0)` padding alias với obstacle thật ở ngay tâm UAV; center ranking có thể ưu tiên mép xa | Kernel mới `_obstacle3_v385` cho Neighbor82: sentinel `(1,1,1)` và thứ tự nearest-edge; kernel `_obstacle3_v332` DSDV frozen giữ nguyên | `test_v385_active_obstacle_edge.py`, V332/V336/V365 tests; no occlusion 3D/peer dead FoV chưa thay đổi → **PARTIAL**. |
| **V5-C07 (trùng căn)** | Cùng alias `(0,0,0)` trong Actor obstacle slots; còn yêu cầu occlusion 3D | Sentinel alias trong Neighbor82 đã được xử lý nhờ V4-C10, **không** khẳng định camera 3D đã có occlusion vật lý | Cùng `test_v385_active_obstacle_edge.py`; **PARTIAL**. |

**V3-C24 reciprocal PHY:** test Warp CPU 128 môi trường ngẫu nhiên gần góc/tòa nhà cho `gain[i,j] == gain[j,i]` chính xác; **chưa tái hiện bug này**. Không áp dụng bản vá phá code PHY UavNetSim chỉ dựa trên cáo buộc V382. Cần test cấu hình biên siêu chính xác hoặc so công thức nguồn trước khi đổi.

## Trạng thái 116 mục, không tuyên bố đã sửa hết

| Domain | CPU FIX có test (bao gồm từ V383/V384) | PARTIAL/tranh luận | Chưa kiểm chứng độc lập | Bác bỏ bằng CPU |
|---|---:|---:|---:|---:|
| V1 schema/config | 7 | 5 | 2 | 0 |
| V2 RL/optimizer | 16 | 6 | 5 | 1 |
| V3 networking | 16 | 7 | 4 | 0 |
| V4 mission/geometry | 10 | 8 | 8 | 0 |
| V5 reward/science | 9 | 7 | 5 | 0 |
| **Tổng** | **58** | **33** | **24** | **1** |

Tổng **57 mục chưa đóng**; không hợp lệ để nói đã sửa 116/116. Mỗi ID đều có status và đường dẫn nguồn gốc trong CSV + Markdown mở. V382 audit ZIP cung cấp phương án chi tiết **110/116** mã, sáu mã V4 còn lại thuộc nhóm đề xuất/matrix chung không có section riêng, vẫn giữ toàn bộ nguyên văn ZIP gốc. Trích phương án từ báo cáo không có nghĩa phương án tự động đúng ở V385.

## Tại sao một số lỗi chưa được sửa theo đề xuất V382?

**V3-C09 scheduler radio index:** Đề xuất tổ chức pha finish → poll → start → arm sẽ đổi lịch sự kiện. Cần dựng packet trace theo SimPy reference tại cùng timestamp và CPU Warp, đo chênh lệch event-by-event rồi mới vá; bỏ qua thứ tự gốc có thể làm sai DCF dù một số test unit PASS.

**V3-C10 half-duplex:** UavNetSim pinned sử dụng các ACK sidecar độc lập của simulator. Bắt tất cả ACK qua cùng một radio-state half-duplex sẽ là một mô hình *khác*, không còn source parity. Nếu nghiên cứu vật lý half-duplex thì cần opt-in đối chứng, không thể gọi là fix tương đương.

**V3-C20 / V4-C12 / V5-C13:** Hệ thống có cả định dạng count thô và UQ8.8; Neighbor82 active dùng `static_raw_count=True`. Đề xuất áp dụng `/256` cho mọi nhánh sẽ sai. Chỉ sửa sau khi test phân tách cả hai định dạng, AoI và delta/MAX, bảo đảm không cộng nhầm đơn vị.

**V4-C03 / V5-C01..C03 discovery/reward farming:** Zhang Eq.(28) không cam kết chỉ thưởng một lần vĩnh viễn hay được phép dùng `truth` ground-truth tại Actor. Latch vĩnh viễn hoặc truth-gating để ngăn lặp sẽ thay đổi objective. Cần khoa học kiểm chứng objective riêng: paper baseline đúng công thức và proposed anti-farming ablation có nhiều seed + held-out; không tuyên bố patch dùng mô hình khác là “fix chuẩn Zhang”.

**V4-C16 global belief:** critic tập trung và reward team-level không đồng nghĩa actor được xem oracle; muốn chứng minh leakage phải test rằng mọi gói RF bị chặn và Actor/reward vẫn nhận tin từ nguồn khác. Đề xuất V382 đổi reward qua GCS là research choice chưa xác nhận, không sửa một cách võ đoán.

**V4-C06 swept collision:** V384 đã có penalty quét đường đi **opt-in**. Bật mặc định đổi reward endpoint của Zhang; chưa có kiểm thử 20.000 episode và so baseline nên giữ là opt-in.

**V3-C15 GPU parity:** host không có CUDA driver. CPU test không chứng minh CUDA Warp binary parity, VRAM, warp scheduler race, kernel launch. Cần GPU thật (Clore) với cùng pinned source và differential trace.

**V5-C09 obs saturation:** Trong source hiện tại `obs[11]` đã clamp ≤1, watermark denominator theo `7×6×400` khi mule ON và `obs[13]≤6/7`. Vì vậy phần khẳng định “mọi nơi >1” chưa có RED CPU sau V383; vấn đề `mission_mask` 3D không cố định trong mọi route profile và cần case cụ thể. Không thay code chỉ để phù hợp cáo buộc.

### Những gì không kiểm chứng được bằng lượt CPU này

- Bitwise parity UavNetSim PHY/MAC full event timelines, jitter backoff, 802.11 AckPacket/DSDV, GPU determinism và OOM ở `env=1024`.
- Không đủ multi-seed, 20k episode, held-out evaluation để chứng minh learning convergence / no reward hacking / generalized no-collision.
- Các mô hình khoa học đang tranh luận như camera alt-specific Pd/Pf, NLoS diffraction 3D, propulsion acceleration và team reward vs GCS information need citations/ablation trước khi sửa thuật toán.
- Những mục chưa có RED/GREEN mới **không được tự nhận là đã sửa** dù có unified diff sẵn từ file V382.
- Một kiểm thử legacy V251 PDR ring vẫn có bất đồng đã chứng minh ngay trên V383 bất biến (`PRIOR_V384_CPU_EVIDENCE/003_baseline_v383_v251_fixture.log`), không thuộc suite V3xx; không thay test hoặc hash gốc để che lỗi.

**Kết luận:** V385 là source code + bằng chứng CPU cho các lỗi mới trong phạm vi đã chỉ rõ; bảng 57 mục còn mở phân biệt *có phương án trong V382* với *đã chạy và xác nhận phương án*. Nếu chạy toàn bộ và GPU trong tương lai, phải dùng SHA/source, không được thay thế kết quả hiện có bằng khẳng định không có bằng chứng.
