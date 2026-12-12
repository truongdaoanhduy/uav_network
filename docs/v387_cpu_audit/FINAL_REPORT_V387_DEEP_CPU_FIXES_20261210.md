# V387 — Kiểm toán độc lập 97 cáo buộc V386, sửa từng lỗi trên CPU

## 1. Đầu vào cố định, tính liêm chính và phạm vi

- **V386 source trước sửa:** commit `46660f358b8f4c9e66582015c936a8feddd9c839`; nhánh V387 riêng `audit/v387-v386-deep-cpu-fixes`.
- **UavNetSim upstream:** submodule commit được pin `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`. Worktree V387 ban đầu chưa `submodule update`; lỗi môi trường này tạo nhiều FAIL giả. Đã khôi phục pin chính xác (`032_submodule_restored_target_GREEN.log` 6 PASS/2 SKIP/1 SHA deselect), không sửa test để che lỗi môi trường.
- **Báo cáo người dùng giao:** `V386_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip`, 34 file, 460399 B, SHA256 `e5b7d6e7b542c54a31b759bce6b0c827dc2238afa022b4e96b1f8b09322ccbbf`, `zipfile.testzip()` PASS. Nguyên vẹn nằm `ORIGINAL_AUDIT/` và bản ZIP riêng trong bundle full source.
- **97 mã** trong CSV gốc gồm 85 `CODE_BUG` và 12 `RESEARCH_DESIGN` theo người kiểm toán. Cùng một nguyên nhân có thể xuất hiện nhiều ID qua W1–W5; không được suy số mã thành số bug độc lập.
- **Phân loại độc lập V387:** **13 `CPU_FIX_REPRODUCED`**, **14 `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`**, **11 `RESEARCH_DESIGN_UNDECIDED`**, **59 `NOT_INDEPENDENTLY_VERIFIED`**. Chỉ các mệnh đề kiểm tra cụ thể được xếp FIX; những phần khác trong cùng ID vẫn có thể mở. **Không có căn cứ nói 97/97 đã sửa.**

## 2. Đối chứng RED→GREEN được thực hiện tuần tự

| ID gốc | Phản ví dụ CPU/Nguyên nhân thực | Cách sửa được chọn thay vì vá mù | CPU evidence |
|---|---|---|---|
| `X2-C03` + `X1-C06`, `X2-C04` | Restore checkpoint V385 thiếu `counts` → `KeyError`, coverage bị rớt key nếu 0 target. | Migrate state; nếu còn `recent` đầy đủ lấy denominator chuẩn, nếu thiếu lịch sử gắn `legacy_coverage_count_approximate`; trả `mean_target_coverage=None`. | `001_x2_c03_RED` → `002_x2_c03_GREEN` **12 PASS**. |
| `X1-C02`, `X2-C01`, `X2-C02` | `ack_power_w<=0` phải kế thừa RF gốc; energy ledger tính sai PA và che residual âm do `np.maximum(0,prop)`. | PA slope lấy từ Mission, ACK zero → base RF, không clamp signed flight, báo energy inconsistency thật. | `003_x1_c02_RED` → `004_x1_c02_GREEN` **4 PASS**. |
| `X1-C03`, `X4-C01`, `X5-C04` phần active | Pin cạn, listen thực trả chỉ 0,038 J nhưng trộn decode premium vào miễn trừ idle; reward ảo. | Xác định requested RX/idle và funded fraction, miễn trừ đúng phần IDLE đã trả. | `005_x4_c01_RED` → `006_x4_c01_GREEN` **3 PASS**. |
| `X5-C02`, `X4-C07` phần latch | Ngưỡng giảm rồi tăng nhận `+10` lần hai trên cùng ô. | **Opt-in trainer Neighbor82** chỉ thưởng discovery một lần/ô/episode, reset chọn lọc; `make_one_hop_world_v365` mặc định giữ Zhang Eq.(28) upward-recrossing; test `035_zhang_eq28_default_AND_one_shot_ablation_GREEN` 31 PASS/6 SKIP. Không chặn `truth`: reward theo niềm tin chứ không oracle. | `007_x5_c02_RED` → `008_x5_c02_GREEN` **29 PASS, 6 SKIP**. |
| `X3-C04` (nguyên nhân thực khác audit) | 0 ô DS của UAV gốc +150 ô peer, payload chỉ 15/62 mục; 10 own +150 peer chỉ 25/62. | Peer quota là tối thiểu, trả phần own slot không dùng cho peer; **lọc ACK/inflight đã tồn tại** trong `_pack_pending_entry_v276`. | `009_x3_c04_RED` → `010_x3_c04_GREEN` **17 PASS**, giữ legacy 302. |
| `X1-C01`, `X3-C02` | Cặp tọa độ biên rect gây asym 4/5 PHY modes (kể cả active A2A); chỉ rooftop được chuẩn hóa trước đó. | Canonical *physical coordinates* trước ray/sphere/roof calculation, không chỉ canonical index và không bỏ mode0/1/2/4. | `011_x3_c02_RED` → `012_x3_c02_GREEN` **9 PASS**. Chưa chứng minh bitwise UavNetSim/SimPy. |
| `X5-C01` (phương án nghiên cứu có kiểm thử) | Điểm peer gossip/hover tăng theo *raw count* lâu dài, bất kể GCS có nhận thông tin hay không. | **Opt-in Neighbor82** trả thưởng thông tin từ DS belief của **GCS thực nhận**, giới hạn độ giảm bất định một lần/ô; peer gossip chưa đến GCS không có credit; giữ counters cũ để đối chứng. | `014_x5_c01_GREEN` **23 PASS** và `026_final_actual_matd3_cpu_v387.log` smoke thực. RED `013` chỉ chứng minh helper mới chưa tồn tại, **không phải bằng chứng độc lập chứng minh mức reward farming cũ**. |
| `X2-C15` (MASAC) | Actor vẫn thay weights khi toàn UAV chết; alpha `exp(120)` gây loss -inf; Bellman soft target cộng entropy UAV chết. | Mask actor/Adam; skip empty team; clamp log alpha [-10,5], mask entropy next-state; giữ target team entropy khi UAV còn sống. | `016_x2_c15_RED` → `017_x2_c15_GREEN` **13 PASS**, thêm `027_x2_c15_next_entropy_RED` → `028_x2_c15_next_entropy_GREEN` **14 PASS**. |
| `X5-C03` phần telemetry | `r2` Zhang discovery bị cộng vào GCS delivered `components[:,1]`, không phải dữ liệu đã giao qua MAC. | Cộng `r1+r2` vào **local information component 0**, giữ component 1 = giao GCS và component 6 = airtime/energy, bảo toàn tổng 8 phần. **Bác bỏ đề xuất auditor chuyển sang component 6** vì nó làm bẩn cột năng lượng. | `018_x5_c03_RED` → `019_x5_c03_GREEN` **29 PASS/6 SKIP**. |
| `X5-C07`, `X2-C07` phần RF mean | UAV chết vẫn phát giá trị placeholder P_MIN=25mW, kéo mean RF sai. | Sum/mean/max power chỉ trên UAV active; mẫu số là số sample thực (không có UAV active → mean None). | `020_x5_c15_RED` → `021_x5_c15_GREEN` **4 PASS**; Matd3 CPU smoke. |
| `X2-C06`, `X5-C18` phần metrics | Reader GCS ở cuối run thấy trạng thái sau auto-reset, có thể mất toàn bộ packet counters episode trước. | Snapshot PDR/gói trước reset; accumulator số episode và số gói hoàn tất O(1) theo số episode, lưu vào checkpoint, giữ riêng PDR cutoff/cohort chưa mature. | `022_x2_c02_target_GREEN`, `023_x2_c02_x5_c15_GREEN` **5 PASS**. |
| `X3-C01`, `X1-C05` | Guard V386 chặn **toàn radio** đang DIFS/BACKOFF ⇒ ACK full queue bị starve dù DATA tail không phải head. | Chỉ bảo vệ slot đang TX và **q_order head** đang tranh chấp, evict DATA tail; thử cả GCS và qcap1. Test V386 cũ về guard radio sai được **cập nhật công khai với giải thích**, không xóa. | `024_x3_c01_RED` → `025_x3_c01_GREEN` **12 PASS**. |

**Lưu ý:** Đối với test đầu tiên của helper mới, `ModuleNotFoundError` khi RED chứng minh thiếu implementation chứ không chứng minh trực tiếp mọi cáo buộc vật lý. Không đánh đồng test helper với mô phỏng dài hạn/packet differential trace.

## 3. Huấn luyện MATD3 thật trên CPU

Log cuối `CPU_EVIDENCE/026_final_actual_matd3_cpu_v387.log`: **4 worlds × 16 steps**, 64 replay transitions, **15 gradient updates**, không có MAC overflow. `radio_energy_j=77.6097583770752`, `energy_flight_j=77314.68711721897`, battery drain `77392.296875`; mean HELLO RF ≈0.06280 W, DATA RF ≈0.06236 W, **384 active-agent samples**. DS thông tin GCS giảm `64.64730334281921`, credit thực được báo `129.29460668563843`, **peer gossip reward=0**, dù raw counter `gcs_max_count_gain=624` (giữ làm telemetry chứ không làm nguồn reward mới).

Đây là bài **smoke CPU có optimizer thực**, không chứng minh tốt hơn baseline, convergence, ổn định về dài hạn hay chất lượng network PDR.

## 4. Vấn đề còn mở, không sửa sai mục tiêu khoa học

- **`X3-C03`, `X4-C02`:** RX idle yêu cầu *union của các khoảng phát trên đồng hồ*, trong khi `total_us` cộng main TX+source ACK sidecar. Số tổng `main_us`, `ack_us` **không đủ** xác định giao/chồng lấp để suy union chính xác. Muốn sửa phải instrument timestamp begin/end + differential event-trace với pinned UavNetSim, không được tự thay bằng `max(main,ack)` hay bỏ hạch toán để lấy PASS.
- **`X3-C10`:** PHY ACK sidecar của source UavNetSim dùng SIFS/phát ACK không cùng hàng đợi DATA; ép half-duplex strict có thể là một **mô hình mới**, không phải parity bitwise upstream. <https://github.com/Zihao-Felix-Zhou/UavNetSim>
- **`X5-C01`/`X5-C02`/`X4-C21`:** team belief Zhang Eq27/28 và GCS-delivery belief là **hai objective khác**. V387 bật reward GCS-uncertainty bounded + one-time crossing cho **Neighbor82**, không sửa lén baseline Zhang. Cần ablation cặp seed, tách `r1`/`r2`/GCS reward. Paper Zhang 2024 DOI <https://doi.org/10.1109/TIV.2024.3352581>.
- **`X5-C05`, `X1-C08`:** Temporal AoI weighted UQ8.8 còn sai khác; phải đọc age/generation của từng sample và đối chứng trước khi đổi `wp.exp(-eta*age)` hàng loạt. V387 chỉ sửa reward latch và metric/snapshot, **chưa** sửa decay.
- **`X3-C05/X3-C07/X3-C08/X3-C20`, `X4-C03/X4-C18`, `X2-C16/X2-C17/X2-C19`:** scheduler radio-ID fairness, nguồn RF khi UAV chết, collision, battery Kahan, MATD3 BatchNorm/mask và AMP cần RED exact+paper/source trước khi quyết định. **Không có kết quả độc lập cho những mã này**, xem báo cáo 97 mục.
- **`X5-C04`, `X1-C04`, `X2-C25/X2-C26`:** nhánh `train_joint_radio` và Vanilla baselines vẫn chưa được port đầy đủ. V387 active one-hop **không** đồng nghĩa fix legacy.
- **Full training 20k episodes, 1024 env, CUDA GPU/Clore/Kaggle, multi-seed, UavNetSim event-trace PHY/MAC bit-parity:** **chưa chạy**. Chính sách tiến độ: **CPU test trước, GPU sau**.

## 5. Hồi quy CPU và bàn giao

**Kết quả cuối toàn bộ test:** **1186 PASS, 0 FAIL, 74 SKIP, 20 DESELECTED (historical SHA-locked), 171.19 giây CPU**. Tệp `CPU_EVIDENCE/033_full_cpu_regression_v387_FINAL.log` ghi nguyên lệnh pytest và kết quả đầy đủ. Lượt trước 1185 PASS/1 FAIL (Zhang baseline) đã được giữ nguyên trong `034_first_final_Zhang_eq28_regression_1FAIL.log`, sửa bằng cờ ablation riêng thay vì bỏ test. Test mục tiêu sau sửa: `035_zhang_eq28_default_AND_one_shot_ablation_GREEN.log` 31 PASS/6 SKIP.

- Lệnh, danh sách 20 SHA-locked ancestor tests được công bố nguyên văn: `CPU_EVIDENCE/029_full_cpu_regression_command.json`. Không loại thêm test lỗi thật.
- Lần chạy đầu FAIL khi thiếu submodule trong worktree mới, không phải regression: `CPU_EVIDENCE/030_ABORTED_v387_many_failure.log`, `031_first_cpu_failure_trace.log`. Pin đã được khôi phục (`032_submodule_restored_target_GREEN.log`).
- Sau khi pin restored, lượt regression đầu có **1 FAIL thực trong Zhang Eq.(28)**: test `test_v383_zhang_claim_counterexamples.py::test_upward_recrossing_reward_matches_eq28_and_is_independent_of_truth` yêu cầu repeated upward crossing. Bản V387 one-shot trước đó bật mặc định trên mọi Neighbor82 world, vô tình phá Zhang baseline. Đã đổi factory mặc định `zhang_once_per_cell_v387=False`, bật rõ `True` chỉ trong trainer Neighbor82; tạo test riêng opt-in, `035...GREEN` 31 PASS/6 SKIP. Log 1 FAIL gốc `034_first_final_Zhang_eq28_regression_1FAIL.log`. Không xóa/loại test Zhang.
- Ma trận mỗi ID `97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv` và giải thích 97 ID `97_ISSUE_V387_CAUSES_TESTS_FIXES_AND_GAPS.md`. Các câu hỏi dùng source của người kiểm toán được gắn nguyên `Source_Agents` và `File_Line` vào CSV để tái kiểm tra.
- Full source archive phải chứa toàn bộ `.py`, config/yaml/toml, audit ZIP + bản đã giải nén, test RED/GREEN/log full suite, pinned UavNetSim source và Git pin/offline provenance; không đóng gói checkpoint/model weight/log render nặng. Dưới 45 MiB; bảng SHA256 manifest từng thành phần.
- **Cảnh báo LOC:** file `events_v67.py` và trainer/MASAC vẫn gần giới hạn 500; `inject_v67.py` đã vượt 500 từ baseline. Không tuyên bố mọi file dưới 500 nếu chưa tách kernel an toàn và chứng minh CPU parity.
