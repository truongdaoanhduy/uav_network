# V394 — DOMAIN 2: BÁO CÁO KIỂM TOÁN, SỬA LỖI VÀ NGHIỆM THU CPU

Phạm vi: Cảm biến · Bản đồ DS · Blackout/AoI · MAX/SUM Fusion · Reward và GCS.

> BÁO CÁO THỰC NGHIỆM CPU. Không chứng minh tính đúng CUDA, tính an toàn toán học toàn bộ trạng thái hay tính tương đương tuyệt đối Zhang/Xue. `CPU_PASS` là code + test trong các ca đã kiểm tra, không có nghĩa toàn bộ phân phối mô phỏng đã được định lượng.

## 1. Nguồn gốc mã, điều kiện môi trường và bảo toàn branch

- Baseline V394: commit `5c97de4ec7f81a81e069a49bffd1dca930899e6e` (untouched).
- Miền 1 đã sửa: commit `a9cb7807815fded017d46404dc40109e756001e8`.
- Miền 2 trên branch `fix/v394-domain2-cpu-20261211`, worktree `/home/aduy/Downloads/UAV_NETWORK_V394_D2_CPU_FIXES_20261211`.
- Full code xây dựng trên Miền 1 + Miền 2, không tự thay action/observation, không đổi Neighbor82 production sang DSDV.
- Warp 1.18.0, CPU x86_64. NVIDIA CUDA driver không khả dụng; GPU pass không có, không được khẳng định.
- Đối chiếu trực tiếp với 21 phát hiện trong D2 plan và source. ZIP gốc 33 files đính kèm bên trong full code ZIP.

## 2. Kết quả cuối

- **19/21** CPU_PASS theo mức kiểm thử từng vấn đề và hồi quy; **2/21** sửa một phần (`D2-18`, `D2-21`), không có 0-bằng-chứng giả là pass.
- Final combined CPU suite: **513 passed, 11 skipped (CUDA), 142 subtests passed**, log `FINAL_D2_D1_NEIGHBOR82_CPU_REGRESSIONS.log` (đã gồm 5/5 test DSDV lịch sử sau khi khai báo rõ ablation, xem `D2_V394_DSDV_HISTORICAL_REGRESSION2.log`).
- Real Neighbor82 CPU Warp run (seed 44, 18 steps, action send GCS): **102 DATA GCS / 102 application E2E ACK / 0 overflow / 51 GCS DS cells**. Log `D2_REAL_NEIGHBOR82_FLOW_PROBE.log`, executable regression `tests/test_v394_domain2_delivery.py`.
- Input effective V394: `routing_profile=neighbor82`, 6 UAV/3 blackout, `tau=.95`, `uncertainty_ceiling=1.0`, `static_raw_count=True`, `zhang_once_per_cell=True`, `enforce_xue_blackout_c3_v395=True`, `r_tp=0`, **`ds_aoi_eta=0.0` baseline**.
- AoI support `ds_aoi_eta>0` đã được sửa & test với eta=.02, **không được âm thầm kích hoạt** trong scenario V394 cũ. Bật eta sẽ thay đổi MDP và cần ablation thống kê độc lập.

## 3. Bảng tình trạng toàn bộ 21 phát hiện

| ID | Mức | Đánh giá | Nguyên nhân | Evidence log |
|---|---|---|---|---|
| **D2-01** | CRITICAL | `CPU_PASS` | Code cấm Zhang MAX + Xue AoI (eta>0), mặc dù raw counts đã giữ provenance riêng. | `D2_01_09_BEFORE.log, D2_01_09_AFTER.log` |
| **D2-02** | CRITICAL | `CPU_PASS` | Hợp nhất EWMA suy giảm sau khi giao gói và không sử dụng ledger_rx_age_s tại thời điểm nhận. | `D2_02_05_BEFORE.log, D2_10_11_AFTER_EXTRA.log` |
| **D2-03** | CRITICAL | `CPU_PASS` | V288 thưởng khám phá dựa vào map chỉ tồn tại trên UAV dù không giao về GCS trong blackout. | `D2_03_07_10_BEFORE.log, D2_03_07_10_AFTER.log` |
| **D2-04** | CRITICAL | `CPU_PASS` | Reward V288/GCS getter quên eta khi đọc UQ8.8/DS; có nguy cơ thưởng dù thông tin đã cũ. | `D2_10_11_AFTER_EXTRA.log` |
| **D2-05** | CRITICAL | `CPU_PASS` | World V79 hardcode aoi_ewma=True, branch raw-count không được phép, gây diễn giải UQ8.8 sai 256x. | `D2_02_05_BEFORE.log, D2_05_06_12_DELIVERY_E2E_GREEN.log` |
| **D2-06** | CRITICAL | `CPU_PASS` | MAX gain dùng số đếm UQ8.8 như integer thật và mất chống lặp/dao động tại nhiều origin. | `D2_05_06_12_DELIVERY_TEST.log, D2_05_06_12_DELIVERY_E2E_GREEN.log` |
| **D2-07** | CRITICAL | `CPU_PASS` | Nhận thưởng lặp khi crossing rồi uncrossing, trả thưởng false alarm và cộng đồng thời r_tp + Zhang bonus. | `D2_03_07_10_BEFORE.log, D2_07_PRODUCTION_ANTIFARM_REGRESSION.log` |
| **D2-08** | HIGH | `CPU_PASS` | Getter gcs_information_gain đọc `.numpy()` mỗi bước gây CPU/GPU stall và thay đổi state khi gọi lặp. | `D2_08_INITIAL_REGRESSION.log, D2_08_AFTER.log` |
| **D2-09** | HIGH | `CPU_PASS` | Observation localDS55/footprint95 trả view vào scratch buffer, bước sau overwrite dữ liệu bước trước. | `D2_01_09_BEFORE.log, D2_01_09_AFTER.log` |
| **D2-10** | HIGH | `CPU_PASS` | Thiếu per-UAV blackout dwell theta, legacy V79 không lọc send intention theo action mask và lưu stale dest nếu failed. | `D2_03_07_10_BEFORE.log, D2_10_TX_FAIL_CLOSED_AFTER.log` |
| **D2-11** | HIGH | `CPU_PASS` | tp_active bị gỡ sau khi DS decay xuống dưới ngưỡng, trong khi tp mission latch không mất. | `FINAL_D2_D1_NEIGHBOR82_CPU_REGRESSIONS.log` |
| **D2-12** | HIGH | `CPU_PASS` | Timestamp last-receive/latest không phân biệt gói mới thực sự kích hoạt bằng chứng, EWMA gen mới vẫn có thể lạm dụng novelty. | `D2_05_06_12_DELIVERY_TEST.log, D2_05_06_12_DELIVERY_E2E_GREEN.log` |
| **D2-13** | MEDIUM | `CPU_PASS` | CPU DS không bỏ sentinel gen=-1, thiếu eta validation và mass cap cho một false alarm. | `D2_BELIEF_BEFORE.log, D2_13_14_AFTER.log` |
| **D2-14** | MEDIUM | `CPU_PASS` | FP64 reference dùng cap n_eff=25 sai lệch Eq17; thiếu log-shift và kiểm tra NaN/negative. | `D2_BELIEF_BEFORE.log, D2_13_14_AFTER.log` |
| **D2-15** | MEDIUM | `CPU_PASS` | Code default tau=.90 và uncertainty_ceiling=.20 không khớp Zhang tau=.95 không gate phụ. | `D2_15_20_BEFORE.log, D2_BASELINE_FIXES_V2.log` |
| **D2-16** | MEDIUM | `CPU_PASS` | DS Warp thiếu guard negative/NaN; FP32 hủy chữ số khi logmf != logme; Deng bỏ hạng thấp ở 1e-7. | `D2_16_BEFORE.log, D2_16_AFTER4.log` |
| **D2-17** | MEDIUM | `CPU_PASS` | Mitigator dùng SUM bất chấp Zhang MAX, hover không tăng independent count sau cooldown, mask positive không clear. | `D2_BELIEF_BEFORE.log, D2_17_21_AFTER.log` |
| **D2-18** | MEDIUM | `PARTIAL_CPU_PASS` | RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287. | `D2_18_RNG_AFTER.log, D2_18_19_07_FOCUSED.log` |
| **D2-19** | MEDIUM | `CPU_PASS` | UQ8.8 saturates 65535 khi eta=0 và decay quá nhỏ làm lượng dương thành 0 vĩnh viễn. | `D2_01_09_BEFORE.log, D2_18_19_07_FOCUSED.log` |
| **D2-20** | LOW | `CPU_PASS` | x=y=1000 được kẹp sang ô19 dù domain DS là [0,1000). | `D2_15_20_BEFORE.log, D2_BASELINE_FIXES_V2.log` |
| **D2-21** | LOW | `PARTIAL_CPU_PASS` | Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool. | `D2_BELIEF_BEFORE.log, D2_17_21_AFTER.log` |

## 4. Phân tích từng nguyên nhân và bản sửa (kèm giới hạn)

### D2-01 — Mutual Exclusion of Zhang Eq. (16) MAX Fusion and Xue Eq. (9) AoI Freshness Decay

- **Nguyên nhân gốc:** Code cấm Zhang MAX + Xue AoI (eta>0), mặc dù raw counts đã giữ provenance riêng.
- **Cách sửa chính:** Cho phép MAX + AoI nếu static_raw_count=True; từ chối tổ hợp UQ8.8 không có eta và provenance sai.
- **Thí nghiệm, chứng cứ và giới hạn:** Khởi tạo/validation RED->GREEN; baseline V394 vẫn eta=0 theo frozen scenario.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-02 — Xue Eq. (9) Upload-Time Mass Discounting Replaced by Continuous Post-Delivery EWMA Count Decay; `ledger_rx_age_s` Dead in Warp

- **Nguyên nhân gốc:** Hợp nhất EWMA suy giảm sau khi giao gói và không sử dụng ledger_rx_age_s tại thời điểm nhận.
- **Cách sửa chính:** Thêm fusion_v395; chiết khấu bằng exp(-eta*receive_delay) một lần, giải mã số đếm tương đương và giữ snapshot GCS qua thời gian.
- **Thí nghiệm, chứng cứ và giới hạn:** m(F): .8*0.5=.4; hai nguồn MAX=.8 và SUM=.88; không tự decay khi t=999. CUDA chưa thử.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-03 — Xue Verification-Disallowed-in-Blackout Constraint (`C3 / Eq. 18`) Violated in `mission_v288.py` and `_reward_v79`

- **Nguyên nhân gốc:** V288 thưởng khám phá dựa vào map chỉ tồn tại trên UAV dù không giao về GCS trong blackout.
- **Cách sửa chính:** Cờ enforce_xue_blackout_c3_v395 mặc định True: reward dùng DS tại GCS; local-only không còn xác minh.
- **Thí nghiệm, chứng cứ và giới hạn:** Test riêng: local-only 0, có GCS 1; giữ Zhang-only ablation riêng để so sánh.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-04 — `mission_v288.py` and `gcs_information_gain_v387.py` Omit `exp(-eta * age)` Decay in UQ8.8 Mode

- **Nguyên nhân gốc:** Reward V288/GCS getter quên eta khi đọc UQ8.8/DS; có nguy cơ thưởng dù thông tin đã cũ.
- **Cách sửa chính:** Cùng fusion_v395 (eta) cho V288 và GCS information gain; chặn trùng r_tp.
- **Thí nghiệm, chứng cứ và giới hạn:** Kiểm thử công thức và hồi quy; chưa có independent reward gradient sensitivity trên nhiều eta.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-05 — Hardcoded `aoi_ewma=True` in `WarpParallelMissionV79.__init__` Breaks `static_raw_count=True`, Kills Monotonic MAC Branch & Causes 256× Amplification

- **Nguyên nhân gốc:** World V79 hardcode aoi_ewma=True, branch raw-count không được phép, gây diễn giải UQ8.8 sai 256x.
- **Cách sửa chính:** World dùng (not static_raw_count), bỏ NotImplemented raw; bộ nguồn cung cấp monotonie counts và ACK generation.
- **Thí nghiệm, chứng cứ và giới hạn:** Test thực 18 bước: 102 DATA, 102 E2E ACK, overflow0; 3 ca packet-level RAW/UQ8.8 pass; chỉ seed44 một kịch bản.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-06 — 256× UQ8.8 Scaling Inflation & Unbounded EWMA Oscillation / Hover Farming in `gcs_max_gain_v364` / `peer_max_gain_v364`

- **Nguyên nhân gốc:** MAX gain dùng số đếm UQ8.8 như integer thật và mất chống lặp/dao động tại nhiều origin.
- **Cách sửa chính:** Bộ nhớ HWM pos/neg mỗi cell; gain tăng chỉ khi vượt mức cao nhất, UQ8.8 chia 256 đúng.
- **Thí nghiệm, chứng cứ và giới hạn:** Gói trùng/nguồn mới không tăng HWM; 256 raw = 1 count. Các counters lưu trên GPU device.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-07 — Target Discovery Oscillation Farming (`once_per_cell=0`), False-Positive Payment & Double-Rewarding in `mission_v288.py`

- **Nguyên nhân gốc:** Nhận thưởng lặp khi crossing rồi uncrossing, trả thưởng false alarm và cộng đồng thời r_tp + Zhang bonus.
- **Cách sửa chính:** Neighbor82 default once-per-cell=True, truth gate, Xue C3, r_tp=0, fail closed nếu dùng V288+rtp khác 0.
- **Thí nghiệm, chứng cứ và giới hạn:** Test không thưởng local/false/repeat; old Zhang Eq28 recrossing chỉ khi ablation explicit.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-08 — `gcs_information_gain_v387.py` CUDA Device-Mismatch Crash, Synchronous `.numpy()` Stall, Side-Effecting Getter & Missing `done[e]` Guard

- **Nguyên nhân gốc:** Getter gcs_information_gain đọc `.numpy()` mỗi bước gây CPU/GPU stall và thay đổi state khi gọi lặp.
- **Cách sửa chính:** Hợp nhất trực tiếp Warp, reduce tensor trên device; cache last_ep,last_step và reset chọn lọc.
- **Thí nghiệm, chứng cứ và giới hạn:** Nhiều lần đọc cùng tick trả cached value; next tick mới update; không đo CUDA throughput vì chưa có driver.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-09 — Persistent Scratch Buffer Aliasing Silently Overwrites Stored Observations in `zhang_local_ds_v280.py` and `zhang_eq26_footprint_v287.py`

- **Nguyên nhân gốc:** Observation localDS55/footprint95 trả view vào scratch buffer, bước sau overwrite dữ liệu bước trước.
- **Cách sửa chính:** Trả copy=True cho cả hai output; snapshot bất biến.
- **Thí nghiệm, chứng cứ và giới hạn:** Cả hai trường hợp alias RED->GREEN trên CPU.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-10 — Missing Per-UAV Blackout AoI Counter $\theta_t^k$ (Xue Eq. 8, 15, 20) & Unmasked Blackout TX in Legacy `WarpParallelMissionV79`

- **Nguyên nhân gốc:** Thiếu per-UAV blackout dwell theta, legacy V79 không lọc send intention theo action mask và lưu stale dest nếu failed.
- **Cách sửa chính:** Thêm theta/norm, reset chọn lọc, penalty opt-in; V79 dùng unfailed mask resolver; xóa stale dest=-1.
- **Thí nghiệm, chứng cứ và giới hạn:** theta 5 bước=5, norm 5/30; 2 env selective reset; fail/mask phải không gửi. Blackout penalty mặc định 0 để giữ reward baseline.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-11 — Post-Delivery Decay in `_reward_v79` Drops `tp_active` While `tp` Remains Latched, Causing Mission-Success vs. Reward Divergence

- **Nguyên nhân gốc:** tp_active bị gỡ sau khi DS decay xuống dưới ngưỡng, trong khi tp mission latch không mất.
- **Cách sửa chính:** Bỏ unlink true-positive trong reward decay; chỉ quản lý false-positive unlatch hợp lệ.
- **Thí nghiệm, chứng cứ và giới hạn:** Sửa source + hồi quy 513 PASS; chưa có dedicated test GCS TP latch decay nhiều lần.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-12 — `mac_delivery_v383.py` Drops Novel EWMA Observations from Gain Metrics, Lets Stale Confirming Uploads Claim Zero-Delay AoI Bonus & Non-EWMA Timestamp Desync

- **Nguyên nhân gốc:** Timestamp last-receive/latest không phân biệt gói mới thực sự kích hoạt bằng chứng, EWMA gen mới vẫn có thể lạm dụng novelty.
- **Cách sửa chính:** Tách gcs_trigger_gen/rx_us; accepted gain theo tăng count; stale packet không lùi gcs_latest, E2E true.
- **Thí nghiệm, chứng cứ và giới hạn:** Test many origins, older novel packet and EWMA gen without higher counts; GCS latest monotonic.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-13 — `dempster_shafer.py` Sentinel Bypass (`gen_ts_s < 0`), Missing `eta` Validation, Rejuvenation Discounting, Negative Mass Leak & Uncapped Single-FA Confirmation

- **Nguyên nhân gốc:** CPU DS không bỏ sentinel gen=-1, thiếu eta validation và mass cap cho một false alarm.
- **Cách sửa chính:** Bỏ slot chưa xác nhận, eta>=0, clamp mass, mặc định max_mass=.8 (uncapped None explicit), UQ8.8 validate.
- **Thí nghiệm, chứng cứ và giới hạn:** 5 hàm CPU test red/green, historical raw likelihood test chuyển explicit max_mass=None.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-14 — `v149_ds_reference.py` Independent `n_eff_cap=25` Clamping Destroys Zhang Eq. (17), Unshifted FP64 Underflow Crash & Silent NaN Propagation

- **Nguyên nhân gốc:** FP64 reference dùng cap n_eff=25 sai lệch Eq17; thiếu log-shift và kiểm tra NaN/negative.
- **Cách sửa chính:** StableDSOptions default cap=None, log-domain stable shift, kiểu float64 nội bộ, lỗi NaN/negative fail-fast.
- **Thí nghiệm, chứng cứ và giới hạn:** Thử 30/25 counts, near-singular, NaN; không khẳng định parity tất cả GPU/cap modes.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-15 — Default `confirm_th=0.90` & `ds_uncertainty_ceiling=0.20` Drift from Zhang (2024) Table II ($\tau=0.95$, No Ceiling)

- **Nguyên nhân gốc:** Code default tau=.90 và uncertainty_ceiling=.20 không khớp Zhang tau=.95 không gate phụ.
- **Cách sửa chính:** Đổi defaults .95/1.0 tại GPUWorldV79Params và DS correlation helper; explicit YAML/user override giữ nguyên.
- **Thí nghiệm, chứng cứ và giới hạn:** Cấu hình Neighbor82 hiệu lực đã in tau=.95, ceiling=1.0; YAML cũ chưa bị sửa.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-16 — `_ds_v79` Missing Negative/NaN Input Guards, FP32 Asymmetric Cancellation (`mf != me`) & `_deng_norm_v79` `1e-7` Cutoff

- **Nguyên nhân gốc:** DS Warp thiếu guard negative/NaN; FP32 hủy chữ số khi logmf != logme; Deng bỏ hạng thấp ở 1e-7.
- **Cách sửa chính:** wp.float64 log evidence internals (fp32 output), validation, giảm cutoff entropy 1e-30, cập nhật call ABI.
- **Thí nghiệm, chứng cứ và giới hạn:** Đối chiếu oracle asymmetric 10000/13684, invalid count, full CPU regressions; CUDA chưa chạy.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-17 — `ds_correlation_mitigation.py` Hardcodes SUM Fusion, Freezes `indep_pos_hits` on Hover & Never Clears `uav_pos_mask`

- **Nguyên nhân gốc:** Mitigator dùng SUM bất chấp Zhang MAX, hover không tăng independent count sau cooldown, mask positive không clear.
- **Cách sửa chính:** Thêm fusion_mode=zhang_max default, last_indep_pos_step, mask clear khi net negative evidence chiếm ưu thế.
- **Thí nghiệm, chứng cứ và giới hạn:** Test 11 ticks cooldown 5 -> 3 independent observations, support negative mask release.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-18 — Sensing RNG Hazards: Legacy `_sense_visible_v79` Overflow & FoV Coupling, Silent RNG Stream Switch in `sensing_v267.py` & Unchecked Bitfield Packing

- **Nguyên nhân gốc:** RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287.
- **Cách sửa chính:** Per-cell draw độc lập + mask 13/19/11/3/9 bits, sensor mode truyền explicit; FoV common-cell parity CPU.
- **Thí nghiệm, chứng cứ và giới hạn:** Supported key-domain tests PASS; episode>=524288 vẫn có thể alias do 19-bit field (ngoài scene_v240 guard), CUDA CRN parity chưa thử.
- **Trạng thái kết luận:** `PARTIAL_CPU_PASS`.

### D2-19 — UQ8.8 Fixed-Point Saturation Ceiling (`255.996`) When `ds_aoi_eta == 0.0` and Zero-Trap Underflow Below `0.001953`

- **Nguyên nhân gốc:** UQ8.8 saturates 65535 khi eta=0 và decay quá nhỏ làm lượng dương thành 0 vĩnh viễn.
- **Cách sửa chính:** Cấm UQ8.8 eta0 (yêu cầu raw-count), giữ ít nhất 1 LSB khi lượng dương nhưng làm tròn 0.
- **Thí nghiệm, chứng cứ và giới hạn:** Lặp sensing sau t=400s vẫn positive>=1 LSB; dtype bounded ushort.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-20 — Domain Boundary Inconsistency at `x == 1000.0` / `y == 1000.0` Across Sensing, Local DS & Blackout Kernels

- **Nguyên nhân gốc:** x=y=1000 được kẹp sang ô19 dù domain DS là [0,1000).
- **Cách sửa chính:** Dùng >=1000 ngoài domain trong sensor/local map; unknown thay vì alias ô biên.
- **Thí nghiệm, chứng cứ và giới hạn:** Test local DS x=1000 -> unknown (F=0,U=1), source half-open; blackout shape contract giữ nguyên.
- **Trạng thái kết luận:** `CPU_PASS`.

### D2-21 — Harness & Utility Validation / Hardcoding Bugs (`peer_ds_evidence_v340.py`, `aoi_metrics.py`, `coverage_metrics.py`, `keyed_rng.py`, `gimbal_cone.py`)

- **Nguyên nhân gốc:** Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool.
- **Cách sửa chính:** Peer harness chấp nhận steps/device param; validate dt/bounds/dedup/uint32; gimbal slew validation.
- **Thí nghiệm, chứng cứ và giới hạn:** CPU helpers PASS; run_peer_then_mule_v340 vẫn chọn device=cpu, GPU harness/eval chưa port nên chưa toàn phần.
- **Trạng thái kết luận:** `PARTIAL_CPU_PASS`.

## 5. Các bất biến nghiên cứu đã giữ và đánh đổi chủ động

- Zhang-only historical tests V288/V357/V364/V383, và DSDV V394 anti-farming được chạy ở **ablation riêng** `enforce_xue_blackout_c3_v395=False, zhang_require_truth_v395=False`; production Neighbor82 giữ True. Không sửa test để bỏ qua thất bại, mà xác định rõ nhiệm vụ mỗi chế độ.
- Zhang/MAX Eq16 vẫn sử dụng MAX theo nguồn với raw counts; Xue/AoI Eq9 chiết khấu khi nhận GCS nếu eta>0; legacy SUM+UQ8.8 có đường chạy explicit riêng.
- D2R-02 giữ `floor(x/50)` và vùng [0,1000), D2R-03 giữ gimbal CPU-only, D2R-04 giữ hằng số alias Deng để tương thích, D2R-05 MAC next_pid multi-radio race chưa động tới (không có song song hóa MAC theo radio trong CPU engine).
- Một cảnh báo D2R-01 trong raw audit đã được thẩm định là false positive, không ghi thành lỗi thứ 22.
- Khi đã loại double reward `r_tp=0`, thang thưởng/gradient thay đổi so với baseline cũ, phải đo hậu kiểm hiệu năng trước khi dùng benchmark scientific.

## 6. Hai điểm chưa thể ghi CPU_PASS đầy đủ

1. **D2-18 (PARTIAL):** FoV CRN parity và các key trong miền hợp lệ đã test CPU; `episode >= 524288` có thể trùng sau mask 19bit ở legacy scene_v240=False. V394 production scene_v240 có guard. CUDA parity test skipped vì chưa có driver. Cần fail-closed hoặc mở rộng mã hóa nếu mục tiêu >524287 episodes.
2. **D2-21 (PARTIAL):** Validation CPU và peer_steps đã sửa; runner peer-only vẫn có đường `device=cpu` cố định, không có CUDA harness. Chưa port GPU để tránh trái yêu cầu CPU-first.

## 7. Vết kiểm thử và tài liệu gốc

- `STATUS_21.csv` & `.json`: bảng máy đọc từng lỗi, severity, patch, log trước/sau, giới hạn.
- `D2_ORIGINAL_FIX_PLAN.md`: phương án thẩm định từ ZIP 30 agent do user cung cấp; báo cáo này đã kiểm tra lại bằng code và CPU.
- `PATCH_V394_D2.diff`: diff từ commit Domain1 tới Domain2 mới, chỉ chứa thay đổi tracked; source unit test mới cũng trong ZIP.
- `D2_*BEFORE*.log` ghi red/repro; `D2_*AFTER*.log` ghi green; `FINAL_D2_D1_NEIGHBOR82_CPU_REGRESSIONS.log` nghiệm thu.
- `D2_REAL_NEIGHBOR82_FLOW_PROBE.log`: GCS DATA/ACK từng bước 0..17. V394 original base và D1 original không bị viết đè.

## 8. Cách chạy lại trên máy Sandbox

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V394_D2_CPU_FIXES_20261211
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v394_domain2*.py tests/test_v394_domain1_fixes.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v383_* tests/test_v384_* research/zhang_xue/tests
git diff --check
```

## 9. Chưa đụng tới Miền 3–5

- Kết quả này chỉ riêng Miền 2 và hồi quy tích hợp với Miền 1; các lỗi Domain3–5 audit **chưa được tuyên bố giải quyết**.
- Trước khi GPU: cần rà CUDA synchronization, race trong D1/D5, test Warp FP32/FP64 precision và anti-farming với nhiều seed và horizon1000.
- Cần đo ablation eta=0 so với eta=.02, PDR, GCS truth, reward scale; không dùng một test deterministic để tuyên bố paper parity.
