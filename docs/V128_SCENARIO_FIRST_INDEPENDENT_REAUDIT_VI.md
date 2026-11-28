# V128 — ĐÁNH GIÁ ĐỘC LẬP KỊCH BẢN TRƯỚC BASELINE (28/11/2026)

## A. Phạm vi, nguồn gốc, giới hạn lời khẳng định

**Đầu vào:** ZIP `UAV_V127_BUGFIXES_ACTION_PILOT_CONSOLIDATED_C01_C102_20261128.zip` SHA256 `0ada1e60a902dda400a0c3e37f705bd129557e8a65ca44cdeaae37dc5d212b36`; 651 ZIP entries, 2,173,006 bytes. Sau cold-extract kiểm tra lại chính mã nguồn V127: root 461/461, research 140/140 SHA PASS; policy 0 violations. V127 kế thừa commit `6cdbf6d54acf01b5a6a94454bcf2ba430cc4284a`. V128 được xây từ đúng file nguồn đã đính kèm, không sửa `uav_network/algorithms/` và KHÔNG thay đổi hai YAML canonical.

**Ba loại bằng chứng không được nhầm:** (1) kiểm tra hash/test chứng nhận file tương ứng và tính đúng đối với test; (2) heuristic/CRN pilot chỉ đo mẫu nhỏ, không chứng nhận cảm biến thực; (3) scientific validity cần đo ngoài mẫu, packet-event parity, tách tham số, convergence, full 900 bước. Không có giấy chứng nhận Q1/A* chung cho một kịch bản.

**Kết luận bắt buộc:** `SCENARIO_FROZEN=false`. KHÔNG học MATD3/MASAC hoặc tune policy khi G01–G07 chưa có bằng chứng đủ; G08 chỉ được chấp nhận về giao diện và action A0, không suy ra hội tụ. Không tự động thêm action. Một chương trình `pytest` pass không suy ra physical validity.

## B. Sơ đồ full flow và bất biến thiết kế

1. World reset: 1.000 × 1.000 m, grid 20 × 20 (50m/cell), 15 target tĩnh, 5 building cylinder, 2 blackout circles, 6 UAV khởi tạo. `GCS_POS_M=(50,50,15)` là **trạm cố định với antenna cao 15 m**, không phải UAV thứ bảy bay ở z15. Có 7 radio/node, UAV cố định `z=50m`, `horizon=900`, `dt=1s`.
2. Mỗi UAV local observation v2 549 features; actor adapter thêm scalar GCS distance + route mask 3 = 553; centralized critic nhận joint features 6 × 553 = 3318. Motion A0 `continuous[-1,1]^2` -> desired vxy (m/s) -> 66-candidate acceleration-limited kinematic shield -> update physical state. CPU `env.step` nhận velocity m/s, Warp nhận normalized vector; bắt buộc `step_normalized_xy_2d` adapter khi so parity.
3. App `compact_3` (`0=NO_APP_SEND`, `1=GCS_SEND`, `2=PEER_SEND`) là lựa chọn mạng, KHÔNG phải categorical learned action của baseline. Bộ local deterministic `event_driven_comm_action` chọn theo mask; HELLO/DV control plane vẫn phát khi app NO_SEND. `enable_peer_dissemination=false`, `enable_data_mule_forwarding=false` canonical; route multi-hop về GCS vẫn tồn tại.
4. Sensing với nadir camera radius 50m, `Pd=0.85, Pf=0.03`; building occlusion ba chiều; sensor dùng ground truth **chỉ bên trong simulator để phát measurement và tính reward**, tuyệt đối không oracle target trong actor hoặc routing. CRN pilot counter-keyed chỉ trên CPU; canonical sequential RNG. Muốn dùng CRN parity trên Warp cần implement chính xác matching key, không tự giả định đã có.
5. `Dempster-Shafer` active: prior `(mT,mF,mU)=(0,0,1)`, `mf=me=.8`, `confirm_th=.90`, ignorance<=.20, provenance raw_u16_count, SUM across origins. `ds_aoi_eta=0` nghĩa AoI không làm discount khối DS; AoI có reward/metrics riêng. Mỗi sensor positive làm tăng positive count, negative tăng negative; phép fusion có thể over-confirm vì phụ thuộc mẫu.
6. Packet: dirty evidence -> local GCS-bound DATA request -> queue -> MAC/PHY/ACK/retries/routing -> GCS origin-tag ledger -> DS confirmation tại GCS -> reward/termination. CPU ứng dụng làm việc theo microsecond event, Warp mô hình CSMA/CA surrogate. 70 + 8·k byte/frame (mã hiện hành), không đồng nhất kích thước payload UavNetSim upstream 1024-byte reference; tối đa 62 entries/frame **không phải** tổng số ô dirty.
7. Reward first visit exploration + delivered TP, penalty FP, AoI, safety/shield, energy. `w_p2p=0` và `lambda_b=0` ở Base: **không có direct peer-info reward/airtime penalty**; năng lượng TX vẫn có thể ảnh hưởng, nhưng không được claim có learned VoI networking. Termination hiện tại theo `gcs_tp_latch` (ever-confirmed), còn `gcs_tp_active` có thể xuống 0 sau contradictory DS.

**Source anchors:** `communication/common.py:24–84`; `belief/dempster_shafer.py:19–49,143–170`; `environment/configuration.py:100–185`; `environment/transition.py:190–215,409–484`; `communication/delivery.py:125–137`; `gpu/mission_v80.py:34–103`; `gpu/kernels/mac_v67.py:260–269`; `learners/actor_adapter.py`; `uav_network/algorithms/baselines/canonical_continuous.py`; YAML canonical.

## C. Kết quả rà soát action: hành động nào có ý nghĩa khoa học?

| Thành phần | Có học trong A0? | Đối chứng / tác động | Quyết định | Lý do |
|---|---|---|---|---|
| Desired XY continuous (2 chiều) | Có | Action thay đổi quỹ đạo, coverage, năng lượng, tiếp cận radio | **GIỮ** | Chính điều khiển hành vi tìm kiếm/network mobility |
| `v_z` | Không | z=50m cố định, không tích hợp physics vertical | **LOẠI** | Action rỗng, chỉ làm tăng chiều và sai checkpoint |
| Speed head riêng | Không | Norm của 2D vxy đã điều khiển tốc độ | **LOẠI** | Redundant; speed coupled sensing phải hiệu chuẩn trước |
| `tx_power` learned | Không | Default 0.1W; direct airtime reward=0; nếu thêm, cần utility under RF stress + interference/energy causal ablation | **GIỮ FIXED** | Varying TX không chứng minh một quyết định có giá trị dài hạn với network currently sparse |
| Learn SEND/HOLD / VoI | Không | V125 5 seeds×300: every-2 delivery gần bằng every-step; reward không tăng, bytes/airtime cần đo chi tiết | **CONTROLLER** | Không biến heuristic thành claim learned communication |
| Learn `PEER_SEND` / role mule | Không | Base PEER OFF; có route multi-hop, nhưng application dissemination OFF | **KHÔNG THÊM** | Không có actuator riêng / verified improvement;
| Gimbal yaw / optical zoom | Không | V127 tổng hợp 3 seeds/300, không có per-seed raw pilot hay executable launcher | **OFF** | CPU-only, sensor model/angular calibration thiếu, Warp parity chưa có |
| `Pd(|v|)` speed-dependent | Không | V127 summary 3-seed ghi 0 FP, **không** tương đương tỷ lệ FP quần thể =0 | **PHASE 3 RESEARCH** | Falanga/Spasojevic hỗ trợ qualitative perception-motion coupling, không định lượng `Pd(v)` của camera dự án |

### Counterexample sửa kết luận V127 về `mf_wide`

`m_T(n,0)=1-(1-m_f)^n` với n positives nếu không negative, từ `counts_to_canonical_ds_stable()`. Khi `m_f=.6`, ba positives dẫn tới `m_T=.936`, `m_U=.064`; vượt cả `confirm_th=.90` và `uncertainty_ceiling=.20`. **Vì vậy `mf_wide<=.60` không ép được zoom Narrow.** Muốn chứng minh lợi ích Zoom, cần sensor calibration (GSD/blurring/resolution/FoV), reliability/verification rules được định nghĩa trước và held-out experiment; không dùng threshold mang tính ad hoc để ép artificial action utility.

CRN chỉ sử dụng cùng random variate keyed theo sự kiện để so sánh công bằng hơn; KHÔNG loại bỏ hoàn toàn stochastic variance và càng không biến 0 FP trên 3 seeds thành 0% FP. Không tự bật `mf(zoom)` hoặc `Pd(v)` trong bản canonical.

## D. 8 scientific gates bắt buộc trước khi freeze — trạng thái V128

| Gate | Tình trạng | Cần chạy và chứng minh | Không được nhầm |
|---|---|---|---|
| G01 — DS TEMPORAL | **BLOCKED** | 5–20 maps/seeds ×900, marked temporal rho 0,.5,.7, cooldown/discount, raw TP/FP GCS, step trace và bootstrap CI | No correlation parameters calibrated; iid CRN pilot không bao trùm correlated sensor |
| G02 — SENSOR QUALITY | **BLOCKED** | Nguồn thật hoặc benchmark camera Pd/Pf với tốc độ, góc, độ cao, GSD; verify target distribution | `Pd=.85 Pf=.03`, `mf=.8` là giả định khác nhau, chưa khớp reliability |
| G03 — RF/ENERGY | **BLOCKED** | Factorial RF noise, building loss, TX 0.1W, sampled channel substeps, PDR/latency/energy/traces | `4.3896e-13` Base vs `4e-11` RFstress ≈91.13x, còn PEER/MULE cùng thay |
| G04 — UavNetSim | **BLOCKED** | Matched packet bytes/payload/ACK, DIFS/SIFS/backoff/hidden terminal, queue/TTL, receive events SimPy vs Warp | Surrogate is not verified equivalent to upstream simulator |
| G05 — CPU↔GPU WHOLE WORLD | **BLOCKED** | Same seed, same topology, same normalized motion/comm, compare every tick positions, DS, ledgers, queue, PDR, reward, terminated/truncated; tolerances declared | 4096×900 no-reset invariant test is **not** parity |
| G06 — NON-ORACLE MISSIONS | **BLOCKED** | Independent 900-step maps with deterministic non-oracle reference controller; report discovery, delivery, coverage, AUC, FP, energy, QoS | 64×100 smoke and sector-patrol pilot do not show learned success |
| G07 — TERMINAL SUCCESS | **BLOCKED** | Formal contract ever-confirmed vs current active, delivered target freshness/FP with contradictory evidence & test single-cell drop | C39 demonstrates possible 14 ever vs 13 active; do not quietly change reward/termination |
| G08 — LEARNER CONTRACT | **PARTIAL** | Validate actor 553/critic 3318, action masks and adapter, replay raw safe transformation, checkpoint ABI, deterministic local comm, clone baseline; after freeze run multi-seed learning curves | `compact_3` exists in env, but canonical actor is only continuous XY |

## E. Đánh giá riêng 4 fixes V127: ĐÚNG HƯỚNG nhưng phạm vi kiểm chứng còn thiếu

* `C19`: `obs_dim=obs+1+mask_dim` thay `obs+4`. Đúng cho schema mask future, giữ nguyên 553 hiện tại; `state_dim=6*obs_dim` vẫn hard-coded 6 nhưng scenario đóng đinh 6. Không gọi semantic-level actor parity pass từ string test.
* `C100`: skip cặp đều cạn pin tại 2-step lookahead hợp logic nếu stationary dead UAV nằm ngoài active collision constraint. Tuy nhiên **cặp một sống một cạn** vẫn phải được check; cần CUDA adversarial pair tests với geometry và fail-closed, không chỉ grep source. Bổ sung bits 16/32 vào telemetry là đúng.
* `C101`: chặn negative/NaN/Inf reward đúng hướng fail-closed CPU và GPU, có thể tái chạy dynamic test. Đây là ràng buộc thiết kế `reward coefficients≥0`; không chứng minh reward physical balancing.
* `C102`: cập nhật GPU `gcs_last_rx_us` với `new_info!=0` match cách CPU tính `gcs_last_novel_rx_us` cho phần thưởng AoI. **Cần chú ý** CPU còn `gcs_last_rx_us` theo timestamp mới nhất khác với `last_novel`; vừa sửa tên GPU variable có nguy cơ semantic drift khi module khác dùng latest freshness. V127 test kiểm tra chuỗi source, không phải packet-event parity. Đề xuất tách `last_novel`/`last_latest` semantic hoặc alias có hợp đồng rõ, test out-of-order with same-origin counts/no novel case / cross-origin older gen / out-of-order ACK.

## F. Rà soát 102 mã và các giỏ trạng thái

V127 ghi 38 `CLOSED_VERIFIED_IN_CODE`, 31 `RETIRED_OR_LOCKED_SCOPE`, 3 `DOCUMENTED_ABI_OR_RUNNER_CONTRACT`, 30 `SCIENTIFIC_GATE_G01_G08`. **Sổ quản trị đúng là 102 mã duy nhất, nhưng tên giỏ 'closed' không nhất thiết có đủ dynamic evidence**. Bản V128 giữ nguyên nguyên văn registry, bổ sung cột phản biện, không làm giả rằng scientific gates đã đóng.

Những mã V127 cho `RETIRED_OR_LOCKED_SCOPE` nhưng vẫn cần theo dõi live: `C49` repeated dirty data, `C51` canonical labeling (wrapper đã pin nhưng cần dry-run provenance), `C59` >62 dirty threshold/priority, `C60` stale HELLO next hop, `C63` changed route cache backcompat, `C71` missing per-seed historic action traces; `C89` Bayes dead legacy code nằm trong repo cần **scope freeze / compatibility** chứ không xóa bừa. Không thay các fixed modules cho những điểm này khi chưa có RED test hiện hành. Các mã 30 science chưa được coi là code bugs.

**Đính kèm:** `outputs/v128_scenario_first/V128_ALL_C01_C102_REVIEW.csv` và `V128_ALL_C01_C102_REVIEW_VI.md` có từng ID, nguyên nhân của V127, bucket gốc, quyết định V128 và bằng chứng cần chạy. Chi tiết số dòng nguồn được giữ trong `V126_to_V127_source.diff`, các file source chính, và các test V127/V128.

## G. Kiểm định Warp song song: yêu cầu cấp độ kiểm chứng

- **CPU**, deterministic unit tests và per-seed trace. Ground-truth taint test: thay `true_targets` nhưng giữ đúng local observation fixture, policy action không được đổi; chỉ reward/measurement generator thay theo định nghĩa.
- **CUDA unit/parity**: cùng chuẩn float32/timestep, scenario exact SHA; khởi tạo `WarpParallelMissionV80` 6 UAV, kernel and safety reasons. So số lượng giải mã bit, energy, termination và queue counters với CPU trong tolerance tính toán đã đăng ký.
- **Scalability**: 4096 worlds × 900 GPU; log sticky errors every 150 tick; peak VRAM, nonfinite, overflow, dead-pair skip, no auto-reset. Kịch bản RF stress phải ghi reset semantics riêng. Gate này chỉ chứng nhận hiệu năng/vệ sinh workload đã quan sát.
- **Packet-level**: đối chiếu upstream UavNetSim SimPy theo cùng event stream, size, channel, random backoff; khácness do event order phải mô tả, không tự dùng `uavnetsim_equivalent=true`.
- **Training**: sau freeze, đảm bảo canonical MATD3/MASAC đúng SAC entropy/TD3 twin critics, continuous only, decentralized actor/centralized critic; 3–5 training seeds ×900, mỗi 100 ckpt held-out, JSONL all episodes, gradients, |a| saturation, PDR, coverage, AUC, FP/TP, throughput, energy and 95% CI. Không dùng smoke `64×100` làm hội tụ.

## H. Phân loại paper vs giá trị tự thiết kế

**Primary sources đã tìm và kiểm tra:** Zhang et al. 2024 IEEE *Transactions on Intelligent Vehicles*, DOI `10.1109/TIV.2024.3352581` — DS belief maps, multi-UAV search (không suy rằng paper chuẩn hóa mọi `mf/Pd` tại đây). Zeng et al. 2019 IEEE *Transactions on Wireless Communications*, DOI `10.1109/TWC.2019.2902559` — propulsion model, không hàm ý aircraft measured. Su et al. 2014, `10.1002/int.21695`; Shafer 2016, `10.1016/j.ijar.2016.05.003` — DS dependent evidence. Zihao Zhou et al. ICCC 2025 UavNetSim-v1 DOI `10.1109/ICCC65529.2025.11149314`, upstream `https://github.com/Zihao-Felix-Zhou/UavNetSim-v1` — discrete-event protocol source, không bit parity với Warp. Al-Hourani et al. Globecom 2014, DOI `10.1109/GLOCOM.2014.7037248` — statistical air-ground channel, không chứng minh 12 dB/building heuristic. Falanga et al. 2018 `https://arxiv.org/abs/1804.04811` và Spasojevic et al. 2020 `https://arxiv.org/abs/2005.13986` — coupled perception/motion, **không phải** đúng hàm `Pd(v)` số cụ thể. Popović et al. 2020 *Autonomous Robots*, DOI `10.1007/s10514-020-09903-2` — FoV vs resolution tradeoff; không quy định `mf_wide<=0.60`.

**Parameter tự chọn/heuristic:** map 1km, 15 targets, GCS (50,50,15), 5 buildings/2 blackout, `mf=me=.8`, Pd .85/Pf .03, threshold .90, RSSI noise, building extra loss=12dB, `lambda_b=0`, `w_p2p=0`, speed-dependent pilot values, FoV 35/50/75m, heuristic local `event_driven_comm_action`, 62 entries cap, and DS+AoI synthetic score. Từng quyết định có thể hợp lệ khi công bố rõ giả định, nhưng không được gắn nhãn 'bằng chứng reviewer/Q1 đã chuẩn hóa'. ICRA/IROS/ICCC là **hội nghị**, không gọi là Q1 tạp chí; quartile Q1 tùy năm/cơ sở dữ liệu được khai báo.

## I. Phạm vi công việc V128

* Đã giữ nguyên source active và DS-only. Thêm test động bác bỏ đề xuất Zoom, source provenance, GCS fixed, full registry set và numeric validation CPU/GPU.
* Kịch bản chưa thể tuyên bố hết conflict chỉ vì khóa hết 102 ticket. **Không tự chỉnh config để vượt gate**, không thay đổi pure continuous learner.
* GPU results của lượt chạy độc lập nằm trong `outputs/v128_scenario_first/` nếu có thể thu về trong phiên; trường hợp chỉ xác thực Vast remote, báo đường dẫn, commit/source SHA và trạng thái, không chèn log cũ thành log mới.


## J. EVIDENCE ĐÃ CHẠY THẬT SAU KHI ĐÓNG GÓI GỐC V127 — V128 GPU

Đã sao chép `6cdbf6d` nguyên vẹn tại Vast rồi tái áp dụng 5 file C19/C100/C101/C102 khớp **byte-for-byte SHA256** với ZIP V127; không dùng `v127` label để suy đoán. `tests/test_v124_ds_duplicate_provenance.py` + `test_v124_ds_revisit_and_crn.py` + `test_v121_shield_tie_break.py` + `test_v115_action_abi_and_defaults.py`: 31 PASS, 9 subtests. Thêm `test_v124_ds_gpu_cooldown.py` + `test_v120_conflict_resolution_gates.py` + `test_v121_network_parity.py` + `test_v122_scenario_fixes_and_gates.py`: 18 PASS, 7 subtests. Cả hai nhóm exit 0.

CUDA no-reset `4096 × 900` seed44 gentle patrol PASS, 0 early terminal, 0 nonfinite, 0 safety, 0 overflow, 0 energy increase, 0 physical violation. Peak VRAM 2576 MiB, all 4096 worlds terminate exactly step900, output `V128_FRESH_VAST_GPU_RECEIPT.json`. Trình chạy có thể dùng `wp.synchronize*` để lấy thời gian đúng cho đa-stream; không được suy ra whole-world parity từ kết quả này. Full remote raw files vẫn lưu ở Vast; bản gói có *receipts and sampled milestone logs* chứ không tự nhận đã thu toàn bộ raw trace.

**G01 mới:** bài calibration nhiều tổ hợp chạy CPU trên Vast được dừng trước khi trả kết quả để tránh phát sinh chi phí; không có fresh 45-run result. Các file calibration V120/V121 trong V127 là lịch sử, không thay thế gate G01 hiện hành. Script tái chạy CUDA `scripts/maintenance/v128_run_fresh_vast_gates.sh` đã kiểm tra cú pháp; không tự động training.
