# V394 — Miền 3: Báo cáo sửa lỗi PHY, RF, SINR, nhiễu xạ và radio energy

## Phạm vi và bằng chứng

> **Không phải giấy chứng nhận CUDA hoặc paper parity.** Tất cả kiểm tra chỉ chạy CPU Warp 1.18.0, số lượng ca thử hạn chế. Giá trị CPU_PASS là bản vá đáp ứng ca test có bằng chứng, không khẳng định tính đúng của mọi khả năng di chuyển, kênh truyền hay công suất.

- Baseline gốc: `5c97de4ec7f81a81e069a49bffd1dca930899e6e` (không thay đổi).
- Miền 1: `a9cb7807815fded017d46404dc40109e756001e8`.
- Miền 2: `5da2889a50ec7e1146e23eca8c07409d07740de6`.
- Branch độc lập Miền 3: `fix/v394-domain3-cpu-20261211`.
- Nguồn thẩm định: `D3_ORIGINAL_FIX_PLAN.md` và `ORIGINAL_111_INDEX.csv`, cộng kiểm tra source pin UavNetSim `c2703f24`.
- **18/21 `CPU_PASS`; 3/21 `PARTIAL_CPU_PASS` (D3-11, D3-13, D3-14).** Không che giấu phần sửa một phần.
- Vòng hồi quy cuối: **579 passed, 26 skipped, 142 subtests passed**; log `FINAL_DOMAIN1_DOMAIN2_DOMAIN3_CPU_REGRESSIONS.log`.
- Real Neighbor82 (18 s, seed44, 6 UAV) kiểm thử thực: **102 DATA đến GCS, 102 E2E ACK, 0 overflow, 51 cells tại GCS**; `D3_REAL_NEIGHBOR82_DATA_ACK_18_STEP.log`. Đây là stress smoke test, không phải PDR benchmark.
- Trong suite ngoài phạm vi nghiệm thu còn **6 test V388 lịch sử thất bại**: 4 `test_v388_gcs_information_guards` và 2 `test_v388_swept_binary_collision`. Đã chạy đúng 6 test trên baseline Miền 2 và xác nhận fail giống nhau (`CROSS_TEST_PREEXISTING_D2.log`). Không tính 6 test này vào 579 pass và không nhận là đã fix.

## Bảng toàn bộ 21 phát hiện

| ID | Mức | Trạng thái | Mô tả | Log kiểm tra |
|---|---|---|---|---|
| **D3-01** | HIGH | `CPU_PASS` | Decode-Time Gain Evaluation in `_source_frame_sinr_v319` Retroactively Erases Interference From Dead/Blackout Radios and Permits Mid-Frame Blackout Bypass | `P0_PHY_CROSS_AFTER2.log` |
| **D3-02** | HIGH | `CPU_PASS` | `apply_source_snapshot_policy_v330` Caches Stale Non-Zero Gains Across Blackout-Zone Crossings and Radio Death for Up to 100 ms | `P2_TOPOLOGY_AFTER.log` |
| **D3-03** | HIGH | `CPU_PASS` | `_source_overlap_energy_v384` Hardcodes `{1, 6, 11}` Buckets, Mis-Isolates Non-Multichannel Diagnostics, and Charges RX Listen Energy Across All 3 Channels Simultaneously | `P0_PHY_CROSS_AFTER2.log` |
| **D3-04** | MEDIUM | `CPU_PASS` | `_source_overlap_energy_v384` Subtracts Static `ack_tx_w_v383` Instead of Latched `ack_sidecar_w_v392`, Corrupting Diagnostic `rx_interf_energy` | `D3_04_21_14_GREEN.log` |
| **D3-05** | MEDIUM | `CPU_PASS` | `_v337_main_tx_w` Ignores Latched ACK Power in `s.frame_tx_power` in `route_mode in (0, 1)` Without HELLO/DATA Power Control | `P1_ENERGY_FOCUSED3.log` |
| **D3-06** | HIGH | `CPU_PASS` | Hardcoded PA Slope `5.0e-6` (`η = 0.20`) Across 11 Active Kernel Expressions Violates Energy Conservation if PA Efficiency or `pa_dc_w` Changes | `P1_ENERGY_FOCUSED3.log` |
| **D3-07** | HIGH | `CPU_PASS` | `phy_v67.py` `_in_blackout_v67` Uses `if bo_stride > 0:` Instead of Column Count, Causing OOB Memory Read on 2-Column Per-Env Arrays and Dropping Column 2 on Shared 3-Column Arrays | `P0_PHY_CROSS_AFTER2.log` |
| **D3-08** | HIGH | `CPU_PASS` | `roof_diffraction_v250.py` Uses 2D Horizontal Projection (Overestimating Fresnel `v` on Steep 3D Links), Returns `0.0 dB` Inside Building Footprints, and Hardcodes Wavelength | `P0_ROOF_AFTER.log` |
| **D3-09** | MEDIUM | `CPU_PASS` | `phy_v67.py` CPU/Warp Parity Divergence on `rooftop_knife_edge` With Cylinders and Missing Physical-Coordinate Endpoint Sorting in NumPy | `P3_LEGACY_PHY_IMPORT_CHECK.log` |
| **D3-10** | MEDIUM | `CPU_PASS` | Legacy `phy.py` Warp Kernel Has Wrong `g0` (+0.0945%), Broken FP32 Reciprocity, Missing `z >= 0` Vertical Check, and Out-of-World Blackout Clamping | `P3_LEGACY_PHY_IMPORT_CHECK.log` |
| **D3-11** | MEDIUM | `PARTIAL_CPU_PASS` | CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power) | `D3_11_CPU_REFERENCE_PARTIAL.log` |
| **D3-12** | MEDIUM | `CPU_PASS` | `radio_energy_v383.py:57` Computes `actual[e, u]` Without Kahan Compensation `comp[e, u]`, Causing Battery-Ledger Drift Near Depletion | `P1_ENERGY_FOCUSED3.log` |
| **D3-13** | LOW | `PARTIAL_CPU_PASS` | Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects | `D3_13_BACKWARD_COMPAT_FIX.log` |
| **D3-14** | MEDIUM | `PARTIAL_CPU_PASS` | Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py` | `D3_04_21_14_GREEN.log` |
| **D3-15** | MEDIUM | `CPU_PASS` | Missing `if HAS_WARP:` Guards in `ack_rf_v383.py`, `radio_energy_v383.py`, and `ack_carry_energy_v392.py` Crash Non-Warp Imports | `P3_LEGACY_PHY_IMPORT_CHECK.log` |
| **D3-16** | MEDIUM | `CPU_PASS` | `phy_motion_v330.py` `predict_rf_pose_v330` Extrapolates Unclamped 2D Linear Positions Without World-Boundary or Acceleration-Profile Alignment | `D3_04_21_14_GREEN.log` |
| **D3-17** | MEDIUM | `CPU_PASS` | `_sum_interf_v67` Reads Main-Frame Channel Instead of Locked Direct-ACK Channel When `rx_lock_direct_ack == 1` | `P1_ENERGY_FOCUSED3.log` |
| **D3-18** | MEDIUM | `CPU_PASS` | `energy_full_step_preflight` Reserve (`full_step_reserve_j`) Under-Reserves Mode-2 Concurrent ACK Sidecars and Bare V80 `radio_rx_power_w_v345` | `P1_RESERVE_AFTER.log` |
| **D3-19** | MEDIUM | `CPU_PASS` | `radio_energy_v383.py` & `ack_carry_energy_v392.py` Edge-Case Accounting Bugs (FP32 Tiny-Negative Sticky Overflow, Missing `radio_alive` Guard on Direct-ACK Carry, Cross-Window `tx_p` Drift) | `P1_ENERGY_FOCUSED3.log` |
| **D3-20** | LOW | `CPU_PASS` | `communication/common.py:is_in_blackout` Lacks Out-of-World Manhattan Bounds Guard Present in `phy_v67.py` | `D3_20_BORDER_PASS.log` |
| **D3-21** | LOW | `CPU_PASS` | `_accumulate_rf_v383` Lacks `radio_alive` Guard on `target` Loop | `D3_04_21_14_GREEN.log` |

## Chi tiết nguyên nhân, cách sửa và giới hạn bằng chứng

### D3-01 — Decode-Time Gain Evaluation in `_source_frame_sinr_v319` Retroactively Erases Interference From Dead/Blackout Radios and Permits Mid-Frame Blackout Bypass

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Dùng gain tại thời điểm kết thúc khung làm mất nhiễu đã phát và có thể nhận dữ liệu sau blackout.
**Bản sửa đã thực hiện:** Tích phân P_rx(t)=P_tx,gain(t) theo mỗi lát PHY, tích phân nhiễu cùng kênh, fail-closed khi tín hiệu ngắt.
**Bằng chứng và giới hạn:** Test gain đổi trong khung và chồng lấn 3/7,3/8; không đồng nhất với pinned UavNetSim decode-time gain trên kênh động.
**Log trước/sau:** `P0_PHY_BEFORE_VALID.log` → `P0_PHY_CROSS_AFTER2.log`.

### D3-02 — `apply_source_snapshot_policy_v330` Caches Stale Non-Zero Gains Across Blackout-Zone Crossings and Radio Death for Up to 100 ms

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Snapshot 100 ms/1m giữ link cũ dù blackout/radio chết trong giữa khoảng làm mới.
**Bản sửa đã thực hiện:** Chuyển zero-gain/positive ngay, radio chết xóa gain và cache timestamp; duy trì lịch 10ms.
**Bằng chứng và giới hạn:** Biên sự kiện kiểm tra ở 10ms thay vì event-by-event SimPy.
**Log trước/sau:** `P0_PHY_BEFORE_VALID.log` → `P2_TOPOLOGY_AFTER.log`.

### D3-03 — `_source_overlap_energy_v384` Hardcodes `{1, 6, 11}` Buckets, Mis-Isolates Non-Multichannel Diagnostics, and Charges RX Listen Energy Across All 3 Channels Simultaneously

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Năng lượng nghe/CCA cộng cả 3 kênh và sai điều kiện chồng phổ khi các radio chọn kênh khác.
**Bản sửa đã thực hiện:** Dùng selected CCA channel và abs(ch1-ch2)<5, nhiễu RX chỉ cộng phát đúng kênh, giữ TX/RX half duplex.
**Bằng chứng và giới hạn:** Đã kiểm tra ch1, ch3/7 có chồng, ch3/8 không chồng, và busy RX theo một kênh.
**Log trước/sau:** `P0_PHY_BEFORE_VALID.log` → `P0_PHY_CROSS_AFTER2.log`.

### D3-04 — `_source_overlap_energy_v384` Subtracts Static `ack_tx_w_v383` Instead of Latched `ack_sidecar_w_v392`, Corrupting Diagnostic `rx_interf_energy`

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Năng lượng tín hiệu ACK sidecar bị tính theo công suất fallback chứ không phải công suất lúc bắt đầu.
**Bản sửa đã thực hiện:** `ack_sidecar_w_v392` đã chốt theo slot, dùng chính xác trong tích phân desired/interference.
**Bằng chứng và giới hạn:** ACK ở 0.5W x 0.01gain x100µs cho exposure 0.5, nhiễu0.
**Log trước/sau:** `(source review)` → `D3_04_21_14_GREEN.log`.

### D3-05 — `_v337_main_tx_w` Ignores Latched ACK Power in `s.frame_tx_power` in `route_mode in (0, 1)` Without HELLO/DATA Power Control

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Main ACK ST_TX_ACK trong route mode legacy đọc power thiết lập lại, không đọc frame latched.
**Bản sửa đã thực hiện:** `_v337_main_tx_w` dùng frame_tx_power khi ST_TX_ACK ở mọi route mode.
**Bằng chứng và giới hạn:** Test legacy frame_tx_power 0.4W -> output 0.4W.
**Log trước/sau:** `(source review)` → `P1_ENERGY_FOCUSED3.log`.

### D3-06 — Hardcoded PA Slope `5.0e-6` (`η = 0.20`) Across 11 Active Kernel Expressions Violates Energy Conservation if PA Efficiency or `pa_dc_w` Changes

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Hệ số chuyển công suất PA bị mã hóa cứng 5e-6 trong 11 đường PHY/MAC active.
**Bản sửa đã thực hiện:** Thêm pa_static_w,pa_slope cho params/SimDims, thay 11 vị trí dùng dims.pa_slope; validation số hữu hạn.
**Bằng chứng và giới hạn:** Test slopes 1/5/7 có debit khác nhau; các kernel legacy không nhận SimDims còn là giới hạn D3-13.
**Log trước/sau:** `(source review)` → `P1_ENERGY_FOCUSED3.log`.

### D3-07 — `phy_v67.py` `_in_blackout_v67` Uses `if bo_stride > 0:` Instead of Column Count, Causing OOB Memory Read on 2-Column Per-Env Arrays and Dropping Column 2 on Shared 3-Column Arrays

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** _in_blackout_v67 kiểm tra bo_stride để đọc radius per-row, làm mất radius khi shared (M,3) stride0.
**Bản sửa đã thực hiện:** Dùng shape[1]>=3 để chọn radius per-row; giữ unit radius theo shape.
**Bằng chứng và giới hạn:** Shared 2x3 blackout test đúng; source validation shape.
**Log trước/sau:** `P0_PHY_BEFORE_VALID.log` → `P0_PHY_CROSS_AFTER2.log`.

### D3-08 — `roof_diffraction_v250.py` Uses 2D Horizontal Projection (Overestimating Fresnel `v` on Steep 3D Links), Returns `0.0 dB` Inside Building Footprints, and Hardcodes Wavelength

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Nhiễu xạ rooftop lấy 2D horizontal thay slant 3D, bỏ qua đoạn truyền qua nội thất mái.
**Bản sửa đã thực hiện:** Viết lại `roof_diffraction_v250.py`, slant ray, h_perp, λ nguồn UavNetSim, interior-footprint, Warp/NumPy parity.
**Bằng chứng và giới hạn:** 7 pass 1 CUDA skip; vẫn chỉ single-dominant-edge xấp xỉ, không chứng minh mô hình nhiều cạnh.
**Log trước/sau:** `(source review)` → `P0_ROOF_AFTER.log`.

### D3-09 — `phy_v67.py` CPU/Warp Parity Divergence on `rooftop_knife_edge` With Cylinders and Missing Physical-Coordinate Endpoint Sorting in NumPy

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** CPU/Warp rooftop có xử lý khác nhau với cylinder, hướng đầu mút khiến sai số float32.
**Bản sửa đã thực hiện:** Host rejects cylinder trong rooftop mode; Warp fail-closed cylinder; xếp thứ tự đầu mút trước geometry intersection.
**Bằng chứng và giới hạn:** Kiểm tra code reject và các rooftop reciprocal tests; CUDA parity chưa chạy.
**Log trước/sau:** `(source review)` → `P3_LEGACY_PHY_IMPORT_CHECK.log`.

### D3-10 — Legacy `phy.py` Warp Kernel Has Wrong `g0` (+0.0945%), Broken FP32 Reciprocity, Missing `z >= 0` Vertical Check, and Out-of-World Blackout Clamping

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** `kernels/phy.py` legacy dùng gain g0 lệch pinned nguồn, clamp ngoài bản đồ và thiếu lower z/reciprocity.
**Bản sửa đã thực hiện:** Dùng source UavNetSim g0 và NLoS, reject outside blackout, thêm z>=0, sort XYZ đầu mút trước kiểm tra vật cản.
**Bằng chứng và giới hạn:** NumPy và Warp legacy 7 radio đối chiếu FP32/đảo đầu mút, 17 historical tests pass.
**Log trước/sau:** `(source review)` → `P3_LEGACY_PHY_IMPORT_CHECK.log`.

### D3-11 — CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power)

**Trạng thái:** `PARTIAL_CPU_PASS`.
**Nguyên nhân thực tế:** CPU reference `communication/channel.py` không loại dead TX, power không chốt, chỉ một kênh và SINR nhiễu đỉnh.
**Bản sửa đã thực hiện:** Sửa radio_alive, channel overlap, tx-frame-power latch, ACK channel; giữ peak-lock legacy để tránh phá nghiệm thu cũ.
**Bằng chứng và giới hạn:** Chưa port tích phân overlap 10% nhiều lock và source-multi-channel full parity cho NumPy reference; không tuyên bố tương đương UavNetSim.
**Log trước/sau:** `(source review)` → `D3_11_CPU_REFERENCE_PARTIAL.log`.

### D3-12 — `radio_energy_v383.py:57` Computes `actual[e, u]` Without Kahan Compensation `comp[e, u]`, Causing Battery-Ledger Drift Near Depletion

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Radio actual spend bị min(battery,joules), bỏ qua số dư hiệu dụng Kahan compensation.
**Bản sửa đã thực hiện:** Giới hạn actual bằng max(0,battery-comp), funded RX fraction clamp 0..1.
**Bằng chứng và giới hạn:** Test battery=.08 comp=.03 => actual=.05 và battery về 0.
**Log trước/sau:** `(source review)` → `P1_ENERGY_FOCUSED3.log`.

### D3-13 — Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects

**Trạng thái:** `PARTIAL_CPU_PASS`.
**Nguyên nhân thực tế:** 4 kernel energy legacy không gọi ở đường active, nhưng dead battery, RX union và API thiếu giới hạn pin tối đa / PA scalar.
**Bản sửa đã thực hiện:** Thêm dead/overflow guard cho listen, TX union khi có, funded energy min, ACK âm airtime guard; giữ nguyên ABI 4 kernel.
**Bằng chứng và giới hạn:** Các test legacy và API cũ pass; nhánh ACK legacy vẫn 5e-6 và không có e_max_j (không thể sửa đầy đủ mà không thêm API), đây là legacy-only.
**Log trước/sau:** `D3_13_LEGACY_ENERGY_GREEN.log` → `D3_13_BACKWARD_COMPAT_FIX.log`.

### D3-14 — Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py`

**Trạng thái:** `PARTIAL_CPU_PASS`.
**Nguyên nhân thực tế:** Các kernel RF và launcher ghi cứng 6/7 radio dù MAC network có n_uav biến đổi.
**Bản sửa đã thực hiện:** GCS RF index shape-1, prediction kernel dùng radio_n, buffers dynamic/n_radio ở V80, 4/8 test.
**Bằng chứng và giới hạn:** Kernel standalone 4/8 pass; toàn kịch bản observation, reward, actor ABI vẫn thiết kế 6 UAV, chưa port toàn world.
**Log trước/sau:** `(source review)` → `D3_04_21_14_GREEN.log`.

### D3-15 — Missing `if HAS_WARP:` Guards in `ack_rf_v383.py`, `radio_energy_v383.py`, and `ack_carry_energy_v392.py` Crash Non-Warp Imports

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Import Warp-only symbols/decorators ở top-level làm import fail khi không cài Warp.
**Bản sửa đã thực hiện:** Dời imports của 8 modules vào if HAS_WARP, giữ state metadata guard; test subprocess force sys.modules[warp]=None.
**Bằng chứng và giới hạn:** 8/8 modules import thành công; chưa chứng minh mọi package trong repo import được không Warp.
**Log trước/sau:** `D3_15_GUARD_POST_REGRESSION.log` → `P3_LEGACY_PHY_IMPORT_CHECK.log`.

### D3-16 — `phy_motion_v330.py` `predict_rf_pose_v330` Extrapolates Unclamped 2D Linear Positions Without World-Boundary or Acceleration-Profile Alignment

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** RF moving pose nội suy XY không kiểm tra finite và clamp world bounds khi shield được bật.
**Bản sửa đã thực hiện:** Kernel `predict_rf_pose_clamped_v396` có isfinite, clamp nếu safety shield, giữ out-of-bounds khi Zhang no-shield.
**Bằng chứng và giới hạn:** Cấu hình 4/8 UAV: x995,v20,half -> clamp1000 vs no-shield1005. Một số nonfinite ở pos chưa phải scope.
**Log trước/sau:** `(source review)` → `D3_04_21_14_GREEN.log`.

### D3-17 — `_sum_interf_v67` Reads Main-Frame Channel Instead of Locked Direct-ACK Channel When `rx_lock_direct_ack == 1`

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Interference khi RX lock là ACK tra kênh main frame thay vì kênh ACK latched.
**Bản sửa đã thực hiện:** `_sum_interf_v67` chuyển wanted channel sang ACK khi rx_lock_direct_ack; các kênh phát khác xét overlap.
**Bằng chứng và giới hạn:** Lock ACK ch6, interferer ch6 => nhận đúng 0.001W.
**Log trước/sau:** `(source review)` → `P1_ENERGY_FOCUSED3.log`.

### D3-18 — `energy_full_step_preflight` Reserve (`full_step_reserve_j`) Under-Reserves Mode-2 Concurrent ACK Sidecars and Bare V80 `radio_rx_power_w_v345`

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Dự trữ điện năng cả bước không tính ACK sidecar đồng thời hoặc max(RX,TX) ở V80.
**Bản sửa đã thực hiện:** Thêm override `radio_power_w` cho conservative reserve; dùng max TX/RX + concurrent ACK slots, loại reserve trùng ở V345.
**Bằng chứng và giới hạn:** Có case RX10W, PA1, ACK slots >0; giới hạn có thể over-retire, chưa có exhaustive safety proof.
**Log trước/sau:** `(source review)` → `P1_RESERVE_AFTER.log`.

### D3-19 — `radio_energy_v383.py` & `ack_carry_energy_v392.py` Edge-Case Accounting Bugs (FP32 Tiny-Negative Sticky Overflow, Missing `radio_alive` Guard on Direct-ACK Carry, Cross-Window `tx_p` Drift)

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Báo overflow khi joules âm cỡ rounding, carry ACK từ radio chết, đổi TX power giữa slices của cùng window.
**Bản sửa đã thực hiện:** Tolerance -1e-6 clamp về 0, guard ACK radio_alive, reject mixed-window tx_power, Kahan funded debit.
**Bằng chứng và giới hạn:** Tiny negative không overflow, -1e-4 fault; không thay base power không xóa accumulator.
**Log trước/sau:** `(source review)` → `P1_ENERGY_FOCUSED3.log`.

### D3-20 — `communication/common.py:is_in_blackout` Lacks Out-of-World Manhattan Bounds Guard Present in `phy_v67.py`

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** `is_in_blackout` NumPy Manhattan clamp ngoài 1km vào ô biên tạo blackout giả.
**Bản sửa đã thực hiện:** Fail closed out-of-map [0,W*cell), dùng math.floor.
**Bằng chứng và giới hạn:** Ngoài rìa -10/1000m -> False, các ô đúng vẫn True.
**Log trước/sau:** `(source review)` → `D3_20_BORDER_PASS.log`.

### D3-21 — `_accumulate_rf_v383` Lacks `radio_alive` Guard on `target` Loop

**Trạng thái:** `CPU_PASS`.
**Nguyên nhân thực tế:** Frame đã lưu exposure vẫn có thể decode nếu máy phát bị vô hiệu ở cuối frame.
**Bản sửa đã thực hiện:** Skip dead TX ở tích phân và _source_frame_sinr_v319 return0 nếu TX hoặc RX đã chết.
**Bằng chứng và giới hạn:** Test RED 30000 SINR -> GREEN 0 sau chết TX, vẫn xử lý loss theo packet events.
**Log trước/sau:** `D3_04_21_14_REPRO.log` → `D3_04_21_14_GREEN.log`.

## Ba mục chưa sửa hết

**D3-11**: CPU NumPy reference vẫn áp dụng SINR theo nhiễu đỉnh cho historical scheduler. Đã sửa radio sống/chết, kênh chồng lấn, công suất TX latched, nhưng chưa port nhánh multi-radio, overlap-weighted, multiple RX lock đầy đủ. Production V394 dùng Warp Neighbor82 không dùng scheduler tham chiếu này.

**D3-13**: Các kernel năng lượng lịch sử vẫn có API 4/5 đối số cố định. Để giữ đúng mọi test legacy, kernel ACK cũ vẫn dùng 5e-6 và không truyền e_max_j, trong khi đường active `debit_actual_radio_v383` đã dùng `pa_slope`. Các chốt depleted radio, TX union, funded listen, âm airtime đã sửa mà không phá API. Chưa ghi PASS hoàn toàn.

**D3-14**: Test standalone GCS antenna và predicted RF cho 4/8 UAV đạt; song mission reward/action/observation vẫn giữ baseline 6 UAV/7 radio. Không mở rộng toàn simulator ngoài scope Miền 3.

## Đối chiếu source UavNetSim, phân biệt mô hình và nguồn nghiên cứu

- **Mạng đang hoạt động**: Neighbor82 (không quay về DSDV); RF/ACK từ source-compatible UavNetSim mode2. DSDV chỉ còn branch legacy/ablation lưu tương thích.
- **Nhiễu xạ rooftop**: approximation single dominating knife-edge ITU với slant/perpendicular 3D, không phải bản sao ray-tracing nhiều vật cản hay mô hình đã hiệu chuẩn thực nghiệm.
- **RF moving PHY 10ms**: Warp snapshot mỗi lát 10ms và tích phân gain khi nhận; khác logic pinned SimPy decode-time gain. Đừng tuyên bố đồng nhất packet trace trong kênh động.
- **PA/DC**: profile `linear_pa_dc` (`pa_static_w=.5`, `pa_slope=5`) và profile `uavnetsim_rf_only` (`pa_static_w=0`, `pa_slope=1`) là hai lựa chọn mô hình. Preset ở đây là bộ tham số đề nghị; simulator chưa có name-enum định nghĩa theo nhãn.
- **RX/IDLE**: tiêu hao radio hardware do mô hình dự án mở rộng, không phải tự động có trong UavNetSim source. TX sidecar ACK được phép đồng thời với main TX trong mô hình source; nguồn trừ năng lượng RF có thể khác hardware PA/DC.
- **Energy preflight**: conservative bound bao gồm ACK sidecar/RX; do lớn hơn thực tế có thể nghỉ hưu UAV sớm, cần ablation throughput/energy.
- **Miền 1 và 2**: các test đã nghiệm thu vẫn pass trong suite tích hợp. Các domain4-5 chưa được tuyên bố fix.

## Kiểm thử tái hiện và giấy tờ đính kèm

- `STATUS_21.csv`, `STATUS_21.json`: máy đọc status, nguyên nhân, bản sửa, log và giới hạn từng mục.
- `D3_ORIGINAL_FIX_PLAN.md` là tài liệu người dùng cung cấp; báo cáo này diễn giải dựa trên source và test chạy thật.
- `P0_PHY_BEFORE_VALID.log` chứng cứ RED đúng; `P0_PHY_CROSS_AFTER2.log`, `P0_ROOF_AFTER.log`, `P1_ENERGY_FOCUSED3.log` và các log D3 là GREEN.
- `P2_WIDE_PHY_1.log`: 332 passed, 6 failed đã được đối chứng baseline và không thuộc D3 regressions.
- `FINAL_DOMAIN1_DOMAIN2_DOMAIN3_CPU_REGRESSIONS.log`: vòng nghiệm thu cuối 579/0 failed.
- `CROSS_TEST_PREEXISTING_D2.log`: 6 failures baseline tồn tại trước D3, không bỏ qua chứng cứ.
- `PATCH_V394_D3.diff`: thay đổi tracked từ commit D2; 4 bài test Miền 3 mới nằm trong full ZIP.
- `third_party/UavNetSim/`: source submodule pin upstream, bỏ img nonessential chỉ để ZIP dưới 45MiB.

## Cách chạy lại trên máy Sandbox

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V394_D3_CPU_FIXES_20261211
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v394_domain3*.py tests/test_v394_domain2*.py tests/test_v394_domain1_fixes.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v383_* tests/test_v384_*
git status --short --branch
```

## Chưa nghiệm thu

- Không có NVIDIA CUDA driver nên chưa chạy GPU parity, no CUDA performance/memory benchmark.
- Chưa thực hiện hàng triệu transition MATD3 / nhiều seed horizon 1000 / fading ngoài spec.
- Chưa xác minh toàn bộ UavNetSim source packet-trace parity trên moving PHY 10ms.
- Chưa thay toàn bộ các kernel legacy/CPU reference dùng công thức peak-interference sang UavNetSim overlap.
- Không push GitHub; branch D3 riêng không đụng baseline V394 D1 D2.
