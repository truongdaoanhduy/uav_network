# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V385 — DOMAIN W1 (AGENT B)

- **Vai trò:** Discovery Agent B (Độc lập hoàn toàn với Agent A; không đọc `domainW1_agentA.md`).
- **Phạm vi kiểm toán:** Delta V382 → V385 trên mã nguồn READ-ONLY tại `SOURCE` (48 file sửa đổi, 18 module mới `*_v383.py`, 61 file test `test_v383/384/385_*.py`, 116 mục trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`, báo cáo `FINAL_REPORT_V385_CPU_20261210.md`, và log hồi quy `010_full_regression.log` → `013_regression_repair_GREEN.log`).
- **Phân bổ phán quyết trong bảng CSV V385 (116 mục):**
  - `FIX_REPRODUCED_CPU`: **58**
  - `PARTIAL_OR_CONTESTED`: **33**
  - `NOT_INDEPENDENTLY_VERIFIED`: **24**
  - `ALLEGATION_REFUTED_BY_CPU`: **1** (`V382-V2-C12` — **không phải** `V382-V3-C24`; `V382-V3-C24` mang nhãn `NOT_INDEPENDENTLY_VERIFIED` trong CSV nhưng lại bị diễn giải bác bỏ ở `FINAL_REPORT_V385_CPU_20261210.md:33`).

---

## Tóm tắt kết quả kiểm toán

| Mã | Mức độ | Reachability | V385_Status | Tóm tắt ngắn gọn |
|---|---|---|---|---|
| `W1-B-01` | P1 | `ACTIVE_NEIGHBOR82` | `REGRESSION_IN_V385` | Bản vá `V3-C03` (`inject_v67.py`) gây lãng phí 75.8% dung lượng gói (chỉ gửi 15/62 ô) khi UAV chuyển tiếp có `own=0, peer>62`. |
| `W1-B-02` | P1 | `ACTIVE_NEIGHBOR82` | `REFUTED_DISPUTED` | Bác bỏ lập luận phủ nhận `V3-C24`: cung cấp phản ví dụ FP32 chính xác chứng minh `gain[i,j] != gain[j,i]` trên cả hình chữ nhật (371/5000) và hình trụ (1610/5000). |
| `W1-B-03` | P1 | `SHARED_CORE` | `REFUTED_DISPUTED` | Mục duy nhất `ALLEGATION_REFUTED_BY_CPU` (`V382-V2-C12`) mâu thuẫn với diff V382→V383: lỗi `-1.3333` có thật ở V382 và đã được âm thầm vá ở `masac/learner.py:385-387` trước khi chạy test. |
| `W1-B-04` | P1 | `ACTIVE_NEIGHBOR82` | `NEW_BUG_IN_V385` | Bản vá `V2-C15` miễn trừ `idle_baseline` theo trạng thái `active` trước bước, tạo thưởng ảo (`+2.0`/UAV) trợ cấp năng lượng TX khi UAV nghỉ hưu ở preflight, cộng dồn telemetry sai trên world `failed`, và chưa nối vào `train_joint_radio_v345.py`. |
| `W1-B-05` | P1 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_FIX` | Bản vá `V1-C03`/`V5-C15` (`metrics_v313.py:76`) tắt hoàn toàn kiểm tra `dsdv_control_lost > 0` trên Neighbor82 thay vì đánh dấu mất hợp lệ. |
| `W1-B-06` | P2 | `ACTIVE_NEIGHBOR82` | `NEW_BUG_IN_V385` | Module tách mới `source_overlap_v383.py` thiếu điều kiện bảo vệ `s.radio_alive[e, other] == 0` khi tính nhiễu RF và thời gian bận RX union. |
| `W1-B-07` | P2 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_FIX` | Bản vá `V1-C09` không chặn `legacy_ls >= steps` (gây 0 cập nhật gradient âm thầm) và `v380_neighbor82_schema.py` thiếu kiểm tra `batch_size` / `learning_starts_transitions` lúc parse JSON. |
| `W1-B-08` | P2 | `LEGACY` | `INCOMPLETE_FIX` | Bản vá `V2-C10` trong `canonical_continuous.py` tắt `requires_grad_(False)` trên critics nhưng không bọc `try...finally`. |
| `W1-B-09` | P2 | `ACTIVE_NEIGHBOR82` | `NEW_BUG_IN_V385` | Module mới `one_hop_episode_metrics_v383.py` chia `mean_target_coverage` cho tổng `state['episodes']` ngay cả khi có episode `targets == 0`. |
| `W1-B-10` | P2 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_FIX` | Bản vá `V5-C06` dùng chung trần `max_learned_power_w` cho cả `prior_hello` và `prior_data`, kẹp bão hòa `prior_hello` tại `+1.0` khi `fixed_hello_w_override > max_learned_power_w`. |
| `W1-B-11` | P3 | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_FIX` | Bản vá `V3-C18` (`mac_storage_v383.py:78-100`) đẩy gói DATA đã ghi nhận `pdr_gcs_admitted` nhưng chỉ bật trên Neighbor82; chế độ DSDV vẫn rớt âm thầm `PKT_E2E_ACK`. |
| `W1-B-12` | P3 | `SHARED_CORE` | `OPEN_CONFIRMED` | Kiểm toán tách module 500 LOC (`train_one_hop_power_v365.py` đúng 500/500 dòng, biên an toàn = 0), xác nhận 2 bản vá hồi quy `010_full_regression.log`, và các lỗ hổng biên trong bộ test `test_v383/384/385_*.py`. |

---

## Chi tiết phát hiện

### [W1-B-01] Bản vá `V3-C03` (`FIX_REPRODUCED_CPU`) gây nghẽn cổ chai Data Mule: cắt 75.8% dung lượng gói (chỉ gửi 15/62 ô) khi UAV chuyển tiếp không có dữ liệu tự thu thập
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `REGRESSION_IN_V385`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489` (và bộ test `tests/test_v384_data_mule_topk.py:8-33`)
- **Bằng chứng code:**
  ```python
  # research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489
  if too_many != 0:
      peer_quota = wp.max(1, k_entries // 4)
      # Vòng tier == 1 (peer): dừng ngay khi cnt >= peer_quota
      # Vòng tier == 0 (own): chỉ lấp phần còn lại bằng dữ liệu của chính UAV (o == u)
  ```
- **Nguyên nhân gốc rễ:**
  Để sửa lỗi bỏ đói dữ liệu đồng đội (`V382-V3-C03`), bản vá V384 chia hai pha chọn Top-K khi tổng số mục đủ điều kiện vượt quá `k_entries` (`too_many != 0`): đặt hạn mức cứng `peer_quota = max(1, k_entries // 4)` (với `k_entries = 62`, `peer_quota = 15`), đóng tối đa `peer_quota` mục từ đồng đội (`tier = 1`), sau đó chỉ cho phép đóng mục tự cảm biến (`tier = 0`, tức `o == u`) vào `k_entries - cnt` khe còn lại. Hàm **không có bước lấp ngược (backfill)** các khe trống còn lại bằng dữ liệu đồng đội khi số mục tự cảm biến ít hơn `k_entries - peer_quota`.
- **Phản ví dụ cụ thể:**
  Giả sử UAV 0 đóng vai trò nút chuyển tiếp (data mule) vừa nhận 100 ô dữ liệu từ các UAV đồng đội (`peer_eligible = 100`) và có 0 ô tự cảm biến mới (`own_eligible = 0`), với `k_entries = 62`:
  - Tổng mục hợp lệ `= 100 > 62` ⇒ `too_many = 1`.
  - Pha `tier = 1` đóng đúng `peer_quota = 62 // 4 = 15` mục rồi dừng.
  - Pha `tier = 0` tìm 0 mục của `u`.
  - Kết quả: gói DATA gửi về GCS chỉ chứa **15/62 mục**, bỏ phí **47/62 khe (75.8% băng thông payload)**, làm giảm **4.13×** thông lượng chuyển tiếp của Data Mule.
  - Test `tests/test_v384_data_mule_topk.py:14-17` đặt `own = 70` và `peer = 70`, nên pha `tier = 0` luôn đủ 47 mục để lấp đầy `62`, hoàn toàn che khuất hồi quy này.
- **Tác động:** Phá vỡ trực tiếp vai trò chuyển tiếp (relay / data mule) trên Neighbor82 mỗi khi UAV chuyển tiếp hoạt động gần GCS hoặc bay qua vùng đã bão hòa cảm biến.

---

### [W1-B-02] Bác bỏ lập luận phủ nhận `V3-C24`: `compute_channel_gain_v67` vẫn vi phạm đối xứng điện từ (`gain[i,j] != gain[j,i]`) trên cả hình chữ nhật và hình trụ
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `REFUTED_DISPUTED`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:194-226`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:12-75`
  - `tests/test_v385_wave1_red.py:34-55`
  - `docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md:33`
  - `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V3-C24`)
- **Bằng chứng code & mâu thuẫn tài liệu:**
  1. `phy_v67.py:194` vẫn tính trực tiếp `dx, dy, dz = xj - xi, yj - yi, zj - zi` theo thứ tự `(i -> j)` mà không chuẩn hóa đầu mút tia `min(i, j) -> max(i, j)` như hàm tham chiếu NumPy đối xứng. Cả phép giao đoạn-hình chữ nhật (`rect_geometry_v234.py:12-75`, dựa trên tỷ số `(xmin - x0) / dx` và phép so sánh biên `t0 <= t1`) lẫn phép giao đoạn-hình trụ (`phy_v67.py:210-222`, dựa trên `t = clamp(-((xi-bx)*dx + (yi-by)*dy) / a, 0, 1)`) đều không bất biến khi đảo dấu `(dx, dy)` và đổi điểm gốc `(xi, yi) ↔ (xj, yj)` dưới số học dấu phẩy động FP32.
  2. `tests/test_v385_wave1_red.py:34-55` chỉ rút **128 mẫu tọa độ ngẫu nhiên phân phối đều**. Với phân phối đều trên mặt phẳng liên tục, xác suất để một tia ngẫu nhiên rơi vào dải lân cận 1 ULP (`~1e-7`) quanh góc hình chữ nhật hoặc tiếp tuyến hình trụ là gần như bằng 0. Do đó test luôn trả về đối xứng và `FINAL_REPORT_V385_CPU_20261210.md:33` kết luận bác bỏ cáo buộc.
  3. Ngoài ra, có sự **bất nhất nội bộ**: `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` xếp `V382-V3-C24` là `NOT_INDEPENDENTLY_VERIFIED` (thừa nhận trong cột `V385_Why_Unfixed_or_Retained` rằng *"additional tangency/Ulp boundary case needed"*), không phải `ALLEGATION_REFUTED_BY_CPU`.
- **Phản ví dụ FP32 chính xác (đã thực thi tái lập bằng NumPy FP32 mô phỏng nguyên văn từng phép tính của kernel):**
  - **Hình chữ nhật (`rect_geometry_v234.py`) — 371/5000 mẫu chạm góc bất đối xứng:**
    - `P0 = (461.77703857421875, 454.14129638671875)`
    - `P1 = (612.940673828125, 309.634521484375)`
    - `rect = (cx=592.30810546875, cy=406.9420471191406, hw=39.916297912597656, hh=39.4250602722168)`
    - Kết quả FP32: chiều `P0 -> P1` trả về **`1` (bị chặn NLOS)**; chiều `P1 -> P0` trả về **`0` (thông suốt LOS)** ⇒ lệch trực tiếp suy hao vật cản (hàng chục dB) giữa `gain[i,j]` và `gain[j,i]`.
  - **Hình trụ (`phy_v67.py:210-222`) — 1610/5000 mẫu tiếp tuyến bất đối xứng:**
    - `P0 = (371.76898193359375, 149.52255249023438)`
    - `P1 = (250.2285614013672, 372.2097473144531)`
    - `cyl = (bx=287.5307922363281, by=237.0458984375, r=32.011314392089844)`
    - Kết quả FP32: chiều `P0 -> P1` trả về **`0` (LOS)**; chiều `P1 -> P0` trả về **`1` (NLOS)**.
- **Tác động:** Liên kết một chiều giả tạo tại biên/góc vật cản (DATA đi được nhưng PHY/E2E ACK chiều ngược bị suy hao NLOS hoặc ngược lại), phá vỡ định lý tương hỗ điện từ (EM reciprocity) mà bản NumPy tham chiếu đã đảm bảo.

---

### [W1-B-03] Nhãn `ALLEGATION_REFUTED_BY_CPU` duy nhất (`V382-V2-C12`) mâu thuẫn trực tiếp với diff V382→V383: lỗi có thật ở V382 và đã được âm thầm vá trước khi chạy test
- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `REFUTED_DISPUTED`
- **File:Line:**
  - `uav_network/algorithms/masac/learner.py:382-387`
  - `uav_network/algorithms/configuration/schema.py:34, 83-84`
  - `tests/test_v383_masac_entropy_target.py:6-18`
  - `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V2-C12`)
- **Bằng chứng diff V382 → V385 (`uav_network/algorithms/masac/learner.py:382-387`):**
  ```diff
   active = (obs[:, 9] > .5).float()
   controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
               else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
  -targets_c.append((a.target_continuous_entropy / self.continuous_dim * controls * active).mean())
  +target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
  +          if self.learn_power else a.target_continuous_entropy * active)
  +targets_c.append(target_c.mean())
  ```
- **Nguyên nhân gốc rễ & phản ví dụ:**
  1. Trong `uav_network/algorithms/configuration/schema.py:34, 83-84`, cấu hình mặc định `LearnerConfig()` có `continuous_dim = 3`, `motion_dim = 2`, `network.power_control = "fixed"` (`self.learn_power == False`), và `masac.target_continuous_entropy = -2.0`.
  2. Trên mã nguồn **V382 gốc**, công thức cũ tính:
     `controls = 3 - int(3 > 2) = 2` ⇒ `target_c = (-2.0 / 3) * 2 * active = -1.333333... * active` (lệch đúng **33.3%** so với `-2.0`, hoàn toàn khớp cáo buộc `V382-V2-C12`).
  3. Ở **V383** (giữ nguyên trong **V385**), tác giả **đã vá trực tiếp** `masac/learner.py:385-386` sang `a.target_continuous_entropy * active` khi `not self.learn_power` (thậm chí để sót nhánh `else` của biến `controls` ở dòng 384 trở thành mã chết), sau đó chạy `tests/test_v383_masac_entropy_target.py` trên **mã đã vá**, thu được `-2.0`, và gán sai nhãn `ALLEGATION_REFUTED_BY_CPU` kèm giải thích *"two CPU entropy target tests prove -2.0, not alleged -1.3333"*.
- **Tác động:** Làm sai lệch hoàn toàn báo cáo kiểm toán khoa học: phủ nhận một lỗi P1/CRITICAL có thật ở V382 dù thực tế đã phải vá mã nguồn mới đạt xanh, đồng thời để lại mã chết ở dòng 384 (`controls` nhánh `else` không còn được dùng).

---

### [W1-B-04] Bản vá `V2-C15` (`PARTIAL_OR_CONTESTED`) tạo thưởng ảo trợ cấp năng lượng TX khi UAV nghỉ hưu ở preflight, cộng dồn telemetry sai trên world `failed`, và bỏ sót `train_joint_radio_v345.py`
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_BUG_IN_V385`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:260, 356-361`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:270-316`
  - `scripts/gpu/train_joint_radio_v345.py:189-190`
- **Bằng chứng code:**
  ```python
  # scripts/gpu/train_one_hop_power_v365.py:260, 356-361
  active = obs[..., 9] > .5  # Trạng thái TRƯỚC bước (pre-step)
  ...
  idle_baseline = active.to(torch.float32).sum(-1) * float(idle_power_w) * float(world.params.dt_s)
  sum_fields['radio_idle_baseline_exempt_j'] += float(idle_baseline.sum().item())
  reward = _reward_from_novel_gcs_evidence_v362(
      mission_r, extra_gcs, extra_peer, radio_j, retries,
      failed=failed, radio_idle_baseline_j=idle_baseline)
  ```
- **Nguyên nhân gốc rễ & phản ví dụ:**
  1. **Trợ cấp ngược năng lượng TX trên bước nghỉ hưu (preflight retirement):** Khi `energy_full_step_preflight=True` (mặc định trên Neighbor82), nếu 1 UAV có `0 < battery < reserve_j` ở đầu bước thì `obs[..., 9]` vẫn là `1.0` (`active = True`). Tuy nhiên bên trong `world.step()`, `mute_unfunded_v252` tắt `radio_alive = 0` **trước khi MAC chạy**, nên `debit_actual_radio_v383` cộng `0.0 J` (`radio_listen_energy_j = 0.0`) cho UAV nghỉ hưu đó. Khi tính thưởng, `idle_baseline` vẫn cộng thêm `0.2 J` (`idle_power_w * dt_s`) cho UAV đã tắt radio đó và trừ vào tổng `radio_j` của cả đội.
     - *Ví dụ số:* World có 6 UAV sống đầu bước (`idle_baseline = 6 * 0.2 = 1.2 J`), 1 UAV nghỉ hưu ở preflight (tốn `0.0 J` radio), 5 UAV còn lại tốn `5 * 0.2 = 1.0 J` IDLE + `0.2 J` TX/RX = `1.2 J` tổng `radio_j`. Công thức `clamp(1.2 - 1.2, 0.0) = 0.0 J` ⇒ **miễn phí hoàn toàn `0.2 J` năng lượng phát TX thực tế**, tặng thưởng ảo **`+2.0`** (`10.0 * 0.2`) cho mỗi UAV nghỉ hưu!
  2. **Sai lệch telemetry trên world `failed`:** Dòng 357 cộng `idle_baseline.sum()` vào `sum_fields['radio_idle_baseline_exempt_j']` **không lọc `failed == 0`**, dù `_reward_from_novel_gcs_evidence_v362` bỏ qua phần thưởng phụ trên world `failed`.
  3. **Thiếu dây nối sang script anh em:** `scripts/gpu/train_joint_radio_v345.py:189-190` gọi `_reward_from_novel_gcs_evidence_v362` nhưng không truyền `radio_idle_baseline_j`, giữ nguyên hình phạt IDLE cũ.
- **Tác động:** Tạo kẽ hở thưởng biên tại thời điểm UAV cạn pin (nghỉ hưu ở preflight giúp cả đội được xóa chi phí TX) và làm sai lệch báo cáo `radio_idle_baseline_exempt_j`.

---

### [W1-B-05] Bản vá `V1-C03`/`V5-C15` (`FIX_REPRODUCED_CPU`) tắt hoàn toàn kiểm tra tràn hàng đợi điều khiển (`dsdv_control_lost > 0`) trên Neighbor82
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `INCOMPLETE_FIX`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76`
- **Bằng chứng code:**
  ```python
  # research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76
  if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
      raise RuntimeError("...")
  ```
- **Nguyên nhân gốc rễ:**
  Để khắc phục việc `read_neighbor82_production_metrics_v381` ném `RuntimeError` với thông báo DSDV cũ khi hàng đợi điều khiển tràn trên Neighbor82, bản vá V383 thêm điều kiện `and net.routing_profile == 'dsdv'`. Hệ quả là trên Neighbor82, khi `dsdv_control_lost > 0` (tức gói điều khiển HELLO82 bị rớt do tràn FIFO điều khiển), hệ thống không ném lỗi và **cũng không đánh dấu `valid = False` hay cảnh báo nghiêm trọng**; số liệu mất mát chỉ bị đẩy im lặng vào trường `all_at_stop_control_fifo_lost`.
- **Tác động:** Nếu một cấu hình thử nghiệm Neighbor82 gây tắc nghẽn hàng đợi điều khiển, pipeline đánh giá vẫn coi tập dữ liệu là hoàn toàn hợp lệ (`valid=True`), làm sai lệch độ tin cậy thống kê của giao thức 82B.

---

### [W1-B-06] Module tách mới `source_overlap_v383.py` thiếu điều kiện kiểm tra `s.radio_alive[e, other] == 0` khi cộng nhiễu và thời gian bận RX union
- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_BUG_IN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Bằng chứng code:**
  - Trong `mac_v67.py:51` (`_cca_busy_v67`) và `mac_v67.py:143` (`_rx_interf_v67`), vòng lặp duyệt nút phát `other` luôn có chốt bảo vệ:
    `if s.radio_alive[e, other] == wp.uint8(0): continue`
  - Ngược lại, trong `source_overlap_v383.py`, cả `_accumulate_rf_v383` (dòng 26–38) lẫn `_source_overlap_energy_v384` (dòng 71–95) **không kiểm tra `s.radio_alive[e, other] == 0`** khi cộng `rx_rf_exposure_v383` và xác định kênh bận (`busy = 1`) cho `rx_decoded_airtime_us` (chỉ kiểm tra `s.radio_alive[e, rx]` ở phía máy thu).
- **Tác động:** Trong trường hợp nút phát `other` bị tắt nguồn (`radio_alive = 0`) khi vẫn còn giữ trạng thái `ST_TX` hoặc `direct_ack_end != NEVER_US` mà ma trận `gain` chưa được xóa về `0` ở bước cắt lát (hoặc trong các bài test/call-path cô lập như `tests/test_v384_rx_union_energy.py`), nút đã chết vẫn tiếp tục phát nhiễu ảo và làm tăng năng lượng RX của toàn bộ các UAV lân cận.

---

### [W1-B-07] Bản vá `V1-C09` (`PARTIAL_OR_CONTESTED`) bỏ sót nhánh `legacy_ls >= steps` (gây 0 cập nhật gradient âm thầm) và thiếu preflight trong `v380_neighbor82_schema.py`
- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `INCOMPLETE_FIX`
- **File:Line:**
  - `scripts/gpu/train_joint_radio_v345.py:101-111`
  - `scripts/gpu/train_one_hop_power_v365.py:114-130`
  - `scripts/gpu/v380_neighbor82_schema.py`
- **Bằng chứng code:**
  Preflight mới kiểm tra `batch_size > min(capacity, envs * steps)` và `transition_ls > envs * steps`, nhưng khi người dùng truyền `--learning-starts` dạng legacy (`legacy_ls`, đơn vị vector steps), cả hai script đều **không kiểm tra `legacy_ls >= steps`**.
- **Phản ví dụ:**
  Chạy `train_one_hop_power_v365.py --envs 8 --steps 10 --batch 16 --learning-starts 10`:
  - `batch_size = 16 <= min(500_000, 80)` ⇒ qua preflight.
  - `transition_ls is None` ⇒ qua preflight.
  - Trong vòng lặp `for t in range(10):`, `t` chạy từ `0..9`, luôn `< legacy_ls (10)` ⇒ kết thúc toàn bộ thí nghiệm với **0 lần cập nhật mạng** mà không có lỗi hay cảnh báo.
  - Ngoài ra, `parse_v380_neighbor82_pilot_config` trong `v380_neighbor82_schema.py` vẫn chấp nhận file JSON cấu hình có `batch_size > min(replay_capacity, envs * steps)` hoặc `learning_starts_transitions > envs * steps` cho tới tận lúc chạy trainer.
- **Tác động:** Có thể lãng phí toàn bộ lượt chạy huấn luyện dài (đặc biệt trên GPU) với 0 bước học mà không bị chặn sớm từ bước kiểm tra cấu hình.

---

### [W1-B-08] Bản vá `V2-C10` (`FIX_REPRODUCED_CPU`) tắt `requires_grad_(False)` trên critics trong `canonical_continuous.py` nhưng không bọc `try...finally`
- **Severity:** P2
- **Reachability:** `LEGACY`
- **V385_Status:** `INCOMPLETE_FIX`
- **File:Line:** `uav_network/algorithms/baselines/canonical_continuous.py:251-261, 433-446`
- **Bằng chứng code:**
  Trong cả `CanonicalContinuousMATD3.update_actor` (dòng 251–261) và `CanonicalContinuousMASAC.update_actor` (dòng 433–446):
  ```python
  for critic in self.critics_q1: critic.requires_grad_(False)
  # ... tính actor_losses và gọi self.precision.step_actors(...) ...
  for critic in self.critics_q1: critic.requires_grad_(True)
  ```
  Không có khối `try...finally` bảo vệ như `masac/learner.py`.
- **Tác động:** Nếu bước `backward()` hoặc `step_actors()` ném ngoại lệ `FloatingPointError` (loss/gradient non-finite) và vòng gọi bắt ngoại lệ để phục hồi/ghi log, toàn bộ tham số của `critics_q1` (và `critics_q2` ở MASAC) bị kẹt vĩnh viễn ở `requires_grad = False`.

---

### [W1-B-09] Module mới `one_hop_episode_metrics_v383.py` tính sai mẫu số `mean_target_coverage` khi có episode `targets == 0`
- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_BUG_IN_V385`
- **File:Line:** `scripts/gpu/one_hop_episode_metrics_v383.py:13-37`
- **Bằng chứng code:**
  ```python
  # scripts/gpu/one_hop_episode_metrics_v383.py:13-37
  targets = int(b['truth'].numpy()[e].sum())
  tp = int(b['gcs_tp'].numpy()[e].sum())
  record = dict(..., target_coverage=tp/targets if targets else None, ...)
  state['episodes'] += 1
  for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
      if record[key] is not None:
          state['totals'][key] = state['totals'].get(key, 0.0) + record[key]
  ...
  def episode_summary(state):
      n = state['episodes']
      return dict(episodes=n,
          **{'mean_'+key: (total/n if n else None) for key, total in state['totals'].items()}, ...)
  ```
- **Phản ví dụ:**
  Giả sử có 2 episode hoàn thành: episode 1 có `targets = 4, tp = 4` (`target_coverage = 1.0`), episode 2 có `targets = 0` (`target_coverage = None`). Khi đó `state['episodes'] = 2`, `state['totals']['target_coverage'] = 1.0`, và `episode_summary` trả về `mean_target_coverage = 1.0 / 2 = 0.5` thay vì `1.0`. Nếu tất cả episode đều có `targets == 0`, khóa `mean_target_coverage` bị mất hẳn khỏi dict kết quả thay vì `None`.
- **Tác động:** Làm sai lệch số liệu tóm tắt độ phủ mục tiêu trong JSON kết quả huấn luyện nếu xuất hiện cấu hình/map không có mục tiêu.

---

### [W1-B-10] Bản vá `V5-C06` (`FIX_REPRODUCED_CPU`) kẹp bão hòa quan sát `prior_hello` tại `+1.0` khi `fixed_hello_w_override > max_learned_power_w`
- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `INCOMPLETE_FIX`
- **File:Line:**
  - `scripts/gpu/train_joint_radio_v345.py:30-40`
  - `scripts/gpu/train_one_hop_power_v365.py:188, 203, 319`
  - `scripts/gpu/one_hop_cli_v383.py:103-104`
- **Bằng chứng code:**
  `train_one_hop_power_v365.py` truyền cùng một tham số `max_power_w=max_learned_power_w` vào `hop_observation95_v365`, và `_obs95` chuẩn hóa **cả** `last_hello` lẫn `last_data` qua `_normalize_prior_power_v385(power, max_power_w)` có kẹp cứng `torch.clamp(..., -1., 1.)`.
- **Phản ví dụ:**
  Trong thí nghiệm ablation `power_mode='fixed_hello_learn_data'` với `max_learned_power_w = 0.1 W` và `--fixed-hello-w-override 0.25` (hoặc `0.5`, được `one_hop_cli_v383.py:103-104` hỗ trợ tường minh) mà không bật `--prune-fixed-power-obs-v376`: giá trị chuẩn hóa của `prior_hello` cho `0.1 W`, `0.25 W` và `0.5 W` đều bị kẹp thành `+1.0`, làm mất khả năng phân biệt mức công suất HELLO thực phát trong vector quan sát.
- **Tác động:** Gây aliasing đầu vào quan sát cho các kịch bản ablation công suất HELLO cố định cao hơn trần công suất DATA học được.

---

### [W1-B-11] Bản vá `V3-C18` (`PARTIAL_OR_CONTESTED`) chỉ kích hoạt cơ chế nhường chỗ `PKT_E2E_ACK` trên Neighbor82 và để lại dữ liệu `pdr_gcs_admitted` của gói DATA bị đẩy
- **Severity:** P3
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `INCOMPLETE_FIX`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100`
- **Bằng chứng code:**
  ```python
  if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
      ...
      if victim_pos >= 0:
          s.q_used[e, r, victim_phys] = wp.uint8(0)
          ...
          wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction
  ```
- **Phân tích:**
  1. Bảo vệ `ph != int(s.active_slot[e, r])` (dòng 90) ngăn việc đẩy khung đang phát trên kênh — đây là điểm đúng.
  2. Tuy nhiên, điều kiện `and dims.neighbor82_v377 != 0` bỏ qua hoàn toàn chế độ DSDV (nơi `PKT_E2E_ACK` vẫn bị rớt âm thầm khi queue đầy). Ngoài ra, nếu gói DATA bị đẩy hướng về GCS thì nó đã được đếm vào `pdr_gcs_admitted` và ghi vào vòng `pdr_seq`/`pending_valid` từ lúc nạp queue (chỉ được phản ánh qua `stats_drop`, không có bộ đếm riêng cho eviction do ACK). Các khía cạnh còn lại của `V3-C18` (khóa cứng `6` UAV ở một số kernel mở rộng và đẩy lùi `gcs_last_rx_us`) vẫn mở như CSV ghi nhận.

---

### [W1-B-12] Đánh giá tách module 500 LOC, 2 bản vá hồi quy `010_full_regression.log`, và chất lượng 61 file test `test_v383/384/385_*.py`
- **Severity:** P3
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `OPEN_CONFIRMED`
- **File:Line:**
  - `tests/test_v383_owned_module_sizes.py`
  - `scripts/gpu/train_one_hop_power_v365.py` (500 dòng)
  - `scripts/gpu/train_joint_radio_v345.py:107-111`
  - `tests/test_v383_*.py`, `tests/test_v384_*.py`, `tests/test_v385_*.py`
- **Kết quả thẩm định độc lập:**
  1. **Tách module 500 LOC:** 4 module bị tách đều nằm trong ngưỡng: `mac_v67.py` (315 dòng), `runtime_v67.py` (434 dòng), `events_v67.py` (479 dòng), và `train_one_hop_power_v365.py` (**đúng 500/500 dòng**). Các dây nối import sang 18 module `*_v383.py` đều nhất quán, không có import gãy hay hàm mồ côi. Tuy nhiên, `train_one_hop_power_v365.py` có **biên an toàn = 0 dòng** (chỉ cần thêm 1 dòng vá lỗi sẽ làm vỡ lại `test_v383_owned_module_sizes.py`).
  2. **2 lỗi hồi quy trong `010_full_regression.log`:**
     - Lỗi 1 (`test_joint_radio_energy_rejects_invalid_hardware_rx_idle_profile`): do bản vá `V1-C09` ban đầu đặt kiểm tra `batch_size` trước kiểm tra hồ sơ công suất `rx_power_w / idle_power_w`. Đã sửa sạch bằng cách đảo thứ tự kiểm tra tại `train_joint_radio_v345.py:107-111` (xác nhận xanh ở `013_regression_repair_GREEN.log`).
     - Lỗi 2 (`test_v383_owned_module_sizes.py`): đã sửa bằng cách tách `scripts/gpu/one_hop_action_units_v383.py` (27 dòng) ra khỏi `train_one_hop_power_v365.py`.
  3. **Chất lượng 61 file test mới (`test_v383/384/385_*.py`):**
     - Điểm tốt: Phần lớn test Warp/PyTorch chạy trực tiếp trên kernel thật thay vì mock (chỉ 8/61 file dùng `SimpleNamespace`/`monkeypatch` cho các kiểm tra biên cục bộ như preflight hoặc scalar metrics). Các bản vá `V2-C24` (`matd3/learner.py` Polyak BN), `V2-C07` (`checkpoints.py` lưu/khôi phục optimizer + precision), `V2-C13` (`bf16` trong `precision.py`), `V2-C23` (thứ tự `attempted` + `grad_clip=0`), `V4-C10`/`V5-C07` (sentinel `(1,1,1)` và `edge2` trên Neighbor82) đều khớp mã nguồn và được kiểm tra đúng trọng tâm.
     - Lỗ hổng kiểm thử nghiêm trọng đã phát hiện:
       - `test_v384_data_mule_topk.py`: không kiểm tra trường hợp `own_eligible < k_entries - peer_quota` (`W1-B-01`).
       - `test_v385_wave1_red.py`: dùng 128 mẫu ngẫu nhiên phân phối đều để phủ nhận lỗi biên FP32 1-ULP (`W1-B-02`).
       - `test_v383_masac_entropy_target.py`: chạy trên bản V383 đã vá rồi dùng kết quả xanh để gán sai nhãn `ALLEGATION_REFUTED_BY_CPU` cho lỗi có thật ở V382 (`W1-B-03`).
       - `test_v385_reward_and_bn_red.py`: không kiểm tra bước có UAV nghỉ hưu ở preflight (`W1-B-04`).
       - `test_v384_rx_union_energy.py`: không kiểm tra nút phát có `radio_alive == 0` (`W1-B-06`).
