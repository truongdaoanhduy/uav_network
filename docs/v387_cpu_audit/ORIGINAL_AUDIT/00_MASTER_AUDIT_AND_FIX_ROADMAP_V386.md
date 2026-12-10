# BÁO CÁO TỔNG HỢP KIỂM TOÁN CHUYÊN SÂU & LỘ TRÌNH VÁ LỖI TẬN GỐC — PHIÊN BẢN V386

- **Đối tượng kiểm toán:** `V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210.zip` (Commit `46660f358b8f4c9e66582015c936a8feddd9c839`, đối chiếu Delta từ V385 commit `9708470ec3ff5447b07f45ceefd72a61ff3710e4`).
- **Tài liệu chuẩn đối chiếu:**
  - *Xue et al. (2026)* — `electronics-15-01875.pdf`
  - *Zhang et al. (2024)* — `Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf`
  - *UavNetSim-v1* — `SOURCE/third_party/UavNetSim/` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
- **Cơ chế kiểm toán:** 5 miền (`X1`–`X5`) × [2 Agent Khám phá độc lập + 1 Trọng tài thứ 3 xác minh dòng code + 2 Kiến trúc sư sửa lỗi độc lập + 1 Tổng hợp viên Wave 0–2] = **30 báo cáo kỹ thuật chuyên sâu**.

---

## 1. BỨC TRANH TOÀN CẢNH V386 (97 MỤC XÁC NHẬN, 8 BÁC BỎ)

| Chỉ tiêu | Số lượng | Chi tiết phân rã |
|---|---:|---|
| **Tổng mục xác nhận (Confirmed Unique)** | **97** | `X1`: 10 · `X2`: 27 · `X3`: 21 · `X4`: 21 · `X5`: 18 |
| **Cơ chế đồng thuận** | **62 / 35** | `CONSENSUS_ACCEPTED` (A+B): **62** · `ARBITER_CONFIRMED` (đơn lẻ, đã xác minh): **35** |
| **Bị bác bỏ (False Positives)** | **8** | `X1-R01`, `X2-R01..R03`, `X3-R01`, `X4-R01..R03` (Domain X5: 0) |
| **Phân loại `Bug_Class`** | **85 / 12** | **`CODE_BUG`**: **85** (bắt buộc vá tận gốc) · **`RESEARCH_DESIGN`**: **12** (ablation/config switch) |
| **Mức độ nghiêm trọng** | **5 / 47 / 35 / 10** | `CRITICAL`: **5** · `HIGH`: **47** · `MEDIUM`: **35** · `LOW`: **10** |
| **Khả năng chạm tới (`Reachability`)** | **61 / 25 / 11** | `ACTIVE_NEIGHBOR82`: **61** · `SHARED_CORE`: **25** · `LEGACY`: **11** |
| **Trạng thái trên V386** | **67 / 21 / 8 / 1** | `UNFIXED_IN_V386`: **67** · `PARTIAL_FIX_V386`: **21** · `NEW_IN_V386`: **8** · `REGRESSION_V386`: **1** |

### Kiểm tra Delta V385 → V386 & Ngưỡng `<= 500 LOC/file`
- **Thay đổi mã nguồn:** **9 file production sửa đổi**, **1 module mới** (`scripts/gpu/one_hop_energy_ledger_v386.py`, 67 LOC), **10 file test mới** (`tests/test_v386_*.py`), **0 file bị xóa**.
- **Trạng thái giới hạn `<= 500 LOC`:** Tất cả 10 file production trong delta V386 hiện đều đạt `<= 500 LOC`, nhưng 2 file lõi đã sát trần:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`: **483 LOC** (chỉ còn 17 dòng dự phòng)
  - `scripts/gpu/train_one_hop_power_v365.py`: **481 LOC** (chỉ còn 19 dòng dự phòng)
  - *Bắt buộc:* Mọi bản vá Wave 0–1 trên 2 file này phải tách helper module mới để không vượt ngưỡng 500 LOC.

---

## 2. CHẤM ĐIỂM ĐỘC LẬP 23 TUYÊN BỐ SỬA LỖI CỦA V386 (`12 CPU_FIX_REPRODUCED` + `11 PARTIAL_CPU_FIX`)

Kiểm toán trực tiếp cho thấy V386 đã thực sự khắc phục đúng phần lõi ở các nhóm **HELLO/DATA/ACK airtime classification** (`W1-C07`), **NumPy/Warp Manhattan blackout parity** (`W3-C20`), và **loại bỏ UAV preflight-retire khỏi mẫu số miễn trừ IDLE**. Tuy nhiên, nhiều mã được gắn nhãn `CPU_FIX_REPRODUCED` thực chất **mới đóng một phần**, và V386 làm phát sinh **8 lỗi mới (`NEW_IN_V386`) + 1 hồi quy (`REGRESSION_V386`)**:

1. **Đóng sạch hoàn toàn (2/12 `CPU_FIX_REPRODUCED`):**
   - `W1-C07` (HELLO/DATA/E2E_ACK classification độc lập với cờ điều khiển công suất)
   - `W3-C20` (NumPy `_in_bo` Manhattan out-of-bounds parity với Warp)
2. **Đóng phần lõi nhưng còn lỗ hổng phụ (6/12 `CPU_FIX_REPRODUCED`):**
   - `W1-C01`, `W2-C03`, `W4-C10`, `W5-C04` (`funded_idle_baseline_v386` đã loại UAV retire & world fail, nhưng thiếu nhân `funded_fraction` khi `rx_w > idle_w` gần lúc cạn pin ở `X4-C01`/`X1-C03`, và chưa nối vào `train_joint_radio_v345.py` ở `X1-C04`).
   - `W1-C02`, `W3-C07` (`phy_v67.py:196-207` chỉ chuẩn hóa thứ tự đầu mút cho `obstacle_model_id == 3`; các mode `0, 1, 2, 4` gồm cả `uavnetsim_a2a` và vật cản trụ vẫn bất đối xứng `float32`, gây sai lệch tới `36.4 dB` ở `X3-C02`/`X1-C01`).
3. **Đóng 1 phần hoặc gây hồi quy mới (4/12 `CPU_FIX_REPRODUCED`):**
   - `W1-C04`, `W2-C01` (gây **hồi quy `KeyError: 'counts'` (`X2-C03`/`X1-C06`)** khi resume checkpoint V385 legacy do `state.setdefault('counts', {})[key] = state['counts'].get(...) + 1` đánh giá RHS trước LHS; đồng thời `episode_summary` vẫn rớt khóa `mean_target_coverage` khi mọi episode đều `targets == 0`).
   - `W3-C01`, `W3-C17` (đã xóa `pending_valid` đúng khi evict DATA, nhưng guard toàn radio `ST_DIFS/ST_BACKOFF/ST_SIFS` ở `mac_storage_v383.py:80-82` quá rộng gây bỏ đói E2E ACK khi nghẽn, bỏ lọt `frozen == 1`, và vô tác dụng trên GCS vì chỉ tìm `PKT_DATA` ở `X3-C01`/`X1-C05`).
4. **Đánh giá 11 mã `PARTIAL_CPU_FIX`:**
   - **9/11 đúng là partial** (ví dụ `W4-C03`/`W5-C02`/`W5-C14` đã chia `/256.0` UQ8.8 trong `mission_v288.py`, nhưng vẫn thiếu `wp.exp(-eta * age)` và sót `mac_delivery_v383.py`; `W1-C09`/`W4-C02` tách `one_hop_energy_ledger_v386.py` nhưng lại gây crash legacy khi `ack_power_w <= 0.0`, kẹp `np.maximum(0., prop)` biến check `propulsion_j < -1e-3` thành dead code, và hardcode `5.`/`6`/`7`/`0.1 W`).
   - **2/11 bị gán nhầm (`W2-C02`, `W5-C15`)**: hoàn toàn chưa sửa gì trong `train_one_hop_power_v365.py` (`read_neighbor82_gcs_metrics_v381` vẫn đọc sau `auto_reset_gpu()` tại dòng `377`/`449`, và `power_hello_sum`/`power_data_sum` tại dòng `269-270`, `436-437` vẫn cộng cả UAV chết bị ép `P_MIN = 0.025 W`).

---

## 3. PHÁN QUYẾT DỨT KHOÁT CHO 6 MỤC TRANH LUẬN CỦA TÁC GIẢ V386

| Mã V385 | Vấn đề tranh luận | Phán quyết Trọng tài V386 | Bằng chứng đối chiếu mã nguồn & Paper / UavNetSim |
|---|---|---|---|
| **`W3-C03`** | Direct PHY ACK sidecar chạy song song với `ST_TX` | **`RESEARCH_DESIGN` (Ủng hộ cơ sở `UavNetSim-v1`)** | `third_party/UavNetSim/entities/drone.py:432-458` & `dsdv.py:201-233` gọi thẳng `phy.unicast(ack_packet)` sau SIFS mà không khóa `channel_states[tx]`. Giữ để bảo toàn parity DSDV với `UavNetSim-v1`, nhưng cần ghi rõ giả định full-duplex sidecar trong Limitations với Neighbor82. |
| **`W4-C01`** | `radio_energy_v383.py:40` trừ `total_us = main_us + ack_us` cộng dồn khỏi `dt_s` | **`CODE_BUG` (Bác bỏ phản biện V386)** | `third_party/UavNetSim/energy/energy_model.py:1-97` hoàn toàn không có `radio_listen_energy`. Mô hình listen là mở rộng nội bộ; thời gian không phát thực tế bắt buộc là `dt_s - tx_union_s` (khớp `source_overlap_v383.py:67, 86-102`), không thể trừ trùng overlap khiến `listen_s` bị cắt về `0.0 s`. |
| **`W5-C01`** | `gcs_max_gain_v364` / `peer_max_gain_v364` cộng `+2.0`/`+0.2` theo raw count | **`CODE_BUG` CRITICAL (`X5-C01`)** | Dù chặn replay gói cũ, UAV đứng yên (`static_raw_count=True`, `cooldown=0`, FoV 100 m) vẫn sinh mẫu cảm biến mới ở `1 Hz` khi $m(U) = 0.2^{10} \approx 10^{-7}$, thu `+33.0..+36.0/step` (`+32,400..+66,000`/episode), áp đảo thưởng nhiệm vụ (`+12,615`), trái Zhang Eq. (27) và Xue Eq. (14). |
| **`W5-C02`** | `r2` không kiểm tra `truth` và không latch `v288_was_above` | **Tách đôi:** Bỏ `truth` = **`RESEARCH_DESIGN`**; Không latch = **`CODE_BUG` CRITICAL (`X5-C02`)** | Zhang Eq. (28) chạy $T=50$ bước (1 ô/bước) nên không kiểm tra `truth`; nhưng V386 chạy $T=1000$, `cooldown=0` và thiếu reset ô sau xác nhận theo Xue Eq. (12). Unlatch `above[e,c]=0` cho phép 1 ô dao động thu `+40.0` trong 7 bước (trung bình `1.221` lần/ô, tối đa `6` lần/100 s). |
| **`W4-C09`** | Reward CTDE tập trung từ `mission_v288` | **Privacy hợp lệ (`CTDE`), nhưng xung đột mục tiêu MDP = `RESEARCH_DESIGN` (`X5-C03`)** | `mission_v288.py` không rò vào Actor `obs`, nhưng `r1+r2` (`+12,150`) tính từ tự quét mà không cần truyền 802.11b, lấn át gấp `26.1×` thưởng giao GCS (`+465`). |
| **`W5-C03`** | Cộng đúp `loc` & telemetry `components[e,1]` | **`CODE_BUG` (`X5-C03`)** | Không cộng đúp tổng vì `w_loc_team=0.0`, nhưng `mission_v288.py:117` dùng `components[e,1] += r2` trộn lẫn `delivered` (GCS) và `r2` (team crossing) vào cùng cột telemetry. |

---

## 4. CÁC LỖI NGHIÊM TRỌNG NHẤT (`CRITICAL`) & LỖI MỚI PHÁT SINH (`NEW_IN_V386` / `REGRESSION_V386`)

### 5 Lỗi `CRITICAL` (4 `CODE_BUG` + 1 `RESEARCH_DESIGN`)
1. **`[X2-C15]` `MASAC` không mask UAV chết & không kẹp biên `log_alpha`** (`CODE_BUG`, `SHARED_CORE`): `_sample()`, `actor_loss`, `hd`/`td` thiếu mask UAV chết; `log_alpha_continuous`/`log_alpha_discrete` không được clamp dễ bùng nổ entropy.
2. **`[X3-C04]` `_pack_mule_tier_topk_v384` bỏ quên bộ lọc `ack_origin_gen` & `_inflight_covers_v305` trong vòng `pass_id`** (`CODE_BUG`, `ACTIVE_NEIGHBOR82`): lãng phí **75.8% payload** khi `own == 0` và xoay vòng gói theo giây.
3. **`[X5-C01]` Hover Count-Farming & 5× Peer Gossip-Farming vô hạn** (`CODE_BUG`, `ACTIVE_NEIGHBOR82`): `+32,400..+66,000`/episode từ `gcs_max_gain_v364`/`peer_max_gain_v364`.
4. **`[X5-C02]` Discovery Oscillation Farming trên `v288_was_above`** (`CODE_BUG`, `ACTIVE_NEIGHBOR82`): không chốt vĩnh viễn / không reset ô khi `m(F)` dao động quanh `0.95`.
5. **`[X4-C21]` Global Oracle Team-Belief trong `mission_v288.py`** (`RESEARCH_DESIGN`, `ACTIVE_NEIGHBOR82`): hợp nhất niềm tin toàn cục tức thời bỏ qua kênh truyền 802.11 (cần ablation switch rõ ràng thay vì mặc định chạy ngầm).

### 8 Lỗi `NEW_IN_V386` + 1 `REGRESSION_V386`
- **`X2-C03` (`REGRESSION_V386`, HIGH):** `one_hop_episode_metrics_v383.py:29` gây `KeyError: 'counts'` khi resume checkpoint V385 cũ.
- **`X1-C02` / `X2-C01` / `X4-C10` (`NEW_IN_V386`, HIGH):** `one_hop_energy_ledger_v386.py` crash khi `ack_power_w <= 0.0`, kẹp `np.maximum(0., prop)` sớm làm biến mất check `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:292-293`, và `tx_funded` lệch khi `tx_nom == 0`.
- **`X4-C01` (`NEW_IN_V386`, HIGH):** `funded_idle_baseline_v386` thiếu nhân `funded_fraction` lên `idle_exposure`, miễn trừ sai 100% năng lượng RX decode gần lúc cạn pin.
- **`X2-C02` / `X3-C16` (`NEW_IN_V386`, MEDIUM):** Hardcode hệ số PA `5.`, `6` UAV / `7` radio / `0.1 W` trong file mới `one_hop_energy_ledger_v386.py`.
- **`X4-C11` (`NEW_IN_V386`, MEDIUM):** `active_uav_seconds` đếm cả UAV preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu `E_sense`.
- **`X1-C10` (`NEW_IN_V386`, LOW):** `test_v383_owned_module_sizes.py` bỏ sót `one_hop_energy_ledger_v386.py`.

---

## 5. LỘ TRÌNH VÁ LỖI TẬN GỐC THEO WAVE (`04_synthesized_root_cause_fixes/`)

Mỗi miền (`X1`–`X5`) đã có sẵn bản thiết kế vá lỗi hợp nhất (Dual-Fix Synthesis) tách rạch ròi **`CODE_BUG` (vá ngay)** và **`RESEARCH_DESIGN` (gắn cờ ablation)**, kèm **Non-Mocked Regression Tests** và đảm bảo **mọi file `<= 500 LOC`**:

- **Wave 0 — Chặn hỏng học, crash & rò rỉ dữ liệu (`CRITICAL` + `REGRESSION_V386`):**
  1. Vá `KeyError: 'counts'` & schema `mean_target_coverage` trong `one_hop_episode_metrics_v383.py` (`X1-C06`, `X2-C03`).
  2. Vá `one_hop_energy_ledger_v386.py` (`ack_power_w <= 0.0`, bỏ kẹp sớm `prop`, bỏ hardcode `5.`/`6`/`7`, nhân `funded_fraction` cho `idle_exposure`) và nối `train_joint_radio_v345.py` (`X1-C02..C04`, `X2-C01..C02`, `X4-C01`, `X4-C10`).
  3. Khóa farming vô hạn: thay `gcs_max_gain_v364`/`peer_max_gain_v364` theo information-gain có bão hòa (`X5-C01`), chốt vĩnh viễn hoặc reset ô theo Xue Eq. (12) cho `v288_was_above` (`X5-C02`), tách cột `components` (`X5-C03`).
  4. Vá `_pack_mule_tier_topk_v384` giữ bộ lọc `ack_origin_gen` & `_inflight_covers_v305` trong vòng `pass_id` (`X3-C04`), và mask UAV chết + kẹp `log_alpha` trong `MASAC` (`X2-C15`).
  5. Di chuyển `read_neighbor82_gcs_metrics_v381` ra trước `world.auto_reset_gpu()` và lọc UAV chết khỏi `power_hello_sum`/`power_data_sum` (`X1-C09`).
- **Wave 1 — Đúng vật lý PHY/MAC, DS/AoI & Parity CPU/GPU:**
  1. Chuẩn hóa đầu mút `(ax,ay,az) -> (bx1,by1,bz1)` toàn cục cho mọi `obstacle_model_id` (`0..4`) và hình trụ trong `phy_v67.py` (`X1-C01`, `X3-C02`).
  2. Thay `total_us` bằng `tx_union_s` trong `radio_energy_v383.py:40` (`X3-C03`), sửa guard eviction `mac_storage_v383.py` theo slot đầu `q_order[e,r,0]` & hỗ trợ GCS + DSDV (`X3-C01`, `X1-C05`), tách helper khỏi `events_v67.py` (483 LOC) & `train_one_hop_power_v365.py` (481 LOC).
  3. Bổ sung `wp.exp(-eta * age)` cho nhánh `static_raw_count=0` và chia `/256.0` UQ8.8 trong `mac_delivery_v383.py` (`X5-C05`, `X1-C08`).
- **Wave 2 — Ablation có kiểm soát (`12 RESEARCH_DESIGN`) & Dọn dẹp `LEGACY` (`11` mục):**
  - Đưa toàn bộ `12` mục `RESEARCH_DESIGN` (bao gồm `X3-C10` direct PHY ACK sidecar, `X4-C21` Global Oracle Team-Belief, `X5-C03` r1+r2 vs GCS delivery, `r2` truth-gating) vào config flag tường minh để chạy ablation đối chứng trước khi chốt bài báo.

---

## 6. CẤU TRÚC GÓI KIỂM TOÁN `V386_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip`

- `00_MASTER_AUDIT_AND_FIX_ROADMAP_V386.md` — Báo cáo tổng hợp điều hành, chấm điểm 23 tuyên bố V386, phán quyết 6 mục tranh luận & lộ trình Wave 0–2.
- `01_ALL_CONFIRMED_ISSUES_MATRIX_V386.csv` — Bảng 97 lỗi đã xác nhận (đầy đủ 13 cột, phân tách `Bug_Class`, `Reachability`, `V386_Status`, `Prior_V385_ID`).
- `02_REJECTED_FALSE_POSITIVES_LOG_V386.md` — Nhật ký 8 mục bị trọng tài bác bỏ kèm bằng chứng dòng code V386.
- `03_arbiter_verified_reports/` — 5 báo cáo trọng tài độc lập (`domainX1..X5_arbiter.md`).
- `04_synthesized_root_cause_fixes/` — 5 kế hoạch vá lỗi hợp nhất + Non-Mocked Regression Tests (`domainX1..X5_synthesized_fix_plan.md`).
- `05_raw_dual_agent_discovery/` — 10 báo cáo khám phá thô từ cặp Agent A & B (`domainX1..X5_agent{A,B}.md`).
- `06_raw_dual_agent_fixes/` — 10 thiết kế sửa lỗi thô độc lập từ cặp Fix A & B (`domainX1..X5_fix{A,B}.md`).
- `07_v385_to_v386_exact_diff.txt` — Diff SHA256 chính xác giữa V385 và V386.
