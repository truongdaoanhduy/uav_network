# BÁO CÁO KIỂM TOÁN TỔNG THỂ & LỘ TRÌNH VÁ LỖI TẬN GỐC — V387 (DEEP AUDIT & ROOT-CAUSE FIX ROADMAP)

- **Phiên bản kiểm toán:** `V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210` (branch `audit/v387-v386-deep-cpu-fixes`, commit `8ab0409f72089d82a664a3f6b69ca2a5148c2231`, SHA256 ZIP: `be5e8e1c9809079bc9aa8cc653575d625c31aced2067f8259baa557e31faa6d0`)
- **Baseline đối chiếu:** V386 (`46660f358b8f4c9e66582015c936a8feddd9c839`) & `UavNetSim-v1` (`c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
- **Bài báo tham chiếu:** Xue et al. (2026) (`electronics-15-01875.pdf`) & Zhang et al. (2024) (`Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf`)
- **Giao thức kiểm toán:** 4 pha độc lập trên 5 miền (`Y1`–`Y5`): **Phase 1** (2-Agent Independent Discovery: 10 agent) $\to$ **Phase 2** (3rd-Agent Independent Arbiter: 5 agent đối chiếu trực tiếp mã nguồn V387) $\to$ **Phase 3** (2-Agent Independent Root-Cause Fix: 10 agent) $\to$ **Phase 4** (Dual-Fix Synthesis: 5 agent).

---

## 1. TỔNG QUAN KẾT QUẢ KIỂM TOÁN V387

| Chỉ tiêu | Giá trị | Ghi chú |
|---|---:|---|
| **Tổng vấn đề duy nhất được xác nhận** | **93** | `62 CONSENSUS_ACCEPTED` + `31 ARBITER_CONFIRMED` |
| **Phát hiện bị bác bỏ (`ARBITER_REJECTED`)** | **9** | `Y1`: 2, `Y2`: 3, `Y3`: 1, `Y4`: 3 (2 + 1 tiểu mục), `Y5`: 0 |
| **Phân bổ theo Domain** | **93** | `Y1`: 8 \| `Y2`: 26 \| `Y3`: 21 \| `Y4`: 21 \| `Y5`: 17 |
| **Phân bổ Mức độ nghiêm trọng** | **93** | `CRITICAL`: **4** \| `HIGH`: **42** \| `MEDIUM`: **38** \| `LOW`: **9** |
| **Phân bổ `Bug_Class`** | **93** | `CODE_BUG`: **79** \| `RESEARCH_DESIGN`: **13** \| `HYBRID (CODE_BUG + RESEARCH_DESIGN)`: **1** (`Y1-C06`) |
| **Phân bổ `Reachability`** | **93** | `ACTIVE_NEIGHBOR82`: **52** \| `SHARED_CORE`: **28** \| `HYBRID`: **2** \| `LEGACY`: **11** |
| **Phân bổ `V387_Status`** | **93** | `UNFIXED_IN_V387`: **60** \| `PARTIAL_FIX_V387`: **17** \| `INCOMPLETE_V387_FIX`: **5** \| `NEW_IN_V387`: **6** \| `NEW+UNFIXED`: **1** \| `REGRESSION_V387`: **4** |

### Các lỗi `CRITICAL` (4 lỗi)
1. **`Y2-C01` (`REGRESSION_V387` — `masac/learner.py:403`)**: `entropies_c` chia cho `count` (số UAV sống), nhưng `targets_c` vẫn gọi `.mean()` (chia toàn batch `B`), kéo `log_alpha_continuous` lên trần `+5.0` (`alpha_c ≈ 148.41`) ngay khi có UAV chết giữa episode.
2. **`Y4-C21` (`UNFIXED_IN_V387` — `ACTIVE_NEIGHBOR82`)**: Thiết kế mô hình bay/năng lượng/động lực học biên và bất đối xứng giữa thực nghiệm Neighbor82 với điều kiện biên chuẩn.
3. **`Y5-C02` (`PARTIAL_FIX_V387` — `SHARED_CORE`)**: Hover Count-Farming & 5× Peer Gossip-Farming đã đóng trên `neighbor82_v377=True` nhưng vẫn **MỞ hoàn toàn** trên mọi nhánh không phải Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`).
4. **`Y5-C03` (`PARTIAL_FIX_V387` — `SHARED_CORE`)**: `zhang_once_per_cell_v387=False` mặc định vẫn mở lỗ hổng Discovery Oscillation Farming ($r_2$) trên mọi nhánh ngoài Neighbor82 (và chưa có trong `GPUWorldV80Params` mặc định).

---

## 2. THẨM ĐỊNH DELTA V386 $\to$ V387 & CHẤM ĐIỂM 27 TUYÊN BỐ CỦA V387

### 2.1. Kiểm tra Diff chính xác V386 $\to$ V387 & Quy tắc `<= 500 LOC/file`
- **Thay đổi mã nguồn (ngoài `third_party/`):** `12` file sửa (`11` production + `1` test), `92` file thêm (`2` module production mới: `gcs_information_gain_v387.py`, `one_hop_metrics_v387.py` + `12` file test `test_v387_*.py` + docs/CPU evidence), `0` file xóa.
- **Vi phạm `<= 500 LOC/file`:** **`1` file vi phạm** — `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` phình từ `536` lên **`550 LOC` (`+50` dòng vượt trần)**. Hai file cận trần: `train_one_hop_power_v365.py` (`494 LOC`) và `uav_network/algorithms/masac/learner.py` (`494 LOC`).
- **Môi trường kiểm chứng V387:** `036_final_cpu_regression_result.json` chỉ chạy trên CPU (`1,186 PASS, 0 FAIL, 74 SKIP, 20 deselected`; `cuda_tested: false`; chưa chạy huấn luyện dài 20k episodes).

### 2.2. Kết quả chấm điểm 13 `CPU_FIX_REPRODUCED` + 14 `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`

| Nhóm tuyên bố V387 | Kết quả Trọng tài V387 | Chi tiết chính |
|---|---|---|
| **`13 CPU_FIX_REPRODUCED`** | **Đóng sạch 100%: 2** (`X1-C03`, `X4-C01`)<br>**Đóng phần lõi / còn sót: 4** (`X1-C01`, `X1-C02`, `X2-C01`, `X3-C02`)<br>**Chưa đóng sạch: 4** (`X1-C05`, `X2-C02`, `X3-C01`, `X5-C07`)<br>**Hồi quy mới (`REGRESSION_V387`): 3** (`X1-C06`, `X2-C03`, `X2-C04`) | - `X1-C06 / X2-C03 / X2-C04`: fallback `counts.get(key, int(state['episodes']) - 1) + 1` ở `one_hop_episode_metrics_v383.py:42` làm sai mẫu số `mean_target_coverage` tới `10×` khi các episode đầu có `targets == 0`.<br>- `X1-C05 / X3-C01`: `mac_storage_v383.py:95-98` chỉ tìm `PKT_DATA` (GCS thật chỉ chứa `PKT_E2E_ACK`), bỏ sót `frozen == 1` (`ST_IDLE`) và DSDV (`route_mode == 2`); `test_v387_x3_c01_ack_no_starve.py` nhồi giả `PKT_DATA` vào GCS.<br>- `X5-C07`: `train_one_hop_power_v365.py:311` vẫn thiếu `* dt_s` cho `active_uav_seconds`. |
| **`14 PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`** | **Xác nhận trung thực: 8** (`X1-C07`, `X4-C10`, `X1-C08`, `X4-C07`, `X5-C02`, `X5-C03`, `X5-C04` + một phần `X1-C09/X2-C07`)<br>**Trung thực nhưng còn lỗi phụ / hồi quy / vượt LOC: 6** (`X2-C06`, `X5-C18`, `X2-C15`, `X3-C04`, `X5-C01`) | - `X2-C15` (`Y1-C02 / Y2-C01`): `masac/learner.py:403` vẫn gọi `target_c.mean()` gây hồi quy `CRITICAL` cho `log_alpha_continuous`.<br>- `X3-C04` (`Y1-C04 / Y3-C03`): `inject_v67.py` tăng lên `550 LOC > 500`, không thoát sớm vòng 400 ô, vẫn giữ xoay vòng tie-break theo giây.<br>- `X5-C01` (`Y1-C06 / Y4-C09 / Y5-C01`): `gcs_information_gain_v387.py` mới thiếu check `failed` / `post_step_blocked`, hardcode `400` ô.<br>- `X2-C06 / X5-C18` (`Y2-C06 / Y5-C06`): `neighbor82_gcs_metrics` dòng `462` vẫn đọc sau `auto_reset_gpu()`, 1 episode `cohort_invalid` làm `None` toàn run (`one_hop_metrics_v387.py`). |

### 2.3. Các Hồi quy & Lỗi Mới phát sinh trong V387 (`REGRESSION_V387` + `NEW_IN_V387`)
- **4 `REGRESSION_V387`:** `Y1-C01` / `Y2-C03` (`one_hop_episode_metrics_v383.py:42`), `Y2-C01` (`masac/learner.py:403` CRITICAL), `Y2-C04` (`one_hop_energy_ledger_v386.py:59` bỏ kẹp sai số làm tròn âm nhỏ gây `RuntimeError: V373 negative energy`).
- **7 `NEW_IN_V387`:** `Y1-C06 / Y4-C09 / Y5-C01` (`gcs_information_gain_v387.py` thiếu `failed`/`blocked`, hardcode `400`), `Y1-C08` (điểm mù test `test_v383_owned_module_sizes.py` & `test_v387_*.py`), `Y3-C15` (lát cắt cứng `[:, :6]` mới tại `one_hop_energy_ledger_v386.py:74`), `Y5-C04` (xung đột tỷ lệ `+12,150` vs `+800` khi `peer_novel=0`), `Y5-C17` (`mean_active_power_v387` trả về `None` gây `TypeError` khi `active_samples == 0`).

---

## 3. LỘ TRÌNH VÁ LỖI TẬN GỐC THEO ĐỢT (WAVE 0 $\to$ WAVE 2)

> **Nguyên tắc kiến trúc bắt buộc:**
> 1. **100% file production `<= 500 LOC/file`:** Tách module sạch sẽ trước khi thêm patch vào `inject_v67.py` (`550 -> ~430-465 LOC`), `events_v67.py` (`483 -> ~320 LOC`), `mission_v80_shield.py` (`507 -> ~480 LOC`), `train_one_hop_power_v365.py` (`494 -> ~497 LOC`), `masac/learner.py` (`494 -> ~495 LOC`).
> 2. **Tách rạch ròi `CODE_BUG` vs. `RESEARCH_DESIGN`:** Mọi vấn đề `RESEARCH_DESIGN` (13 mục + phần `RESEARCH_DESIGN` của `Y1-C06`) được đóng gói thành **cờ ablation opt-in** (`use_*` / `enable_*`), giữ nguyên hành vi đối chứng mặc định khi chưa bật.
> 3. **Mọi sửa đổi phải đi kèm Non-mocked Regression Test** chạy trực tiếp trên Warp CPU/GPU.

### Wave 0 — Khẩn cấp: Hồi quy V387, `CRITICAL` & Tách file `<= 500 LOC`
1. **MARL Core (`Y2-C01`, `Y2-C02`, `Y2-C08`, `Y2-C10`):**
   - `masac/learner.py:403`: Sửa `targets_c.append(target_c.sum() / count)`; lọc `eligible` cho `share_actor_parameters=True`, mask `expected_q` bằng `next_alive`, mask `_sample()` (tách helper sang `learner_update_utils_v388.py` để giữ `masac/learner.py <= 500 LOC`).
   - Chuẩn hóa `_normalize_prior_power_v385` theo canon ABI `[0.025, 0.5] W` và sửa checkpoint RNG/isfinite (`rng_state_v388.py`).
2. **Metrics, Ledger & Telemetry (`Y1-C01`, `Y1-C05`, `Y2-C03`, `Y2-C04`, `Y2-C06`, `Y4-C01`, `Y5-C06`, `Y5-C17`):**
   - `one_hop_episode_metrics_v383.py:42`: Sửa fallback `counts.get(key, 0) + 1`.
   - `one_hop_energy_ledger_v386.py:59`: Kiểm tra `world_prop < -2e-3` trước khi raise và giữ `flight_tol_j = max(1e-3, 5e-4 * prop.size)`.
   - `train_one_hop_power_v365.py` + `one_hop_metrics_v387.py`: Chụp `neighbor82_gcs_metrics` trước `auto_reset_gpu()`, nhân `* dt_s` cho `active_uav_seconds` sau preflight, tách `valid_*` trong `one_hop_metrics_v387.py` để 1 episode `cohort_invalid` không xóa trắng PDR/delay, và tránh `None` gây `TypeError` khi `active_samples == 0`.
3. **MAC, Tách `inject_v67.py` & DS Farming (`Y1-C03`, `Y1-C04`, `Y3-C01`, `Y3-C03`, `Y5-C01`, `Y5-C02`, `Y5-C03`):**
   - Tách 4 `@wp.func` đóng gói MULE/pending từ `inject_v67.py` (`550 LOC`) sang module riêng (`inject_mule_v387.py` / `inject_quota_v388.py`), đưa `inject_v67.py` xuống `~430-465 LOC`, thêm thoát sớm và bỏ tie-break xoay vòng theo giây.
   - `mac_storage_v383.py`: Bảo vệ slot contending thực tế (kể cả `frozen == 1` tại `ST_IDLE` và `p >= 1`), hỗ trợ DSDV (`route_mode == 2`) và fallback eviction thực trên hàng đợi GCS toàn `PKT_E2E_ACK`.
   - `gcs_information_gain_v387.py`: Bổ sung guard `failed[e]` / `blocked[e]` và bỏ hardcode `400` ô.
   - Đóng Hover Count-Farming, Peer Gossip-Farming và Discovery Oscillation Farming đồng bộ trên mọi nhánh dùng chung (`SHARED_CORE`).

### Wave 1 — Sửa tận gốc `ACTIVE_NEIGHBOR82` & `SHARED_CORE`
- **MARL & Training (`Y2-C05`, `Y2-C11`..`Y2-C24`):** Cộng `unattributed_radio_j`, sửa `HybridMATD3V344` discrete logit reg + skip target/metric khi `optimized_actors == 0`, sửa `RolloutBatchNorm1d` double-EMA, `MaskedAdamV383` ownership/cleanup/state_dict, `precision.py` AMP overflow feedback & sàn `MIN_GRAD_SCALE = 1.0`, đồng bộ biên TTL `route_expiry <= now`.
- **Networking (`Y3-C02`, `Y3-C04`..`Y3-C08`, `Y3-C11`, `Y3-C12`, `Y3-C14`, `Y3-C15`, `Y3-C18`..`Y3-C21`):** Tách `tx_union_airtime_us` cho Mode-2 RX/Listen khỏi `total_us` TX; tách phase barrier khỏi `events_v67.py` (`483 -> ~320 LOC`) để khử thiên lệch chỉ số radio ở `t_min`; sửa `stats_retry`, `cw_inclusive_upper`, `decode-time SINR` blackout, multichannel `busy_rf_w`, `mac_delivery_v383` dịch bit `>> 8`, và đồng bộ NumPy oracle `compute_channel_gain_v67_np`.
- **Dynamics, Obstacles & Energy (`Y4-C02`..`Y4-C04`, `Y4-C06`..`Y4-C09`, `Y4-C11`..`Y4-C14`, `Y4-C18`..`Y4-C20`):** Sửa `_obstacle3_v385` cho cả DSDV & Neighbor82 (bỏ hardcode `1000.0`, xét `(hx, hy)` và chiều cao mái), chuẩn hóa Moving PHY V330 (`fraction = 1.0` + `reject_mac_overflow_v248`), sửa `roof_diffraction_v250.py` theo ITU-R P.526-16, đặt Kahan `comp = 0.0` khi kẹp pin `<= 0.0`, tham số hóa `pa_slope` trong `SimDimsV67`, và reset đủ 4 buffer V383/V384 trong `_reset_with_device_mask`.
- **DS Evidence, AoI & Telemetry (`Y5-C05`, `Y5-C08`, `Y5-C10`, `Y5-C12`, `Y5-C14`..`Y5-C16`):** Khôi phục UQ8.8 `/256.0` và `wp.exp(-eta * age)` đúng chuẩn, sửa `mission_v79_reset_obs.py` (`obs[11]`, `obs[13]`), sửa `metrics_v313.py` đếm `control_lost` qua reset, và sửa `_extra_swept_penalty_v306` ($O(k^2) \to$ bitmask cặp).

### Wave 2 — `RESEARCH_DESIGN` Opt-in Ablations & `LEGACY` Parity
- **13 + 1 mục `RESEARCH_DESIGN`:** Đóng gói toàn bộ thành cờ config opt-in (`use_*` / `enable_*`), gồm: `enable_accel_energy` (Zeng Eq. 12), `reward_balance_mode_v387` & `peer_information_gain_weight_v387`, `xue_shafer_discount_v387`, `local_ds_mode`, `sensor_ar1_rho` / `sensor_revisit_cooldown_steps`, `gcs_info_aoi_decay_v388`, `funded_idle_marginal_mode`, `disk_uniform_warmup`, `cw_inclusive_upper=0`, `use_full_duplex_ack=False`...
- **11 mục `LEGACY`:** Chỉ áp dụng trên `train_joint_radio_v345.py`, `ST_TX_ACK`, `radio_listen_v345.py`, `third_party/UavNetSim/energy/energy_model.py`, và nhánh CPU/baseline khi chạy thực nghiệm đối chứng.

---

## 4. CẤU TRÚC GÓI KIỂM TOÁN (`bundle_v387_audit`)
- `00_MASTER_AUDIT_AND_FIX_ROADMAP_V387.md` — Báo cáo tổng thể & lộ trình sửa lỗi tận gốc V387.
- `01_ALL_CONFIRMED_ISSUES_MATRIX_V387.csv` — Ma trận đầy đủ **93 lỗi đã xác nhận** (`Domain, ID, Title, Verdict, Severity, Bug_Class, Reachability, V387_Status, Prior_V386_ID, Detected_By, File_Line`).
- `02_REJECTED_FALSE_POSITIVES_LOG_V387.md` — Nhật ký **9 phát hiện bị bác bỏ (`ARBITER_REJECTED`)**.
- `03_arbiter_verified_reports/` — 5 báo cáo Trọng tài độc lập (`domainY1_arbiter.md` .. `domainY5_arbiter.md`).
- `04_synthesized_root_cause_fixes/` — 5 kế hoạch sửa lỗi hợp nhất (`domainY1_synthesized_fix_plan.md` .. `domainY5_synthesized_fix_plan.md`).
- `05_raw_dual_agent_discovery/` — 10 báo cáo Phase 1 Discovery (`domainY{1..5}_agent{A,B}.md`).
- `06_raw_dual_agent_fixes/` — 10 thiết kế Phase 3 Fix (`domainY{1..5}_fix{A,B}.md`).
- `07_v386_to_v387_exact_diff.txt` — Diff SHA256 chính xác từng file từ V386 sang V387.
