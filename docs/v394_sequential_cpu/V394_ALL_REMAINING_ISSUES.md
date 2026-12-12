# V394 – Complete 87-claim audit inventory (CPU, no GPU)

Original source: `docs/v391_cpu_audit/87_CLAIMS_V391_TRIAGE.csv` (87 claims).
The historical arbiter called 74 code bugs and 13 research/design claims; **not all alleged bugs reproduced**.
**Do not treat historical V388 severity as proof of current V394 reachability.**

## Historical dispositions (before V393/V394)

- `NOT_REPRODUCED`: 52
- `DESIGN_NOT_CHANGED`: 13
- `FIXED_CPU`: 4
- `PARTIALLY_REFUTED_STATIC`: 3
- `PARTIAL_CPU`: 3
- `STATIC_RISK_UNTESTED`: 2
- `PROPOSED_PATCH_REJECTED`: 2
- `REACHABILITY_STATIC_LEGACY_ONLY`: 2
- `PACKAGING_FIXED`: 1
- `STATIC_EDGE_REACHABILITY_UNVERIFIED`: 1
- `NOT_A_PROVEN_BUG`: 1
- `FIXED_CPU_WITH_CORRECTED_CAUSE`: 1
- `NEEDS_SOURCE_TRACE`: 1
- `FIXED_CPU_SCHEMA_NOTE`: 1

## V394 evidence dispositions (not a claim of completion)

- `OLD_NOT_REPRODUCED_UNVERIFIED`: 52
- `OPEN_OR_INTENTIONAL_DESIGN`: 10
- `HISTORIC_CPU_FIXED`: 5
- `UNVERIFIED_OR_PATCH_REJECTED`: 3
- `NOT_APPLICABLE_ACTIVE_FP32`: 2
- `PARTIAL_OPTIN_ANTIFARM`: 2
- `PARTIAL_CPU_V390`: 1
- `NEEDS_REVIEW`: 1
- `CPU_FIX_V389`: 1
- `CPU_FIX_V391`: 1
- `BOUNDED_PARITY_TESTED`: 1
- `SOURCE_TRACE_TESTED`: 1
- `NEW_ACTUAL_RETRANSMISSION_COUNTER`: 1
- `RESEARCH_ABLATION_V393`: 1
- `PHYSICS_OPTIN_V393`: 1
- `PARTIAL_CPU_METRICS_V393`: 1
- `CONTROLLED_TERMINAL_PDR_TESTED`: 1
- `PARETO_PILOT_SCREEN_COMPLETED`: 1
- `FIXED_CPU_SCHEMA_NOTE`: 1

## All claims – individual original assertion and reviewed status

| ID | Severity | Reachability | Historical disposition | V394 CPU scope | Original claim (abbrev) |
|---|---|---|---|---|---|
| Z1-C01 | CRITICAL | SHARED_CORE | FIXED_CPU | HISTORIC_CPU_FIXED | Hồi quy lệch phân phối RF trong MASAC giữa canonical_continuous()/_sample() và toàn bộ 6 nhánh _expected_q* + conditional_logp |
| Z1-C02 | HIGH | SHARED_CORE | PACKAGING_FIXED | HISTORIC_CPU_FIXED | Xóa uav_network/algorithms/checkpoints/__init__.py gây hồi quy ModuleNotFoundError ở 2 test hiện hữu |
| Z1-C03 | HIGH | SHARED_CORE | STATIC_RISK_UNTESTED | NOT_APPLICABLE_ACTIVE_FP32 | precision.py:162, 180-187 đặt sàn AMP scale = torch.finfo(torch.float32).tiny (~1.175e-38), gây underflow FP16 về 0.0 và tràn nghịch đảo |
| Z1-C04 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | mac_storage_v383.py:78-115 & event_finish_v383.py:228-241: coalesce_queued_app_ack_v388 gây ghi đè kênh ACK & không làm mới q_expiry, cả 2 cờ mặc định False, và protects_head chỉ che p == 0 |
| Z1-C05 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | tx_union_airtime_us_v388 chỉ vá nhánh nghe RX/idle ở Mode 2; PA TX cộng dồn (total_us > dt_s) vẫn vượt trần dự phòng và bỏ sót radio_listen_v345.py:24 |
| Z1-C06 | HIGH | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | scripts/gpu/run_v81_real_rollout.py vẫn dài 1125 LOC (vượt trần <= 500 LOC) và test_v383_owned_module_sizes.py bỏ sót toàn bộ module V386–V388 |
| Z1-C07 | MEDIUM | SHARED_CORE | PARTIALLY_REFUTED_STATIC | UNVERIFIED_OR_PATCH_REJECTED | masac/learner.py:455-471 không kiểm tra self.precision.last_applied["alpha"] khi bước alpha bị skip trong AMP FP16 |
| Z1-C08 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Mẫu số telemetry bị pha loãng bởi tác tử chết trong masac/learner.py và matd3/learner.py |
| Z1-C09 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Sửa chuẩn hóa quan sát Y5-C10 bỏ sót obs[12] (vẫn chia N_UAV + 1 = 7, kẹt trần 6/7) và thiếu phiên bản ABI cho checkpoint MATD3/MASAC |
| Z1-C10 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | docs/v388_cpu_audit/93_CLAIM_PROGRESS_V388.csv lệch đồng bộ nặng với WORKLOG.md và mã nguồn thực tế V388 |
| Z1-C11 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Điểm mù trong bộ test tests/test_v388_*.py và cổng 068_full_cpu bỏ sót test_v60/test_v63, che lấp trực tiếp Z1-C01 .. Z1-C07 |
| Z2-C01 | HIGH | SHARED_CORE | FIXED_CPU | HISTORIC_CPU_FIXED | Bất nhất quán giữa action_utils.canonical_continuous (giữ lệnh RF khi SILENT) và trọng số entropy (1 - probs[:, 0]) của MASAC |
| Z2-C02 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Pha loãng metric actor_grad_norm, hc/hd/tc (MASAC) và actor_output_penalty (MATD3) bởi các UAV đã chết |
| Z2-C03 | MEDIUM | SHARED_CORE | PARTIALLY_REFUTED_STATIC | UNVERIFIED_OR_PATCH_REJECTED | MASAC.update_actor bỏ sót kiểm tra self.precision.last_applied["alpha"] sau alpha_step() khi FP16 GradScaler overflow |
| Z2-C04 | MEDIUM | SHARED_CORE | STATIC_RISK_UNTESTED | NOT_APPLICABLE_ACTIVE_FP32 | MixedPrecision._positive_scale dùng torch.finfo(torch.float32).tiny (1.175e-38) làm inv_scale ≈ 8.5e+37, gây kẹt tràn L2-norm vĩnh viễn |
| Z2-C05 | MEDIUM | ACTIVE_NEIGHBOR82 | PARTIAL_CPU | PARTIAL_CPU_V390 | Bỏ rơi unattributed_radio_j khỏi thống kê năng lượng V388 và điều kiện kiểm tra propulsion_j < -1e-3 trở thành mã chết |
| Z2-C06 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | funded_idle_baseline_v386 phạt toàn bộ P_TX_DC * t_tx thay vì chi phí biên và schema cho phép idle_power_w <= 10 W > P_TX_DC |
| Z2-C07 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Bất nhất hệ tọa độ quan sát/hành động công suất RF (_normalize_prior_power_v385) và bão hòa +1.0 từ POWER_REF = 0.1 W khi max_learned_power_w < 0.1 W |
| Z2-C08 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | Warmup chiếu hình vuông lên đĩa tròn dồn 21.46% mẫu lên biên //xy// == 1, gọi thừa model.act() và mã chết 0.0 |
| Z2-C09 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | one_hop_checkpoint_v383.py lỗi đa-GPU (set_rng_state_all), thiếu kiểm tra isfinite, lỗi uint32 khi phục hồi, và train_one_hop_power_v365.py thiếu random.seed(seed) |
| Z2-C10 | LOW | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | one_hop_cli_v383.py thiếu replay_capacity trong operational và train_one_hop_power_v365.py cấp phát ~2.31 GB replay trước kiểm tra start_step >= end_step |
| Z2-C11 | MEDIUM | ACTIVE_NEIGHBOR82 | STATIC_EDGE_REACHABILITY_UNVERIFIED | UNVERIFIED_OR_PATCH_REJECTED | HybridMATD3V344 thiếu điều chuẩn discrete logits và vẫn chạy Polyak update / ghi actor_loss=0.0 khi optimized_actors == 0 |
| Z2-C12 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | HybridMATD3V344 nhân bản 6 cặp Centralized Critic dư thừa (tốn 6× tính toán) và cố định epsilon = 0.3 không suy giảm |
| Z2-C13 | LOW | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Lệch biên TTL 328–350 µs giữa hello_rx_at_us và route_expiry trong one_hop_world_v365.py |
| Z2-C14 | LOW | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Trễ 1 bước của prior_hello / prior_data và next_obs khi UAV bị preflight-retire hoặc cạn pin giữa bước |
| Z2-C15 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | RolloutBatchNorm1d cập nhật EMA nhiều lần (2×–7×) mỗi bước và Polyak lerp_ gây trễ EMA 2 tầng (15.86×) |
| Z2-C16 | LOW | SHARED_CORE | NOT_A_PROVEN_BUG | NEEDS_REVIEW | MaskedAdamV383 lưu self.masks theo id(p), không xóa sau step(), và không lưu vào state_dict() |
| Z2-C17 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | HybridMeasuredReplay gọi pin_memory() mỗi bước, state_dict(copy=False) lộ live-view khi đầy, và checkpoints.py thiếu lưu/khôi phục RNG state |
| Z2-C18 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | MATD3._relaxed_destination nhầm underflow probs == 0 với mask và dùng Gumbel ngẫu nhiên tau=1.0 trong target_actions() |
| Z2-C19 | LOW | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Các module LEGACY (VanillaMATD3, VanillaMASAC, GPUHybridReplayBuffer, train_joint_radio_v345.py, train_localobs_v376.py) giữ nguyên các lỗi chưa sửa từ V387 |
| Z3-C01 | HIGH | ACTIVE_NEIGHBOR82 | FIXED_CPU_WITH_CORRECTED_CAUSE | CPU_FIX_V389 | Data race không nguyên tử trên s.next_seq[e] trong inject_payload_v388.py:79 song song với wp.atomic_add tại inject_v67.py:376 |
| Z3-C02 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | mac_storage_v383.py:100-115 chỉ bảo vệ p == 0, vẫn cho phép evict gói DATA đang tranh chấp ở p >= 1 |
| Z3-C03 | MEDIUM | SHARED_CORE | FIXED_CPU | HISTORIC_CPU_FIXED | Lỗi mới của coalesce_queued_app_ack_v388: không gia hạn q_expiry, caller chuyển tiếp ghi đè kênh & tăng next_pid, và 2 cờ ACK V388 mặc định False |
| Z3-C04 | MEDIUM | ACTIVE_NEIGHBOR82 | PROPOSED_PATCH_REJECTED | CPU_FIX_V391 | reset_v67.py:54-59 vẫn đếm nhầm gói PKT_DATA đã bị evict cục bộ vào v313_censored_unreceived_at_reset |
| Z3-C05 | MEDIUM | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | radio_listen_v345.py:24 vẫn trừ tx_airtime cộng dồn thay vì tx_union_airtime_us_v388, và steady_full_step_reserve_j thiếu dự trữ sidecar/listen |
| Z3-C06 | HIGH | ACTIVE_NEIGHBOR82 | PARTIALLY_REFUTED_STATIC | BOUNDED_PARITY_TESTED | Vòng lặp 1 lượt for r in range(dims.n_radio) tạo thiên lệch theo chỉ số radio tại các sự kiện đồng thời t_min |
| Z3-C07 | HIGH | ACTIVE_NEIGHBOR82 | NEEDS_SOURCE_TRACE | SOURCE_TRACE_TESTED | _v316_start_source_direct_ack đóng băng ST_DIFS/ST_BACKOFF ngay lập tức, bỏ qua listen() 1 µs và wait_idle_channel() 20 µs của UavNetSim |
| Z3-C08 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Đánh giá SINR theo decode-time gain kết hợp rx_lock == -1 cho phép giải mã xuyên 98,75% blackout |
| Z3-C09 | HIGH | ACTIVE_NEIGHBOR82 | PROPOSED_PATCH_REJECTED | NEW_ACTUAL_RETRANSMISSION_COUNTER | stats_retry đếm thừa lần hết hạn retry cuối dẫn đến drop (ret >= max_retx) |
| Z3-C10 | HIGH | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | _deliver_data_v67 so sánh thô int(np_v) > old_pos trên giá trị EWMA Q8 làm chặn bằng chứng tươi hơn và sai thang 256× |
| Z3-C11 | HIGH | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | WarpParallelMissionV80.__init__ ghi đè vô điều kiện dims.ack_tx_power_w = 0.1 W |
| Z3-C12 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Bộ định thời DSDV_WAITING_POLL_US (600 ms) vẫn khởi tạo và bắn sự kiện no-op trong Neighbor82 |
| Z3-C13 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Lệch pha 328 µs giữa hello_rx_at_us và route_expiry tại biên TTL trong mặt nạ one-hop |
| Z3-C14 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Hardcode cứng 6 UAV / 7 radio tiếp tục tồn tại trong one_hop_energy_ledger_v386.py, one_hop_world_v365.py, mission_v80.py |
| Z3-C15 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | busy_rf_w = wp.max(p_ch1, wp.max(p_ch6, p_ch11)) tính CCA/năng lượng thu xuyên kênh trực giao khi bật source_multichannel |
| Z3-C16 | MEDIUM | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Cụm lỗi nhánh Legacy ST_TX_ACK (event_finish_v383.py:94, 108, 237, 240, mac_v67.py:57, 64) |
| Z3-C17 | LOW | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Hàm tham chiếu NumPy compute_channel_gain_numpy_v67 chưa sắp xếp đầu mút theo tọa độ vật lý như bản Warp |
| Z3-C18 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | Direct PHY ACK sidecar phát song song với ST_TX (khớp quirk thượng nguồn UavNetSim-v1) |
| Z3-C19 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | Mặc định cw_inclusive_upper = 1 ([0, CW]) trong runtime_v67.py:77 khác với [0, CW - 1] của UavNetSim |
| Z3-C20 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | GPUWorldV80Params.validate() khóa cứng Neighbor82, Power Control và source_dynamic_phy_v330 chỉ chạy trên device == 'cpu' |
| Z3-C21 | LOW | LEGACY | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | Vòng lặp purge DSDV vô hạn mỗi 2 giây (routing_v312.py:120-149) khớp quirk thượng nguồn UavNetSim |
| Z4-C01 | CRITICAL | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | RESEARCH_ABLATION_V393 | Kiến trúc Global Oracle Team-Belief trong mission_v288.py chia sẻ tức thời bản đồ niềm tin không qua mạng 802.11 |
| Z4-C02 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | energy_flight_j vẫn gộp 15 W avionics & thiếu $E_{\text{sense}}$; prior_hello/prior_data lưu công suất chưa thực thi cho UAV bị preflight-retire |
| Z4-C03 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | PA spend mode-2 cộng dồn total_us vẫn vượt trần steady_full_step_reserve_j; mission_v80.py:165 thiếu mức trần cho data_power_control_v343/ack_power_w_v373; radio_listen_v345.py:24 chưa dùng tx_un |
| Z4-C04 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | UAV cạn pin (battery <= 0) bị loại khỏi kiểm tra va chạm No-Shield; _zhang_penalty_v284 thiếu guard failed[e]; bước bay cuối miễn phí khi tắt preflight |
| Z4-C05 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | swept_penalty_optin vẫn mặc định False trên Neighbor82/No-Shield dù V388 đã sửa lỗi đếm bậc hai $k(k-1)$ bằng bitmask |
| Z4-C06 | HIGH | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | PHYSICS_OPTIN_V393 | Các kernel đẩy Warp và steady_full_step_reserve_j bỏ qua thành phần gia tốc và độ nghiêng lực đẩy (Zeng 2019) |
| Z4-C07 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | _obstacle3_v385 chỉ bật khi neighbor82_v377=True (bỏ rơi DSDV V365 trên _obstacle3_v332), trộn khoảng cách biên với vector tâm không có (hx, hy), và hardcode map_size=1000.0 |
| Z4-C08 | HIGH | ACTIVE_NEIGHBOR82 | PARTIAL_CPU | PARTIAL_CPU_METRICS_V393 | Sổ cái năng lượng còn khe hở sau bản vá flight_physical_j/rounding_j: radio_energy_v383.py:54 bỏ qua Kahan comp, unattributed_radio_j chưa được cộng, moving_network_endurance_v372.py:85 còn dùng  |
| Z4-C09 | HIGH | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Lỗ hổng discovery farming vẫn mở trên DSDV V365 & train_joint_radio_v345.py, mission_v288.py thiếu suy giảm AoI, _move_v79 thiếu * dt_s, và XOR aliasing trong _v232_unit_counter |
| Z4-C10 | HIGH | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | train_joint_radio_v345.py bỏ qua one_hop_energy_ledger_v386.py, trộn TX chưa kẹp với RX đã kẹp, thiếu radio_idle_baseline_j, và chia sai mẫu số công suất |
| Z4-C11 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Moving PHY V330 dừng tại frac = 0.99, tiếp tục ghi đè snapshot PHY/HELLO sau overflow giữa bước, bỏ qua _update_phy và dùng decode-time gain |
| Z4-C12 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | roof_diffraction_v250.py trả về 0.00 dB cho liên kết bị vùi trong tòa nhà và dùng khoảng cách ngang 2D thay vì khoảng cách nghiêng 3D |
| Z4-C13 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Các kernel Warp vẫn hardcode PA slope 5.0e-6 (1/0.20) và debit_actual_radio_v383 trộn pa_dc_w tĩnh với net.tx_power_current[e] động |
| Z4-C14 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | _zhang_penalty_v284 và _extra_swept_penalty_v306 hardcode biên bản đồ [0, 1000] và coi tòa nhà là lăng trụ 2D cao vô hạn |
| Z4-C15 | MEDIUM | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | _source_overlap_energy_v384 dùng wp.max(p_ch1, wp.max(p_ch6, p_ch11)) khi bật source_multichannel thay vì chỉ kênh đang thu |
| Z4-C16 | MEDIUM | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Safety Shield V80/V79/V96 hardcode biên [10, 990], dt = 1.0, và nhánh return sớm khi phys_fail != 0 không hoàn tác debit radio |
| Z4-C17 | LOW | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Các kernel radio/nghỉ hưu legacy không nhất quán (radio_listen_v345.py, ack_power_v373.py, hello_power_v337.py, data_power_v343.py, mission_energy_v252.py, experimental_power_relay.py) |
| Z4-C18 | LOW | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | third_party/UavNetSim/energy/energy_model.py không trừ năng lượng bay, sai công suất hover 8.14x, và dùng mô hình tuyến tính lệch chuẩn V388 |
| Z4-C19 | LOW | SHARED_CORE | FIXED_CPU | HISTORIC_CPU_FIXED | _finalize_reset_v79 chỉ xóa net.tx_airtime, bỏ sót tx_union_airtime_us_v388 và 6 bộ đếm radio tích lũy từ pha warmup 600ms sau reset |
| Z5-C01 | HIGH | ACTIVE_NEIGHBOR82 | PARTIAL_CPU | CONTROLLED_TERMINAL_PDR_TESTED | Hồi quy V388 trong neighbor82_snapshot_before_reset_v388 bỏ quên terminal_worlds=done làm rơi episode cuối, kèm tồn dư cohort_invalid / unmatured_episodes trong one_hop_metrics_v387.py |
| Z5-C02 | CRITICAL | SHARED_CORE | REACHABILITY_STATIC_LEGACY_ONLY | PARTIAL_OPTIN_ANTIFARM | Hover Count-Farming & 5× Peer Gossip-Farming vô hạn vẫn MỞ trên toàn bộ nhánh ngoài Neighbor82 (DSDV / HELLO90 / HELLO110 / V345) |
| Z5-C03 | CRITICAL | SHARED_CORE | REACHABILITY_STATIC_LEGACY_ONLY | PARTIAL_OPTIN_ANTIFARM | zhang_once_per_cell_v387=False mặc định vẫn mở lỗ hổng Discovery Oscillation Farming ($r_2$) trên mọi nhánh ngoài Neighbor82 |
| Z5-C04 | HIGH | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | PARETO_PILOT_SCREEN_COMPLETED | Xung đột tỷ lệ 15.19× giữa thưởng đội cục bộ mission_v288 (+12,150) và gcs_information_gain_v387 (+800), cộng peer_novel=0 triệt tiêu động lực relay 2-hop |
| Z5-C05 | HIGH | SHARED_CORE | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Định dạng UQ8.8 /256.0 thiếu wp.exp(-eta * age) trong mission_v288 & gcs_information_gain_v387; mac_delivery_v383 thổi phồng 256× bộ đếm max_gain và nhầm đơn vị gen với giây |
| Z5-C06 | HIGH | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | mean_active_power_v387 vẫn trả về None khi power_active_samples == 0, gây crash TypeError ở các script so sánh downstream |
| Z5-C07 | HIGH | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | train_joint_radio_v345.py hoàn toàn chưa được đồng bộ với các bản vá V386–V388 |
| Z5-C08 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | one_hop_episode_metrics_v383.py vẫn dùng bộ đếm chốt cứng (gcs_tp/gcs_fp_ever) và effective_runtime_manifest_v378.py thiếu kiểm toán cờ ngữ nghĩa V387–V388 |
| Z5-C09 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | Production Neighbor82 khóa cứng ds_aoi_eta=0.0, mission_v79.py:148 hardcode aoi_ewma=True, và count-aging lệch khỏi Xue et al. (2026) Eq. (9)–(12) |
| Z5-C10 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | metrics_v313.py tắt fail-closed control_lost > 0 trên Neighbor82, bỏ qua v383_control_lost_total qua reset, và rò rỉ 5 khóa all_at_stop_* DSDV |
| Z5-C11 | MEDIUM | ACTIVE_NEIGHBOR82 | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | Actor 88D/89D/90D chỉ quan sát 1 ô DS 50 m × 50 m (0.25% bản đồ, 1/11 FoV) |
| Z5-C12 | MEDIUM | SHARED_CORE | DESIGN_NOT_CHANGED | OPEN_OR_INTENTIONAL_DESIGN | ds_correlation_mitigation.py tách rời khỏi Warp runtime; sensor_revisit_cooldown_steps=0 mặc định khiến 2 báo giả liên tiếp đẩy $m(F)=0.9600 \ge 0.95$ |
| Z5-C13 | MEDIUM | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | prior_hello/prior_data khởi tạo và reset cứng tại POWER_REF = 0.1 W, bị cắt ngọn +1.0 khi max_learned_power_w < 0.1 W |
| Z5-C14 | MEDIUM | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Phân kỳ CPU/GPU & rò rỉ Dec-POMDP trên nhánh legacy (observations.py:130, delivery.py, _obstacle3_v332) |
| Z5-C15 | LOW | LEGACY | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | Sai lệch công thức KPI phụ trợ trong dual_fidelity_eval.py, source_workload_v330.py và v177_model_metrics.py |
| Z5-C16 | LOW | ACTIVE_NEIGHBOR82 | NOT_REPRODUCED | OLD_NOT_REPRODUCED_UNVERIFIED | v380_neighbor82_schema.py báo nhầm 3 khóa tùy chọn hợp lệ vào mục extra và chưa hỗ trợ cấu hình cờ thưởng V387 |
| Z5-C17 | LOW | SHARED_CORE | FIXED_CPU_SCHEMA_NOTE | FIXED_CPU_SCHEMA_NOTE | Tồn dư observation_normalization: obs[12] (ACK watermark fraction wm_cnt) chia mẫu số gồm self-slot dst == u bất khả đạt (max = 6/7) |

## All remaining CPU/research risks not fully closed

Claims marked NOT_REPRODUCED have NOT become confirmed production defects; their V389 evidence remains evidence against the audit allegation, not a proof of universal absence.

- **Z1-C03 HIGH** – `precision.py:162, 180-187` đặt sàn AMP `scale = torch.finfo(torch.float32).tiny` (`~1.175e-38`), gây underflow FP16 về `0.0` và tràn nghịch đảo
  - Historical: `STATIC_RISK_UNTESTED`. V394: `NOT_APPLICABLE_ACTIVE_FP32`. AMP GradScaler floor not on active FP32 path; legacy FP16 risk not patched.
- **Z1-C07 MEDIUM** – `masac/learner.py:455-471` không kiểm tra `self.precision.last_applied["alpha"]` khi bước `alpha` bị skip trong AMP FP16
  - Historical: `PARTIALLY_REFUTED_STATIC`. V394: `UNVERIFIED_OR_PATCH_REJECTED`. Do not patch without reproduction; previous fix proposal unproven/partly refuted.
- **Z2-C03 MEDIUM** – `MASAC.update_actor` bỏ sót kiểm tra `self.precision.last_applied["alpha"]` sau `alpha_step()` khi FP16 GradScaler overflow
  - Historical: `PARTIALLY_REFUTED_STATIC`. V394: `UNVERIFIED_OR_PATCH_REJECTED`. Do not patch without reproduction; previous fix proposal unproven/partly refuted.
- **Z2-C04 MEDIUM** – `MixedPrecision._positive_scale` dùng `torch.finfo(torch.float32).tiny` (`1.175e-38`) làm `inv_scale ≈ 8.5e+37`, gây kẹt tràn L2-norm vĩnh viễn
  - Historical: `STATIC_RISK_UNTESTED`. V394: `NOT_APPLICABLE_ACTIVE_FP32`. Same AMP scale concern on legacy mixed precision code; not active FP32.
- **Z2-C05 MEDIUM** – Bỏ rơi `unattributed_radio_j` khỏi thống kê năng lượng V388 và điều kiện kiểm tra `propulsion_j < -1e-3` trở thành mã chết
  - Historical: `PARTIAL_CPU`. V394: `PARTIAL_CPU_V390`. V390 unattributed energy reporting included, check exact remaining scientific accounting separately.
- **Z2-C06 MEDIUM** – `funded_idle_baseline_v386` phạt toàn bộ `P_TX_DC * t_tx` thay vì chi phí biên và schema cho phép `idle_power_w <= 10 W > P_TX_DC`
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z2-C08 MEDIUM** – Warmup chiếu hình vuông lên đĩa tròn dồn `21.46%` mẫu lên biên `||xy|| == 1`, gọi thừa `model.act()` và mã chết `0.0`
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z2-C11 MEDIUM** – `HybridMATD3V344` thiếu điều chuẩn discrete logits và vẫn chạy Polyak update / ghi `actor_loss=0.0` khi `optimized_actors == 0`
  - Historical: `STATIC_EDGE_REACHABILITY_UNVERIFIED`. V394: `UNVERIFIED_OR_PATCH_REJECTED`. Do not patch without reproduction; previous fix proposal unproven/partly refuted.
- **Z2-C12 MEDIUM** – `HybridMATD3V344` nhân bản 6 cặp Centralized Critic dư thừa (tốn 6× tính toán) và cố định `epsilon = 0.3` không suy giảm
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z2-C16 LOW** – `MaskedAdamV383` lưu `self.masks` theo `id(p)`, không xóa sau `step()`, và không lưu vào `state_dict()`
  - Historical: `NOT_A_PROVEN_BUG`. V394: `NEEDS_REVIEW`. No V394 direct proof; inspect prior evidence.
- **Z3-C01 HIGH** – Data race không nguyên tử trên `s.next_seq[e]` trong `inject_payload_v388.py:79` song song với `wp.atomic_add` tại `inject_v67.py:376`
  - Historical: `FIXED_CPU_WITH_CORRECTED_CAUSE`. V394: `CPU_FIX_V389`. Earlier corrected bug origin and applied CPU patch; V393 broad gate passed.
- **Z3-C04 MEDIUM** – `reset_v67.py:54-59` vẫn đếm nhầm gói `PKT_DATA` đã bị evict cục bộ vào `v313_censored_unreceived_at_reset`
  - Historical: `PROPOSED_PATCH_REJECTED`. V394: `CPU_FIX_V391`. V391 source-local never-transmitted DATA eviction now counts as real loss; full CPU tests pass.
- **Z3-C06 HIGH** – Vòng lặp 1 lượt `for r in range(dims.n_radio)` tạo thiên lệch theo chỉ số radio tại các sự kiện đồng thời `t_min`
  - Historical: `PARTIALLY_REFUTED_STATIC`. V394: `BOUNDED_PARITY_TESTED`. 76 UavNetSim SimPy-vs-Warp exact-timestamp sender permutations +4 source ACK/DATA overlap cases CPU PASS; exact mixed timestamp ties & all schedules remain unproven.
- **Z3-C07 HIGH** – `_v316_start_source_direct_ack` đóng băng `ST_DIFS`/`ST_BACKOFF` ngay lập tức, bỏ qua `listen()` 1 µs và `wait_idle_channel()` 20 µs của `UavNetSim`
  - Historical: `NEEDS_SOURCE_TRACE`. V394: `SOURCE_TRACE_TESTED`. V393 actual SimPy ACK after SIFS, reject proposal to add DIFS/backoff to direct PHY ACK; finite source traces PASS.
- **Z3-C09 HIGH** – `stats_retry` đếm thừa lần hết hạn retry cuối dẫn đến drop (`ret >= max_retx`)
  - Historical: `PROPOSED_PATCH_REJECTED`. V394: `NEW_ACTUAL_RETRANSMISSION_COUNTER`. V393 mac_retries remains legacy ACK timeout incl terminal; new actual PHY DATA retry counter distinguishes.
- **Z3-C18 MEDIUM** – Direct PHY ACK sidecar phát song song với `ST_TX` (khớp quirk thượng nguồn `UavNetSim-v1`)
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z3-C19 MEDIUM** – Mặc định `cw_inclusive_upper = 1` (`[0, CW]`) trong `runtime_v67.py:77` khác với `[0, CW - 1]` của `UavNetSim`
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z3-C20 MEDIUM** – `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và `source_dynamic_phy_v330` chỉ chạy trên `device == 'cpu'`
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z3-C21 LOW** – Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) khớp quirk thượng nguồn `UavNetSim`
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z4-C01 CRITICAL** – Kiến trúc Global Oracle Team-Belief trong `mission_v288.py` chia sẻ tức thời bản đồ niềm tin không qua mạng 802.11
  - Historical: `DESIGN_NOT_CHANGED`. V394: `RESEARCH_ABLATION_V393`. Legal CTDE central reward is not necessarily Actor leakage; V393 GCS reward experimental alternative.
- **Z4-C06 HIGH** – Các kernel đẩy Warp và `steady_full_step_reserve_j` bỏ qua thành phần gia tốc và độ nghiêng lực đẩy (Zeng 2019)
  - Historical: `DESIGN_NOT_CHANGED`. V394: `PHYSICS_OPTIN_V393`. Separate V393 Warp acceleration/tilt positive-KE model, 8 CPU parity cases; default Zhang steady kept.
- **Z4-C08 HIGH** – Sổ cái năng lượng còn khe hở sau bản vá `flight_physical_j`/`rounding_j`: `radio_energy_v383.py:54` bỏ qua Kahan `comp`, `unattributed_radio_j` chưa được cộng, `moving_network_endurance_v372.py:85` còn dùng `flight_j` có dấu, và dead code ở `train_one_hop_power_v365.py:300`
  - Historical: `PARTIAL_CPU`. V394: `PARTIAL_CPU_METRICS_V393`. Energy rounding separated from physical propulsion. Full V388 unattributed/radio Kahan root claim not all addressed.
- **Z5-C01 HIGH** – Hồi quy V388 trong `neighbor82_snapshot_before_reset_v388` bỏ quên `terminal_worlds=done` làm rơi episode cuối, kèm tồn dư `cohort_invalid` / `unmatured_episodes` trong `one_hop_metrics_v387.py`
  - Historical: `PARTIAL_CPU`. V394: `CONTROLLED_TERMINAL_PDR_TESTED`. V394 9 actual 1000s terminal worlds (3 seeds x 3 offered windows) with TTL-free tail, real RF zero-gain expired PDR0; not learned RL policy PDR.
- **Z5-C02 CRITICAL** – Hover Count-Farming & 5× Peer Gossip-Farming vô hạn vẫn MỞ trên toàn bộ nhánh ngoài Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`)
  - Historical: `REACHABILITY_STATIC_LEGACY_ONLY`. V394: `PARTIAL_OPTIN_ANTIFARM`. V394 DSDV90/110 V365 one-per-cell + GCS high-watermark; 12 FP32 3-seed pilots improve GCS throughput/cutoff PDR; V345 legacy unchanged.
- **Z5-C03 CRITICAL** – `zhang_once_per_cell_v387=False` mặc định vẫn mở lỗ hổng Discovery Oscillation Farming ($r_2$) trên mọi nhánh ngoài Neighbor82
  - Historical: `REACHABILITY_STATIC_LEGACY_ONLY`. V394: `PARTIAL_OPTIN_ANTIFARM`. Real Warp recrossing [10,0,10,0,10] -> [10,0,0,0,0] in V394 DSDV90/110 opt-in; Zhang original remains.
- **Z5-C04 HIGH** – Xung đột tỷ lệ `15.19×` giữa thưởng đội cục bộ `mission_v288` (`+12,150`) và `gcs_information_gain_v387` (`+800`), cộng `peer_novel=0` triệt tiêu động lực relay 2-hop
  - Historical: `DESIGN_NOT_CHANGED`. V394: `PARETO_PILOT_SCREEN_COMPLETED`. V393 18 + V394 24 matched pilots +16 fresh-seed robustness screens; 5-seed candidate weights only, no true optimum.
- **Z5-C09 MEDIUM** – Production Neighbor82 khóa cứng `ds_aoi_eta=0.0`, `mission_v79.py:148` hardcode `aoi_ewma=True`, và count-aging lệch khỏi Xue et al. (2026) Eq. (9)–(12)
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z5-C11 MEDIUM** – Actor 88D/89D/90D chỉ quan sát 1 ô DS `50 m × 50 m` (`0.25%` bản đồ, `1/11` FoV)
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.
- **Z5-C12 MEDIUM** – `ds_correlation_mitigation.py` tách rời khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` mặc định khiến 2 báo giả liên tiếp đẩy $m(F)=0.9600 \ge 0.95$
  - Historical: `DESIGN_NOT_CHANGED`. V394: `OPEN_OR_INTENTIONAL_DESIGN`. Source-fidelity choice, existing design risk, or partial fix; requires scientific decision.

## High-level remaining classes beyond old audit
- No 20,000-episode MARL convergence, no held-out learned policy long-episode matured PDR; user postponed full convergence.
- No CUDA/CPU parity, device-memory proof or GPU OOM verification; user postponed GPU.
- MAC parity covers a finite permutation family only: DATA-vs-ACK equal timestamp, multiple channels, simultaneous queue overflow remain unproven.
- Legacy V345 raw peer/MAX reward and 0.5W learned cap remain historical reproduction path; opt-in V394 only modifies DSDV HELLO90/110 V365 trainer.
- Reward coefficients change the scientific objective; not potential-based policy invariant; no global optimum can be inferred from short three-seed pilots.
- True physical flight energy with acceleration requires aircraft/hardware calibration; steady Zeng is retained as frozen baseline.
- Sources: source SHA manifest, original UavNetSim pinned submodule and docs/v393 and v394 CPU evidence.
