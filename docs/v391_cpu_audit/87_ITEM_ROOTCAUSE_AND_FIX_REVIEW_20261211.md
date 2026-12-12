# 87-item review V391: Original audit proposed fixes vs currently tested behavior

Original audit SHA256: 03b0ef11bbbf8e8c339ce8d1f4f9d54bc551f0c51ecb76db377c2e7eb0a56916 (34 archive members, CRC verified).

This is a claim-by-claim DOCUMENTARY triage, NOT a new 87-bug CPU reproduction. V389 statuses inherited, shown explicitly. Only 7 rows below carry new V391 verification evidence. Prior 93-claim V387 list overlaps these claims, do not add them.

## Confirmed observations this review

- Z3-C11 allegation of unconditional ACK 0.1W in V391 is false: source reads params, 2 PHY/MAC tests PASS and constructor sets 0.4W.

- Z4-C01 team reward does credit local evidence before any GCS receive (real Warp CPU behavior); scientific reward objective, not Actor observation leak.

- Z4-C05 unconditional swept=True is not safe when shield=True.

- Z5-C06 None for zero-active is intentional and JSON-serializable; no actual consumer crash reproduced.

- Z5-C02/C03 Neighbor82 trainer passes once-per-cell True and has finite GCS reward; 7 tests PASS; legacy still under analysis.

- Z3-C04 V391 narrow correction previously passes 1294 CPU and 272 legacy tests.


## Why not delete

Legacy UavNetSim comparator/vanilla MATD3/MASAC/old runner are still referenced by reproduction scripts and tests. Deleting them before decoupling invalidates results. Keep pinned third_party/UavNetSim untouched. Preserve historical frozen production YAMLs.


## All 87 entries


### Z1-C01: Hồi quy lệch phân phối RF trong `MASAC` giữa `canonical_continuous()`/`_sample()` và toàn bộ 6 nhánh `_expected_q*` + `conditional_logp`

Original severity/class/reach: CRITICAL / CODE_BUG / SHARED_CORE. V389 prior: **FIXED_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C01`** | `tests/test_v388_core_rf_canonical.py` | Khởi tạo `MASAC(learn_power=True, continuous_dim=3)` trên đủ 4 mode critic + `_factorized_critic_enabled=True`; batch gồm UAV sống (`RF=0.75`) và UAV chết (`RF=-1.0` sau `canonical_continuous`). Khẳng định cả 6 nhánh `_expected_q*` tại `route==0` khớp `critic(state, canonical_joint)` (`atol=1e-6`), và `conditional_logp == parts.sum(-1)` khi `probs[:, 0] == 1.0`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/action_utils.py:21-31`; `uav_network/algorithms/masac/learner.py:99-107, 170-171, 192-193, 222-224, 245-246`; `uav_network/algorithms/core/factorized_candidate.py:55-56, 74-75.


### Z1-C02: Xóa `uav_network/algorithms/checkpoints/__init__.py` gây hồi quy `ModuleNotFoundError` ở 2 test hiện hữu

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **PACKAGING_FIXED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C02`** | `tests/test_v60_algorithm_smoke.py`, `tests/test_v63_folder_architecture.py` | Chạy trực tiếp 2 bộ test gốc; khẳng định `uav_network.algorithms.checkpoints.load_policy is uav_network.algorithms.core.checkpoints.load_policy`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/checkpoints/__init__.py` (bị xóa); `tests/test_v60_algorithm_smoke.py:75`; `tests/test_v63_folder_architecture.py:28.


### Z1-C03: `precision.py:162, 180-187` đặt sàn AMP `scale = torch.finfo(torch.float32).tiny` (`~1.175e-38`), gây underflow FP16 về `0.0` và tràn nghịch đảo

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **STATIC_RISK_UNTESTED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C03`** | `tests/test_v388_amp_scale_floor.py` | Chạy `MixedPrecisionController(mode="fp16")` thật với `nn.Linear` + `torch.autocast(..., dtype=torch.float16)` qua 40 bước backoff tràn giả lập; khẳng định `scale >= float(torch.finfo(torch.float16).tiny)`, `loss_fp16 * scale != 0.0`, và `load_state_dict` tự nâng checkpoint có `scale=1e-30`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/precision.py:162, 180-187.


### Z1-C04: `mac_storage_v383.py:78-115` & `event_finish_v383.py:228-241`: `coalesce_queued_app_ack_v388` gây ghi đè kênh ACK & không làm mới `q_expiry`, cả 2 cờ mặc định `False`, và `protects_head` chỉ che `p == 0`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C04`** | `tests/test_v388_ack_queue_ownership.py` | Chạy `WarpCompressedRadioNetworkV67` thật: (1) coalesce qua `event_finish_v383` giữ nguyên kênh `q_expiry[+2*q_cap]`, gia hạn `q_expiry`, không tăng `next_pid`; (2) `state=ST_BACKOFF` với `p=0` không có tuyến & `p=1` có tuyến → bảo vệ `contend_pos=1`; (3) `s.frozen[e,r]=1` chặn eviction. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-115`; `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:228-241`; `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:106-107.


### Z1-C05: `tx_union_airtime_us_v388` chỉ vá nhánh nghe RX/idle ở Mode 2; PA TX cộng dồn (`total_us > dt_s`) vẫn vượt trần dự phòng và bỏ sót `radio_listen_v345.py:24`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C05`** | `tests/test_v388_tx_union_energy.py` | Chạy `debit_actual_radio_v383` và `apply_radio_listen_energy_v345(..., route_mode=2)` với `dt_s=0.2`, `tx_airtime=250_000 us`, `tx_union_airtime_us_v388=180_000 us`; khẳng định `overflow==0`, `listen_s==0.02s` khớp 2 kernel (`1e-7`), và `decompose_step_energy_v386` cân bằng không raise. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-45`; `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:24.


### Z1-C06: `scripts/gpu/run_v81_real_rollout.py` vẫn dài `1125 LOC` (vượt trần `<= 500 LOC`) và `test_v383_owned_module_sizes.py` bỏ sót toàn bộ module V386–V388

Original severity/class/reach: HIGH / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C06`** | `tests/test_v63_folder_architecture.py`, `tests/test_v383_owned_module_sizes.py` | Kiểm đếm 100% file `.py` toàn repo và 24 module sở hữu đều `<= 500 LOC`; chạy `python scripts/gpu/run_v81_real_rollout.py --help` + rollout CPU 2 bước. |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** scripts/gpu/run_v81_real_rollout.py:1-1125`; `tests/test_v383_owned_module_sizes.py:5-8`; `tests/test_v63_folder_architecture.py:34-40.


### Z1-C07: `masac/learner.py:455-471` không kiểm tra `self.precision.last_applied["alpha"]` khi bước `alpha` bị skip trong AMP FP16

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **PARTIALLY_REFUTED_STATIC**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C07`** | `tests/test_v388_amp_applied_clocks.py` | Kích hoạt overflow riêng trên nhóm `alpha` dưới `MixedPrecisionController(mode="fp16")` khi `actor` thành công; khẳng định `alpha_optimizer_applied == 0.0`, không ghi `alpha_loss` vào `dense_sink`, không có `inf`/`nan`, và `actor_updates` tăng +1. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/masac/learner.py:455-471.


### Z1-C08: Mẫu số telemetry bị pha loãng bởi tác tử chết trong `masac/learner.py` và `matd3/learner.py`

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C08`** | `tests/test_v388_z1_c08_telemetry_dead_agent_invariance.py` | So sánh batch 6/6 UAV sống vs 1/6 UAV sống (+ 5 UAV chết) trên `MASAC` và `MATD3` thật; khẳng định `actor_grad_norm`, `continuous_entropy`, `discrete_entropy`, `target_continuous_entropy`, `actor_output_penalty` khớp `rtol=1e-4` (không giảm 6×) và không `NaN` khi 0/6 sống. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/masac/learner.py:425-427, 465-474`; `uav_network/algorithms/matd3/learner.py:408-411.


### Z1-C09: Sửa chuẩn hóa quan sát `Y5-C10` bỏ sót `obs[12]` (vẫn chia `N_UAV + 1 = 7`, kẹt trần `6/7`) và thiếu phiên bản ABI cho checkpoint `MATD3`/`MASAC`

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C09`** | `tests/test_v388_z1_c09_obs12_and_checkpoint_abi.py` | Lấp đầy watermark cho mọi `dst != u` (cả `enable_data_mule=0/1`) trên GPU Warp & CPU → `obs[12] == 1.0` và `|gpu - cpu| < 1e-6`; `load_policy()` từ chối payload thiếu `obs_schema_version` bằng `ValueError` và chỉ cho phép khi `allow_legacy_obs_schema=True`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:219-232`; `research/zhang_xue/src/zhang_xue/environment/observations.py:105-107.


### Z1-C10: `docs/v388_cpu_audit/93_CLAIM_PROGRESS_V388.csv` lệch đồng bộ nặng với `WORKLOG.md` và mã nguồn thực tế V388

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C10`** | `tests/test_v388_z1_c10_claim_csv_consistency.py` | Chạy `python scripts/maintenance/sync_claim_progress_v388.py --check` trên CSV thật → 0 dòng `IN_PROGRESS_014`, 0 dòng lệch `WORKLOG.md`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** docs/v388_cpu_audit/93_CLAIM_PROGRESS_V388.csv:1-94.


### Z1-C11: Điểm mù trong bộ test `tests/test_v388_*.py` và cổng `068_full_cpu` bỏ sót `test_v60`/`test_v63`, che lấp trực tiếp `Z1-C01` .. `Z1-C07`

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ1_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z1-C11`** | Cổng `069_full_cpu` (`pytest -q tests/`) | Xác nhận chạy đầy đủ không bỏ sót `test_v60_algorithm_smoke.py`, `test_v63_folder_architecture.py`, `test_v383_owned_module_sizes.py` và toàn bộ `tests/test_v388_*.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** tests/test_v388_core_rf_canonical.py:15-22`; `tests/test_v388_amp_scale_floor.py:5-16`; `tests/test_v388_amp_applied_clocks.py:25-35`; `tests/test_v388_ack_queue_ownership.py:25-44`; `docs/v388_cpu_audit/CPU_EVIDENCE/068_full_cpu_command.json.


### Z2-C01: Bất nhất quán giữa `action_utils.canonical_continuous` (giữ lệnh RF khi `SILENT`) và trọng số entropy `(1 - probs[:, 0])` của `MASAC`

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **FIXED_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C01` | `CODE_BUG` | `HIGH` | Wave 0 | **Chọn A + tinh chỉnh B** | Fix A bắt trúng cả 4 hàm `_expected_q*` (`L170, L192, L222, L245`) vẫn ép `choices[..., 0, -1] = 0` khi `learn_power=True` (Fix B bỏ sót); kết hợp điều kiện an toàn `has_rf_head` của B. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/action_utils.py:26-31`; `uav_network/algorithms/masac/learner.py:99-107, 398-402.


### Z2-C02: Pha loãng metric `actor_grad_norm`, `hc/hd/tc` (MASAC) và `actor_output_penalty` (MATD3) bởi các UAV đã chết

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C02` | `CODE_BUG` | `MEDIUM` | Wave 0 | **Kết hợp A + B** | Cả A và B đều lọc `[active_agents]` cho `actor_grad_norm`, `hc/hd/tc` (MASAC) và `[eligible]` cho `actor_output_penalty` (MATD3); dùng helper tách file của A (`masac_metrics_v389.py`) để giải tỏa `masac/learner.py` (496 LOC). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/masac/learner.py:425-427, 465, 469-476`; `uav_network/algorithms/matd3/learner.py:409-410.


### Z2-C03: `MASAC.update_actor` bỏ sót kiểm tra `self.precision.last_applied["alpha"]` sau `alpha_step()` khi FP16 GradScaler overflow

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **PARTIALLY_REFUTED_STATIC**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C03` | `CODE_BUG` | `MEDIUM` | Wave 0 | **Đồng thuận A = B** | Kiểm tra `self.precision.last_applied["alpha"]`, bỏ clamp và lược bỏ `alpha_grad_norm` non-finite khi skip, phát `alpha_optimizer_applied: 0.0`. Gộp gọn vào `masac_metrics_v389.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/masac/learner.py:455-461, 470.


### Z2-C04: `MixedPrecision._positive_scale` dùng `torch.finfo(torch.float32).tiny` (`1.175e-38`) làm `inv_scale ≈ 8.5e+37`, gây kẹt tràn L2-norm vĩnh viễn

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **STATIC_RISK_UNTESTED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C04` | `CODE_BUG` | `MEDIUM` | Wave 0 | **Đồng thuận A = B** | Đặt `MIN_GRAD_SCALE = 2.0 ** -10` (`1/1024`) thay `torch.finfo(torch.float32).tiny` (`1.175e-38`): vừa cho phép sub-unit scale FP16, vừa giữ `inv_scale^2 = 1.05e6 << fp32.max`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/precision.py:162, 180-187.


### Z2-C05: Bỏ rơi `unattributed_radio_j` khỏi thống kê năng lượng V388 và điều kiện kiểm tra `propulsion_j < -1e-3` trở thành mã chết

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **PARTIAL_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C05` | `CODE_BUG` | `MEDIUM` | Wave 0 | **Kết hợp A + B** | Cộng `energy_unattributed_radio_j` (dùng `setdefault` của A để tương thích resume cũ); thay dead-code `propulsion_j < -1e-3` bằng kiểm tra `rounding_j < -max(1e-3, 2e-3 * float(envs))` khớp ngưỡng `-2e-3`/world của ledger. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_energy_ledger_v386.py:49-51, 61-68`; `scripts/gpu/one_hop_energy_stats_v388.py:11-30`; `scripts/gpu/train_one_hop_power_v365.py:165-180, 291-302.


### Z2-C06: `funded_idle_baseline_v386` phạt toàn bộ `P_TX_DC * t_tx` thay vì chi phí biên và schema cho phép `idle_power_w <= 10 W > P_TX_DC`

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C06` | `RESEARCH_DESIGN` | `MEDIUM` | Opt-in | **Kết hợp A + B** | Giữ mặc định `idle_baseline_mode='rx_only_v388'` bảo toàn baseline; thêm opt-in `'full_dt_marginal'` tính chi phí biên `(P_TX_DC - P_idle) * t_tx`; thêm guard schema `idle_power_w <= rx_power_w` (trừ khi bật `allow_super_idle=True`). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** scripts/gpu/one_hop_energy_ledger_v386.py:71-94`; `scripts/gpu/v380_neighbor82_schema.py:93-94`; `scripts/gpu/train_joint_radio_v345.py:85-86.


### Z2-C07: Bất nhất hệ tọa độ quan sát/hành động công suất RF (`_normalize_prior_power_v385`) và bão hòa `+1.0` từ `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W`

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C07` | `CODE_BUG` | `MEDIUM` | Wave 1 | **Chọn A** | Kiểm chứng V388 `hybrid_matd3_v344.py:53-78` cho thấy Critic/Replay/Fixed-Power ABI cố định ở `[0.025, 0.5] W`. Phương án B (đổi Critic sang `[0.025, max_learned_power_w]`) sẽ làm gãy chế độ `fixed_hello_power_w > max_learned_power_w`. Chọn A: chuẩn hóa `_normalize_prior_power_v385` theo `[0.025, 0.5] W` và kẹp `init_prior_w = min(POWER_REF, float(max_learned_power_w))`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/train_joint_radio_v345.py:30-40`; `scripts/gpu/train_one_hop_power_v365.py:156-157, 389-390`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 126-128.


### Z2-C08: Warmup chiếu hình vuông lên đĩa tròn dồn `21.46%` mẫu lên biên `||xy|| == 1`, gọi thừa `model.act()` và mã chết `0.0`

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C08` | `RESEARCH_DESIGN` | `MEDIUM` | Opt-in | **Kết hợp A + B** | Dọn ngay dead-code `0.` và bỏ gọi thừa `model.act()` khi `in_warmup=True` vào `one_hop_step_utils_v389.py`; giữ mặc định `warmup_xy_sampling='square_projected'` và thêm opt-in `'uniform_disk'` ($r = \sqrt{u}, \theta = 2\pi v$). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** scripts/gpu/train_one_hop_power_v365.py:224-252.


### Z2-C09: `one_hop_checkpoint_v383.py` lỗi đa-GPU (`set_rng_state_all`), thiếu kiểm tra `isfinite`, lỗi `uint32` khi phục hồi, và `train_one_hop_power_v365.py` thiếu `random.seed(seed)`

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C09` | `CODE_BUG` | `MEDIUM` | Wave 1 | **Kết hợp A + B** | Khắc phục tự mâu thuẫn của Fix A (code L1043 vẫn ghi `get_rng_state_all()`). Gom vào `rng_state_v389.py`: lưu **đúng 1 CUDA device**, mã hóa `np.uint32` qua `int32` view + tag tương thích `weights_only=True`, kiểm tra `isfinite` trước lưu/sau nạp, thêm `random.seed(seed)`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_checkpoint_v383.py:47-58, 72-87`; `scripts/gpu/train_one_hop_power_v365.py:135-136.


### Z2-C10: `one_hop_cli_v383.py` thiếu `replay_capacity` trong `operational` và `train_one_hop_power_v365.py` cấp phát ~2.31 GB replay trước kiểm tra `start_step >= end_step`

Original severity/class/reach: LOW / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C10` | `CODE_BUG` | `LOW` | Wave 1 | **Đồng thuận A = B** | Thêm `'replay_capacity'` vào `operational` (`one_hop_cli_v383.py:131`); kiểm tra `peek_resume_step_v389` trước khi cấp phát ~2.31 GB `JointTensorReplayV383`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_cli_v383.py:131, 160-161`; `scripts/gpu/train_one_hop_power_v365.py:158, 205-206.


### Z2-C11: `HybridMATD3V344` thiếu điều chuẩn discrete logits và vẫn chạy Polyak update / ghi `actor_loss=0.0` khi `optimized_actors == 0`

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **STATIC_EDGE_REACHABILITY_UNVERIFIED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C11` | `CODE_BUG` | `MEDIUM` | Wave 1 | **Kết hợp A + B** | Phạt L2 trên discrete logits hợp lệ theo `mask` (dùng hệ số tách `cont_reg_coef=0.001, discrete_reg_coef=0.001` của B), trả `actor_loss=None` và chỉ Polyak-update `target_actors` khi `optimized_actors > 0`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/baselines/hybrid_matd3_v344.py:298-300, 312-313, 330-334.


### Z2-C12: `HybridMATD3V344` nhân bản 6 cặp Centralized Critic dư thừa (tốn 6× tính toán) và cố định `epsilon = 0.3` không suy giảm

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C12` | `RESEARCH_DESIGN` | `MEDIUM` | Opt-in | **Kết hợp A + B** | Giữ mặc định `share_team_critic=False` và `epsilon_end=None`; khi bật, dùng 1 cặp twin critic chung cho team reward `r` (ghi vào `contract` chặn resume chéo) và lịch giảm tuyến tính `epsilon` với `epsilon_decay_steps`. |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** uav_network/algorithms/baselines/hybrid_matd3_v344.py:88-89, 245-258`; `scripts/gpu/train_one_hop_power_v365.py:48, 224.


### Z2-C13: Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`

Original severity/class/reach: LOW / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C13` | `CODE_BUG` | `LOW` | Wave 1 | **Đồng thuận A = B** | Bỏ điều kiện `s.now[e] - last >= ROUTE_TTL_US` ở `one_hop_world_v365.py:52`, lấy `s.route_expiry <= s.now` làm nguồn chân lý TTL duy nhất đồng bộ với MAC. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_world_v365.py:50-59.


### Z2-C14: Trễ 1 bước của `prior_hello` / `prior_data` và `next_obs` khi UAV bị preflight-retire hoặc cạn pin giữa bước

Original severity/class/reach: LOW / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C14` | `CODE_BUG` | `LOW` | Wave 1 | **Đồng thuận A = B** | Tính `post_alive = active & (battery > 0)` sau bước vật lý, kẹp `h_post, d_post` về `P_MIN` qua `one_hop_step_utils_v389.py` trước khi tạo `next_obs` và cập nhật `prior_hello`/`prior_data`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/train_one_hop_power_v365.py:267-270, 285, 303, 389-390.


### Z2-C15: `RolloutBatchNorm1d` cập nhật EMA nhiều lần (`2×–7×`) mỗi bước và Polyak `lerp_` gây trễ EMA 2 tầng (`15.86×`)

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C15` | `CODE_BUG` | `MEDIUM` | Wave 1 | **Chọn A** | Fix A gọn hơn và ít rủi ro hồi quy: thêm `_freeze_stats` + context manager `freeze_bn_stats(module)` trong `RolloutBatchNorm1d` (`models.py`) và đổi `lerp_` thành `copy_` cho toàn bộ buffers trong `MATD3.update_targets`, giúp giảm ròng `-4 LOC` cho `matd3/learner.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/models.py:14-27`; `uav_network/algorithms/matd3/learner.py:302-310, 345-359, 441-462.


### Z2-C16: `MaskedAdamV383` lưu `self.masks` theo `id(p)`, không xóa sau `step()`, và không lưu vào `state_dict()`

Original severity/class/reach: LOW / CODE_BUG / SHARED_CORE. V389 prior: **NOT_A_PROVEN_BUG**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C16` | `CODE_BUG` | `LOW` | Wave 1 | **Kết hợp A + B** | Lưu khóa `(gi, pi)` (ổn định qua serialization), hỗ trợ stateless `step(closure=None, *, masks=None)`, xóa `_pending_masks.clear()` trong `finally:`, và giữ tương thích ngược `set_masks(...)`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/masked_adam_v383.py:12-30, 49.


### Z2-C17: `HybridMeasuredReplay` gọi `pin_memory()` mỗi bước, `state_dict(copy=False)` lộ live-view khi đầy, và `checkpoints.py` thiếu lưu/khôi phục RNG state

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C17` | `CODE_BUG` | `MEDIUM` | Wave 1 | **Kết hợp A + B** | Mặc định `UAV_HYBRID_PINNED_STAGING="1"` trên CUDA, `state_dict(copy=True)` trong `hybrid_replay.py`; `checkpoints.py` dùng chung `rng_state_v389.py` (tương thích `weights_only=True`) với cờ `restore_rng: bool = False`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/core/hybrid_replay.py:177, 207-221`; `uav_network/algorithms/core/checkpoints.py:21-79.


### Z2-C18: `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask và dùng Gumbel ngẫu nhiên `tau=1.0` trong `target_actions()`

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C18` | `CODE_BUG` | `MEDIUM` | Wave 1 | **Chọn A** | Kiểm chứng `matd3/learner.py:111-169` xác nhận `actor(obs, mask)` trả về `(continuous, probs)`. Chọn A: truyền `valid_mask` tường minh vào `_relaxed_destination(probs, valid_mask)` (không cần đổi chữ ký `actor.forward`), đổi `target_actions()` sang masked deterministic `argmax`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** uav_network/algorithms/matd3/learner.py:100-107, 159-160.


### Z2-C19: Các module `LEGACY` (`VanillaMATD3`, `VanillaMASAC`, `GPUHybridReplayBuffer`, `train_joint_radio_v345.py`, `train_localobs_v376.py`) giữ nguyên các lỗi chưa sửa từ V387

Original severity/class/reach: LOW / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ2_synthesized_fix_plan.md`. Suggested patch excerpt: | `Z2-C19` | `CODE_BUG` | `LOW` | Wave 2 | **Kết hợp A + B** | Đồng bộ các bất biến vật lý/mask/FP32 sang 4 tệp legacy thực tồn tại trong V388 (`vanilla.py` chứa `GPUHybridReplayBuffer`, `vanilla_masac.py`, `train_joint_radio_v345.py`, `train_localobs_v376.py`). *(Lưu ý: tệp `gpu_hybrid_replay.py` không tồn tại riêng trong V388.)* |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** uav_network/algorithms/baselines/vanilla.py`; `uav_network/algorithms/baselines/vanilla_masac.py`; `uav_network/algorithms/replay/gpu_hybrid_replay.py`; `scripts/gpu/train_joint_radio_v345.py`; `scripts/gpu/train_localobs_v376.py.


### Z3-C01: Data race không nguyên tử trên `s.next_seq[e]` trong `inject_payload_v388.py:79` song song với `wp.atomic_add` tại `inject_v67.py:376`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **FIXED_CPU_WITH_CORRECTED_CAUSE**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C01`** | HIGH | `CODE_BUG` (`REGRESSION_V388`) | Cả A & B đều thay `s.next_seq[e]` bằng `s.tx_arrival_next[e, u]`; B thêm `wp.max(0, ...)` và modulo không âm. | **Kết hợp A + B.** Dùng `lane_seq = wp.max(0, int(s.tx_arrival_next[e, u]) - 1)` và modulo không âm `((x % n) + n) % n` trong `inject_payload_v388.py`: vừa xóa 100% data race CPU/CUDA, vừa chống chỉ số âm khi reset bất thường. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/inject_payload_v388.py:70-83, 130, 136`, `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:366-367, 376, 397-414.


### Z3-C02: `mac_storage_v383.py:100-115` chỉ bảo vệ `p == 0`, vẫn cho phép evict gói DATA đang tranh chấp ở `p >= 1`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C02`** | HIGH | `CODE_BUG` (`PARTIAL_FIX_V388`) | Cả A & B đều quét tìm slot routable đầu tiên ở mọi `p >= 0`; B giữ thêm `ST_SIFS` trong `protects_contender` và fallback `q_order[0]`. | **Kết hợp A + B.** Giữ `ST_SIFS` như V388/Fix B, quét `p0 = 0..cnt-1` theo điều kiện định tuyến khớp `_select_routable_slot_v67` như Fix A/B, bảo vệ chính xác `contending_phys` thay vì `p == 0`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:100-115`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:93-135.


### Z3-C03: Lỗi mới của `coalesce_queued_app_ack_v388`: không gia hạn `q_expiry`, caller chuyển tiếp ghi đè kênh & tăng `next_pid`, và 2 cờ ACK V388 mặc định `False`

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **FIXED_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C03`** | MEDIUM | `CODE_BUG` (`NEW_IN_V388`) | Cả A & B đều gia hạn `q_expiry` và trả `-(existing + 2)`; khác ở mặc định 2 cờ V388 (`A`: chỉ bật `coalesce` mặc định cho `neighbor82`; `B`: bật cả 2 cờ cho cả `dsdv` và `neighbor82`). | **Chọn A về mặc định cờ + hợp nhất A/B về mã trả về.** Trả `-(existing + 2)`, gia hạn `q_expiry`, bảo vệ `event_finish_v383.py` và `mac_delivery_v383.py`. Đặt `coalesce_queued_app_ack_v388: bool | None = None` mặc định `True` khi `neighbor82_v377=True`, giữ `False` mặc định cho `dsdv` thuần để không phá parity `UavNetSim-v1`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-90`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:228-244`, `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:95-96`, `scripts/gpu/one_hop_world_v365.py:209.


### Z3-C04: `reset_v67.py:54-59` vẫn đếm nhầm gói `PKT_DATA` đã bị evict cục bộ vào `v313_censored_unreceived_at_reset`

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **PROPOSED_PATCH_REJECTED**. Current scoped review: **CPU_NARROW_FIX_CONFIRMED**.

**Evidence:** V391 commit 13ea689; 1294 full CPU PASS, 272 legacy PASS; evicted never-transmitted source DATA no longer reset-censored.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C04`** | MEDIUM | `CODE_BUG` (`PARTIAL_FIX_V388`) | A đặt `pdr_expiry_v308 = s.now[e]` (dùng đúng `s.pdr_cohort_v308_enabled` & quét ngược từ `pdr_offer_idx`); B đặt `wp.int64(0)` (dùng tên giả `dims.enable_pdr_audit`). | **Chọn Fix A.** Kiểm chứng V388 `SOURCE` cho thấy trường thực tế là `s.pdr_cohort_v308_enabled[e]` và `pdr_expiry_v308` là `wp.int32`. Gán `s.pdr_expiry_v308[e, r, pslot] = s.now[e]` đúng kiểu, `pdr_expiry_v308 > s.now[e]` luôn `False` (kể cả `now == 0`), không đổi ABI. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:116-138.


### Z3-C05: `radio_listen_v345.py:24` vẫn trừ `tx_airtime` cộng dồn thay vì `tx_union_airtime_us_v388`, và `steady_full_step_reserve_j` thiếu dự trữ sidecar/listen

Original severity/class/reach: MEDIUM / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C05`** | MEDIUM | `CODE_BUG` (`INCOMPLETE_V388_FIX`) | A truyền cả struct `dims: SimDimsV67` vào `apply_radio_listen_energy_v345` và nhận `ack_sidecar_pa_w` (DC); B truyền scalar `route_mode: int` và nhận `sidecar_ack_power_w` (RF W -> `rf_pa_dc_power_w`). | **Chọn Fix B.** Truyền scalar `route_mode: int` nhẹ thanh ghi Warp hơn truyền cả struct `SimDimsV67`; API `sidecar_ack_power_w` theo đơn vị RF Watts nhất quán với `tx_power_w` sẵn có trong `steady_full_step_reserve_j`. |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:24-25`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53.


### Z3-C06: Vòng lặp 1 lượt `for r in range(dims.n_radio)` tạo thiên lệch theo chỉ số radio tại các sự kiện đồng thời `t_min`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **PARTIALLY_REFUTED_STATIC**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C06`** | HIGH | `CODE_BUG` | A giữ `events_v67.py` ~475 LOC (sát trần 500) bằng cách dời timeout helper sang `event_finish_v383.py`; B tách 4 pha barrier sang `event_phases_v388.py` (~185 LOC), đưa `events_v67.py` xuống ~320 LOC. | **Chọn Fix B (`event_phases_v388.py`).** `events_v67.py` đang 484 LOC; tách 4 pha barrier sang `event_phases_v388.py` tạo dư địa ~180 LOC an toàn dưới trần 500 LOC, tránh xung đột khi đồng thời vá `Z3-C09` và `Z3-C12`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413.


### Z3-C07: `_v316_start_source_direct_ack` đóng băng `ST_DIFS`/`ST_BACKOFF` ngay lập tức, bỏ qua `listen()` 1 µs và `wait_idle_channel()` 20 µs của `UavNetSim`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NEEDS_SOURCE_TRACE**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C07`** | HIGH | `CODE_BUG` | A và B **đồng thuận 100%**: đặt `source_listen_poll_due = now + 1` trong `_v316_start_source_direct_ack`. | **Hợp nhất A & B.** Đồng bộ hoàn toàn cơ chế poll `1 µs` + lưới `20 µs` với nhánh DATA/HELLO (`mac_v67.py:251-258`) và `UavNetSim/mac/csma_ca.py:188-209`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`, `third_party/UavNetSim/mac/csma_ca.py:188-209.


### Z3-C08: Đánh giá SINR theo `decode-time gain` kết hợp `rx_lock == -1` cho phép giải mã xuyên 98,75% blackout

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C08`** | HIGH | `CODE_BUG` | A mở rộng shape mảng `rx_sig_energy` đã có trong `layout_v67.py:160` (**0 descriptor mới**) và bọc điều kiện `dims.neighbor82_v377 != 0`; B tạo mảng mới `rx_sig_energy_v388`. | **Chọn Fix A (Zero-new-descriptor).** Mở rộng `rx_sig_energy` đã tồn tại giữ nguyên số descriptor `wp.array` trong `NetworkBuffersV67` (bảo vệ CUDA stack budget) và bảo toàn parity DSDV gốc khi `neighbor82_v377 == 0`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:145-159`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190.


### Z3-C09: `stats_retry` đếm thừa lần hết hạn retry cuối dẫn đến drop (`ret >= max_retx`)

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **PROPOSED_PATCH_REJECTED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C09`** | HIGH | `CODE_BUG` | A và B **đồng thuận 100%**: chỉ gọi `wp.atomic_add(s.stats_retry, e, 1)` trong nhánh `else:` (`ret < dims.max_retx`). | **Hợp nhất A & B.** Đặt ngay trong helper xử lý ACK timeout của Phase 2 (`event_phases_v388.py`) để sửa triệt để cả 2 nhánh timeout cùng lúc. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-357, 382-388`, `third_party/UavNetSim/mac/csma_ca.py:171-181.


### Z3-C10: `_deliver_data_v67` so sánh thô `int(np_v) > old_pos` trên giá trị EWMA Q8 làm chặn bằng chứng tươi hơn và sai thang `256×`

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C10`** | HIGH | `CODE_BUG` | A sửa trực tiếp trên đúng symbol V388 (`dims.aoi_ewma`, `s.ledger_pos/neg`, `>> 8`); B dùng tên giả `s.gcs_ledger_pos`, `dims.static_raw_count`. | **Chọn Fix A.** Khớp 100% mã nguồn V388 (`mac_delivery_v383.py:178-203`), giữ `wp.int32` chuẩn cho `gcs_max_gain_v364`/`peer_max_gain_v364`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203.


### Z3-C11: `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1 W`

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **AUDIT_ASSERTION_REFUTED**.

**Evidence:** Source mission_v80.py:139 writes float(params.ack_power_w_v373); CPU test 2 PASS; one-hop factory ack_power_w=.4 sets dims=.4.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C11`** | HIGH | `CODE_BUG` | A và B **đồng thuận 100%**: đổi `ack_power_w_v373: float | None = None`, gán `0.0` khi `None` để kế thừa `tx_power_current`. | **Hợp nhất A & B.** Thêm kiểm tra `ack_power_w_v373 != self.tx_power_w` trong `validate()` như Fix A để giữ chặt guard CPU khi override công suất ACK khác `tx_power_w`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:139`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6.


### Z3-C12: Bộ định thời `DSDV_WAITING_POLL_US` (600 ms) vẫn khởi tạo và bắn sự kiện no-op trong Neighbor82

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C12`** | MEDIUM | `CODE_BUG` | A sửa `reset_v67.py:139`; B thêm guard ở cả `reset_v67.py:139` và Phase 2 của `event_phases_v388.py`. | **Chọn Fix B (phòng thủ 2 lớp).** Vừa không khởi tạo `DSDV_WAITING_POLL_US` tại `reset_v67.py:139`, vừa chặn tái lập lịch trong `event_phases_v388.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-215, 258-260.


### Z3-C13: Lệch pha `328 µs` giữa `hello_rx_at_us` và `route_expiry` tại biên TTL trong mặt nạ one-hop

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C13`** | MEDIUM | `CODE_BUG` | A và B **đồng thuận 100%**: gán `s.hello_rx_at_us[e, rx, tx] = t` (mốc kết thúc giải mã) tại `routing_v312.py:293`. | **Hợp nhất A & B.** Xóa hoàn toàn độ lệch pha `328 µs` giữa `hello_rx_at_us` và `route_expiry`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_world_v365.py:50-59`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`, `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293.


### Z3-C14: Hardcode cứng `6` UAV / `7` radio tiếp tục tồn tại trong `one_hop_energy_ledger_v386.py`, `one_hop_world_v365.py`, `mission_v80.py`

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C14`** | MEDIUM | `CODE_BUG` | A và B **đồng thuận 100%**: thay `[:6]`, `range(6)`, `7` bằng `dims.n_uav`, `dims.n_radio`, `dims.gcs_id`. | **Hợp nhất A & B** trên `one_hop_energy_ledger_v386.py`, `one_hop_world_v365.py`, `mission_v80.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 77-81`, `scripts/gpu/one_hop_world_v365.py:71, 73, 148, 162, 169, 178`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:146-150.


### Z3-C15: `busy_rf_w = wp.max(p_ch1, wp.max(p_ch6, p_ch11))` tính CCA/năng lượng thu xuyên kênh trực giao khi bật `source_multichannel`

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C15`** | MEDIUM | `CODE_BUG` | A suy kênh lắng nghe `rx_ch` từ `active_slot` -> `q_order[0]` -> `SOURCE_CH_0` (khớp `_busy_v67`); B đọc `dsdv_purge_due[e, rx + 2*n]` (kênh TX cũ, dễ bị stale). | **Chọn Fix A.** `dsdv_purge_due[e, rx + 2*n]` chỉ lưu kênh của lần TX gần nhất nên có thể lệch kênh khi `rx` chưa phát hoặc vừa chuyển kênh. Dùng `active_slot`/`q_order[0]` nhất quán 100% với `_busy_v67`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:105-108.


### Z3-C16: Cụm lỗi nhánh Legacy `ST_TX_ACK` (`event_finish_v383.py:94, 108, 237, 240`, `mac_v67.py:57, 64`)

Original severity/class/reach: MEDIUM / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C16`** | MEDIUM | `CODE_BUG` (`LEGACY`) | A và B đồng thuận dùng `finished_us`, xóa dòng 240, sửa kênh `_sum_interf_v67`; A bổ sung điều kiện `if not (dims.route_mode == 2 and ptype == PKT_DATA):` tránh tăng thừa `next_pid`. | **Chọn Fix A.** Giải quyết trọn vẹn cả 3 lỗi legacy `ST_TX_ACK` và tránh tăng thừa `next_pid` khi reuse `q_pid`. |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 237, 240`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64.


### Z3-C17: Hàm tham chiếu NumPy `compute_channel_gain_numpy_v67` chưa sắp xếp đầu mút theo tọa độ vật lý như bản Warp

Original severity/class/reach: LOW / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C17`** | LOW | `CODE_BUG` | A và B **đồng thuận 100%**: chuẩn hóa đầu mút `(ax,ay,az) <= (bx1,by1,bz1)` trong `compute_channel_gain_numpy_v67`. | **Hợp nhất A & B** tại `phy_v67.py:77-117` (cho cả `rooftop_knife_edge`, `segment_box_hit` và hình trụ). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-129.


### Z3-C18: Direct PHY ACK sidecar phát song song với `ST_TX` (khớp quirk thượng nguồn `UavNetSim-v1`)

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C18`** | MEDIUM | `RESEARCH_DESIGN` | Cả A & B giữ mặc định sidecar song song (`UavNetSim-v1`) và thêm cờ opt-in bán song công (`False`). | **Chọn tên cờ `strict_half_duplex_ack_v388: bool = False`** (ngắn, tường minh), chặn phát Direct PHY ACK khi `state in (ST_TX, ST_TX_ACK)`. |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:257-264`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-317`, `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`, `third_party/UavNetSim/entities/drone.py:432-458`, `third_party/UavNetSim/phy/channel.py:164-166, 182-187.


### Z3-C19: Mặc định `cw_inclusive_upper = 1` (`[0, CW]`) trong `runtime_v67.py:77` khác với `[0, CW - 1]` của `UavNetSim`

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C19`** | MEDIUM | `RESEARCH_DESIGN` | Cả A & B giữ mặc định `1` ở `runtime_v67.py:77` và `0` ở profile `uavnetsim_a2a`; A expose trực tiếp `cw_inclusive_upper: int = 0` trong `GPUWorldV80Params`. | **Chọn Fix A.** Expose tường minh `cw_inclusive_upper: int = 0` trong `GPUWorldV80Params` (mặc định `0` cho `uavnetsim_a2a`, cho phép ablation `1` chuẩn IEEE 802.11). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`, `third_party/UavNetSim/mac/csma_ca.py:68-70.


### Z3-C20: `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và `source_dynamic_phy_v330` chỉ chạy trên `device == 'cpu'`

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C20`** | MEDIUM | `RESEARCH_DESIGN` | A thêm 1 cờ `allow_cuda_unvalidated_v388`; B tách 2 cờ `allow_cuda_experimental_v388` và `allow_dynamic_phy_neighbor82_v388` (kèm `UserWarning`). | **Chọn Fix B.** Tách riêng 2 cờ opt-in (CUDA vs Dynamic PHY) tránh việc mở khóa CUDA vô tình mở luôn `source_dynamic_phy_v330` chưa kiểm định. |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:52-108.


### Z3-C21: Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) khớp quirk thượng nguồn `UavNetSim`

Original severity/class/reach: LOW / RESEARCH_DESIGN / LEGACY. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ3_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z3-C21`** | LOW | `RESEARCH_DESIGN` (`LEGACY`) | Cả A & B giữ mặc định `0`/`False` (quirk `UavNetSim-v1`) và thêm cờ opt-in bỏ qua `route_dist == 127`. | **Chọn cờ `dsdv_poison_once_v388: int = 0`** trong `SimDimsV67` (tên ngắn gọn, khớp quy ước int của `SimDimsV67`). |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`, `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75.


### Z4-C01: Kiến trúc Global Oracle Team-Belief trong `mission_v288.py` chia sẻ tức thời bản đồ niềm tin không qua mạng 802.11

Original severity/class/reach: CRITICAL / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **REAL_ORACLE_REWARD_DESIGN**.

**Evidence:** CPU Warp probe: self DS delta=1.0, cross=1 with zero GCS delivery. No Actor observation leakage inferred. Keep alternative opt-in reward. See evidence.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C01** | `RESEARCH_DESIGN` | `CRITICAL` | Cả hai đồng thuận đọc GCS holder (`N_UAV = 6`) cho bài toán có mạng 802.11 và giữ chế độ Oracle (`holder = u`) qua cờ cấu hình. Fix A dùng chuỗi `mission_v288_belief_source: str = "gcs_delivered"`; Fix B dùng bool `zhang_oracle_team_belief: bool = False` (gọn hơn trên Warp và nhất quán kiểu `bool` của `GPUWorldV80Params.validate()`). | **Chọn cờ `zhang_oracle_team_belief: bool = False` của B** (validate chặt `type(...) is bool`), mặc định đọc GCS `holder = 6`, ghi nhãn metadata `oracle_upper_bound=True` khi bật `True`. |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75.


### Z4-C02: `energy_flight_j` vẫn gộp `15 W` avionics & thiếu $E_{\text{sense}}$; `prior_hello`/`prior_data` lưu công suất chưa thực thi cho UAV bị preflight-retire

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C02** | `CODE_BUG` | `HIGH` | Fix A tạo `propulsion_energy_v389.py` + 2 buffer GPU `(E, 6)` (`step_avionics_energy_j`, `step_sense_energy_j`) ghi chính xác theo tỷ lệ `paid / req_j` (đúng cả khi `preflight=False` cắt bước); Fix B ước lượng trên CPU từ `active_post`. Cả hai đều kẹp lại `h`, `d` theo `active` hậu preflight trước khi lưu `next_obs` và `prior_hello`/`prior_data`. | **Chọn kiến trúc 2 buffer GPU + `propulsion_energy_v389.py` của A** (chính xác từng UAV khi cạn pin/partial step), kết hợp kẹp `h_exec`/`d_exec` trong `train_one_hop_power_v365.py` (chỉ `+2 LOC`). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:46`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:420`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:192`, `scripts/gpu/one_hop_energy_stats_v388.py:12-13, 24`, `scripts/gpu/train_one_hop_power_v365.py:267-270, 285, 389-390.


### Z4-C03: PA spend mode-2 cộng dồn `total_us` vẫn vượt trần `steady_full_step_reserve_j`; `mission_v80.py:165` thiếu mức trần cho `data_power_control_v343`/`ack_power_w_v373`; `radio_listen_v345.py:24` chưa dùng `tx_union_airtime_us_v388`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C03** | `CODE_BUG` | `HIGH` | **2 lỗi ở Fix A:** (1) `steady_full_step_reserve_j` của A tính `p_pa = tx_power_w / pa_eff` **quên `p_circuit_w = 0.5 W`** (trong khi `rf_pa_dc_power_w` là `0.5 + tx_power / eta_pa`); (2) A gọi `zeng_propulsion_power_with_accel_w(v_max_mps, a_max_mps2, cfg)` **sai chữ ký** (thực tế nhận `(v_prev_xy, v_new_xy, dt_s, cfg)` tại `rotary_energy.py:56-61`). Fix B dùng đúng `rf_pa_dc_power_w` và đúng chữ ký. | **Chọn công thức `steady_full_step_reserve_j` dùng `rf_pa_dc_power_w` và chữ ký đúng của B**, bổ sung thêm `sensor_power_w`, `rx_power_w`, `enable_accel`, `a_max_mps2`, `pa_eff` và kiểm tra biên `total_us` + `tx_union_airtime_us_v388` trong `radio_listen_v345.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-45`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:161-166`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:24.


### Z4-C04: UAV cạn pin (`battery <= 0`) bị loại khỏi kiểm tra va chạm No-Shield; `_zhang_penalty_v284` thiếu guard `failed[e]`; bước bay cuối miễn phí khi tắt preflight

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C04** | `CODE_BUG` | `HIGH` | Đồng thuận 100%: thêm guard `failed[e] != 0` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306`; giữ UAV chết `j` (`battery <= 0`, `vel = 0`) là vật cản tĩnh cho UAV sống `i`; cắt bước `alpha = clamp(battery / step_j, 0, 1)` khi `preflight=False`. | Hợp nhất sạch trong `zhang_no_shield_v284.py`: tính `step_j` trước khi cộng `pos`, truyền `failed`, giữ `j` chết là vật cản tĩnh và chỉ đánh dấu bit phạt cho UAV sống. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:36-47, 65, 72-73, 98-99, 140, 147-148, 185-186`, `scripts/gpu/moving_network_endurance_v372.py:40.


### Z4-C05: `swept_penalty_optin` vẫn mặc định `False` trên Neighbor82/No-Shield dù V388 đã sửa lỗi đếm bậc hai $k(k-1)$ bằng bitmask

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **UNCONDITIONAL_TRUE_FIX_UNSAFE**.

**Evidence:** When shield=True & swept=True, actual world params.validate() raises ValueError. Must protect baseline and offer config-gated No-Shield sweep.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C05** | `CODE_BUG` | `HIGH` | **Bẫy chung ở CẢ Fix A & Fix B:** Cả hai đặt cứng `swept_penalty_optin: bool = True` tại `mission_v80.py:23`, **gây crash `ValueError` ngay lập tức** tại `mission_v80.py:110-111` (`if self.swept_penalty_optin and not self.zhang_reward_no_shield: raise ValueError(...)`) cho mọi cấu hình Shield mặc định (`zhang_reward_no_shield=False`)! | **Sửa tận gốc:** Đặt `swept_penalty_optin: bool \| None = None` ở `mission_v80.py:23`; trong `validate()` tự phân giải `if self.swept_penalty_optin is None: self.swept_penalty_optin = bool(self.zhang_reward_no_shield)` (bật mặc định cho mọi No-Shield/Neighbor82, không làm crash Shield). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 394-402`, `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:144-145, 190, 203-209.


### Z4-C06: Các kernel đẩy Warp và `steady_full_step_reserve_j` bỏ qua thành phần gia tốc và độ nghiêng lực đẩy (Zeng 2019)

Original severity/class/reach: HIGH / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C06** | `RESEARCH_DESIGN` | `HIGH` | **Lỗi lệch vật lý ở Fix A:** `zeng_propulsion_power_w_v389` của A dùng `v` cuối thay `v_avg`, dùng `sqrt(sqrt(kappa^2+x^2)-x)` (mất ổn định số), và **thiếu chia `eta_prop`** cho động năng `p_kin` — không khớp `rotary_energy.py:68-81`! Fix B khớp 100% từng dòng với `rotary_energy.py:68-81`. | **Chọn công thức Zeng 2019 Appendix A Eq. 69 chuẩn CPU-parity của B** và đặt trong `propulsion_energy_v389.py` dùng chung cho 3 kernel bay (`enable_accel_energy: bool = False` mặc định). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:40-46`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:413-420`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:185-192`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-100.


### Z4-C07: `_obstacle3_v385` chỉ bật khi `neighbor82_v377=True` (bỏ rơi DSDV V365 trên `_obstacle3_v332`), trộn khoảng cách biên với vector tâm không có `(hx, hy)`, và hardcode `map_size=1000.0`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C07** | `CODE_BUG` | `HIGH` | Đồng thuận cao: áp dụng `_obstacle3_v385` cho cả DSDV V365 (giữ cờ `legacy_obstacle3_v332: bool = False` của B cho test cũ), truyền `map_size_m`, và dùng vector điểm biên gần nhất `(edx, edy)` khi ngoài hộp + vector thoát ngắn nhất tới cạnh gần nhất khi trong hộp (đồng thời giữ `z < roof_h` nhất quán với `Z4-C14`). | Hợp nhất A + B ngay trong `zhang_obstacle3_v332.py` (~178 LOC `<= 500`), giữ ABI 30 chiều (`RECT_OBS_DIM_V332 = 30`). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:24-162.


### Z4-C08: Sổ cái năng lượng còn khe hở sau bản vá `flight_physical_j`/`rounding_j`: `radio_energy_v383.py:54` bỏ qua Kahan `comp`, `unattributed_radio_j` chưa được cộng, `moving_network_endurance_v372.py:85` còn dùng `flight_j` có dấu, và dead code ở `train_one_hop_power_v365.py:300`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **PARTIAL_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C08** | `CODE_BUG` | `HIGH` | Đồng thuận 100%: (1) trong `radio_energy_v383.py`, gọi `debit_battery_v388` **trước** rồi tính `actual[e,u] = wp.max(0.0, bat_before - battery[e,u])`; (2) cộng `energy_unattributed_radio_j`, `energy_avionics_j`, `energy_sense_j` vào `one_hop_energy_stats_v388.py`; (3) đổi `moving_network_endurance_v372.py:85` sang `flight_physical_j` + `rounding_j`; (4) thay dead code `train_one_hop_power_v365.py:300` bằng check `ledger['flight_j']` & `ledger['rounding_j']`. | Áp dụng đầy đủ cả 4 điểm, dùng `debit_battery_v388` (gọn hơn, không lặp code Kahan). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:54-63`, `scripts/gpu/one_hop_energy_ledger_v386.py:49-51, 61-68`, `scripts/gpu/one_hop_energy_stats_v388.py:12-28`, `scripts/gpu/train_one_hop_power_v365.py:293, 300`, `scripts/gpu/moving_network_endurance_v372.py:85.


### Z4-C09: Lỗ hổng discovery farming vẫn mở trên DSDV V365 & `train_joint_radio_v345.py`, `mission_v288.py` thiếu suy giảm AoI, `_move_v79` thiếu `* dt_s`, và XOR aliasing trong `_v232_unit_counter`

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C09** | `CODE_BUG` | `HIGH` | Đồng thuận 100%: (1) `zhang_once_per_cell_v387: bool = True` mặc định; (2) truyền `dt_s` vào `_move_v79` và gọi `propulsion_energy_v389` (giảm `mission_v79_kernels.py` từ `498 -> ~490 LOC`); (3) thêm AoI decay `wp.exp(-aoi_eta * age)` vào `mission_v288.py` (lấy `age` từ `net.now[e] - net.ledger_gen[...]` của B để khớp chính xác `_reward_v79`); (4) thay XOR bằng trộn phi giao hoán Murmur3/SplitMix32 trong `_v232_unit_counter`. | Hợp nhất A + B (chọn cách tính `age` theo `net.now[e]` của B để khớp `_reward_v79`). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:26`, `scripts/gpu/one_hop_world_v365.py:210-214`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-88`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:181-182, 192`, `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py.


### Z4-C10: `train_joint_radio_v345.py` bỏ qua `one_hop_energy_ledger_v386.py`, trộn TX chưa kẹp với RX đã kẹp, thiếu `radio_idle_baseline_j`, và chia sai mẫu số công suất

Original severity/class/reach: HIGH / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C10** | `CODE_BUG` | `HIGH` | Đồng thuận 100%: thay `_frame_radio_energy_j_per_world` trong `train_joint_radio_v345.py` bằng `decompose_step_energy_v386`, `funded_idle_baseline_v386`, `post_preflight_active_v388`, `powered_sample_v387`, và cập nhật `caveat`. | Áp dụng trực tiếp (giảm `train_joint_radio_v345.py` từ `300 -> ~288 LOC`). |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** scripts/gpu/train_joint_radio_v345.py:58-69, 183, 261-262.


### Z4-C11: Moving PHY V330 dừng tại `frac = 0.99`, tiếp tục ghi đè snapshot PHY/HELLO sau overflow giữa bước, bỏ qua `_update_phy` và dùng decode-time gain

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C11** | `CODE_BUG` | `MEDIUM` | Bổ sung lẫn nhau: cả hai dùng `frac = (slice_index + 0.5) / 100.0`, chặn snapshot khi `overflow` giữa lát cắt (`reject_mac_overflow_v248`), và đồng bộ cuối bước tại `frac = 1.0`. Với decode-time gain, Fix A đề xuất nhân sẵn `s.gain[e, other, rx]` vào `rx_rf_exposure_v383` trong `_source_overlap_energy_v384` (tích phân $\int P_{\text{tx}}(t)G(t)\,dt$ theo lát cắt, tương đương bit-level khi gain tĩnh). | Kết hợp `reject_mac_overflow_v248` + `frac = (slice_index + 0.5)/100.0` + chốt `frac = 1.0` + tích phân `tx_w * gain(t) * dt` trong `source_overlap_v383.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:183-213, 347-351`, `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:153-159.


### Z4-C12: `roof_diffraction_v250.py` trả về `0.00 dB` cho liên kết bị vùi trong tòa nhà và dùng khoảng cách ngang 2D thay vì khoảng cách nghiêng 3D

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C12** | `CODE_BUG` | `MEDIUM` | **Lỗi thiếu `cos_el` ở Fix B:** Fix B chỉ thay `dist` bằng `dist_3d` mà quên nhân `cos_el = dist_2d / dist_3d` vào `h_perp = (roof - z - t*dz) * cos_el` (sai ITU-R P.526-16 §4.1 ở góc nâng cao). Fix A có đủ `cos_el` và `dist_3d`, đồng thời dùng `max(..., knife_edge_db(v))` cho nội khối. | **Chọn công thức ITU-R P.526-16 3D có `cos_el` của A**, kết hợp điều kiện nội khối đầy đủ của B (`z < roof or (z + dz) < roof`, kể cả tia thẳng đứng `dx=dy=0`) với sàn `max(30.0, knife_edge_db(v))`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:29-48, 54-89.


### Z4-C13: Các kernel Warp vẫn hardcode PA slope `5.0e-6` (`1/0.20`) và `debit_actual_radio_v383` trộn `pa_dc_w` tĩnh với `net.tx_power_current[e]` động

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C13** | `CODE_BUG` | `MEDIUM` | **Lỗi thiếu `pa_static_w = 0.5 W` ở Fix A:** Fix A viết `cur_pa_dc_w = net.tx_power_current[e] * pa_slope`, bỏ mất công suất mạch nền `0.5 W`! Fix B viết đúng `pa_dc_live = dims.pa_static_w + dims.pa_slope * net.tx_power_current[e]`. | **Chọn thiết kế `dims.pa_static_w` (0.5) + `dims.pa_slope` (5.0) của B**, thay toàn bộ `5.0e-6` inline trong `events_v67.py` (+0 LOC), `event_finish_v383.py` (+0 LOC), `ack_power_v373.py`, `radio_energy_v383.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:141-142`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32, 37`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:156, 160, 428, 432`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:89, 93`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34.


### Z4-C14: `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên bản đồ `[0, 1000]` và coi tòa nhà là lăng trụ 2D cao vô hạn

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C14** | `CODE_BUG` | `MEDIUM` | Đồng thuận 100%: tham số hóa `map_size_m` thay `1000.0` và kiểm tra `z_u >= bh` (đọc cột `4` hoặc `rect_building_height_m`) trong `_zhang_penalty_v284` và `_extra_swept_penalty_v306`. | Áp dụng trực tiếp trong `zhang_no_shield_v284.py` và `mission_v80.py`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:76, 80-94, 155-182.


### Z4-C15: `_source_overlap_energy_v384` dùng `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` khi bật `source_multichannel` thay vì chỉ kênh đang thu

Original severity/class/reach: MEDIUM / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C15** | `CODE_BUG` | `MEDIUM` | Đồng thuận 100%: khi `dims.source_multichannel != 0`, đọc `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` và chọn đúng `p_ch1`/`p_ch6`/`p_ch11`. | Áp dụng trực tiếp trong `source_overlap_v383.py:102-109`. |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:105-108.


### Z4-C16: Safety Shield V80/V79/V96 hardcode biên `[10, 990]`, `dt = 1.0`, và nhánh `return` sớm khi `phys_fail != 0` không hoàn tác debit radio

Original severity/class/reach: MEDIUM / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C16** | `CODE_BUG` | `MEDIUM` | Đồng thuận cao: tham số hóa `map_size_m` và `margin_m` trong `mission_v80_shield_math.py:71-72`; hoàn tác debit radio khi `phys_fail != 0` mới phát sinh trong `_move_v80_open`. Fix B đặt kernel rollback (~12 LOC) vào `battery_debit_v388.py` giúp giữ `mission_v80_shield.py` gọn gàng. | Chọn đặt `rollback_radio_on_phys_fail_v389` trong `battery_debit_v388.py` (hoàn trả `battery`, `battery_comp`, xóa `step_radio_energy_j`, `radio_listen_energy_j`), gọi từ `mission_v80.py` chỉ khi `not p.zhang_reward_no_shield`. |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield_math.py:71-72`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:391-405`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:308-345.


### Z4-C17: Các kernel radio/nghỉ hưu legacy không nhất quán (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`, `mission_energy_v252.py`, `experimental_power_relay.py`)

Original severity/class/reach: LOW / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C17** | `CODE_BUG` | `LOW` | Đồng thuận 100%: `radio_listen_v345.py` dùng `tx_union_airtime_us_v388` + ghi `paid = wp.max(0.0, pre - battery[e, u])`; `ack_power_v373.py` dùng `net.tx_power_current[e]` + `dims.pa_slope * 1.e-6`; `experimental_power_relay.py` dùng `debit_battery_v388`. | Áp dụng trực tiếp trên cả 3 file legacy. |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:24, 30`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`, `scripts/gpu/experimental_power_relay.py:91-94`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py.


### Z4-C18: `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay, sai công suất hover `8.14x`, và dùng mô hình tuyến tính lệch chuẩn V388

Original severity/class/reach: LOW / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C18** | `CODE_BUG` | `LOW` | Đồng thuận 100%: đồng bộ `third_party/UavNetSim/energy/energy_model.py` theo `ZengBatteryConfig` (`168.49 W + 15.0 W = 183.49 W` tại hover), trừ năng lượng bay vào `residual_energy`, giữ tùy chọn profile legacy. | Áp dụng trực tiếp với `energy_profile="zeng_v388"` (tùy chọn `"legacy_uavnetsim"`). |

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** third_party/UavNetSim/energy/energy_model.py:1-100.


### Z4-C19: `_finalize_reset_v79` chỉ xóa `net.tx_airtime`, bỏ sót `tx_union_airtime_us_v388` và 6 bộ đếm radio tích lũy từ pha warmup 600ms sau reset

Original severity/class/reach: LOW / CODE_BUG / SHARED_CORE. V389 prior: **FIXED_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ4_synthesized_fix_plan.md`. Suggested patch excerpt: | **Z4-C19** | `CODE_BUG` | `LOW` | Đồng thuận 100%: trong `_finalize_reset_v79` (`mission_v79_reset_obs.py:173-174`), xóa sạch cả 8 mảng radio tích lũy từ pha warmup 600ms (`tx_airtime`, `tx_union_airtime_us_v388`, `hello_tx_airtime_us`, `data_tx_airtime_us`, `rx_decoded_airtime_us`, `hello_extra_energy_j`, `data_extra_energy_j`, `radio_listen_energy_j`). | Áp dụng trực tiếp (`+7 LOC`, `305 -> 312 LOC <= 500`). |

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:165-175`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:467-476.


### Z5-C01: Hồi quy V388 trong `neighbor82_snapshot_before_reset_v388` bỏ quên `terminal_worlds=done` làm rơi episode cuối, kèm tồn dư `cohort_invalid` / `unmatured_episodes` trong `one_hop_metrics_v387.py`

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **PARTIAL_CPU**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `REGRESSION_V388`] **Hồi quy `neighbor82_snapshot_before_reset_v388` thiếu `terminal_worlds=done` & tồn dư `cohort_invalid`/`unmatured_episodes`** - **So sánh A vs B:** Cả hai đồng thuận truyền mặt nạ `done` vào `neighbor82_snapshot_before_reset_v388` $\to$ `read_neighbor82_production_metrics_v381(network, terminal_worlds=...)` và tách `matured_valid_pdr_percent`. - *Điểm mạnh Fix B:* Kiểm tra tường minh `if x['mean_e2e_delay_ms'] is not None:` trước khi cộng `valid_delivered_delay_ms_total` và `delivered_delay_ms_total`, dùng `done.cpu().numpy()` (an toàn cả khi `done` nằm trên CUDA tensor), và định nghĩa `matured = bool(x['pdr_matured_at_cutoff']) or gen == 0` để không phạt oan episode không sinh gói. - *Điểm mạnh Fix A:* Giữ tương thích ngược checkpoint V387/V388 bằng `.get('matured_valid_generated_to_gcs', 0)`. - **Phương án hợp nhất:** Kết hợp `done.cpu().numpy()` + kiểm tra `is not None` + `matured = bool(x['pdr_matured_at_cutoff']) or gen == 0` (Fix B) với tên tham số rõ nghĩa `terminal_worlds=None` và `.get(...)` tương thích checkpoint (Fix A). ```diff --- a/scripts/gpu/one_hop_metri

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_metrics_v387.py:57-84`, `scripts/gpu/train_one_hop_power_v365.py:377-385, 453`, `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:86-93.


### Z5-C02: Hover Count-Farming & 5× Peer Gossip-Farming vô hạn vẫn MỞ trên toàn bộ nhánh ngoài Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`)

Original severity/class/reach: CRITICAL / CODE_BUG / SHARED_CORE. V389 prior: **REACHABILITY_STATIC_LEGACY_ONLY**. Current scoped review: **ACTIVE_NEIGHBOR82_GUARDED_LEGACY_OPEN**.

**Evidence:** 7 CPU tests PASS for GCS gain and discovery latch; DSDV legacy reward behavior not fully checked.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: CRITICAL | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V388`] **Hover Count-Farming & 5× Peer Gossip-Farming mở trên toàn bộ nhánh ngoài Neighbor82 (`DSDV`/`HELLO90`/`HELLO110`/`V345`)** - **So sánh A vs B:** Đồng thuận 100%: đặt mặc định `if network_information_gain_reward_v387 is None: network_information_gain_reward_v387 = True` tại `one_hop_world_v365.py:216-217`, đảm bảo cấp phát/reset `gcs_min_u_v387` cho mọi profile (Fix B nhấn mạnh edge-case `auto_reset_gpu()`), và đồng bộ `train_joint_radio_v345.py` (liên thông `Z5-C07`). Giữ `network_information_gain_reward_v387=False` làm tham số opt-out tường minh cho test hồi quy V364. --- #### `Z5-C03` [CRITICAL | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V388`] **`zhang_once_per_cell_v387=False` mặc định mở Discovery Oscillation Farming ($r_2$) ngoài Neighbor82** - **So sánh A vs B:** Đồng thuận 100%: 1. `scripts/gpu/one_hop_world_v365.py:210-213`: đổi mặc định `if zhang_once_per_cell_v387 is None: zhang_once_per_cell_v387 = True`. 2. `scripts/gpu/train_one_hop_power_v365.py:144`: đổi `zhang_once_per_cell_v387=neighbor82_v377` thành `zhang_once_per_cell_v387=True`. 3. Giữ `zhang_once_per_

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_world_v365.py:216-217`, `scripts/gpu/train_one_hop_power_v365.py:336-339, 445-446`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-203`, `scripts/gpu/train_joint_radio_v345.py:180-190.


### Z5-C03: `zhang_once_per_cell_v387=False` mặc định vẫn mở lỗ hổng Discovery Oscillation Farming ($r_2$) trên mọi nhánh ngoài Neighbor82

Original severity/class/reach: CRITICAL / CODE_BUG / SHARED_CORE. V389 prior: **REACHABILITY_STATIC_LEGACY_ONLY**. Current scoped review: **ACTIVE_NEIGHBOR82_GUARDED_LEGACY_OPEN**.

**Evidence:** 7 CPU tests PASS for GCS gain and discovery latch; DSDV legacy reward behavior not fully checked.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: CRITICAL | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V388`] **`zhang_once_per_cell_v387=False` mặc định mở Discovery Oscillation Farming ($r_2$) ngoài Neighbor82** - **So sánh A vs B:** Đồng thuận 100%: 1. `scripts/gpu/one_hop_world_v365.py:210-213`: đổi mặc định `if zhang_once_per_cell_v387 is None: zhang_once_per_cell_v387 = True`. 2. `scripts/gpu/train_one_hop_power_v365.py:144`: đổi `zhang_once_per_cell_v387=neighbor82_v377` thành `zhang_once_per_cell_v387=True`. 3. Giữ `zhang_once_per_cell_v387=False` làm tham số opt-in tường minh khi cần tái lập Zhang Eq. (28) gốc. --- ### WAVE 1 — HIGH SEVERITY CORE & DOWNSTREAM CRASHES (`Z5-C05`, `Z5-C06`, `Z5-C07`) #### `Z5-C05` [HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V388`] **UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` phóng đại `256×` & nhầm `gen` với giây** - **So sánh A vs B (Phân giải xung đột nhỏ):** 1. *Trong `mac_delivery_v383.py:196-203`*: Fix A dùng `if dims.aoi_ewma != 0: gain_counts = (gain_counts + 128) // 256`; Fix B dùng `gain_counts = raw_gain if dims.static_raw_count != 0 else (raw_gain >> 8)`. **

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_world_v365.py:210-213`, `scripts/gpu/train_one_hop_power_v365.py:144`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-88.


### Z5-C04: Xung đột tỷ lệ `15.19×` giữa thưởng đội cục bộ `mission_v288` (`+12,150`) và `gcs_information_gain_v387` (`+800`), cộng `peer_novel=0` triệt tiêu động lực relay 2-hop

Original severity/class/reach: HIGH / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z5-C04`** | `scripts/gpu/one_hop_reward_v389.py` (~90 LOC mới), `train_one_hop_power_v365.py` (+2 LOC) | `reward_balance_mode_v389 = "legacy_v387"` (`mission*1.0`, `gcs*2.0`, `relay*0.0`) | `reward_balance_mode_v389 = "gcs_balanced_v389"`: hạ `local_mission_scale=0.2`, nâng `gcs_info_weight=24.0` (tỷ lệ GCS:Local = `4:1`), kết hợp **Potential-Based 2-hop Relay Shaping** của Fix B ($\mathcal{R}_t^{\text{gcs}}$, tổng thế chặn chặt $\le N_{\text{cells}}$, triệt tiêu gossip vòng tròn ngoài tầm GCS). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:17-18, 114-124`, `scripts/gpu/train_one_hop_power_v365.py:336-343, 445-446`, `scripts/gpu/gcs_information_gain_v387.py:56-70.


### Z5-C05: Định dạng UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` thổi phồng `256×` bộ đếm `max_gain` và nhầm đơn vị `gen` với giây

Original severity/class/reach: HIGH / CODE_BUG / SHARED_CORE. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V388`] **UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` phóng đại `256×` & nhầm `gen` với giây** - **So sánh A vs B (Phân giải xung đột nhỏ):** 1. *Trong `mac_delivery_v383.py:196-203`*: Fix A dùng `if dims.aoi_ewma != 0: gain_counts = (gain_counts + 128) // 256`; Fix B dùng `gain_counts = raw_gain if dims.static_raw_count != 0 else (raw_gain >> 8)`. **Chọn `dims.static_raw_count == 0` của Fix B** (vì đây mới là cờ quy định lưu trữ UQ8.8 thực sự, không phụ thuộc lỗi `aoi_ewma=True` ở `Z5-C09`) kết hợp `raw_gain >> 8` (làm tròn xuống theo count nguyên, nhất quán với bộ đếm dương). 2. *Trong `mission_v288.py:66-68` và `gcs_information_gain_v387.py:38-42`*: Fix B tách `if raw_count == 0 and aoi_eta > 0.0:` để tránh gọi `wp.exp(0.0)` vô ích trên cấu hình tĩnh (0 overhead), còn Fix A đọc `int(ep_step[e])` theo mảng `ep_step` per-world (chính xác hơn `now_step: int` vô hướng của Fix B vì mỗi world `e` trong batch có `episode_step[e]` khác nhau sau `auto_reset_gpu()`!). **Hợp nhất:** dùng `ep_step: wp.array(dtype=wp.int32)` củ

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68`, `scripts/gpu/gcs_information_gain_v387.py:38-42`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:162, 172, 196-203.


### Z5-C06: `mean_active_power_v387` vẫn trả về `None` khi `power_active_samples == 0`, gây crash `TypeError` ở các script so sánh downstream

Original severity/class/reach: HIGH / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NO_BUG_PROVEN**.

**Evidence:** 4 targeted CPU tests PASS. No active samples => None => valid JSON null; consumer TypeError not found by these tests.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V388`] **`mean_active_power_v387` trả `None` gây crash `TypeError` ở `compare_rf100_learner_v375.py`, `compare_neighbor82_power_v377.py`, `train_localobs_v376.py`** - **So sánh A vs B:** - *`compare_neighbor82_power_v377.py` & `train_localobs_v376.py`*: Đồng thuận lọc `[x[...] for x in subset if x.get(...) is not None]` chia cho `len(valid)` và định dạng `'NA'` / `'None'` khi `None`. - *`compare_rf100_learner_v375.py:56, 63-66`*: Fix A ném `RuntimeError('Non-finite ...')` / `RuntimeError('Fixed HELLO not 100mW')` khi `r['mean_p_hello_w'] is None`; Fix B đặt `hello_err = None`. **Chọn Fix A** vì RF100 là cổng kiểm định fail-closed xác minh công suất phát cố định `100 mW` — nếu `power_active_samples == 0`, cổng kiểm định bắt buộc báo `RuntimeError` rõ nghĩa thay vì crash `TypeError` hay âm thầm pass. --- #### `Z5-C07` [HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V388`] **`train_joint_radio_v345.py` chưa đồng bộ với các bản vá V386–V388** - **Đối chiếu mã nguồn V388 (Phát hiện & sửa lỗi import của Fix B):** - Kiểm tra `one_hop_energy_stats_v388.py` cho thấy: `post_preflight_active_v

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_metrics_v387.py:15-17`, `scripts/gpu/train_one_hop_power_v365.py:443-444`, `scripts/gpu/compare_rf100_learner_v375.py:56, 63-66`, `scripts/gpu/compare_neighbor82_power_v377.py:98-99, 140-141`, `scripts/gpu/train_localobs_v376.py:96.


### Z5-C07: `train_joint_radio_v345.py` hoàn toàn chưa được đồng bộ với các bản vá V386–V388

Original severity/class/reach: HIGH / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V388`] **`train_joint_radio_v345.py` chưa đồng bộ với các bản vá V386–V388** - **Đối chiếu mã nguồn V388 (Phát hiện & sửa lỗi import của Fix B):** - Kiểm tra `one_hop_energy_stats_v388.py` cho thấy: `post_preflight_active_v388(world, active)` nhận **2 tham số** `(world, active)`, còn `funded_idle_baseline_v386` nằm trong **`scripts/gpu/one_hop_energy_ledger_v386.py`** (Fix B đã viết sai import từ `one_hop_energy_stats_v388` và gọi thiếu tham số `active`). - **Phương án hợp nhất sạch:** - Import `funded_idle_baseline_v386` từ `scripts.gpu.one_hop_energy_ledger_v386` (Fix A), gọi `active = post_preflight_active_v388(world, obs[..., 9].detach().cpu() > .5)` từ `scripts.gpu.one_hop_energy_stats_v388`, nối `gcs_information_gain_v387(world)` (`peer = zeros_like`), `zhang_once_per_cell_v387=True`, và `powered_sample_v387` / `mean_active_power_v387` từ `scripts.gpu.one_hop_metrics_v387`. --- ### WAVE 2 — MEDIUM & LOW `CODE_BUG` (`Z5-C08`, `Z5-C10`, `Z5-C13`, `Z5-C14`, `Z5-C15`, `Z5-C16`, `Z5-C17`) #### `Z5-C08` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V388`] **`one_hop_episode_metr

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** scripts/gpu/train_joint_radio_v345.py:180-190, 212-215, 261-262.


### Z5-C08: `one_hop_episode_metrics_v383.py` vẫn dùng bộ đếm chốt cứng (`gcs_tp`/`gcs_fp_ever`) và `effective_runtime_manifest_v378.py` thiếu kiểm toán cờ ngữ nghĩa V387–V388

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V388`] **`one_hop_episode_metrics_v383.py` dùng `gcs_tp`/`gcs_fp_ever` chốt cứng & `effective_runtime_manifest_v378.py` thiếu cờ V387–V388** - **So sánh A vs B:** Kết hợp ưu điểm cả hai: - Trong `one_hop_episode_metrics_v383.py`: dùng `gcs_tp_active`/`gcs_fp` (fallback `gcs_tp`/`gcs_fp_ever`), giữ đồng thời cả `gcs_true_positives_ever` & `gcs_false_positives_ever` (Fix B) VÀ tách `mission_return = float(comp[0]+comp[2]+comp[3]+comp[4]+comp[5])` từ `b['reward_components']` (Fix A). - Trong `effective_runtime_manifest_v378.py`: bổ sung đủ 5 khóa ngữ nghĩa (`zhang_once_per_cell_v387`, `network_information_gain_reward_v387`, `dsdv_app_ack_priority_v388`, `coalesce_queued_app_ack_v388`, `reward_balance_mode_v389`) và sửa `xue_style_aoi_decay_in_ds` kiểm tra tường minh `not p['zhang_max_fusion_v364'] or bool(p.get('allow_zhang_max_with_aoi', False))`. #### `Z5-C10` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V388`] **`metrics_v313.py` tắt fail-closed `control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total`, và rò rỉ 5 khóa `all_at_stop_*` DSDV** - **So sánh

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/one_hop_episode_metrics_v383.py:26-34`, `scripts/gpu/effective_runtime_manifest_v378.py:34-40, 61-77.


### Z5-C09: Production Neighbor82 khóa cứng `ds_aoi_eta=0.0`, `mission_v79.py:148` hardcode `aoi_ewma=True`, và count-aging lệch khỏi Xue et al. (2026) Eq. (9)–(12)

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z5-C09`** | `ds_fusion_v388.py` (~95 LOC mới), `mission_v79.py` (+4 LOC), `mission_v79_parameters.py` (+2 LOC) | `allow_zhang_max_with_aoi=False`, `xue_shafer_discount_v389=False`, `enable_xue_eq12_cell_reset=False` *(phần `CODE_BUG`: sửa luôn `mission_v79.py:148` thành `aoi_ewma = not bool(params.static_raw_count)`)* | Khi bật `xue_shafer_discount_v389=True`: áp dụng Xue (2026) Eq. (9) trực tiếp lên khối tin Shafer $m'(F) = \psi m(F),\; m'(E) = \psi m(E),\; m'(\Theta) = \text{clamp}(1 - m'(F) - m'(E), 0, 1)$ với $\psi = e^{-\eta \Delta t}$, kẹp $1 - K \ge 10^{-7}$ (Fix B), và tùy chọn gỡ mục tiêu Eq. (12) khi $m'(F) < \tau_{\text{clear}}$. |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:148`, `scripts/gpu/one_hop_world_v365.py:234-247.


### Z5-C10: `metrics_v313.py` tắt fail-closed `control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total` qua reset, và rò rỉ 5 khóa `all_at_stop_*` DSDV

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V388`] **`metrics_v313.py` tắt fail-closed `control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total`, và rò rỉ 5 khóa `all_at_stop_*` DSDV** - **So sánh A vs B:** Cả hai đồng thuận fail-closed khi `np.any(total_control_lost > 0)` (với `total_control_lost = get('v383_control_lost_total') + control_lost`) trên cả `dsdv` lẫn `neighbor82`. Với 5 khóa `all_at_stop_*`, **chọn Fix A** (tách rõ `all_at_stop_trigger_*` $\to$ `legacy_storage_all_at_stop_trigger_*` và `all_at_stop_control_*` $\to$ `neighbor82_hello_fifo_*`) vì giữ được tên có nghĩa cho FIFO HELLO của Neighbor82 thay vì đẩy tất cả sang `legacy_storage_*`. #### `Z5-C13` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V388`] **`prior_hello`/`prior_data` khởi tạo và reset cứng tại `POWER_REF = 0.1 W`, bị cắt ngọn khi `max_learned_power_w < 0.1 W`** - **So sánh A vs B:** Fix A xử lý cả `fixed_h` và `fixed_d` (`init_hello_w = float(fixed_h) if fixed_h is not None else min(POWER_REF, float(max_learned_power_w))`, tương tự cho `init_data_w`); Fix B quên kiểm tra `fixed_d` ở dòng `init_data_w`. **Chọn Fix A**,

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 74-77, 120-124, 171.


### Z5-C11: Actor 88D/89D/90D chỉ quan sát 1 ô DS `50 m × 50 m` (`0.25%` bản đồ, `1/11` FoV)

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / ACTIVE_NEIGHBOR82. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z5-C11`** | `zhang_local_ds_patch_v389.py` (~95 LOC mới), `zhang_local_ds_v280.py` (+8 LOC) | `local_ds_mode = "center_cell"` (ABI 2D giữ nguyên 100% checkpoint 88D/89D/90D) | `local_ds_mode = "patch3x3_frontier"` (22D: `9 × (m_F, m_U)` + 4 hướng trung bình $m_U$ N/E/S/W trong FoV 100 m; **chọn đệm ngoài biên `(0.0, 0.0)` của Fix B** để không dụ UAV lao ra khỏi bản đồ; chỉ đọc private ledger `rx == u`). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41.


### Z5-C12: `ds_correlation_mitigation.py` tách rời khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` mặc định khiến 2 báo giả liên tiếp đẩy $m(F)=0.9600 \ge 0.95$

Original severity/class/reach: MEDIUM / RESEARCH_DESIGN / SHARED_CORE. V389 prior: **DESIGN_NOT_CHANGED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: | **`Z5-C12`** | `ds_fusion_v388.py`, `configuration.py` (+3 LOC), `mission_v79.py` (+2 LOC) | `ds_temporal_rho_hat = 0.0`, `sensor_revisit_cooldown_steps = 0` (i.i.d. Zhang 2024) | Khi bật `ds_temporal_rho_hat > 0.0` (kiểm tra `[0.0, 1.0)` lúc khởi tạo như Fix B): **chọn công thức Bartlett/AR(1) $w(\Delta t) = \frac{1 - \hat{\rho}^{\Delta t}}{1 + \hat{\rho}^{\Delta t}}$ của Fix A** (khớp chính xác `ds_correlation_mitigation.py` đã hiệu chuẩn và hội tụ đúng $N_{\text{eff}} = 1$ khi $\hat{\rho} \to 1$). |

**Delete?** KEEP AS EXPLICIT ABLATION, NOT AUTO-DELETE. **Audit location:** research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:22-145`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`, `research/zhang_xue/src/zhang_xue/environment/configuration.py:85.


### Z5-C13: `prior_hello`/`prior_data` khởi tạo và reset cứng tại `POWER_REF = 0.1 W`, bị cắt ngọn `+1.0` khi `max_learned_power_w < 0.1 W`

Original severity/class/reach: MEDIUM / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V388`] **`prior_hello`/`prior_data` khởi tạo và reset cứng tại `POWER_REF = 0.1 W`, bị cắt ngọn khi `max_learned_power_w < 0.1 W`** - **So sánh A vs B:** Fix A xử lý cả `fixed_h` và `fixed_d` (`init_hello_w = float(fixed_h) if fixed_h is not None else min(POWER_REF, float(max_learned_power_w))`, tương tự cho `init_data_w`); Fix B quên kiểm tra `fixed_d` ở dòng `init_data_w`. **Chọn Fix A**, áp dụng đồng nhất cho `train_one_hop_power_v365.py:156-157, 389-390` (+2 LOC) và `train_joint_radio_v345.py:118-119, 226-227` (+2 LOC). #### `Z5-C14` [MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V388`] **Phân kỳ CPU/GPU & rò rỉ Dec-POMDP trên nhánh legacy (`observations.py:130`, `delivery.py`, `_obstacle3_v332`)** - **So sánh A vs B:** 1. `observations.py:124-133`: **Chọn Fix B** — vừa xóa `self.battery_j[p_id] > 0.0`, vừa lọc `cand_peers` chỉ qua `active_routes` cục bộ (không lặp toàn bộ `range(self.actor_n)`). 2. `delivery.py:100-105`: Đồng bộ MAX-count khi `static_raw_count=True` / `zhang_max_fusion_v364=True` (khớp `mac_delivery_v383.py`). 3. `zhang_obstacle3_v332.py:157`: **Chọn Fix A*

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/train_one_hop_power_v365.py:156-157, 389-390`, `scripts/gpu/train_joint_radio_v345.py:118-119, 226-227.


### Z5-C14: Phân kỳ CPU/GPU & rò rỉ Dec-POMDP trên nhánh legacy (`observations.py:130`, `delivery.py`, `_obstacle3_v332`)

Original severity/class/reach: MEDIUM / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V388`] **Phân kỳ CPU/GPU & rò rỉ Dec-POMDP trên nhánh legacy (`observations.py:130`, `delivery.py`, `_obstacle3_v332`)** - **So sánh A vs B:** 1. `observations.py:124-133`: **Chọn Fix B** — vừa xóa `self.battery_j[p_id] > 0.0`, vừa lọc `cand_peers` chỉ qua `active_routes` cục bộ (không lặp toàn bộ `range(self.actor_n)`). 2. `delivery.py:100-105`: Đồng bộ MAX-count khi `static_raw_count=True` / `zhang_max_fusion_v364=True` (khớp `mac_delivery_v383.py`). 3. `zhang_obstacle3_v332.py:157`: **Chọn Fix A** — thống nhất `kernel = _obstacle3_v385` cho cả Neighbor82 và DSDV/HELLO90/110 (đã có sẵn padding `(1.0, 1.0, 1.0)` và sắp xếp theo khoảng cách biên `edge2`, không cần chỉnh sửa thêm kernel cũ `_obstacle3_v332`). #### `Z5-C15` [LOW | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V388`] **Sai lệch công thức KPI phụ trợ (`dual_fidelity_eval.py`, `source_workload_v330.py`, `v177_model_metrics.py`)** - **Đối chiếu mã nguồn V388 (Phân giải xung đột `v177_model_metrics.py:98`):** Kiểm tra trực tiếp dòng `98` của `v177_model_metrics.py` cho thấy: `if source=="local_targets_found" and not all(v<=15 and v.is_int

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** research/zhang_xue/src/zhang_xue/environment/observations.py:129-133`, `research/zhang_xue/src/zhang_xue/communication/delivery.py:86-92, 100-105`, `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-77, 157.


### Z5-C15: Sai lệch công thức KPI phụ trợ trong `dual_fidelity_eval.py`, `source_workload_v330.py` và `v177_model_metrics.py`

Original severity/class/reach: LOW / CODE_BUG / LEGACY. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: LOW | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V388`] **Sai lệch công thức KPI phụ trợ (`dual_fidelity_eval.py`, `source_workload_v330.py`, `v177_model_metrics.py`)** - **Đối chiếu mã nguồn V388 (Phân giải xung đột `v177_model_metrics.py:98`):** Kiểm tra trực tiếp dòng `98` của `v177_model_metrics.py` cho thấy: `if source=="local_targets_found" and not all(v<=15 and v.is_integer() for v in values):`. Do đó **Fix A đúng 100%** (tham số hóa `num_targets: int = 15`; Fix B đã nhầm `v<=15` thành tốc độ `v_max`). - Với `dual_fidelity_eval.py` và `source_workload_v330.py:125`: cả hai đồng thuận — dùng `horizon_s` động thay vì `120.0`, đổi tên `mean_episode_p95_aoi_s` (hoặc tính `pooled_p95_aoi_s` từ raw samples), yêu cầu `total_targets > 0 and targets_delivered >= total_targets and false_positives == 0 and safety_violations == 0`, và trả `None` thay vì `0.` khi `generated == 0`. #### `Z5-C16` [LOW | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V388` (`ARBITER_CONFIRMED`)] **`v380_neighbor82_schema.py` báo nhầm 3 khóa tùy chọn vào `extra` và thiếu 2 cờ V387** - **So sánh A vs B:** Đồng thuận 100%: khai báo tập hằng `OPTIONAL = {'replay_capacity',

**Delete?** KEEP/ARCHIVE ONLY AFTER DEPENDENCY AND BASELINE TESTS. **Audit location:** uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94`, `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125`, `scripts/gpu/v177_model_metrics.py:98.


### Z5-C16: `v380_neighbor82_schema.py` báo nhầm 3 khóa tùy chọn hợp lệ vào mục `extra` và chưa hỗ trợ cấu hình cờ thưởng V387

Original severity/class/reach: LOW / CODE_BUG / ACTIVE_NEIGHBOR82. V389 prior: **NOT_REPRODUCED**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: LOW | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V388` (`ARBITER_CONFIRMED`)] **`v380_neighbor82_schema.py` báo nhầm 3 khóa tùy chọn vào `extra` và thiếu 2 cờ V387** - **So sánh A vs B:** Đồng thuận 100%: khai báo tập hằng `OPTIONAL = {'replay_capacity', 'dsdv_app_ack_priority_v388', 'coalesce_queued_app_ack_v388', 'zhang_once_per_cell_v387', 'network_information_gain_reward_v387'}`, tính `extra = sorted(set(raw) - REQUIRED - OPTIONAL)`, và kiểm tra kiểu `bool` cho cả 4 cờ boolean tùy chọn. #### `Z5-C17` [LOW | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V388` (`ARBITER_CONFIRMED`)] **`obs[12]` (ACK watermark fraction `wm_cnt`) chia mẫu số gồm self-slot `dst == u` (`max = 6/7`)** - **So sánh A vs B:** Đồng thuận 100% ở GPU (`mission_v79_reset_obs.py:220-232`: `if dst == u: continue`, chia `N_UAV` thay vì `N_UAV + 1`). Ở CPU (`observations.py:105-107`), **chọn `other_dsts = [d for d in range(self.radio_n) if d != u]` của Fix A** (sạch hơn và tránh copy thừa so với gọi `np.delete` 3 lần của Fix B). --- ## 3. NHÓM B (`RESEARCH_DESIGN` — 4 MÃ): CỜ ABLATION OPT-IN KHÔNG PHÁ VỠ BASELINE | Mã lỗi | Tệp đích & Module tách mới | Mặc định (Giữ

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** scripts/gpu/v380_neighbor82_schema.py:43-45, 96-106.


### Z5-C17: Tồn dư `observation_normalization`: `obs[12]` (ACK watermark fraction `wm_cnt`) chia mẫu số gồm self-slot `dst == u` bất khả đạt (`max = 6/7`)

Original severity/class/reach: LOW / CODE_BUG / SHARED_CORE. V389 prior: **FIXED_CPU_SCHEMA_NOTE**. Current scoped review: **NOT_INDEPENDENTLY_VERIFIED_THIS_REVIEW**.

**Evidence:** Historical V389 status retained; test preconditions before patching.

**Prior report says fix at:** `04_synthesized_root_cause_fixes/domainZ5_synthesized_fix_plan.md`. Suggested patch excerpt: LOW | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V388` (`ARBITER_CONFIRMED`)] **`obs[12]` (ACK watermark fraction `wm_cnt`) chia mẫu số gồm self-slot `dst == u` (`max = 6/7`)** - **So sánh A vs B:** Đồng thuận 100% ở GPU (`mission_v79_reset_obs.py:220-232`: `if dst == u: continue`, chia `N_UAV` thay vì `N_UAV + 1`). Ở CPU (`observations.py:105-107`), **chọn `other_dsts = [d for d in range(self.radio_n) if d != u]` của Fix A** (sạch hơn và tránh copy thừa so với gọi `np.delete` 3 lần của Fix B). --- ## 3. NHÓM B (`RESEARCH_DESIGN` — 4 MÃ): CỜ ABLATION OPT-IN KHÔNG PHÁ VỠ BASELINE | Mã lỗi | Tệp đích & Module tách mới | Mặc định (Giữ 100% Baseline V388) | Cờ Ablation Opt-in (Hợp nhất điểm mạnh A & B) | |---|---|---|---| | **`Z5-C04`** | `scripts/gpu/one_hop_reward_v389.py` (~90 LOC mới), `train_one_hop_power_v365.py` (+2 LOC) | `reward_balance_mode_v389 = "legacy_v387"` (`mission*1.0`, `gcs*2.0`, `relay*0.0`) | `reward_balance_mode_v389 = "gcs_balanced_v389"`: hạ `local_mission_scale=0.2`, nâng `gcs_info_weight=24.0` (tỷ lệ GCS:Local = `4:1`), kết hợp **Potential-Based 2-hop Relay Shaping** của Fix B ($\mathcal{R}_t^{\text{gcs}}$, tổng

**Delete?** DO NOT DELETE UNTIL PROVEN UNREACHABLE. **Audit location:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:219-232`, `research/zhang_xue/src/zhang_xue/environment/observations.py:105-107.
