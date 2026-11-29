# V166 — Kiểm toán nguồn gốc 45 lỗi, conflict và giới hạn mô hình

DANH SÁCH ĐÃ ĐƯỢC ĐỐI CHIẾU TRỰC TIẾP VỚI MÃ NGUỒN. Không tuyên bố đã chứng minh hết mọi bug có thể tồn tại.

Đây là 45 **phát hiện thuộc các nhóm khác nhau**, KHÔNG phải 45 bug đã được xác nhận. Chỉ C001–C003 là lỗi phần mềm đã tái hiện và sửa V166; C004–C005 là nguy cơ dùng sai entrypoint, còn lại chủ yếu là sự khác biệt mô hình, giới hạn khoa học/đánh giá và rủi ro vận hành.

Nguồn V166: 322dd5208b9d5fbd05ac479d28c7ae27ad89b939. Frozen V157 YAML SHA256 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530. Canonical learner SHA256 b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.

## Ưu tiên hành động

1. **C001–C003 đã sửa**: reject NaN/Infinity của CCA/SINR, require bool strict braking, pin hash chính các learner V147/V149 được dùng thật.
2. **C004–C005 là misuse risk**: chạy qua official v157_launch và kiểm tra asdict Params, tuyệt đối không dùng raw API overrides rồi nhận đó là frozen run.
3. **P1 khoa học**: Pd/Pf chưa hiệu chuẩn; DS đếm trùng bằng chứng tương quan; mô hình RF/SINR/routing/airtime khác upstream; network hold-static một giây.
4. **P1 training**: replay500K với E1024 chỉ giữ khoảng 488 vector steps, không có pilot dài; Ubuntu RAM7.5GiB không đủ replay12.409GiB, dùng Vast host31GiB.
5. **Ngoài phạm vi nghiệm thu**: field calibration, exact upstream packet event parity, formal shield safety theorem, Q1 novelty và MARL convergence nhiều seed.

## Bảng 45 mục

| ID | Mức | Tầng | Loại | Trạng thái | Source line |
|---|---|---|---|---|---|
| C001 | P1 | PHY_CONFIG | CONFIRMED_CODE_BUG | FIXED_V166 | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:91 |
| C002 | P2 | SAFETY_CONFIG | CONFIRMED_CODE_BUG | FIXED_V166 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:22 |
| C003 | P1 | LEARNER_PROVENANCE | CONFIRMED_CODE_BUG | FIXED_V166 | scripts/gpu/v157_launch.py:21 |
| C004 | P2 | LOWLEVEL_RUNTIME | REPRODUCED_MISUSE_RISK | OFFICIAL_WRAPPER_MITIGATES | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:222 |
| C005 | P2 | ENTRYPOINT_PROVENANCE | REPRODUCED_MISUSE_RISK | OFFICIAL_WRAPPER_MITIGATES | scripts/gpu/v155_cli/v151.py:10 |
| C006 | P2 | MAP | SCIENTIFIC_DESIGN_CHOICE | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:14 |
| C007 | P2 | TARGET_LAYOUT | SCIENTIFIC_DESIGN_CHOICE | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:21 |
| C008 | P2 | MOTION_2D | SCIENTIFIC_DESIGN_CHOICE | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:15 |
| C009 | P1 | SENSOR_DETECTION | SCIENTIFIC_CALIBRATION_GAP | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:22 |
| C010 | P2 | SENSOR_FOV | SCIENTIFIC_CALIBRATION_GAP | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:302 |
| C011 | P1 | DS_REVISITS | SCIENTIFIC_CORRELATION_GAP | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:30 |
| C012 | P1 | DS_FUSION | SCIENTIFIC_CORRELATION_GAP | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:28 |
| C013 | P2 | DS_INTEGER | LIMITATION | COVERED_H1000 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:333 |
| C014 | P2 | COVERAGE_REWARD | SCIENTIFIC_OBJECTIVE_CHOICE | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:409 |
| C015 | P2 | TP_REWARD | SCIENTIFIC_OBJECTIVE_CHOICE | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:423 |
| C016 | P2 | FP_REWARD | SCIENTIFIC_OBJECTIVE_CHOICE | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:431 |
| C017 | P1 | ENERGY_REWARD | SCIENTIFIC_OBJECTIVE_CHOICE | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:47 |
| C018 | P1 | SAFETY_PROOF | FORMAL_PROOF_GAP | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:210 |
| C019 | P2 | BRAKING_WARNING | INTENDED_BASELINE_MODE | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:18 |
| C020 | P1 | AIRFRAME_POWER | SCIENTIFIC_CALIBRATION_GAP | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470 |
| C021 | P2 | RADIO_ENERGY | SCIENTIFIC_CALIBRATION_GAP | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:473 |
| C022 | P1 | UPSTREAM_PHY | UPSTREAM_MODEL_MISMATCH | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:30 |
| C023 | P1 | CAPTURE_EFFECT | UPSTREAM_PACKET_EVENT_MISMATCH | ABLATION_V165_AVAILABLE | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:183 |
| C024 | P2 | CAPTURE_TIMING | LIMITED_CAPTURE_MODEL | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:177 |
| C025 | P2 | CW_BACKOFF | UPSTREAM_PACKET_EVENT_MISMATCH | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:34 |
| C026 | P2 | PACKET_QUEUE_CAP | UPSTREAM_MODEL_MISMATCH | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:29 |
| C027 | P1 | WIRE_PACKET_AIRTIME | UPSTREAM_MODEL_MISMATCH | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:126 |
| C028 | P2 | UPSTREAM_HOP_TTL | UPSTREAM_IMPLEMENTATION_QUIRK | NO_WARP_COPY | upstream/mac/csma_ca.py:116 |
| C029 | P1 | GCS_ROUTING | UPSTREAM_MODEL_MISMATCH | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:197 |
| C030 | P1 | MOTION_RADIO_COUPLING | TIME_DISCRETIZATION_MODEL | OPEN | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54 |
| C031 | P2 | FIXED_COMM_POLICY | INTENDED_BASELINE_MODE | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:11 |
| C032 | P2 | EPISODE_NETWORK_RESET | INTENDED_RESET_DESIGN | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:333 |
| C033 | P2 | PARTIAL_OBSERVATION | POMDP_DESIGN | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:285 |
| C034 | P1 | REPLAY_PHASE_BIAS | TRAINING_STATISTICAL_RISK | OPEN | scripts/gpu/v157_launch.py:164 |
| C035 | P1 | HOST_MEMORY | RESOURCE_CONFLICT | AVOID_WITH_VAST | scripts/gpu/v157_launch.py:162 |
| C036 | P1 | LONG_RUN_MARL | NOT_YET_TESTED | OPEN | scripts/gpu/run_v151_episode_rollout.py:293 |
| C037 | P2 | GRADIENT_REGULARIZATION | ALGORITHM_DESIGN | WATCH_PILOT | uav_network/algorithms/baselines/canonical_continuous.py:80 |
| C038 | P2 | FULL_STATE_CHECKPOINT | OPERATIONAL_LIMITATION | DOCUMENT | scripts/gpu/v157_launch.py:66 |
| C039 | P2 | GPU_OVERFLOW_GUARD | API_USABILITY_RISK | OFFICIAL_RUNNER_GUARDS | scripts/gpu/run_v149_audited_rollout.py:273 |
| C040 | P2 | CUDA_STREAM_ORDER | PREVIOUS_BUG_FIXED | REGRESSION_GATED | scripts/gpu/episode_metrics_v87.py:208 |
| C041 | P2 | PACKET_GPU_CPU_PARITY | COVERAGE_GAP | OPEN_EXTENDED_TEST | scripts/gpu/v165_capture_ablation_actual_warp_probe.py:40 |
| C042 | P1 | SCIENTIFIC_NOVELTY | PAPER_POSITIONING_RISK | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:55 |
| C043 | P2 | UPSTREAM_VERSION | PROVENANCE_GAP | PINNED | upstream/pyproject.toml:7 |
| C044 | P2 | NOISE_NUMERIC | NUMERIC_PRECISION_DIFFERENCE | NO_CHANGE | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:36 |
| C045 | P2 | SYNTHETIC_WORLD | SCIENTIFIC_GENERALIZATION_GAP | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:38 |

## Root cause, impact, resolution, verification cho từng mục

### C001 — PHY_CONFIG (P1, CONFIRMED_CODE_BUG)
Trạng thái: FIXED_V166. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:91
Source code: for name in ("cca_threshold_dbm", "snr_threshold_db"):
Nguyên nhân: Old validate did not reject NaN or infinity for carrier sense dBm and SINR dB thresholds.
Ảnh hưởng: NaN could invalidate comparisons inside PHY and MAC kernels yet run was accepted.
Giải pháp: Reject nonfinite CCA and SINR dB; keep finite negative dB valid.
Bằng chứng / provenance: prepatch/config_override_repro.json; prepatch/v166_rf_validation_expected_fail.log; focused 14 PASS
SHA256 file: b6e59ab1409c630fc94382fdd7bd3e5377495c47c335614a9a5afa3c5d833c30

### C002 — SAFETY_CONFIG (P2, CONFIRMED_CODE_BUG)
Trạng thái: FIXED_V166. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:22
Source code: if type(self.strict_braking_terminate) is not bool:
Nguyên nhân: Original boolean parameter had no type check; string false is truthy and int conversion may fail.
Ảnh hưởng: Unsafe divergence between intended and actual safety termination mode.
Giải pháp: Enforce exact bool at construction before kernels.
Bằng chứng / provenance: prepatch/v166_rf_validation_expected_fail.log; postpatch 14 PASS
SHA256 file: 8dbe2e4f682354cff2ef2bb10eb0d3a353318be90aecd46ebcb895a689d232e9

### C003 — LEARNER_PROVENANCE (P1, CONFIRMED_CODE_BUG)
Trạng thái: FIXED_V166. Code: scripts/gpu/v157_launch.py:21
Source code: EXPECTED_V147="6a99bcb8fcccd12b124fc9d3c18c69ac906cd4891de5ded28232dab82b778e6a"
Nguyên nhân: Official V157 preflight pinned canonical file but training dispatches masked V147 MATD3 and V149 MASAC.
Ảnh hưởng: Actual learner implementation could drift without changing frozen canonical SHA.
Giải pháp: Pin both actually executed variants and fail closed before training; no algorithm edits.
Bằng chứng / provenance: prepatch/v166_masked_pin_expected_fail.log; tests/test_v166_learner_source_pin.py; focused 18 PASS
SHA256 file: bfd6cb0db5c646c7bbc6ed69a5c270d7e1d9cc5a57d8fa80a944611581b033e7

### C004 — LOWLEVEL_RUNTIME (P2, REPRODUCED_MISUSE_RISK)
Trạng thái: OFFICIAL_WRAPPER_MITIGATES. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:222
Source code: kwargs.update(overrides)
Nguyên nhân: Lowlevel from_yaml accepts runtime overrides after loading a byte-identical frozen YAML.
Ảnh hưởng: Direct custom runs may use horizon99 peer TRUE or safety distance1m yet label V157 hash.
Giải pháp: Use official v157_launch and v156_step_contract for frozen runs; record actual serialized params.
Bằng chứng / provenance: prepatch/config_override_repro.json; scripts/gpu/v156_step_contract.py
SHA256 file: b6e59ab1409c630fc94382fdd7bd3e5377495c47c335614a9a5afa3c5d833c30

### C005 — ENTRYPOINT_PROVENANCE (P2, REPRODUCED_MISUSE_RISK)
Trạng thái: OFFICIAL_WRAPPER_MITIGATES. Code: scripts/gpu/v155_cli/v151.py:10
Source code: parser.add_argument("--scenario", type=Path, default=ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml")
Nguyên nhân: Underlying general runner defaults to V103 900-step scenario; official V157 wrapper explicitly passes V157.
Ảnh hưởng: Calling underlying runner directly can train a different benchmark inadvertently.
Giải pháp: Document official entrypoint and audit YAML SHA and episode steps on each launch.
Bằng chứng / provenance: source v155_cli/v151.py and v157_launch.py; V157 step tests
SHA256 file: d2d1315113978a9995c6841e034a5f7f3e519db1a1253a22428c7fe8a2f06e4b

### C006 — MAP (P2, SCIENTIFIC_DESIGN_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:14
Source code: map_size_m: 1000.0
Nguyên nhân: Single synthetic square one-square-kilometer terrain with scaled canonical obstacles rather than measured terrain.
Ảnh hưởng: Cannot claim tested coverage on all disaster environments, maps or geometries.
Giải pháp: Define canonical scenario and run terrain-size and obstacle-density OOD ablations later.
Bằng chứng / provenance: YAML; scale_canonical_geometry; map reset tests
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C007 — TARGET_LAYOUT (P2, SCIENTIFIC_DESIGN_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:21
Source code: num_targets: 15
Nguyên nhân: Static 15 targets with zero mandatory minimum separation or GCS exclusion in active scenario.
Ảnh hưởng: Clustering and edge cases may differ from representative search distributions.
Giải pháp: Report target placement RNG and compare clustered and sparse targets in new scenario versions.
Bằng chứng / provenance: YAML num_targets 15; fixed original spawn implementation
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C008 — MOTION_2D (P2, SCIENTIFIC_DESIGN_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:15
Source code: uav_alt_m: 50.0
Nguyên nhân: Altitude fixed at 50m and movement learned only in two XY action dimensions.
Ảnh hưởng: Not full 3D flight or adjustable-altitude adaptive sensing despite 3D occlusion.
Giải pháp: Call it fixed-altitude 2.5D search model; reserve altitude action for later different scenario.
Bằng chứng / provenance: YAML; mission_v80.py action shape
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C009 — SENSOR_DETECTION (P1, SCIENTIFIC_CALIBRATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:22
Source code: pd: 0.85
Nguyên nhân: Detection and false-alarm probabilities fixed to 0.85 and 0.03 without a measured UAV camera ROC.
Ảnh hưởng: DS confirmation and policy reward sensitive to sensor error assumptions.
Giải pháp: Use ROC calibration or multi-Pd/Pf sensitivity and reliability curves.
Bằng chứng / provenance: YAML pd/pf; mission_v79_kernels.py per-cell Bernoulli RNG
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C010 — SENSOR_FOV (P2, SCIENTIFIC_CALIBRATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:302
Source code: if ddx * ddx + ddy * ddy > 2500.0:
Nguyên nhân: Visible cell centers within fixed radius50m and 3x3 neighborhood; synthetic cylinder occlusion.
Ảnh hưởng: Sensing quality may vary with camera optics height position and footprint rasterization.
Giải pháp: Ablate continuous/ray-traced footprint and edge-of-FOV targets; preserve baseline.
Bằng chứng / provenance: mission_v79_kernels.py sensing; V89 sensor statistics
SHA256 file: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e

### C011 — DS_REVISITS (P1, SCIENTIFIC_CORRELATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:30
Source code: static_evidence_mode: raw_u16_count
Nguyên nhân: Repeated one-second observations accumulate raw evidence for static cells; correlated sensor errors not explicitly modeled.
Ảnh hưởng: Repeated hovering over a target can become artificially overconfident.
Giải pháp: Ablate cooldown or effective sample size, calibrate confusion curve against known truth.
Bằng chứng / provenance: mission_v79_kernels.py positive/negative counter increments; sensor_revisit_cooldown default0
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C012 — DS_FUSION (P1, SCIENTIFIC_CORRELATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:28
Source code: ds_fusion_mode: sum
Nguyên nhân: Six origins contribute evidence counts to common fused DS map; cross-UAV observation errors may be correlated.
Ảnh hưởng: Fusing correlated sources by addition can overstate confidence and amplify false alarms.
Giải pháp: Report dependence assumption and compare cautious/discounted fusion on separate branch.
Bằng chứng / provenance: mission_v79_kernels.py _fuse_uq88_v79 provenance loop
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C013 — DS_INTEGER (P2, LIMITATION)
Trạng thái: COVERED_H1000. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:333
Source code: np_v = wp.min(65535, np_v + 1)
Nguyên nhân: Raw uint16 count saturates at65535; generation in int16; H1000 bounded safely under saturation with one sample per UAV per cell each step.
Ảnh hưởng: Changing to much longer horizon or sampling frequency risks overflow/saturation semantics.
Giải pháp: Keep H1000; require explicit extended horizon bound tests before modification.
Bằng chứng / provenance: V79 validation H1999 max and u16 count clamp
SHA256 file: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e

### C014 — COVERAGE_REWARD (P2, SCIENTIFIC_OBJECTIVE_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:409
Source code: if explore_mode == 2:
Nguyên nhân: First-visit coverage reward is local team exploration, separate from received data at GCS.
Ảnh hưởng: Optimizing coverage alone may fail to maximize end-to-end delivery.
Giải pháp: Report delivery unique target and AoI alongside coverage and return; Pareto studies later.
Bằng chứng / provenance: reward_components per-step and first_visit mode YAML
SHA256 file: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e

### C015 — TP_REWARD (P2, SCIENTIFIC_OBJECTIVE_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:423
Source code: if tp[e, cid] == wp.uint8(0):
Nguyên nhân: True-confirmation reward latched once ever; terminal success requires active confirmation which can subsequently drop.
Ảnh hưởng: Reward and terminal confidence can differ after later contradictory sensor evidence.
Giải pháp: Explain ever-confirmed reward and current-active terminal criteria; log TP confidence drop counts.
Bằng chứng / provenance: gcs_tp and gcs_tp_active and gcs_tp_drops ledger
SHA256 file: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e

### C016 — FP_REWARD (P2, SCIENTIFIC_OBJECTIVE_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:431
Source code: if fp_ever[e, cid] == wp.uint8(0):
Nguyên nhân: False-positive first penalty once-ever plus active hold penalty, unlike per-new-event FP losses.
Ảnh hưởng: Repeated transient false positives can have uneven credit penalty.
Giải pháp: Explain FP-ever and FP-active metrics and weight sensitivity.
Bằng chứng / provenance: reward FP latch and hold penalty
SHA256 file: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e

### C017 — ENERGY_REWARD (P1, SCIENTIFIC_OBJECTIVE_CHOICE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:47
Source code: lambda_b: 0.0
Nguyên nhân: Energy affects actual battery and termination but explicit airtime energy penalty lambda_b is zero and w_p2p zero.
Ảnh hưởng: Network energy not actively optimized through direct reward; action controls movement XY only.
Giải pháp: State task as search delivery constrained by energy rather than jointly optimized radio energy.
Bằng chứng / provenance: V157 YAML and mission_v79_kernels.py reward ledger
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C018 — SAFETY_PROOF (P1, FORMAL_PROOF_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:210
Source code: """Zero-allocation 66-candidate acceleration-disk projection (CPU shield parity)."""
Nguyên nhân: 66 finite candidates plus coordinate-descent and short backup rollout approximate safe feasible trajectories, not joint reachability theorem.
Ảnh hưởng: Dense collisions or hostile commands may cause emergency terminal failures.
Giải pháp: Keep fail-closed detector, report finite scenario stress and no formal CBF claim.
Bằng chứng / provenance: V112 three adverse GPU modes plus V166 1024x1000 results
SHA256 file: 68c0b4eb346e1bcd539d831e2418488c7c78a35222c22a0be05d320bd0428c92

### C019 — BRAKING_WARNING (P2, INTENDED_BASELINE_MODE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:18
Source code: strict_braking_terminate: bool = False  # False = CPU trajectory_safety_violations parity
Nguyên nhân: Physical swept collision terminates but prospective conservative braking warning does not by default.
Ảnh hưởng: Stopping-distance warning may occur without episode termination; avoid strict-safety mislabeling.
Giải pháp: Report warning bit8 independently and ablate strict flag as new condition.
Bằng chứng / provenance: shield _move_v80 physical versus braking flags
SHA256 file: 8dbe2e4f682354cff2ef2bb10eb0d3a353318be90aecd46ebcb895a689d232e9

### C020 — AIRFRAME_POWER (P1, SCIENTIFIC_CALIBRATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470
Source code: p_blade = 79.86 * (1.0 + 3.0 * v * v / 14400.0)
Nguyên nhân: Zeng rotary-wing energy formula with fixed parameters is an analytic reference, not a calibrated measured aircraft.
Ảnh hưởng: Real endurance and energy tradeoffs may deviate on different UAV airframes.
Giải pháp: Report reference power parameters and validate using actual rotor and battery measurements.
Bằng chứng / provenance: _move_v80 p_blade p_ind p_par and YAML e_max_j 180000
SHA256 file: 68c0b4eb346e1bcd539d831e2418488c7c78a35222c22a0be05d320bd0428c92

### C021 — RADIO_ENERGY (P2, SCIENTIFIC_CALIBRATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:473
Source code: air_s = wp.float32(net.tx_airtime[e, u]) / 1.0e6
Nguyên nhân: RF DC energy computed from TX airtime and simplified PA draw, without calibrated RX or baseband power.
Ảnh hưởng: High-RX or MAC contention may cost more energy than model indicates.
Giải pháp: Add optional RX/idle-circuit energy sensitivity in separate version.
Bằng chứng / provenance: net.tx_airtime and energy conservation tests
SHA256 file: 68c0b4eb346e1bcd539d831e2418488c7c78a35222c22a0be05d320bd0428c92

### C022 — UPSTREAM_PHY (P1, UPSTREAM_MODEL_MISMATCH)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:30
Source code: obstacle_model: str = "multi_obstacle"
Nguyên nhân: Warp uses parametric free-space and per-building attenuation vs upstream original A2A terrain and optional Sionna RT channel.
Ảnh hưởng: Coverage and packet delivery differ by propagation assumptions.
Giải pháp: Call Warp an UavNetSim-parameterized PHY surrogate, not full code port; compare NLOS exponent.
Bằng chứng / provenance: actual pinned upstream phy/channel.py and phy/a2a.py
SHA256 file: b6e59ab1409c630fc94382fdd7bd3e5377495c47c335614a9a5afa3c5d833c30

### C023 — CAPTURE_EFFECT (P1, UPSTREAM_PACKET_EVENT_MISMATCH)
Trạng thái: ABLATION_V165_AVAILABLE. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:183
Source code: if dims.enable_strongest_capture != 0 and old_same_slot and p_rx > s.rx_sig[e, rx]:
Nguyên nhân: Warp capture OFF retains first-locked sender; original upstream evaluates per-packet SINR and stronger near sender may decode.
Ảnh hưởng: For simultaneous near-far transmission, upstream receives DATA and ACK while Warp baseline can drop both.
Giải pháp: Keep OFF frozen; V165 opt-in same-slot strongest SINR capture ON for sensitivity only.
Bằng chứng / provenance: V165 8 CPU/CUDA packet cases; original SimPy ACK392 microseconds
SHA256 file: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9

### C024 — CAPTURE_TIMING (P2, LIMITED_CAPTURE_MODEL)
Trạng thái: OPEN. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:177
Source code: # Do NOT allow a late-arriving frame to preempt the receiver:
Nguyên nhân: Opt-in V165 only captures transmitters starting in same DCF slot; no late preamble capture or full partial-overlap SINR.
Ảnh hưởng: Capture ON still not exact original SimPy event parity.
Giải pháp: Test offset starts and packet-end overlap on a separately instrumented PHY.
Bằng chứng / provenance: original upstream phy/channel.py overlap fraction; V165 limited kernel condition
SHA256 file: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9

### C025 — CW_BACKOFF (P2, UPSTREAM_PACKET_EVENT_MISMATCH)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:34
Source code: span = (cw + 1) if dims.cw_inclusive_upper != 0 else wp.max(1, cw)
Nguyên nhân: Warp default CW uses inclusive 0..CW, upstream uses randint(0,CW-1).
Ảnh hưởng: Different backoff distribution changes MAC collision and latency.
Giải pháp: Control CW sampling explicitly in matched probes; keep locked frozen CW policy.
Bằng chứng / provenance: V163 real SimPy vs Warp test and MAC source
SHA256 file: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9

### C026 — PACKET_QUEUE_CAP (P2, UPSTREAM_MODEL_MISMATCH)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:29
Source code: queue_capacity: int = 64
Nguyên nhân: Warp queue max64 selected for bounded GPU memory, upstream 200 capacity.
Ảnh hưởng: Queue drop probability differs under load and biased by offered traffic.
Giải pháp: Measure occupancy and compare q_cap32/64/127 on separate scenario branch.
Bằng chứng / provenance: _qpush_v67 cap check and stats_drop
SHA256 file: b6e59ab1409c630fc94382fdd7bd3e5377495c47c335614a9a5afa3c5d833c30

### C027 — WIRE_PACKET_AIRTIME (P1, UPSTREAM_MODEL_MISMATCH)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:126
Source code: dur = (HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else 360) if is_hello == 1 else (360 if int(s.q_type[e, tx, slot]) == PKT_E2E_ACK else (280 + 32 * int(s.q_entries[e, tx, slot])))
Nguyên nhân: Warp data packet uses compact DS-specific 280+32 microseconds per entry vs upstream 1024byte DATA 8656bits at2Mbps =4328 microseconds.
Ảnh hưởng: Network utilization delay collision and PA energy differ materially between models.
Giải pháp: Quantify effective bytes and airtime, ablate equal payload service time later, keep baseline.
Bằng chứng / provenance: upstream entities/packet.py and V162 corrected 4.328 millisecond unit
SHA256 file: 0dd1bbbcdb95da92e30a01da143a1f9a727865d95ce116639a179c9ce3017608

### C028 — UPSTREAM_HOP_TTL (P2, UPSTREAM_IMPLEMENTATION_QUIRK)
Trạng thái: NO_WARP_COPY. Code: upstream/mac/csma_ca.py:116
Source code: pkd.increase_ttl()
Nguyên nhân: Original SimPy increments internal Packet.__ttl per MAC retransmission; receiver threshold is n_drones+1.
Ảnh hưởng: For original 2 radio ACK-loss, 3 of5 DATA receive attempts TTL-dropped, 6-7 nodes one-hop none; multi-hop unknown.
Giải pháp: Keep Warp MAC retry and hop count separated; describe upstream implementation without absolute conformance claim.
Bằng chứng / provenance: V165 direct original SimPy 2,3,4,6,7,8 node TTL matrix
SHA256 file: 89bfcd382466043cbb460011e16c3c3168c89dc7a8263bcf74cde29cb07910c6

### C029 — GCS_ROUTING (P1, UPSTREAM_MODEL_MISMATCH)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:197
Source code: def _handle_hello_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx: int):
Nguyên nhân: Warp uses HELLO local distance vectors with path masks and expirations, not same routing timers or decisions as original upstream Greedy/DSDV.
Ảnh hưởng: End-to-end GCS latency/route and looping differs even at equal RF.
Giải pháp: Use HELLO/DV surrogate label; compare identical static multi-hop paths under matched load.
Bằng chứng / provenance: HELLO kernel and upstream routing source
SHA256 file: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9

### C030 — MOTION_RADIO_COUPLING (P1, TIME_DISCRETIZATION_MODEL)
Trạng thái: OPEN. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54
Source code: n.step(
Nguyên nhân: MAC simulates full 1second event interval using preceding channel gains, then UAV position update and PHY gain refresh.
Ảnh hưởng: A UAV at15m/s can change line-of-sight within a 1second MAC batch; sub-second PHY mobility not represented.
Giải pháp: Document quasi-static-in-step RF, compare 100ms substep ablation with new scenario version.
Bằng chứng / provenance: mission_v80.step order: MAC, shield move, PHY update
SHA256 file: 8dbe2e4f682354cff2ef2bb10eb0d3a353318be90aecd46ebcb895a689d232e9

### C031 — FIXED_COMM_POLICY (P2, INTENDED_BASELINE_MODE)
Trạng thái: DOCUMENT. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:11
Source code: enable_peer_dissemination: false
Nguyên nhân: PEER semantic data dissemination disabled; fixed GCS policy and routing HELLO still operate; no learned relay/next-hop/TX power.
Ảnh hưởng: Cannot claim the baseline learns communication/routing controls despite modelling network.
Giải pháp: Describe network-aware XY mobility under fixed transmissions; reserve new actions for Phase3.
Bằng chứng / provenance: V157 YAML tx_power fixed0.1; compact3 heuristic not learned
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C032 — EPISODE_NETWORK_RESET (P2, INTENDED_RESET_DESIGN)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:333
Source code: n.state, n.dims, done_wp, 600_000, int(self.params.max_events),
Nguyên nhân: Selective episode reset gives newly reset worlds a HELLO communication warmup of 600ms before motion.
Ảnh hưởng: Policies do not train from a completely cold initial radio network with no HELLO exchanges.
Giải pháp: Document warmup and separate cold-start network ablation if relevant.
Bằng chứng / provenance: _reset_with_device_mask step_v67_masked and no drift tests
SHA256 file: b6e59ab1409c630fc94382fdd7bd3e5377495c47c335614a9a5afa3c5d833c30

### C033 — PARTIAL_OBSERVATION (P2, POMDP_DESIGN)
Trạng thái: DOCUMENT. Code: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:285
Source code: "obs": ((params.envs, 6, 514 + (35 if params.obs_schema_v2 else 0)), wp.float32),
Nguyên nhân: Actor sees 549D locally pooled observation plus alive and compact3 local mask, critic has concatenated observed agents, not full oracle world state.
Ảnh hưởng: Sparse map summaries can slow learned policies but avoiding hidden truth reduces data leakage.
Giải pháp: Publish observation definition and actor vs critic dimension, verify no hidden target truth in actor.
Bằng chứng / provenance: actor input 553 per UAV and central critic3318, V161 training smoke
SHA256 file: b6e59ab1409c630fc94382fdd7bd3e5377495c47c335614a9a5afa3c5d833c30

### C034 — REPLAY_PHASE_BIAS (P1, TRAINING_STATISTICAL_RISK)
Trạng thái: OPEN. Code: scripts/gpu/v157_launch.py:164
Source code: p.add_argument("--replay-capacity",type=int,default=500000)
Nguyên nhân: E1024 with R500000 stores only 488.28125 synchronized vector steps, less than H1000.
Ảnh hưởng: Off-policy critic batches may over-represent recent episode phases and violate stationary coverage of the replay distribution.
Giải pháp: Monitor replay age and episode phase, compare capacity under same compute budget separately.
Bằng chứng / provenance: V161 CPU FP32 ~12.409GiB; V157 E1024 B2048 R500K
SHA256 file: bfd6cb0db5c646c7bbc6ed69a5c270d7e1d9cc5a57d8fa80a944611581b033e7

### C035 — HOST_MEMORY (P1, RESOURCE_CONFLICT)
Trạng thái: AVOID_WITH_VAST. Code: scripts/gpu/v157_launch.py:162
Source code: p.add_argument("--envs",type=int,default=1024)
Nguyên nhân: Local Ubuntu has ~7.5GiB RAM while replay R500k FP32 alone requires ~12.409GiB; Vast host31GiB total RAM and ~26GiB available.
Ảnh hưởng: Full local run can swap/OOM before any valid optimizer study.
Giải pháp: Use Vast 3060 host and preflight RAM/disk; keep replay CPU per recipe.
Bằng chứng / provenance: free -h on Ubuntu and Vast; V161 replay microbenchmark
SHA256 file: bfd6cb0db5c646c7bbc6ed69a5c270d7e1d9cc5a57d8fa80a944611581b033e7

### C036 — LONG_RUN_MARL (P1, NOT_YET_TESTED)
Trạng thái: OPEN. Code: scripts/gpu/run_v151_episode_rollout.py:293
Source code: metrics = {k: float(v) for k, v in learner.update(replay.sample(args.batch_size, target_device=args.learner_device)).items()}
Nguyên nhân: Only two real optimizer updates and 4 held-out test episodes each done, not a 2000-3000 episode pilot or 5-seed 20000 rollout.
Ảnh hưởng: No basis yet to claim stable return, MARL convergence, superior delivery or gradient health.
Giải pháp: Pilot both MATD3 and MASAC seed44 with equal budgets, forensic optimizer logs and heldout validation.
Bằng chứng / provenance: V165/V166 RTX3060 learner smoke PASS, historical P01 collapse different scenario
SHA256 file: f70afa2c1af8080813cf7dc22a43eb702a8119c54bba7d5dfe9ae237790deff2

### C037 — GRADIENT_REGULARIZATION (P2, ALGORITHM_DESIGN)
Trạng thái: WATCH_PILOT. Code: uav_network/algorithms/baselines/canonical_continuous.py:80
Source code: if hp.grad_clip_norm != 0.0:
Nguyên nhân: Canonical MATD3/MASAC intentionally uses MSE, ReLU, no LayerNorm or gradient clipping as textbook baseline.
Ảnh hưởng: Under narrow replay/masked exploration, tanh saturation or critic divergence can recur, not proven current bug.
Giải pháp: Do not edit canonical learner; log pre-tanh, action saturation, critic TD, alpha and gradients before new improvements.
Bằng chứng / provenance: Earlier P01 MATD3 saturation; V161/V166 small learner smoke
SHA256 file: b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135

### C038 — FULL_STATE_CHECKPOINT (P2, OPERATIONAL_LIMITATION)
Trạng thái: DOCUMENT. Code: scripts/gpu/v157_launch.py:66
Source code: "--checkpoint-interval","0",
Nguyên nhân: Official V157 launcher disables full optimizer RNG world and replay checkpoint due storage cost, retaining only model states.
Ảnh hưởng: If Vast stops unexpectedly, replay and optimization trajectory cannot resume exactly.
Giải pháp: For robust long run use a separately versioned full-state checkpoint policy with enough disk; otherwise restart and disclose.
Bằng chứng / provenance: V157 launch command checkpoint interval0
SHA256 file: bfd6cb0db5c646c7bbc6ed69a5c270d7e1d9cc5a57d8fa80a944611581b033e7

### C039 — GPU_OVERFLOW_GUARD (P2, API_USABILITY_RISK)
Trạng thái: OFFICIAL_RUNNER_GUARDS. Code: scripts/gpu/run_v149_audited_rollout.py:273
Source code: require_no_warp_overflow(world, i + 1)
Nguyên nhân: Direct Warp V80 step calls MAC engine with check_host_guards False for throughput; official training runner checks sticky overflow prior to reset.
Ảnh hưởng: Ad hoc code using V80 without world.guard may ignore exception flags on some worlds.
Giải pháp: Enforce per-step overflow and failed state monitoring in every custom test; preserve runner check.
Bằng chứng / provenance: GPU event overflow sticky V112 tests and E4096 endurance
SHA256 file: 8235dd47db5c4a1bc157be2ae0bbca414a5d7792592c278b4479d0876c63da22

### C040 — CUDA_STREAM_ORDER (P2, PREVIOUS_BUG_FIXED)
Trạng thái: REGRESSION_GATED. Code: scripts/gpu/episode_metrics_v87.py:208
Source code: with wp.ScopedStream(_init_stream):
Nguyên nhân: V162 fixed potential heldout Torch/Warp CUDA-stream initialization ordering risk.
Ảnh hưởng: Refactoring stream scopes can reintroduce nondeterministic behavior in validation.
Giải pháp: Retain scoped stream around world init and step, smoke test with nondefault Torch stream.
Bằng chứng / provenance: V162/V165/V166 four heldout episodes each and two optimizer updates
SHA256 file: dad21292592aee2fc7622d752bf431685b74612beda007b12279deedbcdf5e73

### C041 — PACKET_GPU_CPU_PARITY (P2, COVERAGE_GAP)
Trạng thái: OPEN_EXTENDED_TEST. Code: scripts/gpu/v165_capture_ablation_actual_warp_probe.py:40
Source code: ap.add_argument("--enable-strongest-capture",action="store_true",default=False,
Nguyên nhân: Eight controlled packet traces match CPU and RTX3060, but not exhaustive temporal overlap/mobile traffic and all topo combinations.
Ảnh hưởng: Cannot claim full bit-exact equality for all physical and MAC event executions.
Giải pháp: Expand randomized multi-seed frame overlap and hidden terminal tests with a fixed provenance archive.
Bằng chứng / provenance: V165 8/8 full-trace CPU/GPU match; V166 V112 stress three modes
SHA256 file: 3c7671590d1f0a8e9b6798fafea583c246860f13d8bd8bcd84cb5e8e32f085ea

### C042 — SCIENTIFIC_NOVELTY (P1, PAPER_POSITIONING_RISK)
Trạng thái: OPEN. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:55
Source code: belief_inference_mode: dempster_shafer
Nguyên nhân: Zhang 2024 already uses cooperative DS belief search; Electronics 2026 already studies AoI+DS over communication constraints.
Ảnh hưởng: Combining existing pieces alone may not demonstrate a novel contribution in Q1-review.
Giải pháp: Define a falsifiable network-aware control or fidelity tradeoff question and show statistically powered ablations.
Bằng chứng / provenance: IEEE T-IV 2024, Electronics2026; journal quartile must be checked by year
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C043 — UPSTREAM_VERSION (P2, PROVENANCE_GAP)
Trạng thái: PINNED. Code: upstream/pyproject.toml:7
Source code: version = "2.0.0"
Nguyên nhân: Pinned actual upstream implementation is UavNetSim v2.0.0 but some referenced academic text describes UavNetSim-v1.
Ảnh hưởng: Paper results for v1 cannot be assumed byte-identical with v2 source.
Giải pháp: Cite both source commit and publication separately, include upstream source snapshot.
Bằng chứng / provenance: Original Git c2703f24eb58cdb557a5f67ded5c7b0368a964ed
SHA256 file: 72e9eecf097d76eda3ffab4a1b39234008d957709a80a9aaf492a0411bd77388

### C044 — NOISE_NUMERIC (P2, NUMERIC_PRECISION_DIFFERENCE)
Trạng thái: NO_CHANGE. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:36
Source code: mac_noise_power_w: 4.38957709293155e-13
Nguyên nhân: Pinned upstream noise formula evaluates 4.3895770929315463e-13W vs frozen YAML 4.38957709293155e-13W.
Ảnh hưởng: Near-zero relative error ~8e-16, but not float64 bit-exact; calling it exact bit match is incorrect.
Giải pháp: Use tolerance matching and document value provenance, do not edit frozen YAML.
Bằng chứng / provenance: V162 direct original source numeric comparison
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

### C045 — SYNTHETIC_WORLD (P2, SCIENTIFIC_GENERALIZATION_GAP)
Trạng thái: OPEN. Code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:38
Source code: enable_3d_sensing_occlusion: true
Nguyên nhân: 3D synthetic cylindrical building occlusion with fixed targets omits variable weather, clutter, terrain elevation and hardware localization errors.
Ảnh hưởng: Simulation conclusions not transferable to operational disaster site without more evidence.
Giải pháp: Keep synthetic-scenario qualification and add map shift/noise ablations later.
Bằng chứng / provenance: Canonical scenario source and V165 scientific report
SHA256 file: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530

## Câu kết luận khoa học dùng được trong báo cáo

Các engineering gates hiện tại chứng minh bộ mã đã vượt qua những input thử, không cho phép suy ra không có bug trên mọi trạng thái. Mạng Warp là 7-state IEEE802.11b DCF surrogate lấy hằng số từ UavNetSim gốc, không phải bản port event-exact SimPy. Tag frozen V157 bảo toàn, strongest-capture ON là ablation riêng.

Nguồn: UavNetSim original https://github.com/Zihao-Felix-Zhou/UavNetSim ; Zhang 2024 IEEE T-IV https://ieeexplore.ieee.org/document/10388472 ; Zeng 2019 IEEE TWC DOI 10.1109/TWC.2019.2902559 ; Daneshgaran capture IEEE TWC 2008 ; Electronics 2026 https://www.mdpi.com/2079-9292/15/9/1875 ; IETF RFC1812, RFC8200. Q1 và CORE A* phải kiểm theo danh mục/năm chứ không tự gán.
