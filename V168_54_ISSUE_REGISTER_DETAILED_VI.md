# V168: Sổ nguyên nhân gốc toàn diện 54 mục có mã nguồn thực tế

54 mục = 45 mục kế thừa V166 + 6 lỗi V167 + 3 vấn đề V168; có chồng lấn nội dung, không phải 54 bug độc lập hiện tại.

V167 chạy 38 test mục tiêu PASS nhưng full repository 1004 PASS 4 FAIL; V168 2 full suites 1023 PASS 0 FAIL 34 SKIP 203 subtests.

## Mục lục 54 mã lỗi/giới hạn

| ID | Severity | Layer | Status | Source line |
|---|---|---|---|---|
| C001 | P1 | PHY_CONFIG | FIXED_AND_EXTENDED_V168 | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:102 |
| C002 | P2 | SAFETY_CONFIG | FIXED_AND_EXTENDED_V168 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:22 |
| C003 | P1 | LEARNER_PROVENANCE | FIXED_AND_EXTENDED_V168 | scripts/gpu/v157_launch.py:23 |
| C004 | P2 | LOWLEVEL_RUNTIME | OFFICIAL_WRAPPER_MITIGATES | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:239 |
| C005 | P2 | ENTRYPOINT_PROVENANCE | OFFICIAL_WRAPPER_MITIGATES | scripts/gpu/v155_cli/v151.py:10 |
| C006 | P2 | MAP | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:14 |
| C007 | P2 | TARGET_LAYOUT | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:21 |
| C008 | P2 | MOTION_2D | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:15 |
| C009 | P1 | SENSOR_DETECTION | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:22 |
| C010 | P2 | SENSOR_FOV | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:302 |
| C011 | P1 | DS_REVISITS | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:30 |
| C012 | P1 | DS_FUSION | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:28 |
| C013 | P2 | DS_INTEGER | COVERED_H1000 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:333 |
| C014 | P2 | COVERAGE_REWARD | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:409 |
| C015 | P2 | TP_REWARD | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:423 |
| C016 | P2 | FP_REWARD | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:431 |
| C017 | P1 | ENERGY_REWARD | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:47 |
| C018 | P1 | SAFETY_PROOF | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:210 |
| C019 | P2 | BRAKING_WARNING | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:18 |
| C020 | P1 | AIRFRAME_POWER | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470 |
| C021 | P2 | RADIO_ENERGY | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:473 |
| C022 | P1 | UPSTREAM_PHY | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:30 |
| C023 | P1 | CAPTURE_EFFECT | ABLATION_V165_AVAILABLE | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:183 |
| C024 | P2 | CAPTURE_TIMING | OPEN | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:177 |
| C025 | P2 | CW_BACKOFF | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:34 |
| C026 | P2 | PACKET_QUEUE_CAP | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:29 |
| C027 | P1 | WIRE_PACKET_AIRTIME | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:126 |
| C028 | P2 | UPSTREAM_HOP_TTL | NO_WARP_COPY | upstream/mac/csma_ca.py:116 |
| C029 | P1 | GCS_ROUTING | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:197 |
| C030 | P1 | MOTION_RADIO_COUPLING | OPEN | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54 |
| C031 | P2 | FIXED_COMM_POLICY | DOCUMENT | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:11 |
| C032 | P2 | EPISODE_NETWORK_RESET | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:350 |
| C033 | P2 | PARTIAL_OBSERVATION | DOCUMENT | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:302 |
| C034 | P1 | REPLAY_PHASE_BIAS | OPEN | scripts/gpu/v157_launch.py:171 |
| C035 | P1 | HOST_MEMORY | AVOID_WITH_VAST | scripts/gpu/v157_launch.py:169 |
| C036 | P1 | LONG_RUN_MARL | OPEN | scripts/gpu/run_v151_episode_rollout.py:291 |
| C037 | P2 | GRADIENT_REGULARIZATION | WATCH_PILOT | uav_network/algorithms/baselines/canonical_continuous.py:80 |
| C038 | P2 | FULL_STATE_CHECKPOINT | DOCUMENT | scripts/gpu/v157_launch.py:73 |
| C039 | P2 | GPU_OVERFLOW_GUARD | OFFICIAL_RUNNER_GUARDS | scripts/gpu/run_v149_audited_rollout.py:273 |
| C040 | P2 | CUDA_STREAM_ORDER | REGRESSION_GATED | scripts/gpu/episode_metrics_v87.py:208 |
| C041 | P2 | PACKET_GPU_CPU_PARITY | OPEN_EXTENDED_TEST | scripts/gpu/v165_capture_ablation_actual_warp_probe.py:40 |
| C042 | P1 | SCIENTIFIC_NOVELTY | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:55 |
| C043 | P2 | UPSTREAM_VERSION | PINNED | upstream/pyproject.toml:7 |
| C044 | P2 | NOISE_NUMERIC | NO_CHANGE | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:36 |
| C045 | P2 | SYNTHETIC_WORLD | OPEN | research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:38 |
| N001 | P1 | PARAM_VALIDATION_FAIL_OPEN | FIXED_V168 | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:80 |
| N002 | P1 | GPU_OVERFLOW_GUARD_HELDOUT | FIXED_V168 | scripts/gpu/episode_metrics_v87.py:222 |
| N003 | P1 | PROVENANCE_AND_MASK_PARITY | FIXED_V168 | scripts/gpu/v157_launch.py:25 |
| N004 | P1 | CUDA_STREAM_ORDER_TRAIN_INIT | FIXED_V168 | scripts/gpu/run_v151_episode_rollout.py:95 |
| N005 | P2 | CLI_UX_AND_DRYRUN_HYGIENE | FIXED_V168 | scripts/gpu/v155_cli/v151.py:115 |
| N006 | P2 | GPU_VRAM_PEAK_AND_CPU_TEST_GUARD | FIXED_V168 | scripts/gpu/run_v151_episode_rollout.py:443 |
| N007 | P1 | NUMERIC_SEED_RF | FIXED_V168 | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:80 |
| N008 | P2 | 500_LINE_POLICY | FIXED_V168 | scripts/gpu/run_v151_episode_rollout.py:21 |
| N009 | P1 | STALE_MANIFEST | FIXED_V168 | scripts/maintenance/verify_source_manifests.py:19 |

## Gốc lỗi - ảnh hưởng - giải pháp - bằng chứng

### C001 / PHY_CONFIG / P1
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:102; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: for name in ("cca_threshold_dbm", "snr_threshold_db"):
Status: FIXED_AND_EXTENDED_V168; Classification: CONFIRMED_CODE_BUG
Nguyên nhân: Old validate did not reject NaN or infinity for carrier sense dBm and SINR dB thresholds.
Ảnh hưởng: NaN could invalidate comparisons inside PHY and MAC kernels yet run was accepted.
Giải pháp: Reject nonfinite CCA and SINR dB; keep finite negative dB valid.
Bằng chứng: prepatch/config_override_repro.json; prepatch/v166_rf_validation_expected_fail.log; focused 14 PASS

### C002 / SAFETY_CONFIG / P2
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:22; SHA256: 433a1c5c88e4cc5c2baa6cef0bd1ffc8e3585db6f3cdade611d1e16723f3e444
Current code: if type(self.strict_braking_terminate) is not bool:
Status: FIXED_AND_EXTENDED_V168; Classification: CONFIRMED_CODE_BUG
Nguyên nhân: Original boolean parameter had no type check; string false is truthy and int conversion may fail.
Ảnh hưởng: Unsafe divergence between intended and actual safety termination mode.
Giải pháp: Enforce exact bool at construction before kernels.
Bằng chứng: prepatch/v166_rf_validation_expected_fail.log; postpatch 14 PASS

### C003 / LEARNER_PROVENANCE / P1
Source: scripts/gpu/v157_launch.py:23; SHA256: 67fa00e2eeff7232da871c420b7b6ce19b96a6e52ec00fc879d02f207a2406e0
Current code: EXPECTED_V147="6a99bcb8fcccd12b124fc9d3c18c69ac906cd4891de5ded28232dab82b778e6a"
Status: FIXED_AND_EXTENDED_V168; Classification: CONFIRMED_CODE_BUG
Nguyên nhân: Official V157 preflight pinned canonical file but training dispatches masked V147 MATD3 and V149 MASAC.
Ảnh hưởng: Actual learner implementation could drift without changing frozen canonical SHA.
Giải pháp: Pin both actually executed variants and fail closed before training; no algorithm edits.
Bằng chứng: prepatch/v166_masked_pin_expected_fail.log; tests/test_v166_learner_source_pin.py; focused 18 PASS

### C004 / LOWLEVEL_RUNTIME / P2
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:239; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: kwargs.update(overrides)
Status: OFFICIAL_WRAPPER_MITIGATES; Classification: REPRODUCED_MISUSE_RISK
Nguyên nhân: Lowlevel from_yaml accepts runtime overrides after loading a byte-identical frozen YAML.
Ảnh hưởng: Direct custom runs may use horizon99 peer TRUE or safety distance1m yet label V157 hash.
Giải pháp: Use official v157_launch and v156_step_contract for frozen runs; record actual serialized params.
Bằng chứng: prepatch/config_override_repro.json; scripts/gpu/v156_step_contract.py

### C005 / ENTRYPOINT_PROVENANCE / P2
Source: scripts/gpu/v155_cli/v151.py:10; SHA256: 3bd6d1c547407979d46591ed0c7465b117a67b53154943a5230fa1d3da8dca8d
Current code: parser.add_argument("--scenario", type=Path, default=ROOT / "research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml")
Status: OFFICIAL_WRAPPER_MITIGATES; Classification: REPRODUCED_MISUSE_RISK
Nguyên nhân: Underlying general runner defaults to V103 900-step scenario; official V157 wrapper explicitly passes V157.
Ảnh hưởng: Calling underlying runner directly can train a different benchmark inadvertently.
Giải pháp: Document official entrypoint and audit YAML SHA and episode steps on each launch.
Bằng chứng: source v155_cli/v151.py and v157_launch.py; V157 step tests

### C006 / MAP / P2
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:14; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: map_size_m: 1000.0
Status: DOCUMENT; Classification: SCIENTIFIC_DESIGN_CHOICE
Nguyên nhân: Single synthetic square one-square-kilometer terrain with scaled canonical obstacles rather than measured terrain.
Ảnh hưởng: Cannot claim tested coverage on all disaster environments, maps or geometries.
Giải pháp: Define canonical scenario and run terrain-size and obstacle-density OOD ablations later.
Bằng chứng: YAML; scale_canonical_geometry; map reset tests

### C007 / TARGET_LAYOUT / P2
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:21; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: num_targets: 15
Status: DOCUMENT; Classification: SCIENTIFIC_DESIGN_CHOICE
Nguyên nhân: Static 15 targets with zero mandatory minimum separation or GCS exclusion in active scenario.
Ảnh hưởng: Clustering and edge cases may differ from representative search distributions.
Giải pháp: Report target placement RNG and compare clustered and sparse targets in new scenario versions.
Bằng chứng: YAML num_targets 15; fixed original spawn implementation

### C008 / MOTION_2D / P2
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:15; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: uav_alt_m: 50.0
Status: DOCUMENT; Classification: SCIENTIFIC_DESIGN_CHOICE
Nguyên nhân: Altitude fixed at 50m and movement learned only in two XY action dimensions.
Ảnh hưởng: Not full 3D flight or adjustable-altitude adaptive sensing despite 3D occlusion.
Giải pháp: Call it fixed-altitude 2.5D search model; reserve altitude action for later different scenario.
Bằng chứng: YAML; mission_v80.py action shape

### C009 / SENSOR_DETECTION / P1
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:22; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: pd: 0.85
Status: OPEN; Classification: SCIENTIFIC_CALIBRATION_GAP
Nguyên nhân: Detection and false-alarm probabilities fixed to 0.85 and 0.03 without a measured UAV camera ROC.
Ảnh hưởng: DS confirmation and policy reward sensitive to sensor error assumptions.
Giải pháp: Use ROC calibration or multi-Pd/Pf sensitivity and reliability curves.
Bằng chứng: YAML pd/pf; mission_v79_kernels.py per-cell Bernoulli RNG

### C010 / SENSOR_FOV / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:302; SHA256: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e
Current code: if ddx * ddx + ddy * ddy > 2500.0:
Status: OPEN; Classification: SCIENTIFIC_CALIBRATION_GAP
Nguyên nhân: Visible cell centers within fixed radius50m and 3x3 neighborhood; synthetic cylinder occlusion.
Ảnh hưởng: Sensing quality may vary with camera optics height position and footprint rasterization.
Giải pháp: Ablate continuous/ray-traced footprint and edge-of-FOV targets; preserve baseline.
Bằng chứng: mission_v79_kernels.py sensing; V89 sensor statistics

### C011 / DS_REVISITS / P1
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:30; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: static_evidence_mode: raw_u16_count
Status: OPEN; Classification: SCIENTIFIC_CORRELATION_GAP
Nguyên nhân: Repeated one-second observations accumulate raw evidence for static cells; correlated sensor errors not explicitly modeled.
Ảnh hưởng: Repeated hovering over a target can become artificially overconfident.
Giải pháp: Ablate cooldown or effective sample size, calibrate confusion curve against known truth.
Bằng chứng: mission_v79_kernels.py positive/negative counter increments; sensor_revisit_cooldown default0

### C012 / DS_FUSION / P1
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:28; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: ds_fusion_mode: sum
Status: OPEN; Classification: SCIENTIFIC_CORRELATION_GAP
Nguyên nhân: Six origins contribute evidence counts to common fused DS map; cross-UAV observation errors may be correlated.
Ảnh hưởng: Fusing correlated sources by addition can overstate confidence and amplify false alarms.
Giải pháp: Report dependence assumption and compare cautious/discounted fusion on separate branch.
Bằng chứng: mission_v79_kernels.py _fuse_uq88_v79 provenance loop

### C013 / DS_INTEGER / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:333; SHA256: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e
Current code: np_v = wp.min(65535, np_v + 1)
Status: COVERED_H1000; Classification: LIMITATION
Nguyên nhân: Raw uint16 count saturates at65535; generation in int16; H1000 bounded safely under saturation with one sample per UAV per cell each step.
Ảnh hưởng: Changing to much longer horizon or sampling frequency risks overflow/saturation semantics.
Giải pháp: Keep H1000; require explicit extended horizon bound tests before modification.
Bằng chứng: V79 validation H1999 max and u16 count clamp

### C014 / COVERAGE_REWARD / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:409; SHA256: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e
Current code: if explore_mode == 2:
Status: DOCUMENT; Classification: SCIENTIFIC_OBJECTIVE_CHOICE
Nguyên nhân: First-visit coverage reward is local team exploration, separate from received data at GCS.
Ảnh hưởng: Optimizing coverage alone may fail to maximize end-to-end delivery.
Giải pháp: Report delivery unique target and AoI alongside coverage and return; Pareto studies later.
Bằng chứng: reward_components per-step and first_visit mode YAML

### C015 / TP_REWARD / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:423; SHA256: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e
Current code: if tp[e, cid] == wp.uint8(0):
Status: DOCUMENT; Classification: SCIENTIFIC_OBJECTIVE_CHOICE
Nguyên nhân: True-confirmation reward latched once ever; terminal success requires active confirmation which can subsequently drop.
Ảnh hưởng: Reward and terminal confidence can differ after later contradictory sensor evidence.
Giải pháp: Explain ever-confirmed reward and current-active terminal criteria; log TP confidence drop counts.
Bằng chứng: gcs_tp and gcs_tp_active and gcs_tp_drops ledger

### C016 / FP_REWARD / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:431; SHA256: 519163f46f2513cdf336bc53832ab1de191ba44f2b40852d73e9606cc783586e
Current code: if fp_ever[e, cid] == wp.uint8(0):
Status: DOCUMENT; Classification: SCIENTIFIC_OBJECTIVE_CHOICE
Nguyên nhân: False-positive first penalty once-ever plus active hold penalty, unlike per-new-event FP losses.
Ảnh hưởng: Repeated transient false positives can have uneven credit penalty.
Giải pháp: Explain FP-ever and FP-active metrics and weight sensitivity.
Bằng chứng: reward FP latch and hold penalty

### C017 / ENERGY_REWARD / P1
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:47; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: lambda_b: 0.0
Status: DOCUMENT; Classification: SCIENTIFIC_OBJECTIVE_CHOICE
Nguyên nhân: Energy affects actual battery and termination but explicit airtime energy penalty lambda_b is zero and w_p2p zero.
Ảnh hưởng: Network energy not actively optimized through direct reward; action controls movement XY only.
Giải pháp: State task as search delivery constrained by energy rather than jointly optimized radio energy.
Bằng chứng: V157 YAML and mission_v79_kernels.py reward ledger

### C018 / SAFETY_PROOF / P1
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:210; SHA256: 68c0b4eb346e1bcd539d831e2418488c7c78a35222c22a0be05d320bd0428c92
Current code: """Zero-allocation 66-candidate acceleration-disk projection (CPU shield parity)."""
Status: OPEN; Classification: FORMAL_PROOF_GAP
Nguyên nhân: 66 finite candidates plus coordinate-descent and short backup rollout approximate safe feasible trajectories, not joint reachability theorem.
Ảnh hưởng: Dense collisions or hostile commands may cause emergency terminal failures.
Giải pháp: Keep fail-closed detector, report finite scenario stress and no formal CBF claim.
Bằng chứng: V112 three adverse GPU modes plus V166 1024x1000 results

### C019 / BRAKING_WARNING / P2
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:18; SHA256: 433a1c5c88e4cc5c2baa6cef0bd1ffc8e3585db6f3cdade611d1e16723f3e444
Current code: strict_braking_terminate: bool = False  # False = CPU trajectory_safety_violations parity
Status: DOCUMENT; Classification: INTENDED_BASELINE_MODE
Nguyên nhân: Physical swept collision terminates but prospective conservative braking warning does not by default.
Ảnh hưởng: Stopping-distance warning may occur without episode termination; avoid strict-safety mislabeling.
Giải pháp: Report warning bit8 independently and ablate strict flag as new condition.
Bằng chứng: shield _move_v80 physical versus braking flags

### C020 / AIRFRAME_POWER / P1
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470; SHA256: 68c0b4eb346e1bcd539d831e2418488c7c78a35222c22a0be05d320bd0428c92
Current code: p_blade = 79.86 * (1.0 + 3.0 * v * v / 14400.0)
Status: OPEN; Classification: SCIENTIFIC_CALIBRATION_GAP
Nguyên nhân: Zeng rotary-wing energy formula with fixed parameters is an analytic reference, not a calibrated measured aircraft.
Ảnh hưởng: Real endurance and energy tradeoffs may deviate on different UAV airframes.
Giải pháp: Report reference power parameters and validate using actual rotor and battery measurements.
Bằng chứng: _move_v80 p_blade p_ind p_par and YAML e_max_j 180000

### C021 / RADIO_ENERGY / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:473; SHA256: 68c0b4eb346e1bcd539d831e2418488c7c78a35222c22a0be05d320bd0428c92
Current code: air_s = wp.float32(net.tx_airtime[e, u]) / 1.0e6
Status: OPEN; Classification: SCIENTIFIC_CALIBRATION_GAP
Nguyên nhân: RF DC energy computed from TX airtime and simplified PA draw, without calibrated RX or baseband power.
Ảnh hưởng: High-RX or MAC contention may cost more energy than model indicates.
Giải pháp: Add optional RX/idle-circuit energy sensitivity in separate version.
Bằng chứng: net.tx_airtime and energy conservation tests

### C022 / UPSTREAM_PHY / P1
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:30; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: obstacle_model: str = "multi_obstacle"
Status: DOCUMENT; Classification: UPSTREAM_MODEL_MISMATCH
Nguyên nhân: Warp uses parametric free-space and per-building attenuation vs upstream original A2A terrain and optional Sionna RT channel.
Ảnh hưởng: Coverage and packet delivery differ by propagation assumptions.
Giải pháp: Call Warp an UavNetSim-parameterized PHY surrogate, not full code port; compare NLOS exponent.
Bằng chứng: actual pinned upstream phy/channel.py and phy/a2a.py

### C023 / CAPTURE_EFFECT / P1
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:183; SHA256: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9
Current code: if dims.enable_strongest_capture != 0 and old_same_slot and p_rx > s.rx_sig[e, rx]:
Status: ABLATION_V165_AVAILABLE; Classification: UPSTREAM_PACKET_EVENT_MISMATCH
Nguyên nhân: Warp capture OFF retains first-locked sender; original upstream evaluates per-packet SINR and stronger near sender may decode.
Ảnh hưởng: For simultaneous near-far transmission, upstream receives DATA and ACK while Warp baseline can drop both.
Giải pháp: Keep OFF frozen; V165 opt-in same-slot strongest SINR capture ON for sensitivity only.
Bằng chứng: V165 8 CPU/CUDA packet cases; original SimPy ACK392 microseconds

### C024 / CAPTURE_TIMING / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:177; SHA256: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9
Current code: # Do NOT allow a late-arriving frame to preempt the receiver:
Status: OPEN; Classification: LIMITED_CAPTURE_MODEL
Nguyên nhân: Opt-in V165 only captures transmitters starting in same DCF slot; no late preamble capture or full partial-overlap SINR.
Ảnh hưởng: Capture ON still not exact original SimPy event parity.
Giải pháp: Test offset starts and packet-end overlap on a separately instrumented PHY.
Bằng chứng: original upstream phy/channel.py overlap fraction; V165 limited kernel condition

### C025 / CW_BACKOFF / P2
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:34; SHA256: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9
Current code: span = (cw + 1) if dims.cw_inclusive_upper != 0 else wp.max(1, cw)
Status: DOCUMENT; Classification: UPSTREAM_PACKET_EVENT_MISMATCH
Nguyên nhân: Warp default CW uses inclusive 0..CW, upstream uses randint(0,CW-1).
Ảnh hưởng: Different backoff distribution changes MAC collision and latency.
Giải pháp: Control CW sampling explicitly in matched probes; keep locked frozen CW policy.
Bằng chứng: V163 real SimPy vs Warp test and MAC source

### C026 / PACKET_QUEUE_CAP / P2
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:29; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: queue_capacity: int = 64
Status: DOCUMENT; Classification: UPSTREAM_MODEL_MISMATCH
Nguyên nhân: Warp queue max64 selected for bounded GPU memory, upstream 200 capacity.
Ảnh hưởng: Queue drop probability differs under load and biased by offered traffic.
Giải pháp: Measure occupancy and compare q_cap32/64/127 on separate scenario branch.
Bằng chứng: _qpush_v67 cap check and stats_drop

### C027 / WIRE_PACKET_AIRTIME / P1
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:126; SHA256: 0dd1bbbcdb95da92e30a01da143a1f9a727865d95ce116639a179c9ce3017608
Current code: dur = (HELLO_V89_TX_US if dims.enable_peer_telemetry != 0 else 360) if is_hello == 1 else (360 if int(s.q_type[e, tx, slot]) == PKT_E2E_ACK else (280 + 32 * int(s.q_entries[e, tx, slot])))
Status: DOCUMENT; Classification: UPSTREAM_MODEL_MISMATCH
Nguyên nhân: Warp data packet uses compact DS-specific 280+32 microseconds per entry vs upstream 1024byte DATA 8656bits at2Mbps =4328 microseconds.
Ảnh hưởng: Network utilization delay collision and PA energy differ materially between models.
Giải pháp: Quantify effective bytes and airtime, ablate equal payload service time later, keep baseline.
Bằng chứng: upstream entities/packet.py and V162 corrected 4.328 millisecond unit

### C028 / UPSTREAM_HOP_TTL / P2
Source: upstream/mac/csma_ca.py:116; SHA256: 89bfcd382466043cbb460011e16c3c3168c89dc7a8263bcf74cde29cb07910c6
Current code: pkd.increase_ttl()
Status: NO_WARP_COPY; Classification: UPSTREAM_IMPLEMENTATION_QUIRK
Nguyên nhân: Original SimPy increments internal Packet.__ttl per MAC retransmission; receiver threshold is n_drones+1.
Ảnh hưởng: For original 2 radio ACK-loss, 3 of5 DATA receive attempts TTL-dropped, 6-7 nodes one-hop none; multi-hop unknown.
Giải pháp: Keep Warp MAC retry and hop count separated; describe upstream implementation without absolute conformance claim.
Bằng chứng: V165 direct original SimPy 2,3,4,6,7,8 node TTL matrix

### C029 / GCS_ROUTING / P1
Source: research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:197; SHA256: 59d7357022b2fb9820c4d8d2f5eb5f9d5e3114ab4222e10e366d1fdc4169f1a9
Current code: def _handle_hello_v67(s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, tx: int):
Status: DOCUMENT; Classification: UPSTREAM_MODEL_MISMATCH
Nguyên nhân: Warp uses HELLO local distance vectors with path masks and expirations, not same routing timers or decisions as original upstream Greedy/DSDV.
Ảnh hưởng: End-to-end GCS latency/route and looping differs even at equal RF.
Giải pháp: Use HELLO/DV surrogate label; compare identical static multi-hop paths under matched load.
Bằng chứng: HELLO kernel and upstream routing source

### C030 / MOTION_RADIO_COUPLING / P1
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54; SHA256: 433a1c5c88e4cc5c2baa6cef0bd1ffc8e3585db6f3cdade611d1e16723f3e444
Current code: n.step(
Status: OPEN; Classification: TIME_DISCRETIZATION_MODEL
Nguyên nhân: MAC simulates full 1second event interval using preceding channel gains, then UAV position update and PHY gain refresh.
Ảnh hưởng: A UAV at15m/s can change line-of-sight within a 1second MAC batch; sub-second PHY mobility not represented.
Giải pháp: Document quasi-static-in-step RF, compare 100ms substep ablation with new scenario version.
Bằng chứng: mission_v80.step order: MAC, shield move, PHY update

### C031 / FIXED_COMM_POLICY / P2
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:11; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: enable_peer_dissemination: false
Status: DOCUMENT; Classification: INTENDED_BASELINE_MODE
Nguyên nhân: PEER semantic data dissemination disabled; fixed GCS policy and routing HELLO still operate; no learned relay/next-hop/TX power.
Ảnh hưởng: Cannot claim the baseline learns communication/routing controls despite modelling network.
Giải pháp: Describe network-aware XY mobility under fixed transmissions; reserve new actions for Phase3.
Bằng chứng: V157 YAML tx_power fixed0.1; compact3 heuristic not learned

### C032 / EPISODE_NETWORK_RESET / P2
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:350; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: n.state, n.dims, done_wp, 600_000, int(self.params.max_events),
Status: DOCUMENT; Classification: INTENDED_RESET_DESIGN
Nguyên nhân: Selective episode reset gives newly reset worlds a HELLO communication warmup of 600ms before motion.
Ảnh hưởng: Policies do not train from a completely cold initial radio network with no HELLO exchanges.
Giải pháp: Document warmup and separate cold-start network ablation if relevant.
Bằng chứng: _reset_with_device_mask step_v67_masked and no drift tests

### C033 / PARTIAL_OBSERVATION / P2
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:302; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: "obs": ((params.envs, 6, 514 + (35 if params.obs_schema_v2 else 0)), wp.float32),
Status: DOCUMENT; Classification: POMDP_DESIGN
Nguyên nhân: Actor sees 549D locally pooled observation plus alive and compact3 local mask, critic has concatenated observed agents, not full oracle world state.
Ảnh hưởng: Sparse map summaries can slow learned policies but avoiding hidden truth reduces data leakage.
Giải pháp: Publish observation definition and actor vs critic dimension, verify no hidden target truth in actor.
Bằng chứng: actor input 553 per UAV and central critic3318, V161 training smoke

### C034 / REPLAY_PHASE_BIAS / P1
Source: scripts/gpu/v157_launch.py:171; SHA256: 67fa00e2eeff7232da871c420b7b6ce19b96a6e52ec00fc879d02f207a2406e0
Current code: p.add_argument("--replay-capacity",type=int,default=500000)
Status: OPEN; Classification: TRAINING_STATISTICAL_RISK
Nguyên nhân: E1024 with R500000 stores only 488.28125 synchronized vector steps, less than H1000.
Ảnh hưởng: Off-policy critic batches may over-represent recent episode phases and violate stationary coverage of the replay distribution.
Giải pháp: Monitor replay age and episode phase, compare capacity under same compute budget separately.
Bằng chứng: V161 CPU FP32 ~12.409GiB; V157 E1024 B2048 R500K

### C035 / HOST_MEMORY / P1
Source: scripts/gpu/v157_launch.py:169; SHA256: 67fa00e2eeff7232da871c420b7b6ce19b96a6e52ec00fc879d02f207a2406e0
Current code: p.add_argument("--envs",type=int,default=1024)
Status: AVOID_WITH_VAST; Classification: RESOURCE_CONFLICT
Nguyên nhân: Local Ubuntu has ~7.5GiB RAM while replay R500k FP32 alone requires ~12.409GiB; Vast host31GiB total RAM and ~26GiB available.
Ảnh hưởng: Full local run can swap/OOM before any valid optimizer study.
Giải pháp: Use Vast 3060 host and preflight RAM/disk; keep replay CPU per recipe.
Bằng chứng: free -h on Ubuntu and Vast; V161 replay microbenchmark

### C036 / LONG_RUN_MARL / P1
Source: scripts/gpu/run_v151_episode_rollout.py:291; SHA256: 88d74098dcc0a21404ed14453b26f825327a7379d90f99ffc75803fcf5b8f544
Current code: metrics = {k: float(v) for k, v in learner.update(replay.sample(args.batch_size, target_device=args.learner_device)).items()}
Status: OPEN; Classification: NOT_YET_TESTED
Nguyên nhân: Only two real optimizer updates and 4 held-out test episodes each done, not a 2000-3000 episode pilot or 5-seed 20000 rollout.
Ảnh hưởng: No basis yet to claim stable return, MARL convergence, superior delivery or gradient health.
Giải pháp: Pilot both MATD3 and MASAC seed44 with equal budgets, forensic optimizer logs and heldout validation.
Bằng chứng: V165/V166 RTX3060 learner smoke PASS, historical P01 collapse different scenario

### C037 / GRADIENT_REGULARIZATION / P2
Source: uav_network/algorithms/baselines/canonical_continuous.py:80; SHA256: b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135
Current code: if hp.grad_clip_norm != 0.0:
Status: WATCH_PILOT; Classification: ALGORITHM_DESIGN
Nguyên nhân: Canonical MATD3/MASAC intentionally uses MSE, ReLU, no LayerNorm or gradient clipping as textbook baseline.
Ảnh hưởng: Under narrow replay/masked exploration, tanh saturation or critic divergence can recur, not proven current bug.
Giải pháp: Do not edit canonical learner; log pre-tanh, action saturation, critic TD, alpha and gradients before new improvements.
Bằng chứng: Earlier P01 MATD3 saturation; V161/V166 small learner smoke

### C038 / FULL_STATE_CHECKPOINT / P2
Source: scripts/gpu/v157_launch.py:73; SHA256: 67fa00e2eeff7232da871c420b7b6ce19b96a6e52ec00fc879d02f207a2406e0
Current code: "--checkpoint-interval","0",
Status: DOCUMENT; Classification: OPERATIONAL_LIMITATION
Nguyên nhân: Official V157 launcher disables full optimizer RNG world and replay checkpoint due storage cost, retaining only model states.
Ảnh hưởng: If Vast stops unexpectedly, replay and optimization trajectory cannot resume exactly.
Giải pháp: For robust long run use a separately versioned full-state checkpoint policy with enough disk; otherwise restart and disclose.
Bằng chứng: V157 launch command checkpoint interval0

### C039 / GPU_OVERFLOW_GUARD / P2
Source: scripts/gpu/run_v149_audited_rollout.py:273; SHA256: 8235dd47db5c4a1bc157be2ae0bbca414a5d7792592c278b4479d0876c63da22
Current code: require_no_warp_overflow(world, i + 1)
Status: OFFICIAL_RUNNER_GUARDS; Classification: API_USABILITY_RISK
Nguyên nhân: Direct Warp V80 step calls MAC engine with check_host_guards False for throughput; official training runner checks sticky overflow prior to reset.
Ảnh hưởng: Ad hoc code using V80 without world.guard may ignore exception flags on some worlds.
Giải pháp: Enforce per-step overflow and failed state monitoring in every custom test; preserve runner check.
Bằng chứng: GPU event overflow sticky V112 tests and E4096 endurance

### C040 / CUDA_STREAM_ORDER / P2
Source: scripts/gpu/episode_metrics_v87.py:208; SHA256: 9f2a653467e5a52ab2fbc4846003210a50554e999e30bc956baad29ba42b035e
Current code: with wp.ScopedStream(_init_stream):
Status: REGRESSION_GATED; Classification: PREVIOUS_BUG_FIXED
Nguyên nhân: V162 fixed potential heldout Torch/Warp CUDA-stream initialization ordering risk.
Ảnh hưởng: Refactoring stream scopes can reintroduce nondeterministic behavior in validation.
Giải pháp: Retain scoped stream around world init and step, smoke test with nondefault Torch stream.
Bằng chứng: V162/V165/V166 four heldout episodes each and two optimizer updates

### C041 / PACKET_GPU_CPU_PARITY / P2
Source: scripts/gpu/v165_capture_ablation_actual_warp_probe.py:40; SHA256: 3c7671590d1f0a8e9b6798fafea583c246860f13d8bd8bcd84cb5e8e32f085ea
Current code: ap.add_argument("--enable-strongest-capture",action="store_true",default=False,
Status: OPEN_EXTENDED_TEST; Classification: COVERAGE_GAP
Nguyên nhân: Eight controlled packet traces match CPU and RTX3060, but not exhaustive temporal overlap/mobile traffic and all topo combinations.
Ảnh hưởng: Cannot claim full bit-exact equality for all physical and MAC event executions.
Giải pháp: Expand randomized multi-seed frame overlap and hidden terminal tests with a fixed provenance archive.
Bằng chứng: V165 8/8 full-trace CPU/GPU match; V166 V112 stress three modes

### C042 / SCIENTIFIC_NOVELTY / P1
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:55; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: belief_inference_mode: dempster_shafer
Status: OPEN; Classification: PAPER_POSITIONING_RISK
Nguyên nhân: Zhang 2024 already uses cooperative DS belief search; Electronics 2026 already studies AoI+DS over communication constraints.
Ảnh hưởng: Combining existing pieces alone may not demonstrate a novel contribution in Q1-review.
Giải pháp: Define a falsifiable network-aware control or fidelity tradeoff question and show statistically powered ablations.
Bằng chứng: IEEE T-IV 2024, Electronics2026; journal quartile must be checked by year

### C043 / UPSTREAM_VERSION / P2
Source: upstream/pyproject.toml:7; SHA256: 72e9eecf097d76eda3ffab4a1b39234008d957709a80a9aaf492a0411bd77388
Current code: version = "2.0.0"
Status: PINNED; Classification: PROVENANCE_GAP
Nguyên nhân: Pinned actual upstream implementation is UavNetSim v2.0.0 but some referenced academic text describes UavNetSim-v1.
Ảnh hưởng: Paper results for v1 cannot be assumed byte-identical with v2 source.
Giải pháp: Cite both source commit and publication separately, include upstream source snapshot.
Bằng chứng: Original Git c2703f24eb58cdb557a5f67ded5c7b0368a964ed

### C044 / NOISE_NUMERIC / P2
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:36; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: mac_noise_power_w: 4.38957709293155e-13
Status: NO_CHANGE; Classification: NUMERIC_PRECISION_DIFFERENCE
Nguyên nhân: Pinned upstream noise formula evaluates 4.3895770929315463e-13W vs frozen YAML 4.38957709293155e-13W.
Ảnh hưởng: Near-zero relative error ~8e-16, but not float64 bit-exact; calling it exact bit match is incorrect.
Giải pháp: Use tolerance matching and document value provenance, do not edit frozen YAML.
Bằng chứng: V162 direct original source numeric comparison

### C045 / SYNTHETIC_WORLD / P2
Source: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml:38; SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
Current code: enable_3d_sensing_occlusion: true
Status: OPEN; Classification: SCIENTIFIC_GENERALIZATION_GAP
Nguyên nhân: 3D synthetic cylindrical building occlusion with fixed targets omits variable weather, clutter, terrain elevation and hardware localization errors.
Ảnh hưởng: Simulation conclusions not transferable to operational disaster site without more evidence.
Giải pháp: Keep synthetic-scenario qualification and add map shift/noise ablations later.
Bằng chứng: Canonical scenario source and V165 scientific report

### N001 / PARAM_VALIDATION_FAIL_OPEN / P1
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:80; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: if type(self.seed) is not int or not 0 <= self.seed <= 2**31-1:
Status: FIXED_V168; Classification: V167_CONFIRMED_AND_PATCHED
Nguyên nhân: V166 left integer/boolean parameter validation fail-open for invalid max_events, seed, flags, and unsupported peer/mule mode.
Ảnh hưởng: Invalid Params alter simulation assumptions or cause runtime failure.
Giải pháp: V167 strict int/bool/finite guards; V168 also bounds signed int32 seed and linearized RF thresholds.
Bằng chứng: V167 prepatch 37 fail/1pass, postpatch 38pass.

### N002 / GPU_OVERFLOW_GUARD_HELDOUT / P1
Source: scripts/gpu/episode_metrics_v87.py:222; SHA256: 9f2a653467e5a52ab2fbc4846003210a50554e999e30bc956baad29ba42b035e
Current code: overflow_checked_steps = 0
Status: FIXED_V168; Classification: V167_CONFIRMED_AND_PATCHED
Nguyên nhân: Held-out evaluator ran Warp step without checking sticky network overflow.
Ảnh hưởng: Overflowed packet-event traces could contaminate validation metrics.
Giải pháp: Check sticky overflow of active worlds after each eval step, raise RuntimeError.
Bằng chứng: V168 live CUDA fault injection after one real step: active_overflow_worlds=1, RuntimeError raised.

### N003 / PROVENANCE_AND_MASK_PARITY / P1
Source: scripts/gpu/v157_launch.py:25; SHA256: 67fa00e2eeff7232da871c420b7b6ce19b96a6e52ec00fc879d02f207a2406e0
Current code: EXPECTED_V149_ADAM="a763f5e0e122456a0785a468682da682fa3b6e5fcdb5d81b0831ba4bef179458"
Status: FIXED_V168; Classification: V167_CONFIRMED_AND_PATCHED
Nguyên nhân: V157 launcher omitted hash pins for V149 Adam and learner YAML; V151 legacy wrapper omitted MATD3 inactive mask.
Ảnh hưởng: Different optimizer/config code could run under nominally frozen experiment.
Giải pháp: Pin all six source/config files, pass --v147-inactive-agent-mask for V151 MATD3.
Bằng chứng: Six SHA pins preserved, V157 both 2000episode dry-run passes.

### N004 / CUDA_STREAM_ORDER_TRAIN_INIT / P1
Source: scripts/gpu/run_v151_episode_rollout.py:95; SHA256: 88d74098dcc0a21404ed14453b26f825327a7379d90f99ffc75803fcf5b8f544
Current code: with wp.ScopedStream(stream):
Status: FIXED_V168; Classification: V167_CONFIRMED_AND_PATCHED
Nguyên nhân: Training Warp constructor was outside Torch active CUDA stream, unlike heldout.
Ảnh hưởng: Nondefault CUDA stream initialization race and stale tensors possible.
Giải pháp: V167 ScopedStream around world init, V168 preserves it after line-budget cleanup.
Bằng chứng: V161 actual CUDA nondefault-stream heldout and full GPU smoke both PASS.

### N005 / CLI_UX_AND_DRYRUN_HYGIENE / P2
Source: scripts/gpu/v155_cli/v151.py:115; SHA256: 3bd6d1c547407979d46591ed0c7465b117a67b53154943a5230fa1d3da8dca8d
Current code: parser.error("--save-validation-snapshots requires --validation-every-episodes > 0")
Status: FIXED_V168; Classification: V167_CONFIRMED_AND_PATCHED
Nguyên nhân: CLI used nonexistent --eval-interval in error, dryrun created output and checked disk 5GiB.
Ảnh hưởng: Wrong CLI remediation, unnecessary dryrun side effects.
Giải pháp: Fix option name, only mkdir/check disk under --execute.
Bằng chứng: V168 V157 MASAC/MATD3 2000episode dryrun no directory.

### N006 / GPU_VRAM_PEAK_AND_CPU_TEST_GUARD / P2
Source: scripts/gpu/run_v151_episode_rollout.py:443; SHA256: 88d74098dcc0a21404ed14453b26f825327a7379d90f99ffc75803fcf5b8f544
Current code: del world
Status: FIXED_V168; Classification: V167_CONFIRMED_AND_PATCHED
Nguyên nhân: Training world remained allocated when final 1000env heldout was constructed; V165 tests omitted importorskip.
Ảnh hưởng: Unnecessary peak VRAM, tests failed on VM lacking Warp.
Giải pháp: del world and empty_cache before eval, skip Warp-dependent tests if unavailable.
Bằng chứng: V167 test and V168 CUDA both algorithm smoke pass; peak VRAM reduction not independently quantified.

### N007 / NUMERIC_SEED_RF / P1
Source: research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:80; SHA256: 0b9aa02b830d5d365899ed953ff2d055933d1220e4755cf91236c918377213c8
Current code: if type(self.seed) is not int or not 0 <= self.seed <= 2**31-1:
Status: FIXED_V168; Classification: V168_CONFIRMED_AND_PATCHED
Nguyên nhân: V167 allowed seed>=2**32; Warp int32 silently wraps to seed0/1, while finite dB1e308 crashes math.pow.
Ảnh hưởng: Different nominal random seeds yield bitwise identical initial truth and extreme valid inputs cause construction crash.
Giải pháp: Bound seed to signed int32 nonnegative, ensure linear RF CCA/SINR is finite normal float32.
Bằng chứng: evidence/prepatch/seed_wraparound_demonstration.log and V168_N007_repro_failing.log: 8fail7pass before, 15pass after.

### N008 / 500_LINE_POLICY / P2
Source: scripts/gpu/run_v151_episode_rollout.py:21; SHA256: 88d74098dcc0a21404ed14453b26f825327a7379d90f99ffc75803fcf5b8f544
Current code: from scripts.gpu.v168_overflow_guard import require_no_warp_overflow
Status: FIXED_V168; Classification: V168_CONFIRMED_AND_PATCHED
Nguyên nhân: V167 grew training runner to 513 lines in repository with enforced 500-line source limit.
Ảnh hưởng: Two full-source architecture tests failed despite 38 targeted pass.
Giải pháp: Extract shared overflow guard and compact stream init, keep runner exactly 500 lines without changing runtime behavior.
Bằng chứng: evidence/pytest/full_1.log original V167 2 failed architecture; V168 1023 full pass.

### N009 / STALE_MANIFEST / P1
Source: scripts/maintenance/verify_source_manifests.py:19; SHA256: 18bc290742dcb7597cac13b31f188fb0376113478b02481a5ebd09ec9d4fd4ee
Current code: ROOT_MANIFEST = 'SOURCE_SHA256_MANIFEST.json'
Status: FIXED_V168; Classification: V168_CONFIRMED_AND_PATCHED
Nguyên nhân: V167 changed 9 source/tests without refreshing source integrity manifest.
Ảnh hưởng: Full-source portability and SHA manifest regression tests failed.
Giải pháp: Stage all source, regenerate root707/research144 manifests, check policy709.
Bằng chứng: V167 full suite two stale-manifest fails; V168 manifest check, two full pytest and cold extract.

## Kết luận giới hạn

Đủ gate kỹ thuật để chạy Pilot trong kịch bản V157 frozen 2 XY action nếu dùng launcher chính thức; không có formal continuous-time safety proof, exact full SimPy packet parity, camera/radio calibration ngoài thực địa hoặc kết quả hội tụ 2000 episodes/multi-seed.
Original UavNetSim source pinned commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed; original SimPy packet-event và full simulator có raw log. Khác biệt radio capture, CW/backoff, ACK/TTL, compact payload, queue, routing và 1-second RF hold được ghi nhận là mô hình surrogate.
Không tự gán CORE A* cho journal; tách IEEE T-IV (2024), Zeng/Xu/Zhang IEEE TWC2019, Bianchi/Daneshgaran802.11 và AoI-DS2026 theo chuyên ngành/năm.
