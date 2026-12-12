# V382 Step16 - 149-issue audit verification status

This status applies to V382 Step15 (parent source SHA 189480609d47f2060ddc7b243b0f43b90bed886a).
Original V379 source SHA 76dd49e remains unchanged.
Pinned UavNetSim SHA c2703f24eb58cdb557a5f67ded5c7b0368a964ed.

## Proven evidence levels

- RED_GREEN_FIXED: 16 issue IDs, corresponding to 14 unique root causes (two duplicate pairs).
- REVIEWED_NO_PATCH: 1 ID, D2-C17, proposed fix may be unsafe for queued DATA.
- NOT_INDEPENDENTLY_TESTED: 132 IDs, NOT false positives or complete fixes.
- Tests after all changes: 227 PASS in training/MAC group plus 173 PASS and 7 SKIP in PHY/energy group = 400 selected PASS, 7 SKIP.
- CPU only. No CUDA parity, full 20k episode run, full 149 reproductions or full repository tests.

## Fixed IDs, causes and evidence

| ID | Commit | Focused test | Root cause |
|---|---|---|---|
| D1-C01 | 11b9853 | tests/test_v380_step02_cli_config_conflict.py | CLI scientific flags silently ignored with JSON |
| D1-C02 | 34ef9f3 | tests/test_v380_step03_learning_starts_units.py | Vector step vs transition warmup unit mismatch |
| D1-C04 | 6c64f9c | tests/test_v380_step04_neighbor82_json.py | Neighbor82 HELLO82 JSON strict schema missing |
| D1-C16 | f4d98b3 | tests/test_v380_d1_c16_py311_fstring.py | Python 3.11 f-string quote collision |
| D2-C08 | 459d29d | tests/test_v382_step11_d2_c08_team_entropy.py | Team-Q entropy mean instead of sum |
| D2-C18 | 52ec6c8 | tests/test_v382_step10_d2_c18_import_cycle.py | VanillaMASAC cyclic import |
| D2-C19 | 28194ad | tests/test_v382_step12_d2_c19_batchnorm_vmap.py | vmap drops per-critic BatchNorm buffers |
| D2-C20 | f0d9858 | tests/test_v382_step14_d2_c20_empty_gradient_device.py | Empty gradient norm allocated CPU not learner device |
| D2-C25 | 1ec42a2 | tests/test_v382_step13_d2_c25_fp16_logstd.py | FP16 Gaussian exp(-20) underflow |
| D3-C01 | 3e4f53b | tests/test_v381_d3_c01_gcs_request_accounting.py | Accepted GCS action requests not counted |
| D3-C02 | a5d07ae | tests/test_v382_step08_neighbor82_telemetry_contract.py | HELLO82 with disabled telemetry loses neighbor routes |
| D3-C03 | 5fcd5a8 | tests/test_v382_step09_d3_c03_frame_rf_source.py | DATA-only RF and source ACK frame power wrong |
| D3-C04 | 4495143 | tests/test_v381_step07_neighbor82_metrics.py | Missing protocol-specific Neighbor82 metrics |
| D6-C01 | 71bad63 | tests/test_v381_d6_c01_pdr_matured.py | Negative delivered cohort seq incorrectly outstanding |
| D6-C02 | f4d98b3 | tests/test_v380_d1_c16_py311_fstring.py | Duplicate D1-C16 syntax issue |
| D6-C03 | 4495143 | tests/test_v381_step07_neighbor82_metrics.py | Duplicate D3-C04 metric reader issue |

## Reviewed but not patched

D2-C17: SILENT has no new data offer, but normalized power 0 is not 0 W; pending MAC queues can still need DATA power. Reject blind zeroing; queue retransmit test remains.

## Remaining open issues

| ID | Severity | Original cited source | Why not patched |
|---|---|---|---|
| D1-C03 | P0 | scripts/gpu/train_one_hop_power_v365.py:116-117, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C05 | P1 | scripts/gpu/train_one_hop_power_v365.py:63-72, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C06 | P1 | scripts/gpu/train_one_hop_power_v365.py:150, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C07 | P1 | scripts/gpu/hello_data_experiment_v338.py:40-50 | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C08 | P1 | scripts/gpu/train_one_hop_power_v365.py:128-147, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C09 | P1 | scripts/gpu/train_one_hop_power_v365.py:139-142, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C10 | P1 | scripts/gpu/train_one_hop_power_v365.py:11-12, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C11 | P1 | scripts/gpu/hello_data_experiment_v338.py:224-226 | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C12 | P1 | scripts/gpu/effective_runtime_manifest_v378.py:15, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C13 | P1 | RUN_CANONICAL_FULLFLOW.md:7-31 | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C14 | P2 | scripts/gpu/train_one_hop_power_v365.py:570-575 | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C15 | P3 | scripts/gpu/train_one_hop_power_v365.py:43-46, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C17 | P0 | scripts/gpu/train_one_hop_power_v365.py:174-420 | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C18 | P1 | scripts/gpu/train_one_hop_power_v365.py:175, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C19 | P1 | scripts/gpu/hello_data_experiment_v338.py:132-143, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C20 | P2 | scripts/gpu/peer_ds_evidence_v340.py:45 | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C21 | P2 | uav_network/algorithms/baselines/hybrid_matd3_v344.py:25, | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C22 | P2 | research/zhang_xue/configs/scenario_v308_frozen_candidate_UNVERIFIED.yaml | No independent failing test; modifying old or optional code can change scientific semantics |
| D1-C23 | P3 | scripts/gpu/train_fullflow_v336.py:81-84 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C01 | P0 | uav_network/algorithms/matd3/learner.py:99-115, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C02 | P0 | uav_network/algorithms/matd3/learner.py:104-106 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C03 | P0 | uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C04 | P0 | uav_network/algorithms/baselines/hello_power_matd3_v337.py:69, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C05 | P0 | uav_network/algorithms/baselines/canonical_continuous.py:191, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C06 | P0 | uav_network/algorithms/baselines/benchmarl_matd3_reference.py:86, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C07 | P1 | hybrid_matd3_v344.py:246, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C09 | P1 | uav_network/algorithms/masac/learner.py:279-293 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C10 | P1 | uav_network/algorithms/masac/learner.py:267, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C11 | P1 | uav_network/algorithms/core/hybrid_replay.py:110-114, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C12 | P1 | uav_network/algorithms/matd3/learner.py:270-275 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C13 | P0 | uav_network/algorithms/core/checkpoints.py:21-60 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C14 | P2 | uav_network/algorithms/baselines/hybrid_matd3_v344.py:259-261, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C15 | P2 | uav_network/algorithms/baselines/canonical_continuous.py:244-254, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C16 | P2 | uav_network/algorithms/baselines/hybrid_matd3_v344.py:82, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C21 | P1 | uav_network/algorithms/baselines/vanilla.py:323-325 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C22 | P1 | uav_network/algorithms/core/optimization.py:66-74, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C23 | P2 | uav_network/algorithms/matd3/learner.py:423-438 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C24 | P1 | uav_network/algorithms/baselines/hybrid_matd3_v344.py:85 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C26 | P1 | uav_network/algorithms/baselines/hybrid_matd3_v344.py:267, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C27 | P1 | uav_network/algorithms/core/optimization.py:24-63 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C28 | P1 | uav_network/algorithms/core/precision.py:135-167 | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C29 | P2 | uav_network/algorithms/baselines/benchmarl_matd3_reference.py:35-37, | No independent failing test; modifying old or optional code can change scientific semantics |
| D2-C30 | P2 | uav_network/algorithms/core/models.py:49-56, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C05 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:343-344 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C06 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:425, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C07 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:389-405 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C08 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:23-28 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C09 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:313-381 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C10 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:255-260, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C11 | P0 | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:219-227, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C12 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py:18 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C13 | P2 | research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:183 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C14 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:177-197, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C15 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:165-193 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C16 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:122-148 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C17 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:790-865, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C18 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:147-155 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C19 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:177 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C20 | P0 | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:395-406, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C21 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:571-575 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C22 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:126-128 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C23 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:4-6, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C24 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-81, | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C25 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:729-735 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C26 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:434-439 | No independent failing test; modifying old or optional code can change scientific semantics |
| D3-C27 | P3 | research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:565, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C01 | P0 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:256-328 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C02 | P0 | research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C03 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:280-301 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C04 | P1 | research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:34-50, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C05 | P1 | research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:97-104, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C06 | P1 | research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:20, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C07 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:62-125, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C08 | P2 | research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C09 | P2 | third_party/UavNetSim/energy/energy_model.py:52-60, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C10 | P0 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:165-193, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C11 | P0 | research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py:18-29 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C12 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:41-49, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C13 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C14 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:130-150, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C15 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:12-21, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C16 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:375-390 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C17 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:56-67 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C18 | P2 | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:393-399 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C19 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:247-308 | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C20 | P2 | research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:28-29, | No independent failing test; modifying old or optional code can change scientific semantics |
| D4-C21 | P2 | research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C01 | P0 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:698-720 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C02 | P0 | research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:74-82, | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C03 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:62-77, | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C04 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C05 | P1 | research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:37-45 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C06 | P1 | research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C07 | P1 | research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C08 | P1 | research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:19-20, | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C09 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C10 | P1 | scripts/gpu/train_one_hop_power_v365.py:315-333 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C11 | P1 | research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C12 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-319, | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C13 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:721-728 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C14 | P2 | scripts/gpu/train_joint_radio_v345.py:34-36 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C15 | P2 | research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:97-111 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C16 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:106-122, | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C17 | P3 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py:27-50 | No independent failing test; modifying old or optional code can change scientific semantics |
| D5-C18 | P3 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:473-483 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C04 | P1 | research/zhang_xue/src/zhang_xue/environment/configuration.py:198, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C05 | P1 | research/zhang_xue/src/zhang_xue/communication/channel.py:43-45,77-112,169-171, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C06 | P1 | scripts/gpu/episode_metrics_v87.py:213,283,293-295,307-308,329-330,336 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C07 | P1 | requirements.txt:4-8, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C08 | P1 | research/zhang_xue/src/zhang_xue/communication/scheduler.py:232-238,253-257 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C09 | P2 | research/zhang_xue/src/zhang_xue/communication/lifecycle.py:96,160,174,224-236 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C10 | P2 | research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:76-81,100-124 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C11 | P1 | uav_network/experiments/dual_fidelity_eval.py:67-79,84,94,104 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C12 | P1 | research/zhang_xue/src/zhang_xue/gpu/parity_v67_ref.py:95-109 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C13 | P2 | uav_network/experiments/resource_logging.py:27 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C14 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:35-56 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C15 | P1 | research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py:22-27,39-64 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C16 | P1 | research/zhang_xue/src/zhang_xue/environment/observations.py:94, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C17 | P1 | research/zhang_xue/src/zhang_xue/communication/ledger.py:66-77,114-126 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C18 | P2 | research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:33-35,45-50 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C19 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:619-644, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C20 | P2 | research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:81-85,190-196, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C21 | P2 | uav_network/experiments/telemetry.py:49,59-60,164-169 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C22 | P2 | tests/test_v60_algorithm_smoke.py:75, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C23 | P3 | uav_network/experiments/radio_config.py:67,84 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C24 | P1 | research/zhang_xue/src/zhang_xue/communication/delivery.py:100-107, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C25 | P1 | research/zhang_xue/src/zhang_xue/environment/transition.py:136-159,454,462-468 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C26 | P1 | scripts/gpu/v177_model_metrics.py:16,30,92,98 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C27 | P1 | research/zhang_xue/src/zhang_xue/environment/configuration.py:226-235,277-310 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C28 | P1 | research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:20-22, | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C29 | P2 | uav_network/experiments/radio_config.py:70-79 | No independent failing test; modifying old or optional code can change scientific semantics |
| D6-C30 | P2 | scripts/maintenance/check_project_policy.py, | No independent failing test; modifying old or optional code can change scientific semantics |

## Required procedure for each pending ID

1. Establish whether the cited module is reachable from the active Neighbor82 runner.
2. Reproduce the claimed failure with a RED test or primary-source mathematical counterexample.
3. Compare Zhang, Xue, UavNetSim pinned source and alternative repairs where relevant.
4. Commit exactly one root cause, test GREEN and scoped regressions and conduct skeptical SELF-REVIEW.
5. Do not label GPU parity, 20k training or scientific advantage without executing them.

## Major unfinished milestones

- Production trainer with replay ring buffer at 500k/1M and correct completed-episode target.
- Full-state checkpoint/resume including replay, optimizers, RNG and Warp queues/DS/ACK.
- Moving PHY compatible with learned HELLO/DATA power, source matched packet event trace parity.
- CUDA world/learner parity and VRAM/OOM benchmark at 64/256/1024 worlds.
- Multi-seed heldout evaluation; reward farming, sensor calibration, GCS confirmation and peer fairness ablations.

The original 149-item audit is a claims document, not direct proof. Preserve V379 and old Git commits.
