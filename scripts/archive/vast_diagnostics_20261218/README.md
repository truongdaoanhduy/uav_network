# Source Vast đã lưu trước khi xóa máy (18/12/2026)

Mã production nền: `8743b62db88275069d412d5d3d639d1e1d98b095`, nhánh
`fix/v422-no-route-study-20261217`. Lượt này chỉ lưu source chẩn đoán và
các snapshot tạm; không thay thuật toán, reward hoặc lịch Train/Eval/Test.

## Cách sử dụng

- Chạy bằng các entrypoint đang hỗ trợ và root `requirements.txt` đã pin.
- Thư mục này là archive. Script giữ nguyên byte, kể cả đường dẫn tuyệt đối
  của máy Vast cũ; một số cần checkpoint/kết quả bên ngoài để tái hiện.
- Các file trong `runtime_snapshots/` là bản cũ/tạm, không thay source đang
  hoạt động. Một số probe cố ý tái hiện lỗi; lưu source không có nghĩa PASS.
- `diagnostics/requirements-warp1201.txt` chỉ mô tả môi trường lịch sử;
  không thay yêu cầu cài đặt của production.
- Theo yêu cầu chủ dự án, checkpoint không được đưa vào đồng bộ GitHub.
  Cache kernel, bytecode và log sinh tự động cũng không phải source.

## Phạm vi đối chiếu

Đã kiểm 2.379 Git blob source khác nhau trong 13 bản source trên Vast và
thư mục chẩn đoán. 2.215 blob đã nằm trong lịch sử commit production nền;
94 blob nằm trong lịch sử submodule UavNetSim đã pin tại
`c2703f24eb58cdb557a5f67ded5c7b0368a964ed`. Thêm 69 blob source vào archive
này; một blob còn lại là stack trace tự sinh `layernorm_live_stack.txt`,
không đưa vào Git. Hash và AST được kiểm trước khi chép; mỗi file <=500 dòng.

Phạm vi source: Python, shell, TOML, YAML, requirements/text cài đặt,
C/C++/CUDA/header và cấu hình CFG/INI. Các kết quả thực nghiệm không phải
source; bằng chứng Test1000 mới đã lưu riêng trong Library dưới tên
`UAV_TEST1000_ACTOR_LAYOUT_EVIDENCE_20261218.zip` và báo cáo
`UAV_EVAL100_TEST1000_KIEM_CHUNG_20261218.md`.

Giữ Eval 4.000 env/GPU = 40 checkpoint × 100 episode; Test một checkpoint
trên 1.000 env đồng thời. Actor canonical 40×100 được giữ như trước; không
chuyển về forward native1000 trong lượt lưu source này.

## Nguồn gốc từng snapshot

Git blob bên dưới xác định chính xác byte gốc trên Vast. Root nguồn là
`/root/`; đường dẫn archive tính từ thư mục chứa README này.

| Source gốc | Đường dẫn archive | Git blob |
| --- | --- | --- |
| `V421_ROOTCAUSE_EVIDENCE_20261217/requirements-warp1201.txt` | `diagnostics/requirements-warp1201.txt` | `3f35ff188ef2ac65734ebb0ec4f4dba3ee9d7a64` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/cpu-reset-probe.py` | `diagnostics/cpu-reset-probe.py` | `39501df2de6d6ad9f8d24c9c08340848ca243809` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/verify_seed_maps.py` | `diagnostics/verify_seed_maps.py` | `c60af6faea2c2d3109e67c4c9ca9bc2cbe90f970` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/minimal_cpu_reset_info.py` | `diagnostics/minimal_cpu_reset_info.py` | `ae3ea978098b5a6bd94c0f9b14282749c7b67ac8` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/minimal_cpu_reset_info_all.py` | `diagnostics/minimal_cpu_reset_info_all.py` | `85712a23792c9f563ba60fa2742e22d71413d1f8` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/minimal_cpu_reset_explicit_noavx.py` | `diagnostics/minimal_cpu_reset_explicit_noavx.py` | `dfa2a52c287d420b7749a1203a672048664598c0` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/minimal_cpu_reset_no_pch.py` | `diagnostics/minimal_cpu_reset_no_pch.py` | `2417e26b894281fc78c023c639202d8aa5488263` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/isolated_integer_reset.py` | `diagnostics/isolated_integer_reset.py` | `4e0705671a2a6343aad855b00835b0ad9c0bc7c3` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/verify_seed_maps_pure.py` | `diagnostics/verify_seed_maps_pure.py` | `c33d9d00df1b2feb0a8dc8eb0f3fbe7542b2c540` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_driver.py` | `diagnostics/pool4000_driver.py` | `95d2037e1e0b13fff74e247863cc5b230060953c` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/resume_layernorm_validation.py` | `diagnostics/resume_layernorm_validation.py` | `b78be889637e1fb4b2a74d95d6824e3135d8bf3f` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/memory_order_probe.py` | `diagnostics/memory_order_probe.py` | `4287dbbf7680c8880016dc60a2e77455c7964f48` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_retry_driver.py` | `diagnostics/pool4000_retry_driver.py` | `dc9ef189f565cbd2a0c9e0e482b3154cbfceb5db` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/inject_memory_probe.py` | `diagnostics/inject_memory_probe.py` | `27e4887dbcf16f7bfdaa26c5e8a4444cdfe4fb7e` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/continue_norm_trials.py` | `diagnostics/continue_norm_trials.py` | `ebfb7eb466a20475114a9c1256fab0236948f705` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/insert_gpu_gates.py` | `diagnostics/insert_gpu_gates.py` | `9f550845708960d5115514f6f4ed6f66c6bfcca0` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/stress4000_all_active_child.py` | `diagnostics/stress4000_all_active_child.py` | `3cbafa6d5d5c8c5430e05422287b42f827b499b7` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/stress4000_all_active.py` | `diagnostics/stress4000_all_active.py` | `05cf7726715d8c74dd922361db7e5ed9304a1917` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/closed_contact_cuda_gate_child.py` | `diagnostics/closed_contact_cuda_gate_child.py` | `60bf529c33aef7c67ec1ba3769df3d3cf1b099b8` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/closed_contact_cuda_gate.py` | `diagnostics/closed_contact_cuda_gate.py` | `f3f2491dbb160f99312ae8681133fef137668c89` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/resume_layernorm_validation_before_path_fix.py` | `diagnostics/resume_layernorm_validation_before_path_fix.py` | `02c7854e66b38e9099d652a49092e06424904a78` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/replay_full_boundary_gpu_probe.py` | `diagnostics/replay_full_boundary_gpu_probe.py` | `06e6970c6fff20fabf0f723a9c3dcff9c1f5ccf0` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/full4000_active_rollout.py` | `diagnostics/full4000_active_rollout.py` | `716e57ae05b69553b0b8f4fac6ff811944a845fb` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/queue_lossless_and_full4000.py` | `diagnostics/queue_lossless_and_full4000.py` | `17e2d8348515429b6c907c5097d6f960c12e8935` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/priority_lossless_full4000.py` | `diagnostics/priority_lossless_full4000.py` | `cf2fb2ebdaef9f62ec8bf76004dc1cd443d86efa` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/release4000_full_worker.py` | `diagnostics/release4000_full_worker.py` | `3ed0887377badf9bcad95b751868821f87bc9354` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/release4000_driver.py` | `diagnostics/release4000_driver.py` | `b58e688bbbe9c6237ba2f6fe85b8a5a2f25488c6` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/post_release_gpu_tests.py` | `diagnostics/post_release_gpu_tests.py` | `5305ccb0b544f510eea8fe31ef64fb6a48e8c7a5` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/verify_guarded_main_after_gates.py` | `diagnostics/verify_guarded_main_after_gates.py` | `68e3d547b7c8a3b2827d5a62d8529a4a1f466bb0` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/queued_optional_pilots_after_gates.py` | `diagnostics/queued_optional_pilots_after_gates.py` | `1775fe51c67b79df8d3a9b2785256eff9f271731` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/pre_tanh_pilot64.yaml` | `diagnostics/pre_tanh_pilot64.yaml` | `1e7cf5f0917ce2930a2480c9267de75b78abda8b` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/v422_mac_pilot.yaml` | `diagnostics/v422_mac_pilot.yaml` | `3826001d37fec4e3ecc35f50fd3da4782342b920` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/v422_cuda_mac_probe.py` | `diagnostics/v422_cuda_mac_probe.py` | `467a2c69042512c983752dff985e98a7757de8f0` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/recover_pre_tanh_team_val.py` | `diagnostics/recover_pre_tanh_team_val.py` | `8191a7ed5c76560a1bddf409e384ec8251d6d1a8` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/exclusive_gpu_followup.py` | `diagnostics/exclusive_gpu_followup.py` | `4d4be702188ad6d29652540a051db4950adc0bb8` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/run_release_guard_cuda.py` | `diagnostics/run_release_guard_cuda.py` | `9bc298ad0f1868ad614cd835084516bfb547a2ef` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/ee59_cuda_validate.py` | `diagnostics/ee59_cuda_validate.py` | `b9ea064780d17807a953bee5291c86affb7c1da1` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/ee59_cuda_val100_compare.py` | `diagnostics/ee59_cuda_val100_compare.py` | `75281ff595affa1e673bbb409ee906db557ce01e` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/ee59_energy_trace.py` | `diagnostics/ee59_energy_trace.py` | `8293a840fa5b4b7a93f128c31cf07cfd914637e9` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/ee59_energy_trace_serial.py` | `diagnostics/ee59_energy_trace_serial.py` | `8176d78d8a5be0a69a3bcb6d519386b0d79ef4db` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/queue_serial_energy_trace.py` | `diagnostics/queue_serial_energy_trace.py` | `cff334bd83be5977580585a7f4ddf24d8def2a38` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/energy_kpi_tensor_probe.py` | `diagnostics/energy_kpi_tensor_probe.py` | `c6ab9f3e54de667b183189a2a49dfa7112ea734e` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/actor_batch_tensor_probe.py` | `diagnostics/actor_batch_tensor_probe.py` | `2262e7736a3c16303aa937f92086215b40131165` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/ee59_energy_trace_canonical.py` | `diagnostics/ee59_energy_trace_canonical.py` | `0151cebbb145f24bb577c883cf58c21a75670de3` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/a2fa211_cuda_validate.py` | `diagnostics/a2fa211_cuda_validate.py` | `dfa0e01f1077ab3dc1407a42bfec85c0b2be971f` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/final_production_pool_check_20261218.py` | `diagnostics/final_production_pool_check_20261218.py` | `887e600d10ae85da8f24d3e6d0ee02cd2d01d8ea` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/final_test1000_20261218.py` | `diagnostics/final_test1000_20261218.py` | `bb0d5ce8e05798719d5774d60ca7f59c9ec5becb` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/test1000_layout_causal_case_20261218.py` | `diagnostics/test1000_layout_causal_case_20261218.py` | `a36622087d1f7de0f466a87645e6fda53d6b8bdc` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/compare_legacy_test1000_full_schema_20261218.py` | `diagnostics/compare_legacy_test1000_full_schema_20261218.py` | `bd6633b6486e81cced1dbd7f56172520f1ddf55d` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/trace_test1000_target_case_20261218.py` | `diagnostics/trace_test1000_target_case_20261218.py` | `49ba831693d83d6dd64281b5da95cddce41e3731` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/trace_seven_target_cases_20261218.py` | `diagnostics/trace_seven_target_cases_20261218.py` | `1707f419cc7611c3c4636b24e4c72faad04e4af2` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/trace_test1000_all55_worker_20261218.py` | `diagnostics/trace_test1000_all55_worker_20261218.py` | `18773eced758737bcba77e092514e9759143cdd7` |
| `V421_ROOTCAUSE_EVIDENCE_20261217/trace_test1000_all55_driver_20261218.py` | `diagnostics/trace_test1000_all55_driver_20261218.py` | `f0b9e8f41cc3e90e38f2a77b353e2e955a85e510` |
| `uav-v421-4000-lossless/baselines_clean/unified_e2e_training_v414.py` | `runtime_snapshots/uav-v421-4000-lossless/baselines_clean/unified_e2e_training_v414.py` | `e19ef52b1b82eff4c37ad3cc40a44c7d2d9a3d17` |
| `uav-v421-4000-lossless/tests/test_v421_lossless_boundary_replay.py` | `runtime_snapshots/uav-v421-4000-lossless/tests/test_v421_lossless_boundary_replay.py` | `d46a7191fd73fdb1417525c2b7a0674d1ff46d99` |
| `uav-v421-contact/tests/test_v421_narrow_inject.py` | `runtime_snapshots/uav-v421-contact/tests/test_v421_narrow_inject.py` | `9ee3da627ba7a01e02ff188dfbb9d86380e25635` |
| `uav-v421-continue/baselines_clean/v419_deferred_eval_metrics.py` | `runtime_snapshots/uav-v421-continue/baselines_clean/v419_deferred_eval_metrics.py` | `d767cf15a6bcee5e15d1fddad2bdc4b1e37c19f7` |
| `uav-v421-continue/baselines_clean/v419_fig10_metrics.py` | `runtime_snapshots/uav-v421-continue/baselines_clean/v419_fig10_metrics.py` | `66192ce80da91369b3146df37061209bee9be7d9` |
| `uav-v421-continue/baselines_clean/v419_wandb_three_sections.py` | `runtime_snapshots/uav-v421-continue/baselines_clean/v419_wandb_three_sections.py` | `055e1e9d9ebec2bf9d76a542d51b92c89d8299f8` |
| `uav-v421-continue/baselines_clean/unified_e2e_cli_v414.py` | `runtime_snapshots/uav-v421-continue/baselines_clean/unified_e2e_cli_v414.py` | `bf54e2f2bcd0b6c6176d9bb2dbf416d6626bfd11` |
| `uav-v421-continue/baselines_clean/runtime_guards_v421.py` | `runtime_snapshots/uav-v421-continue/baselines_clean/runtime_guards_v421.py` | `b67cf13adc024e76e3564a9857ec5a1bf333ac41` |
| `uav-v421-continue/tests/test_v420_pool8100_integration.py` | `runtime_snapshots/uav-v421-continue/tests/test_v420_pool8100_integration.py` | `4cde1bf41a9a0df468944700a25ac231f9531072` |
| `uav-v421-continue/tests/test_v421_runtime_fault_guards.py` | `runtime_snapshots/uav-v421-continue/tests/test_v421_runtime_fault_guards.py` | `3e4d3923487632053028b695b9fda61fcda1d6bc` |
| `uav-v421-continue/scripts/v419_deferred_val100_test1000.py` | `runtime_snapshots/uav-v421-continue/scripts/v419_deferred_val100_test1000.py` | `5a1d1a93cd955d9d1d3b38f668496972dc85c223` |
| `uav-v421-continue/scripts/eval_pool8100/worker.py` | `runtime_snapshots/uav-v421-continue/scripts/eval_pool8100/worker.py` | `5448878862408b1f7f1586bd3b88f7e5fffaee18` |
| `uav-v421-continue/scripts/eval_pool8100/coordinator.py` | `runtime_snapshots/uav-v421-continue/scripts/eval_pool8100/coordinator.py` | `6faf86b7636af6706d250e2086c0e63f5d419ab0` |
| `uav-v421-continue/scripts/maintenance/warp_noavx/build.py` | `runtime_snapshots/uav-v421-continue/scripts/maintenance/warp_noavx/build.py` | `e345f955732319a0990ffa1af35db87866c2415b` |
| `uav-v422-no-route-study/scripts/maintenance/verify_scenario_lock_v422.py` | `runtime_snapshots/uav-v422-no-route-study/scripts/maintenance/verify_scenario_lock_v422.py` | `5ecbe146dcb1ff4e9a127df8e9b0fd3fbc667eee` |
| `uav-v422-no-route-study/scripts/experiments/v422_no_route_trials.py` | `runtime_snapshots/uav-v422-no-route-study/scripts/experiments/v422_no_route_trials.py` | `a32139bd8ae0a5a21f8ce627272146b042e0970e` |
