# V149 FULL SOURCE – KIỂM TOÁN GATE THEO EVIDENCE (29/11/2026)

**Phạm vi:** Full source V147 đã sao chép độc lập thành V149; không ghi đè nguồn gốc. Kịch bản V103 frozen (SHA `3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5`), learner canonical (SHA `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`). Đọc cùng bảng 32 vấn đề B01–B32 từ V145 (báo cáo gốc trong ZIP tải qua ChatGPT). **KHÔNG** tuyên bố 32/32 đã fix.

## Kết quả gate và log

| Gate | Phép thử thật | Phán quyết |
|---|---|---|
| G0 V148 incoming | ZIP SHA/CRC, 9/9 manifest, 8/8 test gốc | PASS tính toàn vẹn, **không** có nghĩa V148 tích hợp được |
| G1 kiểm tra canonical | SHA frozen + import và CPU update MATD3/MASAC | PASS |
| G2 Adam alpha mới | `evidence/v149/real_cpu_alpha.log` – 3 alive + 100 all-dead + mixed UAV0 dead + torch.save/load | PASS, 6 step counters độc lập |
| G3 Đo lường DS số học | `source/tests/test_v149_ds_reference.py`: high conflict, Yager opt-in, vacuous | PASS – **reference/ablation, không thay active Warp** |
| G4 Regression V103/P02/V130 | `evidence/v149/v149_targeted_regression.log` | **33 PASS, 1 SKIP** |
| G5 Source SHA | `scripts/maintenance/verify_source_manifests.py --write && --check` | **525 full-tree / 141 scenario checksums PASS** |
| G6 CUDA Warp environment | Vast RTX3060 Warp1.19.0 `E1024×20` actual mission, 15 targets/world, finite rewards | PASS môi trường, **không phải PyTorch training** |
| G7 toàn bộ regression | `evidence/v149/pytest_all_cpu.log`, trước khi cập nhật source manifests | **678 PASS, 33 SKIP, 11 FAIL**, cần tiếp tục; không che lỗi |

Tại G7, lỗi chia làm: 3 test cũ ép đúng 30 thuật toán Python file trong khi có 4 module optional; 2 tests đòi reports/outputs V127/V136 không có trong snapshot; 2 policy tests giới hạn 500 dòng (file V140 legacy và V149 runner đều dài hơn); 2 manifest tests stale (đã sửa bằng tool chính thức và check PASS); các test còn lại xem trực tiếp pytest_all_cpu.log. Đây là regression ở compatibility/packaging, không chứng minh mô phỏng sai, nhưng gate full-tree **BLOCKED**.

## Code V149 mới

- `source/uav_network/algorithms/baselines/v149_per_coordinate_adam.py`: Adam per-coordinate (m/v/t độc lập), giữ 1 vector log_alpha và tham số LR để `v140_training_recipe.set_optimizer_lr` có thể đặt LR; Torch optimizer checkpointable.
- `source/uav_network/algorithms/baselines/v149_masked_continuous.py`: masked actor/alpha opt-in MASAC; từ chối load checkpoint format shared-Adam V147; model original frozen.
- `source/scripts/gpu/run_v149_audited_rollout.py`: `--v149-per-agent-alpha` chỉ dành MASAC canonical opt-in; bổ sung model identity SHA/flag. Default vẫn canonical, E1024, B2048, Replay500K CPU FP32, horizon900, **900 vector steps**.
- `source/research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py`: reference float64 chống DS normalization mass underflow, cap25 và Yager ngưỡng rõ; chưa có parity với Warp runtime; không thay kernel.
- `source/tests/test_v149_ds_reference.py` và `evidence/v149/test_real_v149_alpha.py`: test và log thực.
- `source/tests/test_v130_final_scenario_hardening.py`: cập nhật danh sách bốn module optional, không thay canonical fingerprint 30 file.

## Phán quyết chính cho các B01–B32

| Nhóm mã B | Vấn đề/chẩn đoán | V149 quyết định |
|---|---|---|
| B01–B02 | MATD3/MASAC actor/alpha update UAV dead | MASAC **đã sửa opt-in** với Adam per-UAV test và checkpoint PASS; MATD3 giữ V147 masked opt-in; cần CUDA RL convergence |
| B03–B04 | horizon 900/1000, V141/V145 config drift | giữ V103 frozen 900; chưa unified live 20k episodes |
| B05–B06 | replay 500K CPU ~12.4GiB, full-state checkpoint > free disk Vast | giữ chính xác FP32/P02; **SingleObs V148 chưa tích hợp**; disk gate BLOCKED |
| B07–B09 | local heuristic destination; PEER OFF; TX fixed0.1W; UavNetSim PHY | không claim RL routing/relay/TX; Gate-B V148 là synthetic numeric parity, **không** SimPy MAC equivalence |
| B10 | Warp physics/data race CUDA | E1024×20 env PASS; Pytorch+Warp shared-stream + learner backward end-to-end chưa test |
| B11 | ledger-derived coverage ≠ independently measured geometry | separate metric implementation/validation REQUIRED |
| B12–B13 | validation/test disjoint, best checkpoint vs final last | core seed offsets có; V142 live test schedule và checkpoint selection chưa tích hợp |
| B14–B15 | raw shield action; terminated vs truncated | giữ nguyên baseline; report intervention and define horizon time-awareness (Pardo ICML2018) |
| B16–B18 | MATD3/MASAC sample/update fairness, numerical divergence | need multiseed curves/gradients, no claim solved |
| B19–B23 | W&B/HF retries, cloud identity, strict upload, P02 | tests local only; remote online canary and exact resume needed |
| B24–B25 | CPU replay D2H/H2D PCIe, torch.compile VRAM | GPU-only env PASS, full CUDA training BLOCKED |
| B26–B28 | occlusion, DS, FP latching, shield | fov50m/50m cells means not all 9 center points seen every hover step; enable_fp_unlatch true; need truth-blind false alarm ablation |
| B29–B32 | version metadata, eval cost, RTX3060 resource limits | profile isolation/fail-closed preflight needed; no hardcoded ready claim |

### Đính chính V148
- V148 nói 549 vs553 là mismatch: `raw_obs549 + continuous/metadata1 + mask3 = 553`, encoder source validates; alive index9 defined by adapter.
- V148 báo hard latching always: `enable_fp_unlatch=true` source; FP accumulative bias vẫn cần đo.
- V148 `ds_from_u16_counts_safe(25,25)` ra vacuous dù 2 hướng evidence xung đột: nhánh `_renorm(s<1e-7)` tẩy thông tin; V149 numeric ref tránh nhánh vô điều kiện nhưng chưa chứng minh thay Warp.
- V148 P02 ring dùng NumPy khác `torch.Tensor` và `torch.Generator.get_state`, nên không thể `restore_replay` theo P02. Bản demo Torch ring lossless đi cùng ZIP *downloadable audit* cũng chưa có adapter production đầy đủ và không thay default.
- V148 Gate-B so sánh FP32–FP64 tự dựng 4 profile, xác suất collision hardcode: **không** MAC/PHY parity UavNetSim.
- Adam V147 xóa `exp_avg[i]` và dùng một shared step là **bug**; V149 per-coordinate bias correction đúng theo Adam độc lập.

## Nguồn và giới hạn nghiên cứu

- Ackermann et al., MATD3 multi-agent double centralized critics: https://arxiv.org/abs/1910.01465
- Pardo et al., *Time Limits in Reinforcement Learning*, ICML2018: https://proceedings.mlr.press/v80/pardo18a.html
- SAC Haarnoja et al.: https://arxiv.org/abs/1812.05905
- UavNetSim-v1 (ICCC2025): https://arxiv.org/abs/2507.09852 ; official source https://github.com/EdwardS201/UavNetSim-v1
- NVIDIA Warp1.19 PyTorch interoperability: https://nvidia.github.io/warp/v1.19/user_guide/interoperability/pytorch.html

**Không gọi tất cả các nguồn trên là Q1/A\*.** ICML là hội nghị hạng cao và ICCC là hội nghị, không phải journal Q1. Classification paper quality phải kiểm riêng theo venue index hiện hành.

## Lệnh chạy / tái hiện

```bash
cd source
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v149_ds_reference.py tests/test_v103_ds_only_scenario.py tests/test_v130_final_scenario_hardening.py tests/test_p02_operations.py tests/test_p02_1_operations_and_statistics.py tests/test_p02_2_training_config.py
/home/aduy/miniconda3/bin/python scripts/maintenance/verify_source_manifests.py --check
/home/aduy/miniconda3/bin/python scripts/gpu/run_v149_audited_rollout.py --help
```

V149 masked MASAC: khi Python có Torch+Warp CUDA đầy đủ và đủ disk, sử dụng cùng runner với `--algorithm masac --baseline-mode canonical_continuous --v149-per-agent-alpha --replay-capacity 500000 --replay-device cpu --envs 1024 --batch-size 2048 --scenario research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml --learner-config configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml --allow-experimental-physics --steps 900 --output outputs/v149_masac_masked.json`. Đây là experiment, **không** chạy tự động trên Vast vì Python hiện chưa có Torch và ổ trống ~3.9GiB.
