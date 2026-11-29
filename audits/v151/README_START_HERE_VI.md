# V151 — Multi-agent UAV XY-only, one training seed, 20.000 episodes, BenchMARL-style curves
Ngày 29/11/2026. Full source V149 + additive V151; **V149 canonical files và V103 scenario SHA giữ nguyên**.

## Bảng cấu hình chuẩn
| Tên | Giá trị |
|---|---|
| Training seed | 44, chỉ một seed; không dùng multi-seed |
| Training budget | tối thiểu 20.000 episodes thực sự hoàn thành, đo bằng CompletedEpisodeTracker |
| Horizon | tối đa 1.000 simulator steps / episode |
| Vector envs | 1.024 song song |
| Batch | 2.048 |
| CPU replay | 500.000 JOINT world transitions |
| UTD | 4 gradient update calls / vector step, giống tên U4 nhưng KHÔNG giống E4096 B8192 của run cũ |
| Training eval cadence | mỗi 1.000 completed training episodes, đánh giá 100 deterministic validation episodes |
| Final held-out | 1.000 episodes với heldout seed200044, best model theo validation, chỉ chạy sau training |
| Model snapshot | giữ 3 gần nhất, bản best và final riêng |
| W&B entity/project | truongdaoanhduy-uit/uav_search_target |
| HF dataset | duy95/uav-search-diagnostics |

Mỗi vector step = 1.024 transitions của **world**, mỗi transition bao gồm joint 6 UAV. Nếu mọi episode đủ horizon, 20 parallel runs hoàn thành 20.480 episodes và 20.480.000 transitions; overshoot 480 do batch E1024. 20.000 là *episode target*, không phải số vector steps. Training horizon V103 YAML là 900 nhưng V151 override runtime 1.000; không coi kết quả benchmark900 tương đương thí nghiệm mới1000. Lúc khởi tạo 131.072 transitions (~128 vector steps) chưa cập nhật; nếu chạy hết 20.000 vector steps U4 sẽ có khoảng 79.492 learner updates.

## Những gì đã kiểm thử thực tế
- 15/15 V151 unit tests PASS. Training source V149 không bị ghi đè; learner canonical SHA b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135; V103 YAML SHA 3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5.
- Vast mới RTX3060, PyTorch 2.7.1+cu118, Warp1.18.0+cu12, host RAM31GiB, VRAM12GiB, disk32GiB, driver550.120; matplotlib3.10.9, wandb0.31.2, huggingface_hub1.33.0.
- MASAC canonical V149 masked alpha E1024/B2048/H8: 1.024 episodes hoàn thành, 7 U1 updates, validation4/test4 PASS.
- MATD3 canonical E1024/B2048/H8: 1.024 episodes hoàn thành, 7 U1 updates, validation4/test4 PASS.
- MASAC E1024/B2048/H8/U4: 1.024 episodes hoàn thành, **28 optimizer updates**, validation4/test4 PASS.
- MASAC H1000 E64: 64 episodes có length1000, validation4/test4 PASS; **0 SGD updates** vì test dài chỉ kiểm physics.
- W&B real offline .wandb file lưu được, không có WANDB_API_KEY. HF 5 ZIP shards local có SHA256, **chưa upload** do thiếu HF_TOKEN.
- PNG/SVG và CSV từ actual validation checkpoint đã sinh; chỉ 1 checkpoint trong smoke, không chứng minh convergence.
- Trên Vast đã **khởi chạy** training dài với --offline-ok vì W&B/HF credentials chưa có, chạy MASAC trước rồi MATD3 tuần tự. Status realtime thuộc job remote, không thể mặc nhiên tuyên bố 20K đã hoàn tất.

## Cách xem lệnh và chạy
Workspace Vast: /workspace/uav_network_v149_audit/source
Python: /workspace/uav_network_v149_audit/.venv/bin/python

Xem kế hoạch, không khởi chạy:
    /workspace/uav_network_v149_audit/.venv/bin/python scripts/gpu/v151_launch.py --algorithm both --offline-ok

Thực thi hai thuật toán MASAC rồi MATD3 với token W&B/HF đã cấu hình (trực tuyến):
    /workspace/uav_network_v149_audit/.venv/bin/python scripts/gpu/v151_launch.py --algorithm both --execute

Cho phép offline W&B/HF ZIP local:
    /workspace/uav_network_v149_audit/.venv/bin/python scripts/gpu/v151_launch.py --algorithm both --execute --offline-ok

Dùng environment variables WANDB_API_KEY, HF_TOKEN qua secret manager, KHÔNG ghi vào Git, logs, ZIP. W&B version0.31.2 mặc định API CoreWeave Forge, UI forge.coreweave.com/wandb (không ghép API base từ URL run), xem nguồn https://github.com/wandb/wandb . W&B online nếu có key; nếu thiếu phải dùng --offline-ok. Token thiếu => không có URL mới online.

## Snapshot BenchMARL: tương đồng và khác biệt
BenchMARL có checkpoint_interval tính theo collected frames, checkpoint_at_end, keep_checkpoints_num=3, exclude_buffer_from_checkpoint, restore_file, hỗ trợ W&B/CSV/JSON marl-eval: https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/conf/experiment/base_experiment.yaml
V151 chuyển validation cadence từ frames sang actual completed training episodes để người dùng dễ quản lý; mỗi checkpoint vẫn ghi frames thật = vector_step*1024. Model snapshots dạng step*.pt giữ 3 gần nhất, best.pt và final.pt độc lập. Best rank: tỷ lệ full15 -> delivery -> coverage -> raw episodic return. Heldout test 1000 episodes chỉ đánh giá best once, không chọn best dựa final test.

**ĐIỂM CHƯA TƯƠNG ĐƯƠNG BenchMARL**: V151 hiện chưa bật full-state resume. Model-only không chứa CPU replay 500K, Warp world, RNG, partial running episodes; không thể tiếp tục đúng từ vector step cũ. Với 32GiB disk full-state 12+ GiB dễ cạn disk khi atomic rewrite. Nếu cần exact resume phải thuê persistent volume/ổ lớn và kiểm interrupted-vs-continuous parity rồi mới bật checkpoint_interval. Không được claim resume chỉ vì có model.pt.

## W&B chính: live visualization
Đề xuất panels cùng trục X time/true_transitions, chia1e6 trên chart:
- validation/return/mean, validation/return/iqm: episodic return thực, dùng vẽ reward sample-efficiency.
- train/episode_return_mean: return các *completed episodes trong cửa sổ logging*, không phải reward một bước.
- train/step_environment_reward_mean, reward_trace/reward_mean, reward_trace/reward_std: reward một bước.
- validation/gcs_delivery_pct/mean, validation/team_coverage_pct/mean, validation/full15_success/mean, validation/false_confirmed_cells/mean, validation/battery_pct/mean.
- optimizer/critic_loss, optimizer/actor_loss, optimizer/alpha_mean (MASAC), optimizer/learning_rate.
- safety/shield_intervention_mean, safety/*, termination/*; train/training_episodes_completed; time/vector_step; time/true_transitions.
- test/* chỉ xuất hiện sau final heldout; không dùng để lựa chọn checkpoint.

Hình IQL/MAPPO/VDN/IPPO người dùng gửi là các thuật toán khác; hiện V151 chỉ train MATD3/MASAC, không vẽ đường giả. Y normalized return trong screenshot khác y raw episodic return; không được gọi raw return là normalized return.

## Hugging Face chính: backup lossless compressed data
HF dataset mặc định duy95/uav-search-diagnostics, đường dẫn khi có HF_TOKEN:
runs/<run_id>/v151/<algorithm>/seed-44/logs/{progress,optimizer,reward,validation,test}_<byte_range>_<sha>.zip
runs/<run_id>/v151/<algorithm>/seed-44/models/{best,final,snapshot_0,1,2}_<sha>.pt
ZIP có SHA256_MANIFEST.json + true JSONL. Dù không có token thì tạo ZIP local, báo mirror_report.hf_mode=local_zip_only, uploaded_shards=0. Không upload CPU replay mặc định.

## Plot ra hình tương tự, không fabricate normalized
Lệnh chạy khi đã có 2 run:
    python scripts/gpu/v151_plot.py \
      --run MATD3:/workspace/path/matd3/result.json \
      --run MASAC:/workspace/path/masac/result.json \
      --output-dir outputs/v151_plots \
      --ema-alpha 0.25

Sinh sample_efficiency_points.csv, sample_efficiency.png/.svg, plot_manifest.json. X = world transitions (millions), Y = raw episodic validation return. Có thể normalize với fixed external R_low/R_high trước training theo (R - R_low)/(R_high - R_low) nếu report thực sự định nghĩa baseline; truyền --normalized-low / --normalized-high. Không tự chuẩn hóa theo min/max sau train. EMA là smoothing để xem, raw JSONL/CSV lưu nguyên. Một training seed không có bootstrap confidence band giữa seeds, không cần đa seed ở pilot.

## Xung đột còn lại
Xem reports/V151_REMAINING_CONFLICTS_VI.md. V150 full CPU regression vẫn 795 PASS, 10 FAIL, 33 SKIP trước V151; V151 unit15/15 PASS và 4 GPU smoke. V151 generated runner có649 lines, vi phạm source policy MAX500. Chưa chứng minh 20K hội tụ, exact resume, E1024 horizon1000 full learner endurance, Warp vs SimPy parity, DS high-conflict full Warp parity, no-leakage paper-quality/CI hay W&B/HF remote.

## Source layout
- source/: full V149+V151, scripts/gpu/run_v151_episode_rollout.py, v151_launch.py, v151_tracking.py, v151_plot.py.
- patch/: phiên bản độc lập của V151 modules + patch/generated runner.
- build_v151.py: source transform anchored from exact V149 runner, detects changes.
- tests/: 15 unit tests.
- reports/: tests, hashes, GPU run metrics & current conflict report.
- logs/gpu/: actual JSON/JSONL, local ZIP shards, W&B offline file, plot PNG/SVG; không kèm model checkpoint lớn.
