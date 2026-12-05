# V255 — test trên Vast CUDA sau khi thêm 2 BatchNorm ẩn

Ngày: 05/12/2026. Source xuất phát: V254 commit `ca7985f679328e0e8e6d4041749ec6f37f0925b4`. Architecture: `Linear(553,256) → BN(256) → ReLU → Linear(256,256) → BN(256) → ReLU → Linear(256,2) → Tanh` (tanh trong canonical MATD3 action/update path). Không thay Critic, MASAC, scenario V254 hoặc baseline vanilla. Không dùng V248 one-BN/scale.

## GPU smoke thực tế (NVIDIA RTX 3060 12GB, Torch 2.7.1, FP32)

Mỗi seed train 512 env × 160 vector steps (81.920 transition); batch=256, replay_capacity=16.384, learning_starts=1.024, updates_per_step=1, policy_delay=2, 159 Critic updates, 79 Actor updates. Run trên V254 40-target rooftop, seed 44/45; eval deterministic 4 episode × 1.200 steps riêng ở seed 10044/10045. Các episode train chưa kết thúc vì chỉ mới chạy 160/1200 steps: `episodes_ended_total=0` là bình thường, không phải mission failure.

| Chỉ số | Seed 44 | Seed 45 |
|---|---:|---:|
| Status | V84_ROLLOUT_COMPLETED | V84_ROLLOUT_COMPLETED |
| Critic updates | 159 | 159 |
| Actor updates | 79 | 79 |
| BN batches tracked trên mỗi Actor | [79,79] | [79,79] |
| Heldout tanh saturation `abs(a)>0.99`, alive axes | 60.335% | 22.975% |
| Heldout mean `abs(pre_tanh_logit)` | 2.7354 | 2.3470 |
| Heldout mean return | -229.003 | -410.293 |
| Heldout GCS target delivery % | 16.25 | 3.75 |
| Heldout team legal coverage % | 27.752 | 5.576 |
| Full 40 targets success | 0/4 | 0/4 |
| Heldout safety failures | 0/4 | 0/4 |
| Train safety failures | 0 | 0 |
| Train braking-margin warnings (không phải collision) | 3962 | 489 |
| Eval NaN / Inf actor | 0 | 0 |
| Online/target BatchNorm running buffers synced | PASS | PASS |
| Integration and safety gate | PASS | PASS |

**Kết luận giới hạn:** phương án đúng kiến trúc và có thể thực hiện gradient update trên GPU. Saturation không biến mất; hai seed khác nhau mạnh về saturation, delivery và coverage. Không có bằng chứng hội tụ hoặc cải thiện so với baseline vanilla trong run ngắn này. Một lần đánh giá 4 heldout episode/seed không đủ thống kê. Muốn kết luận khoa học cần long-run và so sánh paired seeds với vanilla trong cùng V254 MDP.

## Bằng chứng file (Vast)

- `/workspace/v255_matd3_two_hidden_bn_rooftop_s44.json`: SHA256 `0614473ac811949a71e05a70f057a28d9751b0ddd5eb892b48fd819dfb067ee0`
- `/workspace/v255_matd3_two_hidden_bn_rooftop_s45.json`: SHA256 `b65baca3fb91c10847dbe3bb29a2a4e0c66a56af72ca44fb2e51c6dec2324862`
- `/workspace/v255_matd3_two_hidden_bn_rooftop_s44.pt`: SHA256 `c6e0df7aed4681be12b3d7a33ecdbe5e01a2f960d4a552c45d1b988dad143ec5`, model-only full learner checkpoint (~188 MiB). Seed 45 checkpoint tương tự trên Vast.
- `/workspace/v255_matd3_two_hidden_bn_rooftop_s44.progress.jsonl`, `.stdout.log` và tương đương seed45.
- Không bao gồm full 188 MiB checkpoint vào GitHub source; không tạo release hoặc tự đẩy dữ liệu checkpoint lên cloud khác.

## Kiểm thử kỹ thuật

- `tests/test_v255_matd3_actor_hidden_bn.py`: cấu trúc layer đúng, init Linear/critic parity với vanilla, BN counters mỗi delayed actor update, rollout 1 world, không mutate BN stats ở inference, checkpoint roundtrip và format strict, hành động finite/safe, đồng bộ target, CLI chặn sai mode, guard batch≥2, trường hợp mọi UAV inactive.
- `tests/test_v248_matd3_actor_bn.py` và `tests/test_v85_canonical_baseline_and_scenario_audit.py`: regression V248, actor vanilla và chính sách source 500 dòng.
- 100x-solo train-selected gates: diff check và V255-targeted test trên Sandbox PASS, là SELF-REVIEW, không có AI reviewer độc lập.
- Phạm vi run không chứng minh deterministic restart từ full replay state vì BN variant chưa hỗ trợ P02 full-state resume. Module code nạp model-only `.load` thành công trên unit test.

## Full active regression sau sửa

- Vast GPU: **242 passed, 0 failed, 0 skipped**; lệnh pytest gồm V240–V255, test V248 và V85; log `/workspace/v255_matd3_two_hidden_bn_active_cuda_20261205.log`.
- Sandbox CPU: **183 passed, 59 skipped**, không có thất bại, những bài CUDA bị skip trên CPU đã thực thi trong suite Vast. Log `/tmp/v255_bn_active_cpu_20261205.log`.
- Seed 45 model-only full checkpoint SHA256: `76b89e6791acbfaee53fb6db5f811f38e2d5c0574331a23e54519101e9339673`.
- Source policy `run_v81_real_rollout.py` vẫn đúng giới hạn **500 dòng**; old vanilla canonical `canonical_continuous.py` không sửa.
