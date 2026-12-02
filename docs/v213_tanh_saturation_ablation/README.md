# V213 — Báo cáo kiểm chứng thực nghiệm các giải pháp tanh saturation

Ngày 02-12-2026; source gốc V212 commit `81ecf0d6ba5023fa0b478010d0b9284149fd42a3`; nhánh nghiên cứu riêng `experiment/v213-tanh-causal-ablation-20261202`.

## 1. Điều kiện so sánh

GPU RTX 3060 12 GiB; NVIDIA Warp 1.18.0; PyTorch 2.7.1 CUDA; E=1024 Warp environments; seed=44; bản đồ V157 1 km², 6 UAV, 553 observation chiều, 2 action XY; B=2048, U=4, FP32 learner + replay `cuda_compact_fp32`, `torch.set_float32_matmul_precision('highest')`; replay=262144; uniform TD3 warmup 131072 mẫu; learning_starts=131072; Adam actor/critic learning_rate=3e-4; MATD3 delay=2; MLP [256,256] ReLU; raw observation; raw proposed action replay; reward/shield/scenario giữ nguyên.

Chỉ các hàng ghi U hoặc batch khác mới thay cấu hình đó. Phép đo 64 fixed initial V157 worlds, 6 UAV × 2 actions = 768 số action. Ngưỡng saturation = `abs(tanh(z))>0.99`. T0/T100 checkpoint trước learning, T200 sau learning. H1000 ghi được 1024 episode hoàn chỉnh trên train nhưng **không phải train 20k**. Val100 là 100 heldout worlds, seed=144044, horizon1000, cùng bộ thế giới với từng actor; ghi rõ step checkpoint.

Core learner hash: `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`. Scene hash `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`. Các file này vẫn byte-identical.

## 2. ĐỐI CHỨNG GPU: cái nào hoạt động và cái nào không

| Phương án (MATD3 nếu không ghi rõ) | `|a|>.99` T200 | Mean abs pre-tanh T200 | Kết luận chính xác |
|---|---:|---:|---|
| MATD3 vanilla U4 B2048 | **100%** | 7.033884 | Collapse tái hiện |
| MASAC vanilla U4 B2048 | **0%** | 0.071973 | Chưa collapse tại T200 (khác objective, không phải sửa MATD3) |
| MATD3 vanilla U2 B2048 | **100%** | 6.543691 | **Không giải quyết** |
| MATD3 vanilla U1 B2048 | **83.333%** | 4.416478 | **Chỉ giảm tốc độ collapse**; actor update giảm từ 226 xuống 56 |
| MATD3 vanilla U4 B4096 | **100%** | 7.033575 | **Không giải quyết** |
| MATD3 B8192 | NOT RUN | NOT RUN | Runtime V200 guard chặn, không có kết quả GPU; không được viết OOM hoặc thất bại do học |
| MATD3 bản đồ map_affine 2x-1 / reference_center | 100% trong V211 (chi tiết ở evidence V211) | Xem log V211 | **Không đủ**: không chữa bằng cách đổi range hoặc mean bias |
| MATD3 actor logit L2 `1e-3` (Ackermann-style) U4 B2048 | **0%** | 2.338236 | Có hiệu lực *trong tiêu chí saturation*, nhưng can thiệp thuật toán và chưa chứng minh return tốt hơn |
| MATD3 L2 như trên tới T1000 | **0%** | **2.017136** | Tồn tại trong 1000 vector steps / 1024 complete episodes, tanh derivative0.080419 |
| SOP normalization trên checkpoint vanilla T200 | 0% *hậu xử lý, không train* | Effective mean=1.0 | **Chưa kiểm chứng là giải pháp RL**; do 2D action, `|z_normalized| <= 2` khiến `tanh` không saturate theo toán, nhưng mean abs action bị thay đổi0.24059 và chưa có rollout/eval theo policy SOP |

### Cơ chế và giới hạn

Ở baseline, `a=tanh(z)`, đạo hàm `da/dz=1-a²`; sau learning starts vector-step128, `|z|` của MATD3 lên7.03, `1-a²`≈1.44e-5 ở T200 làm actor backprop gần như đóng. Đây là cơ chế trực tiếp đã chứng minh bằng checkpoint, không chứng minh upstream cause riêng biệt.

Giảm U giảm actor updates trong cùng thời gian môi trường: T200 U1 chỉ 56 actor updates so U4 226, vì vậy 83.3% saturation không có nghĩa hết lỗi. Tăng B lên4096 vẫn 100%. Uniform(-1,1) warmup và FP32 đều đã hoạt động trong baseline. Input raw không có outlier hàng nghìn, song có 200 map features constant1 và mean bias; V211 đã chứng minh naive 2x-1 hoặc reference centering không chữa dứt collapse.

Ackermann source gốc thực sự dùng regularizer `p_reg=mean((actor raw distribution parameters)^2)`, weight1e-3. V213 tạo subclass riêng `AckermannPRegMATD3`, actor loss `-Q1 + 1e-3*mean(pre_tanh²)`, vẫn giữ 6 critic twin/6 actor, FP32, LR3e-4, delay2, reward/shield nguyên bản. Chỉ bật khi có flag **`--v213-matd3-pre-tanh-reg`**. Không gọi đây là *strict vanilla*, không chuyển vào nhánh gốc và không bật mặc định.

## 3. Val100: chính sách có tốt lên không?

**Cả ba sử dụng cùng 100 thế giới V157 validation** (seed144044), đủ100 tập×1000 bước, evaluator `scripts/gpu/v209_paired_val100_one.py`. Val100 chọn actor-only checkpoint, deterministic policy.

| MATD3 checkpoint | Return ↑ | GCS delivery ↑ | Team coverage ↑ | Full 15 success | Safety failed |
|---|---:|---:|---:|---:|---:|
| Vanilla, step200 | **-159.737439** | 32.733333% | 38.2500% | 0 | 0 |
| Ackermann logit L2, step200 | **-156.310842** | 33.200000% | 38.7800% | 0 | 0 |
| Ackermann logit L2, step1000 | **-162.070345** | 32.133333% | 38.3550% | 0 | 0 |

L2 tại checkpoint200 cải thiện so với vanilla200 khoảng **+3.4266 Return**, **+0.4667 điểm phần trăm delivery**, **+0.53 điểm coverage**. Nhưng cùng L2 checkpoint1000 **suy giảm** Return và delivery so với vanilla200, trong khi saturation vẫn 0%. Không có bằng chứng cải thiện nhiệm vụ bền vững.

GPU train log L2 tại vector step900 `shield_cost_mean≈0.66658`, `training_reward_mean≈-0.40045`; mức can thiệp shield và reward plateau vẫn nặng dù tanh không bão hòa. **Đây là phản chứng mạnh đối với suy luận "hết saturation là đã sửa xong bài toán"**. Tuy nhiên không đủ để khẳng định shield là nguyên nhân làm reward plateau; `shield_cost` là squared velocity correction, KHÔNG phải tỉ lệ va chạm hay can thiệp.

## 4. Đánh giá các giả thuyết gốc — chưa được chứng minh và lý do chưa chọn

1. **Safety shield action aliasing / mismatch.** Source `scripts/gpu/replay_v84.py`: `raw` stores proposed action, Warp dynamics execute shielded motion. This is consistent with safe-environment (SE-RL) convention; not automatically bug. Experimental `executed` mode stores safe **velocity** / `v_max` into policy’s **direction/acceleration** action slot; this is not a verified inverse transform. If treated as same action, policy gradient semantics can become wrong. Thus no unconditional fix and no GPU claim, despite valid TMLR2026 paper about action aliasing; need correct action-level mapping and Q/∂Q diagnostics.
2. **Critic `∂Q1/∂a` drift/extrapolation.** Actor optimization `-Q1` may push logits to bounds, but `critic_grad_norm_l2` recorded measures gradients of critic *parameters*, not `∂Q/∂a`. This exact gradient is not captured in V213; upstream contribution **unconfirmed**.
3. **Sparse/plateau reward.** Prior V211 observed late reward near -0.4003 and V213 p_reg near -0.40045 at step900; plausible low-information learning dynamics, not an identified causal root. Reward shaping would change environment and benchmark; don't silently alter frozen scenario or reward.
4. **Centralized high-dim state / phase-synchronized replay.** State3318 vs joint action12 and initial maps constants can impair conditioning, but no causal ablation isolated from actor updates; reference-centering did NOT solve.
5. **Algorithmic pre-tanh L2** helps numeric saturation but not Val100 persistent improvement. It's a candidate *proposed method*, not original baseline. Further full20k/multi-seed and critic-action-gradient / replay-shield analysis needed before adoption.
6. **SOP output normalization** with 2 coordinates mathematically prevents `|a|>0.99` per forward even on bad actor: after offline SOP transformed checkpoint200, action change mean0.24059 (large). No policy rollout/training for SOP; no return improvement claim.
7. **Straight-through bypass `tanh` Jacobian:** no V213 GPU trial; recent arXiv negative result warns of action boundary collapse. Not recommended blindly.
8. **Tuning LR/delay** from 3e-4,d2 violates the exact baseline constraint; previous V211 actor LR1e-4, delay4 only deferred and later Val100 worse; not carried into production.

## 5. Verdict / Apply only validated, in isolated opt-in

- **KEEP** original V212 vanilla MATD3/MASAC as untouched scientific control: source and scene hash immutable.
- **IMPLEMENTED AS OPT-IN ONLY:** V213 Ackermann-style pre-tanh regularizer (flag `--v213-matd3-pre-tanh-reg`) with verified 0% saturation through T1000 and full Val100; **NOT PROMOTED** as a mission-quality fix, because return/delivery drift lower at 1000.
- **DO NOT ENABLE:** U1 as cure, U2, B4096, naive map affine, reference_center, executed replay shortcut, SOP offline normalization as if trained, raw derivative bypass. Each reason in sections2-4.
- Do not claim all possible remedies exhaustively GPU-tested. This is one rigorous bounded case study seed44; full20k or 5+ seeds untested.

## 6. Sources and implementation provenance

- Fujimoto, van Hoof, Meger, ICML2018, *Addressing Function Approximation Error in Actor-Critic Methods*, https://proceedings.mlr.press/v80/fujimoto18a.html ; code https://github.com/sfujim/TD3
- Haarnoja et al. ICML2018, *Soft Actor-Critic*, https://proceedings.mlr.press/v80/haarnoja18b.html
- Wang, Wu, Vuong & Ross, ICML2020, *Striving for Simplicity and Performance in Off-Policy Deep Reinforcement Learning*, https://proceedings.mlr.press/v119/wang20x.html ; code https://github.com/AutumnWu/Streamlined-Off-Policy-Learning
- Ackermann et al. 2019, MATD3, https://arxiv.org/abs/1910.01465 ; code https://github.com/JohannesAck/MATD3implementation (file `matd3/matd3/trainer/matd3.py`, actual p_reg1e-3)
- Lowe et al. NeurIPS2017 MADDPG, https://github.com/openai/maddpg (original p_reg1e-3)
- Markgraf et al. TMLR2026, *Safe RL Using Action Projection: Safeguard the Policy or the Environment?*, https://mlanthology.org/tmlr/2026/markgraf2026tmlr-safe/
- Li et al. ICML2023, *Parallel Q-Learning*, https://proceedings.mlr.press/v202/li23f.html
- Matheron et al. ICANN2020, https://arxiv.org/abs/1911.11679

**Scientific status:** ICML/NeurIPS are prestigious peer-reviewed international conferences but NOT Q1 *journal* quartiles; arXiv alone preprint, TMLR peer reviewed, specific year/category Q1 indexing not independently established. Cite correctly and avoid false labeling.

## 7. How to reproduce

Activate Vast Python `source /workspace/.venv-uav-v211/bin/activate`, `cd /workspace/uav_v212_strict_original_baseline_20261202`.

Use the same canonical command generated by `scripts/gpu/v211_gpu_preprocessing_probe.py --algorithm matd3 --mode raw --steps 240 --output-dir NEW_PATH` (dry-run). For isolated V213 ablation add **`--v213-matd3-pre-tanh-reg`** to the worker command, preserving its other flags. To reproduce the matched controls (U1,U2,B4096), see archived `worker_cmd.json`, `verified_summary.json`, `bounded_result.optimizer.jsonl`, actor snapshots and Val100 exact results. No new GPU execution is required to analyze these files.

Tests: pytest focused V213+V212+V211+V209+V208 **42 passed** after resolving a regression check by restoring the source runner (no deletion of existing baseline assertions). Complete 20k and test1000 were NOT run.

All evidence paths are provided under the ZIP evidence folder with a per-file SHA256 manifest. Treat optimizer exit status1 in bounded 240/1000-run as *intentionally unmet 20k target* only when the saved run’s world/overflow steps, counts and exact error match contract.
