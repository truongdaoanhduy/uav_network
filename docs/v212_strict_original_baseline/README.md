# V212 — Kiểm toán nguyên nhân tanh saturation, bảo toàn MASAC/MATD3 nguyên bản

**Ngày:** 02/12/2026. **Baseline lineage:** V211 commit `15c22fe8563e9e2623f0be1921d5108213c5e82c`.
**Chính sách:** ĐÂY LÀ BẢN BÁO CÁO, KHÔNG PHẢI THUẬT TOÁN MỚI. Không sửa reward, shield, observation, actor/critic, loss, entropy hoặc optimizer. Original V208 `raw` là baseline; V211 `map_affine` và `reference_center` CHỈ là ablation cũ.

## 0. Subtasks và trạng thái thực hiện
1. **Môi trường GPU:** cài mới `requirements.txt` bằng Python 3.10.22 trên Vast RTX3060 12GB. Đã cài và kiểm tra PyTorch 2.7.1+cu118, Warp 1.18.0+cu12, NumPy 2.2.6, cả hai editable packages, GPU CUDA và tensor FP32. PASS.
2. **Đối chiếu baseline với original code:** `uav_network/algorithms/baselines/canonical_continuous.py` byte-identical V211; kịch bản V157 byte-identical; LR3e-4, delay2 của MATD3 đã tồn tại; MASAC KHÔNG CÓ policy delay. PASS.
3. **Phân tích log cũ và real-GPU tái lập:** đọc toàn bộ V211 paired Val100, quan sát t=0, optimizer JSONL, reward JSONL; tái lập 2×240 vector step E1024 trên Vast mới. PASS.
4. **Research:** so sánh TD3 original code/paper, SAC original paper, Matheron et al. về spontaneous actor drift và nghiên cứu tanh bypass negative result. Đã tìm/đọc và tách evidence khỏi inference. PASS.
5. **Causality gate:** chưa đo trong lúc backprop `∂Q_i/∂a_i`, chưa tách riêng ảnh hưởng critic extrapolation, shield, reward và semantics điều khiển. **CHƯA CHỨNG MINH nguyên nhân gốc DUY NHẤT**; không được biến giả thuyết thành kết luận.
6. **Đóng băng baseline:** giữ nguyên source và scenario SHA; không áp bất kỳ remedy không nguyên bản nào. PASS.

## 1. Baseline gốc chính xác, không nhầm hybrid legacy
Cốt lõi **ĐANG DÙNG**:
- `uav_network/algorithms/baselines/canonical_continuous.py` SHA-256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`.
- `research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml` SHA-256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`.
- `configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml`: learning_rate = `0.0003` cho MATD3/MASAC; MATD3 `policy_delay: 2`; MATD3 `target_noise_std: 0.2`, `target_noise_clip: 0.5`, `exploration_noise_std: 0.1`, gamma0.99, tau0.005; MASAC entropy-alpha tự động, update actor MỖI optimizer step.
- Models independent per UAV, MLP [256,256] ReLU, tanh 2XY. Critic centralized twin networks. Không BatchNorm/LayerNorm, Huber, clipping gradients, pre-tanh regularization, learned comm action hay custom entropy hack.
- Communication is **fixed event-driven routing rule**, không phải trained discrete action. V157 6 UAV, 15 mục tiêu tĩnh, 1000 bước, 1km².
- Baseline launch: `--baseline-mode canonical_continuous --replay-action-mode raw --replay-backend cuda_compact_fp32 --fp32-matmul-precision highest --lr-schedule constant`. `runtime.amp_mode = off`, no AMP/TF32.
- Legacy `uav_network/algorithms/baselines/vanilla.py` chứa `GPUHybridReplayBuffer` FP16, nhưng **không phải learner/replay active** trong V208/V211 canonical runner. Không suy diễn lỗi của baseline từ code cũ đó.
- Mặc dù gọi “vanilla”, đây là **áp dụng TD3/SAC vào CTDE nhiều tác nhân**, không phải sao chép nguyên bản thuật toán đơn tác nhân vào môi trường 6 UAV; bất kỳ yếu tố môi trường, MAC và safety khác biệt phải trình bày rõ ở paper.

## 2. Kết quả GPU mới (real, seed44, RTX3060, FP32)
Runtime: E1024 / B2048 / 4 updates per vector step / replay262144 / raw observations / raw action stored / 131072 learning starts / MATD3 uniform warmup 131072 rows. Bounded stop 240 vector steps = 245760 true transitions, 452 optimizer updates; **checkpoint diễn giải tại step200**, không phải train 20k hoàn thành.

| Metric checkpoint step200 / training last step240 | MATD3 raw d2 LR3e-4 | MASAC raw LR3e-4 |
|---|---:|---:|
| Mean abs pre-tanh (64 worlds × 6 UAV × 2 XY, t=0 seed44) | 7.033884 | 0.071973 |
| fraction `abs(tanh(z)) > .99` | 1.0000 | 0.0000 |
| Mean tanh Jacobian `1-a²` | 1.44054e-5 | 0.991752 |
| Last actor gradient L2 (step240) | 2.05430e-5 | 0.0455439 |
| Last critic gradient L2 (step240) | 13.42076 | 18.84845 |
| Optimizer updates (step240) | 452 | 452 |
| Actual actor updates | 226 | 452 |
| `shield_cost_mean` step100 → step200 → step240 | 0.02446 → 0.62658 → 0.69564 | 0.03896 → 0.02990 → 0.02580 |
| Mean reward at step240 | -0.24883 | +0.27440 |
| Full 20k train completed? | NO | NO |
| Val100 rerun on NEW Vast? | NO | NO |

**Reproducibility:** Original MATD3/MASAC step200 probes trên Vast mới khớp đúng các giá trị cũ của V208/V211. 57 tests passed/2 skipped trên Vast mới. Hai runs đạt `overflow_checked_steps=240`, replay `cuda_compact_fp32`, FP32 probes true. Early termination `Training episode goal unmet by max vector steps: 0/20000` là **bounded smoke cố ý**, không phải lỗi học.

Dữ liệu gốc, optimizer/reward/progress JSONL, snapshots `actor_step00000000.pt, actor_step00000100.pt, actor_step00000200.pt` nằm ở:
- Vast: `/workspace/v212_evidence/`
- Sandbox: `/home/aduy/Documents/NCKH/UAV_V212_STRICT_VANILLA_AUDIT_20261202/real_gpu_evidence/`
- Sau copy đã chạy `rsync -aicn` **0 khác biệt**. *Không upload checkpoint nhị phân lên GitHub.*

## 3. Tại sao xảy ra saturation — phân loại mức độ bằng chứng

### A. CHỨNG MINH bằng toán và code
`a=tanh(z)`, `∂a/∂z=1-tanh²(z)`. Actor deterministic được tối ưu bởi `-Q_1(s,a)`, có dạng chuỗi gradient `∇θJ≈(∂Q_1/∂a)(1-a²)(∂z/∂θ)`. Khi z lớn, `(1-a²)` cực nhỏ → nhánh gradient đi qua tanh gần như tắt. Đây là **cơ chế bottleneck trực tiếp**, chưa nói điều gì đã đẩy z lên cao.

### B. ĐÃ LOẠI TRỪ các giải thích đơn lẻ
- **Không phải chỉ do FP16:** Active optimizer/replay dùng FP32; GPU mới đúng và tái lập collapse.
- **Không phải outlier vật lý hàng nghìn:** observation raw t0 min=-0.64 max=1, có 553 chiều và dữ liệu được scale từ encoder.
- **Không phải cứ map mọi chiều về [-1,1] là hết:** T0 input full L2 raw14.605 → uniform 2x-1 tăng22.634, và MATD3 vẫn 100% saturation.
- **Không phải chỉ do mean bias của 200 map constants:** ref-center t0 L2 giảm 3.646, nhưng MATD3 LR3e-4 d2 vẫn 100% saturation. Ref-center LR1e-4 d4 giảm 0% tại step200 nhưng 66.8% tại step1000 và Val100 Return giảm.
- **Không phải do thiếu warmup TD3:** actual MATD3 131072 random uniform rows trước learning starts (verified in logs).
- **Không thể áp policy delay 2 cho MASAC:** không tồn tại delayed policy actor update trong baseline SAC.

### C. CÁC NGUYÊN NHÂN ỨNG VIÊN CHƯA TÁCH BIỆT
1. **Critic-driven action drift:** actor max `Q_1` có thể liên tục được cập nhật hướng tới ±1 kể cả khi Q sai hoặc Q có bề mặt lợi thế ngoài vùng dữ liệu. Cần đo `dQ_i/da_i` trên batch trước/sau update và (Q(s,a_raw)) vs (Q(s,a_exec)). `critic_grad_norm_l2` trong log là *gradient theo THAM SỐ critic*, KHÔNG phải `dQ/da`.
2. **Reward feedback/rank-poor signal:** V211 raw reward step1 +9.9565, sau step501 -0.39964 và step999/1000 khoảng -0.4003, rất ít variation ở cuối horizon; Q có thể gần flat. Chỉ là mối liên hệ, cần thống kê reward components, positive/zero transition density theo actor learning window.
3. **Shield / proposed-vs-executed:** `replay_v84.py` với mode raw lưu action do actor đề xuất, môi trường tiến triển theo safety shield. Shield cost `Σ [(v_candidate-v_safe)/v_max]²` tăng đáng kể với MATD3, và vẫn thấp ở MASAC; phản ánh action mismatch. Đây có thể là thuộc tính MDP “shielded transition” hợp lệ chứ KHÔNG chứng minh sai replay, và không đủ chứng minh tạo ra saturation.
4. **High-dimensional state representation:** 100 unknown=1 và 100 AoI=1, t0 obs norm14.605. Đây là mean bias / uncentered moment, không phải outlier. State critic còn lớn; conditioning có thể tác động gradient nhưng ref-center alone thất bại.
5. **Exploration vs deterministic actor:** MATD3 Gaussian action noise tác động lên executed action bên ngoài policy gradient, còn MASAC tối ưu entropy của squashed stochastic policy, có cơ chế giữ stochasticity; chỉ so sánh 1 seed/early-run chưa nói được nguyên nhân thống kê hoặc độ ưu việt lâu dài.

**Hiện chưa có phép đo phản chứng độc lập đủ để tuyên bố nguyên nhân gốc đơn nhất.** Bước nghiên cứu tiếp theo là **diagnostic read-only** (không sửa loss): log trực tiếp `dQ1/da, dQ2/da`, distribution proposed-vs-safe, Q extrapolation, reward attribution, và paired multi-seed/eval dài; phân tích sau mới quyết định ablations trên nhánh riêng.

## 4. Literature và các remedy được nghiên cứu nhưng KHÔNG bật trong baseline
1. **Fujimoto et al., ICML 2018 (top conference, không phải Q1 journal)** — *Addressing Function Approximation Error in Actor-Critic Methods* https://proceedings.mlr.press/v80/fujimoto18a.html ; official implementation https://github.com/sfujim/TD3/blob/master/TD3.py . Supports twin critics, actor delay d=2, target policy smoothing; default author-code Adam LR3e-4. **All active**, không đổi.
2. **Haarnoja et al., ICML 2018 (top conference, không phải Q1 journal)** — *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor* https://proceedings.mlr.press/v80/haarnoja18b.html . Explains role of max entropy and stochastic actor; active MASAC canonical.
3. **Ackermann et al. 2019, arXiv preprint** — *Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics* https://arxiv.org/abs/1910.01465 ; MATD3 extension. KHÔNG ghi Q1/A* vô căn cứ.
4. **Matheron et al., ICANN / Springer 2020 (peer-reviewed conference, không phải Q1)** — *The problem with DDPG: understanding failures in deterministic environments with sparse rewards* https://arxiv.org/abs/1911.11679 . Reward-free experiment still sees spontaneous deterministic actor drift to bounds and piecewise-flat Q deadlock. Proposed remedies (reward shaping, Q argmax actor regression, SAC) **change method/problem**; not applied to vanilla.
5. **Shamass 2026 arXiv preprint (NOT Q1 peer-reviewed)** — *Unthrottling the Tanh Jacobian in SAC: A Negative Result...* https://arxiv.org/abs/2609.09478 . Straight-through gradient bypass produced policy saturation ~99% and poor performance in a toy, no consistent MetaDrive gains. Strong warning against blindly bypassing tanh derivative.
6. **Henderson et al., AAAI 2018 (conference)** — *Deep Reinforcement Learning that Matters*, https://arxiv.org/abs/1709.06560 , seed and evaluation sensitivity. Không suy kết quả 1 seed/1 short smoke thành convergence.

**Remedy candidate thường được công bố:** observation/reward standardization, entropy actor, delayed updates, gradient regularization, replay reformulation, policy regression, Beta policies, action scaling and safety-aware learning. Các cách này có thể cần ablation ở phiên bản sau và/hoặc thay đổi objective. **KHÔNG dùng** chúng để đánh tráo baseline original MASAC/MATD3.

## 5. Lệnh kiểm tra và chạy lại trên Vast mới
```bash
source /workspace/.venv-uav-v211/bin/activate
cd /workspace/uav_v211_baseline_audit_20261202
python -m pytest -q tests/test_v85_canonical_baseline_and_scenario_audit.py tests/test_v86_canonical_numerical_contracts.py tests/test_v206_pure_vanilla_kaggle_u4_val100.py tests/test_v208_20k_vanilla_gradient_forensics.py tests/test_v209_matd3_actorlr_delay_no_algo_change.py tests/test_v211_fixed_observation_preprocessing.py
python scripts/gpu/v211_gpu_preprocessing_probe.py --algorithm matd3 --mode raw --actor-lr 0.0003 --policy-delay 2 --uniform-warmup-transitions 131072 --steps 240 --output-dir /workspace/v212_evidence_new/matd3_raw --execute
python scripts/gpu/v211_gpu_preprocessing_probe.py --algorithm masac --mode raw --steps 240 --output-dir /workspace/v212_evidence_new/masac_raw --execute
```

Các lệnh này chỉ train **240 vector steps** có chủ đích. Không đánh đồng 20k episode được khai báo ở target với 20k hoàn thành; `val100_complete` false vì không chạy Val100 mới. Không có thay đổi thuật toán do V212.

## 6. Kiểm toán checkpoint t=0 / t=100 / t=200 (bổ sung sau GPU smoke)

Đã chạy **read-only** cùng bộ quan sát V157 cố định gồm 64 worlds × 6 UAV × 2 action coordinate (768 tọa độ) qua các checkpoint 0, 100 và 200 trên GPU mới; chính sách không thay đổi, checkpoint gốc không ghi đè:

| Algorithm | Step 0 pre-tanh / saturation | Step 100 pre-tanh / saturation | Step 200 pre-tanh / saturation |
|---|---:|---:|---:|
| MATD3 original LR3e-4 delay2 | 0.059041 / 0% | 0.059041 / 0% | 7.033884 / 100% |
| MASAC original LR3e-4 | 0.057682 / 0% | 0.057682 / 0% | 0.071973 / 0% |

- **Mạnh hơn test observation t=0:** cả hai actor **không saturation trước khi optimizer chạy**. Với 131072 transition của 1024 env, optimizer bắt đầu sau vector step 128. MATD3 chỉ collapse ở bước 200, sau khi learning bắt đầu. Điều này phản bác giả thuyết "tanh saturation xuất hiện ngay từ input hoặc khởi tạo mạng dù chưa học".
- Tuy nhiên diễn biến **sau khi học** chưa tách được Q-gradient drift, reward plateau, safety shield action mismatch hay critic extrapolation thành nguyên nhân chính. Tuyệt đối không ghi đây là proof cho một cơ chế đơn nhất.
- MASAC vẫn 0% saturation step200; không suy ra chắc chắn MASAC sẽ hội tụ sau 20k episodes.
- Số liệu và hash trong `/home/aduy/Documents/NCKH/UAV_V212_STRICT_VANILLA_AUDIT_20261202/V212_REAL_GPU_SUMMARY_20261202.json`. Đây là file *local Sandbox*, không phải artifact source trong GitHub.
