# V220 — KIỂM TOÁN NGUYÊN NHÂN TANH SATURATION: FULL CODE + GPU THẬT

**Ngày: 02-12-2026.** Đọc bảng CSV V220_REAL_GPU_CAUSAL_INTERVENTIONS.csv, số liệu gốc trong thư mục V220_RAW_GPU_EVIDENCE và source script V220 của cùng archive.

## 0. KẾT LUẬN CÓ BẰNG CHỨNG CAO NHẤT

**Không thể quy Tanh Saturation chủ yếu cho kịch bản UAV, Safety Shield hay khởi tạo Actor sai.** Chuỗi cơ chế trực tiếp quan sát được là **Actor deterministic tối ưu −Q1 qua tanh + gradient Q(action) khác 0 (dù rất nhỏ/ngẫu nhiên) + Adam nhiều lượt cập nhật làm giá trị pre-tanh tăng tới biên ±1**. Phức tạp của môi trường, bản đồ 553 features, 3318-state Critic, input replay raw action bị alias bởi disk/gia tốc/Shield có thể khuếch đại và làm Q khó xấp xỉ, nhưng **không phải điều kiện cần** để xuất hiện hiện tượng.

Đây không phải bằng chứng Adam là bug hoặc TD3 gốc sai. Trong một số bài toán liên tục, action gần biên có thể là tối ưu; tuy nhiên trên V157 Tanh Saturation gắn với suy giảm Delivery/Coverage. Không đưa phần trăm giả Actor/Critic/Adam.

**Original code và V157 không sửa**. All ablation optimizer/objective/Q are DIAGNOSTIC ONLY.

## 1. VẾT CHỨNG CỨ / FREEZE VÀ CẤU HÌNH

- Thuật toán source file uav_network/algorithms/baselines/canonical_continuous.py SHA256 b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.
- YAML scenario_v157_ds_only_1km_step1000.yaml SHA256 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530.
- RTX3060 12GB, Warp1.18, PyTorch2.7.1+cu118, full FP32 compute/model/replay, lr_actor=lr_critic=3e−4, MATD3 policy_delay=2, independent agents, 6 UAV, 15 targets, 553 features/UAV, centralized Critic state3318 + 12 continuous actions, MLP [256,256] ReLU. E1024 B2048 U4, seed44, initial uniform warmup131072 transitions.
- Mỗi GPU run V220 chạy vector steps 240, 452 optimizer updates, checkpoint snapshots T0,T100,T200. Nhiều cơ chế sửa trong các run DIAGNOSTIC: reward = 0, all terminal, freeze Critic/Actor, Q action-blind, SGD Actor, high-epsilon Adam, SAC alpha→0; **không phải vanilla algorithms**.
- Đối chứng MATD3 V220 T200 ACTOR checkpoint tensor **bitwise-equal** V215 MATD3 original T200. Một train seed44; không phải 5–10 independent training seeds hoặc full 20k episodes.
- Tỷ lệ Tanh Saturation đo trên 64 initial-world observations, hành động tanh có |a|>0.99, không phải toàn bộ training-action frequency.

## 2. FULL FLOW V157 VÀ MÃ SOURCE TRỰC TIẾP

1. Scenario và Warp: 1000×1000m, dt1s, v_max15m/s, a_max5m/s², 66-candidate safety shield, network DCF/PHY, DS belief map. File research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py.
2. 6 local Actor MLP ReLU [256,256] input553 → z_i → a_i=tanh(z_i), exploration Gaussian0.1, output2 XY. Source canonical_continuous.py và scripts/gpu/v199_independent_bmm.py.
3. Decoder V157 mode0: d(a)=a/max(1,||a||). Desired velocity 15d(a). Accel limit ||Δv||≤5m/s mỗi bước. Safety Shield thực hiện v_safe; action lệnh đề xuất khác thực tế di chuyển.
4. Reward tổng cộng từ local DS discovery, GCS confirmed deliveries, false-confirm penalty, AoI, shield intervention, safety failure, v.v. Source research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py (reward components index0..7).
5. Source scripts/gpu/replay_v84.py, mode RAW: replay.add_batch(old,state,action,rew,nextobs,nextstate,term), tức Critic học Q(state, ACTOR COMMAND), **không phải** executed v_safe action. Kịch bản đã biến commanded action qua nhiều-to-one projections.
6. Source scripts/gpu/v199_independent_bmm.py, actor loss = mean of −Q1(state, own tanh Actor action substituted for its own replay action; other UAV actions fixed from replay). Critic Q1/Q2 twin Bellman MSE, Adam. MATD3 delayed policy update mỗi2 learner updates. Không LayerNorm, Huber, grad clip, cosine LR, extra regularizer.
7. Bắt đầu learner cập nhật khi replay có ≥131072 rows (=128 vector steps với E1024). U4 có 452 updates ở T240 và ≈226 Actor updates; với U1 vẫn có saturation83.33% ở T200.

## 3. TOÁN HỌC MẮT XÍCH NGUYÊN NHÂN

Tại agent i, Actor loss:

L_actor = − E[Q1(s, (a_replay_minus_i, tanh(z_i(o_i))))].

Gradient qua output:

dL_actor/dz_i = −(dQ1/da_i) · (1 − tanh²(z_i)).

Vì vậy, với Critic ∂Q1/∂a_i có một hướng ổn định (dù sai/nhỏ), gradient Actor sẽ đẩy logits theo hướng tăng Q1. Khi logits tiến sát ±∞ thì tanh→±1, Jacobian→0, mô hình khó điều chỉnh trở lại.

Adam theo tài liệu PyTorch: θ_new = θ_old − lr × m_hat / (sqrt(v_hat)+eps). Mặc định eps=1e−8. **Lưu ý:** giá trị mean abs ∂Q1/∂a≈0.0015 là gradient theo action chứ không phải mọi gradient theo tham số Actor, và không được coi một số này là chứng minh đầy đủ nếu thiếu các can thiệp optimizer.

Trên V217 gốc: update1 z≈0.061 sat0% Jac≈0.995; update64 z≈2.821 sat58.33%; update128 z≈5.253 sat91.67%; update256 z≈6.803 sat100%; update448 z≈7.744 sat100%, Jac≈2.86e−6. Output không bị bão hòa từ init.

## 4. 13 ABLATION GPU V220 CÓ ĐỐI CHỨNG — T200

| Algorithm | Intervention (thay đổi chỉ trong run chẩn đoán) | T200 saturation | mean |z| | |∂Q1/∂a| update448 |
|---|---|---:|---:|---:|
| MATD3 | Original vanilla control | **100%** | 7.0339 | 0.058421 |
| MATD3 | Freeze Critic ở ngẫu nhiên, Actor Adam gốc | **100%** | 5.0285 | **0.001493** |
| MATD3 | Reward learner = 0, environment giữ nguyên | **91.67%** | 4.4579 | 0.000236 |
| MATD3 | Tất cả replay terminal=true, bỏ bootstrap | **100%** | 7.0011 | 0.050331 |
| MATD3 | Freeze Actor optimizer | **0%** | 0.0590 | 0.022476 |
| MATD3 | Critic first-layer action weights bắt buộc =0 | **0%** | 0.0590 | **0.000000** |
| MATD3 | Actor SGD 3e−4, Critic vẫn học | **0%** | 0.0602 | 0.022277 |
| MATD3 | Critic freeze + Actor SGD 3e−4 | **0%** | 0.0590 | 0.001440 |
| MATD3 | Critic freeze + Adam Actor eps=0.01 | **0%** | 0.0933 | 0.001434 |
| MASAC | Vanilla entropy alpha≈0.175 | **0%** | 0.0720 | 0.018510 |
| MASAC | Freeze random Critic + giữ entropy | **0%** | 0.0088 | 0.001375 |
| MASAC | Ép entropy alpha gần0, Critic bình thường | **100%** | 10.6868 | 0.026887 |
| MASAC | Ép alpha gần0 và frozen random Critic | **91.67%** | 5.8121 | 0.001429 |

**Nguyên nhân và phản chứng có thể khẳng định:**

- Critic **đã học sai** không cần thiết để có saturation, bởi random fixed critic không học từ môi trường vẫn làm MATD3+Adam bão hòa100%.
- Reward môi trường không là điều kiện bắt buộc: reward0 vẫn91.67%; Bootstrapping không bắt buộc: all terminal vẫn100%. Điều này không phủ nhận các thành phần đó có thể thay đổi độ nhanh/mức độ saturation và hiệu quả nhiệm vụ.
- Khi không có gradient Q theo action, Actor không bão hòa; khi Actor không cập nhật, output init z≈0.059 không bão hòa.
- Adam có vai trò mạnh: frozen Critic Q gradient≈0.0015 + Adam eps1e−8 →100%, trong khi SGD lr3e−4 hoặc Adam eps1e−2 →0%. **Không khuyến nghị tự sửa optimizer baseline vanilla!**
- MASAC có entropy α≈0.175 →0% sat; α ép gần0 →100%, cả khi critic random fixed →91.67%. Điều này phù hợp với **squashing exploration problem** và hỗ trợ vai trò quan trọng của entropy.
- Không thể dùng một seed đo % đóng góp từng yếu tố; những can thiệp chồng lấn và thay đổi target objective.

## 5. KIỂM TRA KHỞI TẠO / OBSERVATION / CRITIC INPUT

- Mạng được dựng bằng plain nn.Linear + ReLU; PyTorch default nn.Linear init, **giống implementation tác giả TD3 sfujim/TD3.py** không có custom weights initialization. Input 553/features đã chuẩn hóa về miền xấp xỉ [−1,1] trong V216 64 worlds/49 steps, không có outlier vật lý thô.
- Observation initial: 553 features (14 telemetry + 500 map features + 35 HELLO + 4 tail), nhiều đặc trưng bản đồ 0 hoặc1; initial mean L2 norm≈14.60, zero fraction≈57.5%. Critic input 3318 state dimensions so với12 action dimensions, làm bài toán Q xấp xỉ khó; **không tự nó là lỗi range**.
- 12 seeds mặc định PyTorch, fixed random Critic + true initial Warp obs, 226 Actor updates OFFLINE, không replay/network/reward/Shields:

| Offline input condition | Adam saturation trung bình | Số seed cả 2 action sat100% | SGD saturation |
|---|---:|---:|---:|
| Full observation thực + Critic 3318-state | **87.5%** | **9/12** | **0%** |
| Chỉ giữ 14 telemetry, xóa 539 dims khác | **58.33%** | 5/12 | 0% |
| Tất cả 553 obs bằng zero | **20.83%** | 0/12 | 0% |
| Real original obs, giảm Critic state xuống6×14=84 dims | **75%** | 7/12 | 0% |

**Vì vậy, dữ liệu/phân bố observation, các feature bản đồ và high-dimensional Critic là modulators/khuếch đại, nhưng không là điều kiện cần**. Các 12 seed OFFLINE không thay thế kết quả train 5–10 seeds trên môi trường UAV thật.

## 6. ACTION DECODER / ACCEL / SHIELD / REPLAY: CÓ VẤN ĐỀ NHƯNG KHÔNG ĐỘC NHẤT

- V157 tại v_prev=0, a_max5, v_max15: radial distance action ≥1/3 ở cùng một tia cho cùng candidate speed 5m/s, hình học vùng ngoài vòng bán kính1/3 chiếm ≈91.27% diện tích square action. Đây là hình học, không phải % các sampled action bị alias.
- V217 GPU paired controls: (0.25,0.25) vs (0.5,0.5) candidate velocity và 12-step matched return giống hệt; (0.8,0.8) vs (1,1) bị disk projection; Shield còn state-dependent alias riêng.
- Critic Q1 fitted không invariance trên physically equivalent action pairs, ở V217 update448 Q1-equivalent abs mismatch≈0.0138645, radial gradient abs≈0.0490, finite difference/autograd MAE≈6.3e−5. On-policy outside disk, Q1 difference giữa raw action và .9 scaled≈0.011655.
- Replay học Q từ RAW action (source replay_v84.py), trong khi reward/move xuất phát từ action sau constraints. Vì vậy MDP mapping mang nhiều-to-one, làm Q-gradient radial dễ thiếu cơ sở vật lý.
- T200 shield intervention ở V157≈87.65%; T1000≈100%. V218 acceleration-space đã tách alias accel nhưng MATD3 còn saturation83.33% ở T1000 và Delivery22.2%, Coverage26%. V219 thay a_max/v_max vẫn sat100%; nên giới hạn động lực/Shield không đủ giải thích hết.
- Offline V220 không có safety/physics/mạng/reward mà fixed random critic+Actor Adam vẫn saturation. **Môi trường UAV phức tạp KHÔNG CẦN THIẾT để hiện tượng tồn tại.**

## 7. UTD, REPLAY, REWARD — CÓ THỂ KHUẾCH ĐẠI

- 131072 warmup transitions đủ 128 vector steps, rồi U4 starts. U1 T200 sat83.33%, U2 T200 sat100%, U4 T200 sat100%. High U4 làm tăng tốc độ học logit; **U4 không là điều kiện bắt buộc**.
- Reward V157 có DS discovery/delivery positive spikes ban đầu và sau đó nhiều thế giới negative ít thay đổi, cùng tần suất Safety Shield cao. Điều này khiến Q khó học đáng tin cậy; **chưa có phép đo trực tiếp reward causality đủ để định lượng % trách nhiệm**.
- Primacy bias về high update ratio là giả thuyết hợp lý từ Nikishin ICML2022 nhưng chưa chứng minh riêng trên V157; không tự kết luận thiếu replay là root cause khi các can thiệp reward0, frozen Q đã thành công tạo saturation.

## 8. TRÁNH GIẢI PHÁP ẢO: CÓ HẾT SAT CHƯA CHẮC HIỆU QUẢ UAV TỐT

Val100 seed144044 (100 independent worlds, checkpoint T200, same V157):
| Model | Tanh | Return | Delivery | Coverage |
|---|---:|---:|---:|---:|
| MATD3 vanilla | 100% | −159.737 | 32.733% | 38.250% |
| MATD3 Actor SGD (experiment non-vanilla) | **0%** | +149.576 | 34.733% | 32.615% |
| MATD3 Critic action-blind (experiment non-vanilla) | **0%** | +120.756 | 29.800% | 28.780% |

Cách làm Critic action-blind **không thể làm baseline**, vì Actor không học ảnh hưởng hành động. SGD cho Return/Delivery tốt hơn trong một seed nhưng Coverage giảm; chưa có long-run/multi-seed; **không thay optimizer original MATD3 chỉ vì tanh=0**.

## 9. PAPER PRIMARY / ORIGINAL GITHUB

- Fujimoto, van Hoof, Meger, **ICML 2018**: Addressing Function Approximation Error in Actor-Critic Methods; original repo https://github.com/sfujim/TD3/blob/master/TD3.py . Original TD3: Adam lr3e−4, policy delay2, tanh Actor, −Q1 loss, twin Q with clipped target.
- Che Wang et al., **ICML 2020**: Striving for Simplicity and Performance in Off-Policy DRL: Output Normalization and Non-Uniform Sampling. https://proceedings.mlr.press/v119/wang20x.html . Chính paper này nghiên cứu **squashing exploration** và entropy SAC, nhưng output normalization hoặc SOP là biến thể không thuộc MATD3 vanilla.
- Haarnoja et al., SAC algorithms and applications https://arxiv.org/abs/1812.05905 ; entropy α.
- Markgraf et al., **TMLR March 2026**: Safe Reinforcement Learning using Action Projection: Safeguard the Policy or the Environment? https://arxiv.org/abs/2509.12833 . Action aliasing trong SE-RL Critic projection đúng ngữ cảnh V157.
- Nikishin et al., **ICML 2022**: Primacy Bias in Deep RL https://proceedings.mlr.press/v162/nikishin22a.html . Hypothesis về overfitting đầu train/U ratio, chưa chứng minh với GPU V157.
- Lee et al., **ICLR 2025**, SimBa, https://proceedings.iclr.cc/paper_files/paper/2025/hash/741aab8b41a2987867acc9939ad50383-Abstract-Conference.html . Obs normalization/residual/LayerNorm có thể thành ablation nhưng không là baseline nguyên bản.
- PyTorch default init: https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/linear.py ; Adam source/docs https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html .

Chất lượng nguồn: ICML/ICLR top-tier, TMLR peer-reviewed; không tự bịa xếp hạng SCImago Q1 cho conference.

## 10. BẢNG XÁC NHẬN CUỐI / HÀNH ĐỘNG

| Thành phần | Kết luận | Chứng cứ |
|---|---|---|
| Incorrect default init Actor | **Không phải nguồn trực tiếp** z0≈0.059 sat0 | GPU T0, 12-seed offline |
| Critic MUST learn wrong reward | **Bác bỏ điều kiện cần** | frozen random critic MATD3 sat100 |
| Reward MUST be buggy | **Bác bỏ điều kiện cần** | reward0 MATD3 sat91.67 |
| Bootstrap MUST be buggy | **Bác bỏ điều kiện cần** | all terminal sat100 |
| Actor update maximizing Q1 | **Chuỗi cần có trong code** | Actor freeze→0, Q action-blind→0 |
| Adam update against weak Q gradient | **Strong causal amplifier** | frozen Q Adam→100, same Q SGD/high eps→0; 12 offline seeds |
| MASAC entropy difference | **Strong protective effect in these controlled runs** | α≈0.175→0, α≈0→100 |
| Raw replay proposal + shield/accel alias | **Structural mismatch confirmed** | source + GPU matched motions + learned Q mismatch |
| 553 features/3318 critic state | **Modulates but not necessary** | offline zeros/telemetry/low-dim still some sat |
| U4 necessary | **No** | U1 already83.33% |
| Universal correct solution confirmed | **CHƯA** | No 20k/multiseed |

**Đề xuất nghiên cứu:** giữ nguyên MATD3/MASAC vanilla là control. Muốn nghiên cứu nguyên nhân policy collapse, thêm bên nhánh experimental các kiểm định đầu ra Q theo action tương đương, TD-error, Q1 gradient-to-true-return alignment, entropy/noise ablation, thêm seed; không đụng source original. Không dùng Critic blind, freeze Actor hoặc ép alpha như fix. Kiểm tra efficacy bằng Delivery, Coverage, Discovery, Return và safety cùng Val100 qua T100/T200/T1000/20k. Không khẳng định một thủ phạm 80/20 hoặc fix hoàn toàn khi chưa có bằng chứng multi-seed.
