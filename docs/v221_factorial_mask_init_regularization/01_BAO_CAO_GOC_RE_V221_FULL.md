# V221 — Báo cáo phản chứng Tanh Saturation theo từng tầng (02/12/2026)

## Kết luận rút ra từ GPU thật

**Cơ chế trực tiếp:** MATD3 Actor deterministic dùng loss âm Q1, khi Q1 có gradient theo action hướng ra biên, Adam liên tục tối ưu có thể khiến logits z tăng đến tanh≈±1. Đã có phản chứng Critic frozen random Q → tanh100%, reward-zero →91,67%, target terminal-only →100%, Actor frozen hoặc Critic action-blind →0% (V220). Vì vậy **không thể nói môi trường UAV, first-visit reward, khởi tạo sai hay Safety Shield là điều kiện bắt buộc** gây ra Tanh Saturation. Tuy nhiên, V157 có action alias thật, và fitted Q1 không invariant trên action có cùng chuyển động; những yếu tố này có thể góp phần gia tăng gradient sai.

**Trạng thái sửa lỗi:** Chưa có cách chữa Tanh Saturation *và* chứng minh cải thiện chất lượng UAV khi giữ MATD3 vanilla. Chỉ nhánh pre-tanh L2 λ=0,001 đã đưa saturation về 0% tới T1000 nhưng các action vẫn ngoài unit disk và Val100 không cải thiện rõ. Các ablation đều nằm trên nhánh nghiên cứu riêng.

## Nền kiểm toán và điều kiện giữ nguyên

- V157 Frozen scenario SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530
- Vanilla Actor/Critic source SHA256: b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135
- RTX 3060 12GB, FP32 compute, full FP32 GPU replay, NVIDIA Warp, 6 UAV, 15 targets, action XY hai chiều, 553 local observation, state 3318, Critic joint action12, MLP ReLU 256×256, independent actors.
- Strict vanilla: lr actor và critic=3e-4, MATD3 delay=2, tau=.005, gamma=.99, Gaussian exploration noise=.1, target smoothing sigma=.2 clip=.5, Adam default epsilon1e−8; E1024, B2048, U4. Uniform warmup 131072 transitions được xác minh trực tiếp ở bounded_result V220.
- One training seed44, 100 held-out Val100 worlds seed144044, checkpoint T200/T1000. 64 initial worlds để đo component saturation threshold |tanh(z)|>0.99. **Chưa có 20k episodes hoặc 5–10 independent training seeds**, không suy rộng số liệu đó thành hội tụ công bố.
- V220 có 13 GPU training interventions và 12-seed offline random-Q, 65 previous tests. V221 có các test GPU bổ sung, 14-case analytic-Q factorial và 72 tests toàn bộ trước khi bổ sung báo cáo cuối.

## Tầng 1: Original source và các điểm đáng kiểm tra

1. canonical_continuous.py tạo ReLU[256,256] + default nn.Linear init + tanh. V199 BMM tương đương cơ bản và dùng per_actor.sum().backward theo 6 actor độc lập, không tự nhân loss 6 lần cho mỗi actor.
2. mission_v80_shield.py giải mã action qua radial disk projection, vận tốc đích15m/s, clamp gia tốc5m/s² theo dt1s, sau đó Safety Shield 66 ứng viên. V157 ở trạng thái vận tốc đầu0: ngoài vòng action radius1/3 có radial plateau. Tỷ lệ phần diện tích square action ngoài vòng này là 1−π/36≈91,27%. Đây KHÔNG phải tỷ lệ actor action thực tế bị alias.
3. replay_v84.py trong mode RAW lưu actor-command a, reward và nextstate từ movement đã qua shield. Vì vậy Critic cần học sự tương đương nhiều-to-một giữa action và chuyển động. V217 đã đo các cặp action cho cùng vận tốc/return 12-step nhưng Q1 chưa bất biến: |ΔQ1|≈0,01386, radial Q gradient≈0,049 ở update448, autograd-vs-FD MAE≈6,3e−5.
4. Reward V157 thật có các hệ số r_tp25; r_fp12.5; safety_failure_penalty100; first_visit w_loc_team.5; shield w_blocked_motion.2; AoI w_aoi6; lambda_b0. Không thể suy ra “Reward phẳng là nguyên nhân chính” chỉ từ các hệ số. Reward-zero V220 vẫn saturation91,67%.
5. Cần phân biệt discrete 2D tanh coordinate-saturation với vector disk-out. Trên T1000, vanilla và pre-tanh L2 **đều 100% action vectors ngoài disk**, dù L2 có coordinate saturation0%. Việc gọi “giảm saturation” không đồng nghĩa “giảm action aliasing”.
6. Original Actor loss không mask alive obs[...,9], dù act_batch và target actor đã mask; đây là inconsistency cần test, nhưng file experimental v147_masked_continuous.py đã xử lý trước đó. V221 bổ sung mask vào BMM Actor loss, kiểm tra minibatch T240/T1000 thấy mọi dead_rows=0; checkpoint toàn bộ36 actor tensors T200/T1000 **bitwise bằng baseline**, Val100 cũng giống hệt. Vậy thiếu alive mask không gây collapse sớm quan sát trong V157. Với tình huống battery depletion ở kịch bản khác vẫn cần bảo vệ correctness.
7. BMM V199 _step không triển khai nonzero grad clipping, nhưng baseline set grad_clip_norm=0 nên không tạo lỗi thực tế. Với ablation grad-clip>0 phải tạo test riêng. Replay backend các run đã buộc rõ cuda_compact_fp32 chứ không FP16.

## Tầng 2: 13 phép can thiệp V220 xác định cơ chế tối ưu

| V220 MATD3 control / diagnostic | T200 sat |
|---|---:|
| Vanilla | **100%** |
| Critic không học, frozen random | **100%** |
| Reward learner bằng zero | **91,67%** |
| Bỏ toàn bộ bootstrap (đánh dấu terminated cho mọi sample) | **100%** |
| Actor không update | **0%** |
| Critic action input bị vô hiệu | **0%** |
| Actor đổi Adam sang SGD | **0%** |
| Critic frozen + Adam eps=.01 | **0%** |
| MASAC entropy alpha≈.175 | **0%** |
| MASAC alpha≈0 | **100%** |
| MASAC alpha≈0 + Critic frozen | **91,67%** |

Với Q ngẫu nhiên cố định và observation initial thật (12 seed), Actor Adam trung bình87,5% saturation, SGD0%. Hệ số learning rate3e−4 giống nhau nhưng adaptive moment normalization của Adam khác cơ chế SGD; không có căn cứ gọi Adam là bug chuẩn. Kết quả MASAC entropy đối chứng mạnh cho vai trò entropy, nhưng công thức +2alpha tanh(z) chỉ là đạo hàm phần correction squash, không phải toàn bộ SAC policy gradient.

## Tầng 3: V221 GPU thay từng điểm người dùng đề xuất

| Phương án | Saturation T200 | Saturation T1000 | Diễn giải |
|---|---:|---:|---|
| MATD3 vanilla | **100%** | **100%** | đối chứng |
| Alive-masked Actor loss | **100%** | **100%** | hoàn toàn không tác dụng trong horizon này |
| DDPG last init Uniform ±.003 | **100%** | chưa chạy | init không chữa |
| Orthogonal last init gain=.01 | **100%** | chưa chạy | init không chữa |
| Ackermann pre-tanh L2 λ=.001 | **0%** | **0%** | hết saturation coordinate nhưng vẫn alias |
| Adam eps=.01 (trained critic) | **0%** | **91,67%** | trì hoãn chứ không chữa lâu |
| AdamW wd=.01 (actor only) | **100%** | chưa chạy | decoupled weight decay riêng không chữa |

### Val100 quyết định hiệu quả mission (100 worlds, seed144044)

| Biến thể | Return T200 | Delivery T200 | Coverage T200 | Return T1000 | Delivery T1000 | Coverage T1000 |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla | −159,74 | 32,73% | 38,25% | −159,82 | 32,73% | 38,25% |
| Alive mask | giống baseline | giống baseline | giống baseline | giống baseline | giống baseline | giống baseline |
| DDPG small init | −175,00 | 29,73% | 36,50% | — | — | — |
| Orthogonal init | −159,77 | 32,73% | 38,25% | — | — | — |
| Pre-tanh L2 | −156,31 | 33,20% | 38,78% | −162,07 | 32,13% | 38,36% |
| Adam eps=.01 | chưa đo T200 | — | — | −162,16 | 30,87% | 39,90% |

Như vậy L2 giúp không kẹt ở tanh nhưng **không có bằng chứng Delivery/Coverage cải thiện đáng kể**. Adam eps=.01 không còn giữ được hiệu ứng lâu T1000. Việc chỉ chỉnh khởi tạo hoặc AdamW riêng không giải quyết.

## Tầng 4: 14-case factorial — Q GIẢ LẬP, không phải training UAV

Thí nghiệm này sử dụng true Warp initial observations, Actor với cấu trúc thật ReLU 256×256, 150 Actor updates CPU FP32, Q analytic objective thiết kế rõ ràng. **Không sử dụng pretrained V157 Critic, reward hay rollout để huấn luyện**. Mục đích tìm điều kiện đủ/cộng hưởng toán học. Mỗi case seed44.

| Case | Can thiệp | final mean |z| | sat coord | vector disk-out |
|---|---|---:|---:|---:|
| C0 | Q ra biên slope .03, Adam | 5,028 | **100%** | 100% |
| C1 | Như C0, Actor SGD | 0,103 | 0% | 0% |
| C2 | Slope giảm .0015, Adam | 5,003 | **100%** | 100% |
| C3 | Input N(0,1) dimension10 và layer in10 | 4,110 | 97,66% | 100% |
| C4a | Last layer Uniform ±.003 | 5,109 | **100%** | 100% |
| C4b | Last layer Orthogonal gain .01 | 5,844 | **100%** | 100% |
| C5 | True Q optimum interior (.5,.5) | 0,549 | 0% | 0% |
| C5b | target(.2,.2), có Q bias ra biên, KHÔNG alias | 0,218 | 0% | 0% |
| C5c | target(.2,.2), không bias, không alias | 0,203 | 0% | 0% |
| C6 | target(.2,.2), alias nhưng Q vật lý faithful | 0,528 | 0% | 0% |
| C7 | target(.2,.2), **alias + Q bias ra biên** | 4,366 | **100%** | 100% |
| C8 | Q ra biên + entropy-like Jacobian toy λ=.2 | 0,148 | 0% | 0% |
| C9 | Q ra biên + pre-tanh L2=.001 | 2,025 | 0% | **100%** |
| C10 | Q ra biên + Adam eps=.01 | 1,343 | 0% | **100%** |

**2×2 quan trọng:** C5c, C5b, C6, C7 giữ cùng target Q interior (.2,.2) và tách hai biến *alias on/off* và *Critic bias on/off* trong toy model. C7 duy nhất bão hòa trong 2×2. Điều đó cho thấy alias + critic error có thể gây tác dụng cộng hưởng **trong mô hình giả lập**, không chứng minh V157 Critic thực có cùng hàm. Và C0/C2 bão hòa dù không có môi trường alias → không được gọi alias là nguyên nhân BẮT BUỘC.

Tuyên bố 10-case của người dùng (init z0=.154, final6.876…) chưa có original executable/evidence được nạp vào run này để xác minh các chữ số. Các số V221 đo độc lập khác vì dữ liệu đầu vào và Q cụ thể khác. Không được tự đồng nhất một synthetic reward với V157.

## Tầng 5: Phân tích nguyên nhân nào nên nghiên cứu tiếp, tham chiếu nguồn

1. **Fujimoto et al. ICML2018** original TD3 source https://github.com/sfujim/TD3/blob/master/TD3.py — Actor tanh, ReLU[256,256], lr3e−4, policy delay2, Adam; các thành phần đã đối chiếu khớp baseline.
2. **Wang et al. ICML2020** https://proceedings.mlr.press/v119/wang20x.html — squashing exploration, output normalization và sampling; là biến thể, không gọi vanilla MATD3.
3. **Haarnoja et al. SAC** https://arxiv.org/abs/1812.05905 — entropy policy gradient; explain MASAC vs MATD3.
4. **Markgraf et al. TMLR March2026** https://arxiv.org/abs/2509.12833 — action aliasing with safety projection, đúng với V157 structural concern nhưng không chứng minh hết nguyên nhân ở V157.
5. **Bjorck et al. ICLR2022** https://arxiv.org/abs/2110.11222 — activation/tanh action saturation. Không khẳng định paper chứng minh khởi tạo “không bao giờ quan trọng”.
6. **Matheron et al.** https://arxiv.org/abs/1911.11679 — deadlock deterministic Q trong sparse reward environment. V157 reward nhiều thành phần, không được gọi nó đúng y nguyên toy deadlock.
7. **Original openai/maddpg code** https://github.com/openai/maddpg/blob/master/maddpg/trainer/maddpg.py — p_reg ở act_pd.flatparam() với coefficient .001. Đây không mặc định giống deterministic pre-tanh2D của V213; cần ghi rõ ablation.
8. **PyTorch Adam docs** https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html và NN init https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/linear.py.

**Không xếp hạng SCImago Q1 hoặc CORE A* cho từng paper nếu chưa tra chính xác từng venue/năm.** ICML/ICLR là ML top conference; TMLR peer-reviewed journal.

## Chốt

- **Primary observed mechanism:** Actor deterministic maximizing Q1 plus persistent (possibly spurious) Q gradient and Adam's adaptive updates. Environment/Critic/replay shape matter but exact blame proportions unknown.
- **Bác bỏ nguyên nhân sớm:** Wrong initialization, FP16, dead UAV mask, velocity/acceleration-only setting, reward being nonzero, bootstrap being present.
- **Có thể làm nhẹ symptom nhưng NONVANILLA:** pre-tanh L2 λ=.001; hiệu quả mission chưa được xác nhận. Adam eps=.01 chỉ trì hoãn.
- **Chưa thử riêng:** Output normalization SOP policy, LayerNorm/SimBa Critic, C51 distributional Critic (sẽ thay learner architecture), 20k × 5–10 independent train seeds. Không khẳng định PASS/FAIL của các cách chưa chạy.
- **Khuyến nghị:** GIỮ vanilla MATD3/MASAC và V157 để làm control; trước paper thu thập Val100 và nhiều training seeds, Q-invariance, Q-vs-return oracle directional checks, actual action executed, shield intervention, and disk-out along full trajectories. Không tắt Safety Shield nhằm cải thiện saturation.
