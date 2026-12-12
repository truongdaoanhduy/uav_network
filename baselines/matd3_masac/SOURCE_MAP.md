# Bản đồ nguồn — MATD3 / MASAC và nghiên cứu activation / observation normalization

Gói `src/uav_baselines` là triển khai PyTorch nhỏ được viết cho thực nghiệm, có đối chiếu source bên dưới. Nó không phải bản phân phối BenchMARL, không yêu cầu runtime TensorDict/TorchRL và không cam kết cho cùng trajectory từng bit với các repository nguồn. Tài liệu này mô tả thuật toán và interface; kết quả chạy nằm trong evidence/report của từng thí nghiệm.

Bản `activation_study` kế thừa thuật toán của gói baseline và thêm override hidden activation theo actor/critic, instrumentation và chín profile MATD3 A0–A8. Mục 1–6 giữ provenance/contract của baseline; mục 7–8 mô tả phạm vi mới. MASAC vẫn có code nhưng không nằm trong chín ablation MATD3 này. Kết quả của gói trước không được coi là kết quả A0–A8.

## 1. Nguồn đã xác minh

| Nguồn | Commit đã pin | Vai trò |
|---|---|---|
| [BenchMARL 1.5.2](https://github.com/facebookresearch/BenchMARL/tree/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1) | `65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1` | Cấu trúc CTDE, MADDPG/MASAC, model defaults và quy ước loss. |
| [TorchRL v0.10.0](https://github.com/pytorch/rl/tree/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3) | `bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3` | DDPG/TD3/SAC losses, terminal bootstrap, TanhNormal. |
| [MATD3 tác giả](https://github.com/JohannesAck/MATD3implementation/tree/fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1) | `fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1` | Objective actor theo agent và cách kết hợp TD3 với MADDPG. |
| [TD3 tác giả](https://github.com/sfujim/TD3/tree/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16) | `34770ccdcb51df6f6c7d85c1ba7e40d71b940d16` | Twin-min target, clipped target noise, Q1 actor và delayed updates. |
| [TensorDict scale mapping](https://github.com/pytorch/tensordict/blob/19e3497f64d24c2e2e5877a1e17ae8a87910f547/tensordict/nn/utils.py) | `19e3497f64d24c2e2e5877a1e17ae8a87910f547` | Công thức biased-softplus, kiểm riêng floor của mapping. |

Các blob chính để đối chiếu chính xác:

| File nguồn | Git blob SHA |
|---|---|
| [BenchMARL `algorithms/maddpg.py`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/maddpg.py) | `ce3639146e462a0eaf02178786c148cd1fcf0209` |
| [BenchMARL `algorithms/masac.py`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/masac.py) | `c39b9addbb2e246d68139aca4c0fdb04e79b7555` |
| [BenchMARL MLP YAML](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/conf/model/layers/mlp.yaml) | `233d8cbeb200c5f26bbee92c39d50df5e085a052` |
| [TorchRL `objectives/td3.py`](https://github.com/pytorch/rl/blob/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3/torchrl/objectives/td3.py) | `b5623774d82c36b7f68a16a6ac83f64004c43c63` |
| [TorchRL `objectives/sac.py`](https://github.com/pytorch/rl/blob/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3/torchrl/objectives/sac.py) | `7a5e83073cad9256c2429cb916e75cc530763700` |
| [TorchRL continuous distributions](https://github.com/pytorch/rl/blob/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3/torchrl/modules/distributions/continuous.py) | `6ac5a991ead9906e46778d9054c11ffbba7eb9f0` |
| [Original MATD3 trainer](https://github.com/JohannesAck/MATD3implementation/blob/fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1/matd3/matd3/trainer/matd3.py) | `daea23e6e1cd6ce50b9cf2f4c12009796c557386` |
| [Original `TD3.py`](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py) | `0b953d34412d86b398329afff5d4bb47f18ec5fb` |
| [TensorDict `nn/utils.py`](https://github.com/pytorch/tensordict/blob/19e3497f64d24c2e2e5877a1e17ae8a87910f547/tensordict/nn/utils.py) | `a04ed84bf61093fb7c08fb8a67d965342a6c9767` |

`reference/REFERENCE_PROVENANCE_REVIEW.json` ghi URL, commit/blob SHA, SHA256 và kích thước các bản BenchMARL/TorchRL đã lưu. Git blob SHA và SHA256 file là hai phép hash khác nhau. `reference/BASELINE_REFERENCE_REVIEW_VI.md` chứa phân tích dài hơn. Những pin bổ sung về TD3/TensorDict được ghi trực tiếp trong bảng trên.

Paper nền: [MADDPG — Lowe et al.](https://arxiv.org/abs/1706.02275), [TD3 — Fujimoto et al.](https://arxiv.org/abs/1802.09477), [MATD3 — Ackermann et al.](https://arxiv.org/abs/1910.01465), [SAC](https://arxiv.org/abs/1801.01290) và [SAC Algorithms and Applications](https://arxiv.org/abs/1812.05905). MASAC trong gói theo quy ước triển khai BenchMARL; tên MASAC không chỉ một implementation duy nhất trong mọi công trình.

## 2. Từ MADDPG đến MATD3

Registry BenchMARL tại commit trên có MADDPG và MASAC, chưa có MATD3. Gói giữ actor phân tán chỉ nhận observation cục bộ; critic nhận concatenation của observation và **joint action**. Critic không chỉ nhìn action của riêng một agent.

So với MADDPG, MATD3 thêm hai critic độc lập, target lấy minimum, noise làm mượt target action, và lịch cập nhật actor/targets chậm hơn critic:

\[
\tilde a_j'=\operatorname{clip}\left(\pi_j^-(o_j')+
 \operatorname{clip}(\epsilon_j,-c,c),-1,1\right),\quad
y_i=r_i+\gamma(1-t_i)\min_{k=1,2}Q^-_{i,k}(x',\tilde a'_{joint}).
\]

Noise được lấy cho tất cả continuous target actions. Hai critics học từ cùng target; actor dùng Q1. Critic cập nhật mỗi learner update; actor, target actor và target critics cập nhật theo `policy_delay`, đếm bằng critic updates. `terminated` chặn bootstrap, còn time-limit truncation không tự chặn. Runner/adapter phải cung cấp đúng next observation trước autoreset.

Actor objective theo source MATD3 tác giả là:

\[
L_i=-\mathbb E Q_{i,1}(x,a_{-i}^{replay},\pi_i(o_i)).
\]

Chỉ thay action của agent i; teammate actions lấy từ replay và không mang actor gradient. Shared actor vẫn dùng các lần thay own action này; chia sẻ tham số không tự biến nó thành joint team objective. Ngược lại, BenchMARL MADDPG/TorchRL DDPGLoss tạo cả joint current policy action và giảm các Q của nhóm. Gói chọn **counterfactual MATD3**, nên không tuyên bố actor-gradient parity với BenchMARL MADDPG.

Một phép thay DDPGLoss bằng TD3Loss trong BenchMARL chưa đủ: trainer upstream step target updater mỗi optimizer loop. Lịch delayed actor và delayed target cần được thực hiện rõ trong trainer như module `matd3.py` của gói.

## 3. MASAC và các lựa chọn số học

MASAC dùng stochastic decentralized actor, twin centralized joint-action critics, current actor cho next-action sampling và target critics cho bootstrap. Không có target actor. Loss theo agent là:

\[
y_i=r_i+\gamma(1-t_i)\left[\min_k Q^-_{i,k}(x',a'_{joint})-
\alpha\log\pi_i(a'_i|o'_i)\right],
\]

\[
L_\pi=\mathbb E_{b,i}[\alpha\log\pi_i(a_i|o_i)-\min_kQ_{i,k}(x,a_{joint})].
\]

Log-prob được cộng qua action dimensions **của một agent**; entropy không bị cộng cả team vào mỗi target. Actor gradient đi qua joint current actions theo convention BenchMARL. Shared scalar critic được expand qua agents, khiến shared actor objective có mean entropy qua agent, không phải team entropy sum. Với independent networks, đây vẫn là joint group actor objective của MASAC; khác actor objective counterfactual của MATD3.

Scale continuous được tính bằng `biased_softplus_1.0`:

\[
\sigma=\operatorname{softplus}(v+\log(\exp(1-0.01)-1))+0.01.
\]

Scale tại v=0 bằng1, floor của mapping là0.01. Không nhầm floor này với `scale_lb=1e-4` của extractor. Target entropy continuous được đặt **explicit bằng `-cont_dim`**. Đây là contract của gói, không tuyên bố tương đương nhánh auto của TorchRL v0.10.0; source version đó có phép suy từ Composite shape cần thận trọng.

Continuous actions là native `torch.tanh(z)` trong box [-1,1]. Log-Jacobian dùng công thức ổn định trên raw Gaussian sample. Gói không sao chép custom backward/clamping của TorchRL `safe_tanh`, nên numerical behavior tại endpoint FP32 có thể khác. Alpha trong actor loss được detach; log-prob trong alpha loss được detach. Action bounds generic của gói là [-1,1]; không tự suy rằng công thức log-prob này đã bao gồm một affine map khác.

## 4. Mặc định, masks và phần mở rộng UAV

| Thành phần | Contract |
|---|---|
| MLP mặc định | Hai hidden layers 256, Tanh; actor và critic chia sẻ tham số mặc định. `actor_activation`/`critic_activation` override riêng hidden activation; `null` kế thừa `activation`. A0–A8 dùng Tanh/ReLU theo bảng README. |
| Normalization | Observation normalization tắt mặc định. Khi bật: offline fit một lần trên training replay; online fit trong 64 warmup collector steps, rồi đóng băng. Reward scale là hệ số explicit. |
| Optimizer | Adam FP32; thiết kế ưu tiên kiểm thử CPU dễ đọc. Không tuyên bố zero-sync hoặc hiệu năng GPU. |
| Independent critics | Mỗi critic chuẩn hóa theo số valid samples của chính agent; cộng các per-agent losses, tránh mẫu số của agent khác đổi scale gradient. MATD3 independent actor dùng cùng nguyên tắc own-agent loss. |
| Invalid/dead agent | Masks lấy từ observation thô. Optimizer bỏ cập nhật group không active; actor không được nhận privileged World state. |
| Checkpoint | Snapshot learner, optimizer, counters và CPU Torch RNG, với semantic config. Không phải full World/replay/CUDA session checkpoint. |

`disc_dim=0` là baseline continuous. Cấu hình UAV có thể dùng **`disc_dim=8` với masked ST-Gumbel routing**. Đây là phần mở rộng mixed-action riêng: mask route, SILENT, straight-through sampling và entropy categorical không biến nó thành continuous MATD3/MASAC nguyên bản.

Actor/replay/critic dùng cùng **box command** continuous. Việc chuyển command thành chuyển động, giới hạn hình học, hoặc RF vật lý thuộc World. Không thay replay bằng action sau projection rồi vẫn dùng density của action trước projection. `canonical_cont` chỉ xử lý command chuẩn cho agent chết. Các chỉ số tanh được đo trước ánh xạ vật lý; chúng không phải toàn Jacobian của action đã thực thi.

## 5. Profile chống bão hòa và phạm vi thực nghiệm

Baseline có `logit_l2_weight=0`. Các profile dùng soft regularizer trên continuous raw logits là biến thể được khai báo:

\[
L_{reg}=\lambda\,\mathbb E\left[\max(|z|-\delta,0)^2\right].
\]

Với delta bằng0 đây là raw-logit L2. Đây không phải hard bound, không đảm bảo sat99 về0 và không chứng minh policy hội tụ. Penalty flat parameters trong source MATD3 TF1 tác giả còn phụ thuộc representation của distribution; không gọi nó giống chính xác penalty continuous logits của gói. Profile có LayerNorm, observation norm hoặc reward scale cũng phải được ghi riêng để không quy mọi tác dụng cho một thay đổi.

Một seed được dùng cho giai đoạn prototype theo yêu cầu. Log cần giữ config, seed, nguồn dữ liệu và update budget; kết quả một seed không đại diện độ bền đa seed. Diagnostics tách sat95/sat99, endpoint đúng ±1, local derivative đúng0, raw logits và các thống kê theo agent/channel. Tỷ lệ gần biên nhỏ có thể chấp nhận theo hành vi nhiệm vụ; không có ngưỡng phần trăm phổ quát và không lấy riêng sat99 làm chứng nhận chất lượng policy.

## 6. Bản đồ module

| Module | Nội dung cần đọc/sửa khi thay baseline |
|---|---|
| `src/uav_baselines/config.py` | Các lựa chọn model, optimizer, masks, profile và override hidden activation độc lập. |
| `src/uav_baselines/networks.py` | Hai hidden layers 256, actor cục bộ, twin joint-action critics, scale mapping, observation stats và activation overrides. |
| `src/uav_baselines/common.py` | Batch contract, masks, per-agent normalization, optimizer/Polyak, checkpoint và categorical extension. |
| `src/uav_baselines/matd3.py` | Counterfactual actor, target smoothing, twin minimum, delayed cadence và optional logit penalty. |
| `src/uav_baselines/masac.py` | Gaussian reparameterization, stable tanh density, per-agent soft target và alpha updates. |
| `src/uav_baselines/diagnostics.py` | Đo saturation theo component; không suy từ số0 chưa đo. |

Các file tham chiếu và notices được mô tả tại `THIRD_PARTY_NOTICES.md`; giấy phép upstream không tự gán lại quyền cho các file khác trong dự án.


## 7. Phạm vi mới: activation, normalizer và liên hệ với paper

### 7.1. Điều gì được đổi và điều gì được đo?

Actor có hai hidden layers `Linear → [LayerNorm nếu bật] → activation`, rồi Linear head. Trong MATD3, bốn continuous logits đi qua native `torch.tanh`; routing logits vẫn tuyến tính trước mask/categorical/ST-Gumbel. Critic có hai hidden layers với lựa chọn activation riêng và scalar Linear Q head. Đổi `actor_activation` không tự đổi critic; đổi cả hai là can thiệp riêng ở A2/A5. Không áp dụng tanh lên Q output hoặc routing logits.

Các cặp đối chiếu được khai báo bằng file JSON: A0/A1/A2 lần lượt là Tanh/Tanh, ReLU/Tanh, ReLU/ReLU trên observation thô; A3/A4/A5 là các lựa chọn đó với frozen observation statistics. A6 thêm actor LayerNorm vào A5. A7 đổi riêng `reward_scale` từ 1 thành 0.01 so với **A5**; A8 thêm `logit_l2_weight=0.05` so với A7. A7/A8 không có actor LayerNorm. Mọi profile A0–A8 giữ shared actor/critic, FP32, một seed44 và phần routing UAV đã nêu ở mục 4.

A2 là control ReLU được yêu cầu, có cùng loại hidden activation với TD3 tác giả tại commit đã pin. Nó không đồng nhất benchmark, kiến trúc critic multi-agent, action space, initialization hay toàn bộ hyperparameters với paper TD3. A8 là biến thể có objective điều chỉnh, không gọi là vanilla MATD3. Các thay đổi này không cho một upper bound cứng lên continuous logits.

Normalizer dùng mean/variance từng feature, gộp các agent observations hợp lệ và còn sống trong dữ liệu fit. Variance được chặn dưới ở `1e-6`; observation đã chuẩn hóa được clip trong `[-10,10]`. Masks được tính từ observation thô. Offline fit một lần trên `obs` của training replay; online fit trong 64 collector steps đầu rồi đóng băng. Nó khác LayerNorm theo feature trong từng hidden sample, và khác BatchNorm/RSNorm tiếp tục cập nhật thống kê khi học.

Cả A0–A8 đều là MLP nhỏ; **không profile nào triển khai đầy đủ SimBa hoặc SimbaV2**. Frozen input normalization và một actor LayerNorm không thay thế residual blocks, adaptive RSNorm, hyperspherical layers, trainable scalers hay distributional critic của những source đó. Các paper được dùng để chọn giả thuyết kiểm tra, không làm bằng chứng thay cho thí nghiệm UAV.

### 7.2. Nguồn paper chính và giới hạn suy luận

| Nguồn đã xác minh venue | Nội dung liên quan | Giới hạn khi áp dụng ở đây |
|---|---|---|
| [DDPG — ICLR 2016](https://arxiv.org/pdf/1509.02971), bản v6, supplementary §7 | Hidden ReLU 400/300, actor output tanh; low-dimensional BatchNorm và small output initialization. | Không chứng minh ReLU riêng lẻ ngăn output saturation. |
| [TD3 — ICML 2018](https://proceedings.mlr.press/v80/fujimoto18a.html), §6 | Paper dùng hidden ReLU 400/300 và actor output tanh. Source tác giả đã pin hiện dùng 256/256. | Tách paper architecture khỏi revision source; twin-min/smoothing/delay không chặn logits. |
| [Glorot & Bengio — AISTATS 2010](https://proceedings.mlr.press/v9/glorot10a.html) | Activation, initialization và gradient conditioning có liên hệ. | Kết quả feedforward supervised không xác định nguyên nhân duy nhất trong MATD3 UAV. |
| [Glorot, Bordes & Bengio — AISTATS 2011](https://proceedings.mlr.press/v15/glorot11a.html), §3.1 | Rectifier có vùng active gradient khác0, vùng inactive gradient0 và activation không bị chặn trên. | Hidden ReLU vẫn cho phép actor head tạo logits lớn; không có bảo đảm chống tanh saturation. |
| [SimBa — ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/741aab8b41a2987867acc9939ad50383-Abstract-Conference.html), §4/§7.1 | Adaptive RSNorm, pre-LN residual ReLU blocks, post-LN; có ablation frozen initial statistics. | Frozen normalization của gói là một protocol khác; kết quả SAC/DMC không tự chuyển thành bảo đảm cho MATD3. |
| [SimbaV2 — ICML 2025](https://proceedings.mlr.press/v267/lee25u.html) | Hyperspherical normalization, scalers và thiết kế learner liên quan. | Mean bias/scalers và phạm vi projection phải đọc trong source; không suy universal pre-tanh bound. |

Venue được xác minh bằng proceedings hoặc bản paper chính thức. Tài liệu không tự gắn nhãn Q1/A*: quartile tạp chí và xếp hạng hội nghị cần hệ thống/năm cụ thể đã kiểm chứng. Nguồn bổ sung về BatchNorm và LayerNorm, các vị trí đọc trong paper, cùng lưu ý technical text SimbaV2 được ghi tại `research/PAPER_REVIEW_VI.md` và `research/sources.json`.

### 7.3. Pin source bổ sung cho normalizer/architecture

| Repository / file | Commit | Git blob SHA |
|---|---|---|
| [SonyResearch/simba — normalization.py](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/agents/wrappers/normalization.py) | `7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45` | `5192fe39052be290ac4cf39abde8a95a8fdb3200` |
| [SonyResearch/simba — layers.py](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/networks/layers.py) | `7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45` | `56c940b77d63fe13a0766a1d89818bf00e563889` |
| [SonyResearch/simba — policies.py](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/networks/policies.py) | `7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45` | `06993fa29610264b90bb276938bbe3ce292e0512` |
| [SonyResearch/simba — sac_network.py](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/agents/sac/sac_network.py) | `7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45` | `82220b333518e57bd5dcfeb1e907c7bff0c9b3cd` |
| [SimbaV2 — simbaV2_network.py](https://github.com/DAVIAN-Robotics/SimbaV2/blob/86899c277cdc697b2b02d827243de1ea93f20a1d/scale_rl/agents/simbaV2/simbaV2_network.py) | `86899c277cdc697b2b02d827243de1ea93f20a1d` | `09e27644cb055dc8821b374970e69f4ea980f35b` |
| [SimbaV2 — simbaV2_layer.py](https://github.com/DAVIAN-Robotics/SimbaV2/blob/86899c277cdc697b2b02d827243de1ea93f20a1d/scale_rl/agents/simbaV2/simbaV2_layer.py) | `86899c277cdc697b2b02d827243de1ea93f20a1d` | `06b96cba20022a7bbb1537da24943127e9993bf5` |
| [SimbaV2 — simbaV2_update.py](https://github.com/DAVIAN-Robotics/SimbaV2/blob/86899c277cdc697b2b02d827243de1ea93f20a1d/scale_rl/agents/simbaV2/simbaV2_update.py) | `86899c277cdc697b2b02d827243de1ea93f20a1d` | `cab866f1f7d2d870a51949f6a82363bc796047a1` |

Đây là source tham khảo đã đọc, không phải các module được nhúng vào learner của gói. `research/sources.json` ghi đầy đủ provenance và giới hạn; không phân phối raw source MATD3 TF1 chưa xác định được giấy phép. Các bản BenchMARL/TorchRL được lưu tham khảo giữ MIT LICENSE của chính repository trong `reference/`.

## 8. Bản đồ instrumentation, runner và phạm vi bằng chứng

| File | Vai trò và giới hạn |
|---|---|
| `activation_diagnostics.py` | Đạo hàm cục bộ hidden, input stats, Q-only counterfactual gradient trên tối đa64 replay rows đầu. Không phải full network Jacobian hoặc optimizer gradient. |
| `experiment.py` | Gọi diagnostics; stochastic MASAC probe dùng CPU RNG context riêng. Không cập nhật observation stats trong phép đo. |
| `run_replay.py` | Xác minh SHA dữ liệu, fit/freeze observation stats, ghi minibatch schedule và init actor/critic hashes. |
| `run_world.py` | Warmup/freeze stats, real CPU World collection, giữ terminal next_obs trước autoreset và finite-horizon evaluation. |
| `world_adapter.py` | Interface với World V399R1 ngoài gói; box commands vẫn được World ánh xạ vật lý. Helper World có thể kéo theo legacy imports; không tuyên bố cả dependency tree không chứa learner cũ. |
| `tools/record_run.py` | Ghi command/log/receipt, hash source cho từng lượt, output mới và CPU-only process environment. |

Với continuous output, `da/dz = 1 - tanh(z)^2`. `sat99` đo tần suất gần biên, khác tỷ lệ đạo hàm đúng0 khi FP32 làm tròn action thành ±1. Q-probe đo gradient trên64 hàng đầu với deterministic routing; không bao gồm soft regularizer, ST-Gumbel route gradient, clipping hay Adam. Các means không được nhân với nhau như một identity cho full Jacobian. ReLU inactive trên toàn probe không đồng nghĩa chết trên mọi trạng thái.

Thiết kế ablation giữ một seed và schedule offline để hỗ trợ so sánh có kiểm soát. Khi đổi activation, các cập nhật và target actions về sau cũng đổi; không thể quy toàn bộ chênh lệch cuối cho riêng một hệ số đạo hàm tức thời. Online policy khác nhau thu dữ liệu khác nhau. Việc giảm sat99, nếu quan sát được, không tự chứng minh task return tốt hơn, nguyên nhân gốc duy nhất hay độ bền đa seed. Kết quả chỉ được kết luận từ receipt/trace/RESULT và báo cáo thực nghiệm của gói này.

Nguồn tài liệu nền: `baseline_focus/SOURCE_MAP.md`, SHA256 `012cfbff48f49c18b7e0fc47eeb3e8ece4c3ee763474cc3f87f8a9d5daa8cb66`; nội dung đã được bổ sung phạm vi activation study như mô tả ở trên.
