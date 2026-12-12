# Đối chiếu nguồn cho baseline MATD3 và MASAC

Ngày kiểm: 12-12-2026. Phạm vi: đọc source qua GitHub connector và so với V399R1; reviewer này không chạy test hoặc training. Provenance đầy đủ, blob SHA và SHA256 bản tham chiếu nằm trong `REFERENCE_PROVENANCE_REVIEW.json`. Bản source BenchMARL/TorchRL lưu kèm đúng byte blob và LICENSE. Source tác giả MATD3 được đọc để phân tích; không chép nguyên văn vào bản phân phối do không tìm thấy LICENSE trong cây repository.

## 1. Nguồn đã pin và câu trả lời về BenchMARL

- BenchMARL 1.5.2: commit `65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1`. Registry hiện có `Maddpg` và `Masac`, chưa có `Matd3`. Đây là nhận xét về commit đã pin, không phải khẳng định cho mọi phiên bản tương lai.
- TorchRL `v0.10.0`: commit `bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3`. Đọc DDPGLoss, TD3Loss, SACLoss, TD0 return và TanhNormal. Đây là một dependency version nằm trong khoảng BenchMARL cho phép, không tuyên bố tất cả version TorchRL có hành vi giống hệt.
- MATD3 của tác giả: `JohannesAck/MATD3implementation`, commit `fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1`. README liên kết trực tiếp paper Ackermann et al., arXiv:1910.01465.
- Repository TF2 tác giả giới thiệu: `JohannesAck/tf2multiagentrl`, commit `d5442f6b216abed27e6d4a8b02b3f736398cca1c`.

Nguồn chính:

1. [BenchMARL MADDPG](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/maddpg.py)
2. [BenchMARL MASAC](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/masac.py)
3. [BenchMARL MLP defaults](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/conf/model/layers/mlp.yaml)
4. [Original MATD3 trainer](https://github.com/JohannesAck/MATD3implementation/blob/fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1/matd3/matd3/trainer/matd3.py)
5. [TorchRL TD3Loss](https://github.com/pytorch/rl/blob/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3/torchrl/objectives/td3.py)
6. [TorchRL SACLoss](https://github.com/pytorch/rl/blob/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3/torchrl/objectives/sac.py)

## 2. Cấu trúc BenchMARL cần giữ hoặc khai báo thay đổi

Actor của MADDPG chỉ nhận observation cục bộ, với model `centralised=False`. TanhDelta ánh xạ output sang action bounds; exploration Gaussian là module thu thập riêng. Critic nhận state chung nếu môi trường có state, hoặc toàn bộ observation của agent; trong cả hai trường hợp continuous critic dùng **joint actions**. Khi `share_param_critic=True`, một giá trị Q chung được expand qua agent dimension. Khi false, có critic parameters riêng và output theo agent.

MASAC continuous dùng cùng nguyên tắc centralized joint-action critic, hai Q networks mặc định, stochastic actor với TanhNormal và reparameterized samples. `NormalParamExtractor` mặc định dùng `biased_softplus_1.0` cho scale; không phải hard-clamped log_std rồi exp. Alpha mặc định khởi tạo 1.0, được học, target entropy là auto. Nên ghi explicit target entropy trong package nhỏ để tránh phụ thuộc cách suy shape ở các version thư viện.

MLP YAML mặc định là hai hidden layers 256, activation Tanh, không có normalization. `norm_class=None` là default có thật; LayerNorm không phải yêu cầu bắt buộc của BenchMARL hay một chuẩn khoa học chung. Code V399R1 hiện dùng ReLU và các preset có norm là một lựa chọn khác phải ghi rõ.

## 3. Thay MADDPG thành MATD3: thay đổi tối thiểu có ý nghĩa

| Thành phần | Cần thực hiện |
|---|---|
| Actor | Giữ decentralized deterministic policy; không cho privileged state của World vào actor. |
| Critic | Tạo hai centralized critics độc lập, cùng nhìn joint state/observations và joint action; có target tương ứng. |
| Bellman target | Lấy minimum của hai target Q; target được detach. |
| Target smoothing | Gaussian noise độc lập trên target actions, clip noise và clip action vào box hợp lệ. Nếu muốn theo MATD3 paper joint-action smoothing, áp dụng cho tất cả agent. |
| Actor objective | Dùng Q1; với bản theo source MATD3 gốc, chỉ thay action của agent i bằng policy action, giữ action teammate ở replay. |
| Delayed cadence | Critic mỗi update; actor và cả target actor/target critics chỉ mỗi `policy_delay` critic updates. Đếm optimizer updates, không tự suy từ env steps khi UTD thay đổi. |
| Bootstrap | Dùng `terminated`, không lấy time-limit truncation làm terminal. Với autoreset phải giữ terminal observation làm next observation của transition. |

`TD3Loss` của TorchRL tự tính twin-min target và smoothing, nhưng `forward()` vẫn tạo actor loss mỗi lần. `Experiment._optimizer_loop` của BenchMARL step target updater mỗi vòng. Vì vậy đổi DDPGLoss thành TD3Loss **chưa đủ** để có đầy đủ delayed policy và delayed target updates. Cần điều khiển actor optimizer và target updater từ trainer, đồng thời kiểm bằng test đếm update và so weights.

### Phân biệt hai cách lấy gradient actor

MATD3 gốc theo agent i:

\[
L_i=-\mathbb E Q_{i,1}(x,a_{-i}^{replay},\pi_i(o_i)).
\]

Chỉ action i mang gradient actor. Nếu actor parameters chia sẻ, vẫn có thể lấy mean của các loss i; shared parameters nhận tổng gradient từ các lần thay action i. Chia sẻ tham số không tự biến objective thành joint team policy gradient.

BenchMARL MADDPG + TorchRL DDPGLoss gọi actor cho cả nhóm, đưa toàn bộ policy actions hiện tại vào joint critic, rồi giảm các Q_i thành scalar loss. Do đó gradient có thể chạy từ Q_i sang action của agent j. Đây là group objective khác original per-agent counterfactual objective. Khi dựng MATD3 từ khung BenchMARL, lựa chọn theo original MATD3 cần được ghi là thay đổi chủ ý; không gọi hai cách hoàn toàn tương đương.

Trong actor update, freeze critic parameters nhưng vẫn giữ gradient Q theo action. Không đặt toàn bộ critic forward trong `torch.no_grad()` vì như vậy sẽ cắt actor gradient.

## 4. MASAC: entropy và gradient phải nhất quán

TorchRL SACLoss mà BenchMARL gọi có Bellman target theo agent:

\[
y_i=r_i+\gamma(1-t_i)\left[\min_k Q^-_{i,k}(x',a'_{joint})-\alpha\log\pi_i(a'_i|o'_i)\right].
\]

Actor samples joint current actions; loss được giảm theo batch và agent:

\[
L_\pi=\mathbb E_{b,i}\left[\alpha\log\pi_i(a_i|o_i)-\min_kQ_{i,k}(x,a_{joint})\right].
\]

Không có phép detach actions của các agent khác trong đường actor loss của upstream. Vì vậy nếu critic và actor đều không chia sẻ, mean của tất cả Q_i vẫn có thể truyền cross-agent gradients. Đây là cách BenchMARL thực thi; một biến thể MASAC chỉ gradient action i với Q_i phải có tên/contract riêng.

Nếu shared critic trả scalar Q_team rồi expand qua N agent, actor objective rút gọn thành:

\[
L_\pi=\mathbb E_b[\alpha\operatorname{mean}_i\log\pi_i-Q_{team}],
\]

không phải `alpha * sum_i(log_pi_i) - Q_team`. Với Q chung, lấy target trung bình theo agent cho cùng gradient Q như upstream MSE trung bình từng agent, nhưng trị số scalar loss khác nhau một hạng target variance; muốn so loss từng số thì giữ nguyên từng target rồi giảm loss.

Cần cộng log-prob qua **action dimensions của một agent**, rồi giảm qua agent đúng convention. Tanh change-of-variables correction phải dùng raw Gaussian sample; nếu action có affine bounds khác [-1,1], phải tính cả log-scale Jacobian. BenchMARL TanhNormal đã xử lý phân phối qua transform; pure PyTorch implementation phải tự thực hiện hoặc dùng TransformedDistribution đúng event dims. Actor loss dùng alpha đã detach; alpha loss dùng log_prob đã detach, tránh vô tình cập nhật chéo.

MATD3 target actor dùng target parameters. MASAC SAC v2 target dùng **current stochastic actor** cùng **target critics**, không cần target actor. Mục tiêu SAC temperature mặc định thường theo số action dimensions mỗi agent; cần ghi rõ convention này trong config.

## 5. Khác biệt cụ thể với V399R1 hiện có

| V399R1 | So với nguồn BenchMARL/MATD3 |
|---|---|
| `_SharedMLP` và `_BatchedEnsembleMLP` dùng ReLU | BenchMARL MLP mặc định hidden Tanh. Không gọi cùng architecture nếu chưa đổi config. |
| MATD3 joint actor update khi share_actor + share_critic và counterfactual=False | Khớp kiểu cooperative group objective hơn; khác per-agent replay replacement của source MATD3 gốc. |
| MASAC cộng entropy cả team vào target và shared actor loss | Khác convention per-agent/mean entropy của BenchMARL; với N agent tạo hệ số scale khác ở cùng alpha. |
| MASAC clamped log_std rồi exp | Khác biased-softplus scale của BenchMARL. Cả hai có thể là SAC hợp lệ nhưng khác initialization/exploration. |
| Hybrid routing + ST-Gumbel + radial XY projection | Đây là phần thích nghi UAV riêng. BenchMARL continuous MASAC nguồn không phải hybrid này. Không gọi toàn bộ mixed-action learner là copy nguyên gốc upstream. |
| Các cờ LayerNorm, observation/reward norm, warmup, logit penalty | Phải ghi profile rõ; không coi mặc định vanilla và profile ổn định là cùng một thuật toán/cấu hình. |

Code cũ đã dùng `terminated` và delayed actor/targets ở MATD3; các cơ chế này nên được giữ khi tách package. Mask của agent chết và transition invalid thuộc hợp đồng UAV, không nên để lẫn vào generic baseline core nếu có thể đặt rõ ở batch/adapter boundary.

## 6. Đọc source tác giả cần có phán đoán

Trainer TF1 của MATD3 lấy action teammate từ replay khi cập nhật actor, và có regularizer 1e-3 trên distribution flat parameters trước sampling. Đây là một căn cứ source cụ thể cho lựa chọn regularizer, nhưng không chứng minh coefficient đó phù hợp mọi thang reward/obs.

Bản TF2 của tác giả dùng 1e-3 trên output actor; với continuous branch output đó đã qua tanh. Vì vậy nó không tương đương raw-logit L2: gradient action-L2 vẫn bị nhân đạo hàm tanh. TF2 MATD3 mặc định smoothing epsilon bằng 0, smooth own target action và không mask done ở target trong đoạn đã đọc. Không sao chép máy móc các lựa chọn đó vào baseline mới rồi gọi là bảo đảm đúng cho mọi env.

MASAC trong repository TF2 tác giả còn các hàm Gaussian sample/logprob để trống, alpha cố định và các ghi chú chưa hoàn tất. Nó hữu ích để thấy biến thể lịch sử nhưng không phải nguồn triển khai continuous MASAC hoàn chỉnh cho dự án này. Chọn BenchMARL/TorchRL SAC cùng paper SAC là cơ sở phù hợp hơn.

## 7. Kiểm cần có cho package nhỏ

1. Hand-computed Bellman targets: twin minimum, joint target noise, terminated versus truncation.
2. Counterfactual MATD3: thay gradient của action j không được lọt vào actor i; teammate values thực sự là replay actions.
3. MASAC: explicit mean/per-agent entropy, own action event dimensions và affine tanh Jacobian; critic parameters không nhận actor gradients.
4. Delayed update: critic changes mỗi lượt; actor và target weights chỉ thay đúng cadence. Snapshot counters phải resume đúng.
5. Saturation: đo raw pre-tanh logits, sat95/sat99, tỷ lệ action float32 đúng ±1, tỷ lệ local tanh derivative đúng0, theo agent và từng action channel. Tách training samples khỏi evaluation deterministic mean của SAC.
6. Một seed đủ cho debug/prototype; giữ seed, config, replay provenance và update budget. Không suy ra độ bền đa seed hoặc hội tụ từ một run.

Saturation không bắt buộc phải về0. Với a=tanh(z), đạo hàm thành phần là1-a²: tại |a|=0.99 là0.0199, chưa bằng0. Tỷ lệ sat99 nhỏ có thể chấp nhận nếu không tập trung vào action channel quan trọng, không tăng dai dẳng và hành vi/reward vẫn hợp lý. Không có ngưỡng phần trăm phổ quát; hard cap làm thay đổi lớp policy có thể biểu diễn và cần được ghi như biến thể riêng.
