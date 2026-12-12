# Input normalization, hidden activation và tanh saturation của MATD3

Ngày kiểm nguồn: **12-12-2026**. Phạm vi của reviewer: đọc paper/source gốc, xác minh nơi công bố và đề xuất cách diễn giải ablation. **Không chạy test, training hay simulator; không sửa `baseline_focus` và không cài thư viện.** Kết quả CPU mới phải lấy từ evidence do tác tử thực nghiệm tạo, không suy ra từ tài liệu này.

## Kết luận để thiết kế thử nghiệm

**Thử ReLU ở hidden layers và giữ tanh ở continuous output actor là lựa chọn có cơ sở trực tiếp từ DDPG/TD3. Nhưng đổi hidden Tanh thành ReLU không tự bảo đảm output hết bão hòa.** Input normalization, hidden LayerNorm, hidden activation và penalty lên raw output logits là bốn can thiệp khác nhau. Cần giữ chúng thành các cấu hình riêng trước khi quy nguyên nhân cho một thành phần.

Đặc biệt, **critic cuối phải là scalar Q tuyến tính**, không chèn tanh vào output critic vì hiểu nhầm “chỉ lớp cuối dùng tanh”. Nếu đồng thời đổi activation actor và critic, kết luận là tác dụng của thay đổi cả hai network; chưa tách được actor gradient với critic-gradient estimation.

## 1. Paper/venue đã xác minh

| Tài liệu | Nơi công bố đã kiểm | Bằng chứng primary |
|---|---|---|
| Lillicrap et al., Continuous control with deep reinforcement learning | **ICLR 2016** | [PDF tác giả](https://arxiv.org/pdf/1509.02971) có dòng xác nhận conference trên trang đầu; chi tiết kiến trúc ở supplementary §7. |
| Fujimoto et al., Addressing Function Approximation Error in Actor-Critic Methods | **ICML 2018**, PMLR80 | [Proceedings chính thức](https://proceedings.mlr.press/v80/fujimoto18a.html). |
| Glorot & Bengio, Understanding the difficulty of training deep feedforward neural networks | **AISTATS 2010**, PMLR9 | [Proceedings chính thức](https://proceedings.mlr.press/v9/glorot10a.html). |
| Glorot, Bordes & Bengio, Deep Sparse Rectifier Neural Networks | **AISTATS 2011**, PMLR15 | [Proceedings chính thức](https://proceedings.mlr.press/v15/glorot11a.html). |
| Lee et al., SimBa: Simplicity Bias for Scaling Up Parameters in Deep Reinforcement Learning | **ICLR 2025** | [Proceedings ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/741aab8b41a2987867acc9939ad50383-Abstract-Conference.html). |
| Lee et al., Hyperspherical Normalization for Scalable Deep Reinforcement Learning — SimbaV2 | **ICML 2025**, PMLR267 | [Proceedings chính thức](https://proceedings.mlr.press/v267/lee25u.html). |
| Ioffe & Szegedy, Batch Normalization | **ICML 2015**, PMLR37 | [Proceedings chính thức](https://proceedings.mlr.press/v37/ioffe15.html). |
| Ba, Kiros & Hinton, Layer Normalization | **Bản arXiv2016 trong lượt kiểm này** | [Bản tác giả](https://arxiv.org/abs/1607.06450). Không gán accepted-conference status chưa xác minh. |

Không gắn nhãn **Q1** cho các conference papers này. Cũng không tự gán **A\***: đó là nhãn của một hệ thống xếp hạng và một phiên bản/năm cụ thể; lượt này xác minh venue, không xác minh bảng ranking. Việc paper có arXiv không phủ nhận acceptance nếu proceedings đã xác nhận, như DDPG, SimBa và SimbaV2; ngược lại, chỉ có arXiv không đủ để gọi accepted paper.

## 2. DDPG và TD3 thực sự dùng gì?

### DDPG: nguồn trực tiếp cho ReLU hidden + tanh actor output

[DDPG §3 và supplementary §7](https://arxiv.org/pdf/1509.02971) mô tả low-dimensional networks với hidden400/300 dùng rectified activation; actor cuối dùng tanh. BatchNorm được dùng ở state input, actor layers và critic layers trước khi ghép action. Output weights/biases được khởi tạo nhỏ để policy/Q ban đầu gần0. Đây là các lựa chọn đi cùng replay, target networks và optimizer; paper không chứng minh riêng ReLU hoặc normalization làm sat99 luôn0.

**Ứng dụng cho ablation:** đổi hidden activation là một thử nghiệm hợp lệ, nhưng thêm cùng lúc BatchNorm, head initialization khác hoặc optimizer khác sẽ làm mất khả năng quy kết cho activation. Head khởi tạo nhỏ cũng chỉ tác động điểm xuất phát, không tạo cận logits suốt training.

### TD3: cần phân biệt kiến trúc paper và revision source

[TD3 paper §6](https://proceedings.mlr.press/v80/fujimoto18a/fujimoto18a.pdf) dùng hidden400/300 với ReLU cho actor/critic và tanh cuối actor. [Supplement §C](https://proceedings.mlr.press/v80/fujimoto18a/fujimoto18a-supp.pdf) so sánh implementation DDPG của nhóm với OpenAI Baselines; hàng normalized observations là False/True. Không dùng bảng đó để nói mọi TD3 implementation đều phải tắt normalization.

[Source tác giả đã pin](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py) hiện có actor256×256 ReLU, output `max_action * tanh`, critics256×256 ReLU rồi linear Q; file này không có BN/LN. Vì vậy 256×256 của package có thể đối chiếu revision code này, nhưng không gọi là đúng mọi hyperparameter của paper2018. Twin-min target, smoothing và delay kiểm soát việc học value/policy; chúng không đặt hard bound lên pre-tanh logits.

## 3. Paper nền về activation nói gì, và không nói gì?

[Glorot & Bengio2010](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) phân tích activation/gradient qua các lớp và ảnh hưởng initialization. Kết luận nổi bật về mean khiến tầng trên bão hòa liên quan logistic sigmoid; không được đổi thành câu “mọi hidden Tanh luôn sai”. Tanh được cải thiện bằng initialization phù hợp trong thí nghiệm của paper. Đây là nghiên cứu supervised deep networks, không phải chứng minh nguyên nhân cho MATD3/UAV hiện tại.

[Glorot et al.2011](https://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf), §3.1, nêu lợi ích rectifier đồng thời bàn về gradient0 ở vùng inactive và activation không bị chặn. Paper thử regularization và thấy lợi ích trên các supervised datasets. Vì vậy lập luận đúng là ReLU thay đổi đường truyền gradient và sparsity; không phải “ReLU không có vanishing gradient” hoặc “ReLU bảo đảm tanh output không saturation”.

## 4. SimBa và SimbaV2 không phải một nút bật normalization

### SimBa, ICLR2025

[Paper chính thức §4, §7.1](https://proceedings.iclr.cc/paper_files/paper/2025/file/741aab8b41a2987867acc9939ad50383-Paper-Conference.pdf) kết hợp **RSNorm theo từng observation dimension**, residual blocks với pre-LayerNorm/ReLU, và post-LayerNorm. Trong ablation SAC/DMC-Hard, normalization ở input được so riêng với thống kê cố định từ5.000 bước đầu, wrapper normalize trước lưu replay, input LN/BN và oracle stats. Frozen initial stats kém adaptive RSNorm trong setting đó; không ngoại suy thành bảo đảm cho UAV.

[ObservationNormalizer tác giả](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/agents/wrappers/normalization.py) cập nhật stats khi lấy training actions; lúc update dùng stats hiện tại cho cả observation/next-observation. [ResidualBlock](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/networks/layers.py) và [SACEncoder](https://github.com/SonyResearch/simba/blob/7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45/scale_rl/agents/sac/sac_network.py) xác nhận các vị trí LN/ReLU.

**Hệ quả cho báo cáo:** frozen warmup normalization là biến thể dễ kiểm soát, chưa phải exact SimBa RSNorm. Nếu nó không cải thiện, chưa đủ bác bỏ adaptive input normalization. Input LayerNorm cũng không đồng nghĩa hidden LayerNorm.

### SimbaV2, ICML2025

[Proceedings](https://proceedings.mlr.press/v267/lee25u.html) xác nhận acceptance; [bản tác giả v2 §4–5](https://arxiv.org/html/2502.15280v2) trình bày hyperspherical features/weights, scalers, distributional critic và reward scaling. Đây là gói kiến trúc/learning changes trên SAC, không phải bằng chứng rằng chỉ chuẩn hóa input chữa MATD3.

[HyperNormalTanhPolicy](https://github.com/DAVIAN-Robotics/SimbaV2/blob/86899c277cdc697b2b02d827243de1ea93f20a1d/scale_rl/agents/simbaV2/simbaV2_layer.py) vẫn có trainable mean scaler và mean bias. [Update source](https://github.com/DAVIAN-Robotics/SimbaV2/blob/86899c277cdc697b2b02d827243de1ea93f20a1d/scale_rl/agents/simbaV2/simbaV2_update.py) chuẩn hóa các subtree `hyper_dense`, không áp cùng phép chiếu lên mọi scaler/bias. Vì vậy unit-norm hidden features hoặc weight columns **không suy ra một cận cố định cho mean logits**, càng không đảm bảo mọi Gaussian sample sau đó tránh tanh endpoints.

## 5. Bốn cơ chế khác nhau

| Can thiệp | Đại lượng bị đổi | Có thể giúp gì? | Không được suy ra |
|---|---|---|---|
| Input normalization theo feature | `x_j → (x_j−μ_j)/sqrt(var_j+eps)` | Giảm chênh lệch đơn vị/scale trước lớp đầu. | Không chặn output head weights/bias; không bảo đảm logits nhỏ. |
| Hidden LayerNorm | Trung bình/phương sai giữa features của từng sample, rồi affine learnable | Thay scale/conditioning của hidden representation. | Không tương đương centering mỗi input feature qua thời gian; gamma/beta/head vẫn có thể lớn. |
| Hidden Tanh→ReLU | Nonlinearity và Jacobian của hidden layers | Tránh hệ số derivative tanh nhỏ trên các ReLU units đang active. | Không xóa output tanh derivative; inactive ReLU có derivative0 và positive activation không bị chặn. |
| Raw-logit L2/deadzone penalty | Actor objective tác động trực tiếp vào z | Có gradient kéo logits lại, không cần đi qua output tanh. | Không phải normalization, không phải hard constraint, không giữ nguyên objective vanilla. |

BatchNorm là một lựa chọn thứ năm cần gọi đúng tên: train-time stats theo minibatch, thường khác eval-time running stats, kèm affine learnable. [Paper BN](https://proceedings.mlr.press/v37/ioffe15.pdf) và [paper LN](https://arxiv.org/html/1607.06450v1) giúp phân biệt các trục tính statistics. Với replay/target actor, nếu dùng BN phải quy định rõ train/eval mode và cập nhật buffers; không thể coi nó giống một phép fit-once observation scaler.

Observation đã bị giới hạn [-1,1] theo đơn vị vật lý chưa chắc đã có mean0/variance1 theo phân phối dữ liệu. Ngược lại, một dimension padding luôn+1 chưa tự là lỗi: centering nó thành0 có thể chỉ thay vai trò bias. Đây là lý do cần đo histogram/std per-feature thay vì kết luận từ nhìn range. Khi có alive/route masks, lấy masks từ observation thô; không threshold một mask đã chuẩn hóa rồi coi đó là cùng semantic.

## 6. Gradient: phần suy luận toán học, không phải kết quả experiment

Với hai hidden layers, đặt `h1=φ(W1x+b1)`, `h2=φ(W2h1+b2)`, `z=Whh2+bh`, `a=tanh(z)`. Bỏ qua normalization layers trong ký hiệu này:

\[
\frac{\partial a}{\partial x}
=D_{out}W_hD_2W_2D_1W_1,
\qquad D_{out}=\operatorname{diag}(1-a^2).
\]

Hidden Tanh có `D_l=diag(1−h_l²)`; ReLU có0/1 tùy inactive/active (quy ước tại0 do framework chọn). Thay ReLU có thể bỏ co nhỏ do hidden Tanh ở các đường active. Nhưng `D_out` vẫn ở đó, và norms/singular values của các weight matrices vẫn ảnh hưởng gradient. ReLU hidden không bị chặn cũng có thể làm `|z|` lớn hơn, nên hướng tác động lên output saturation phải đo.

Actor objective còn có:

\[
\nabla_\theta Q(x,a)
=J_{z,\theta}^{T}D_{out}\nabla_aQ(x,a).
\]

Do đó chỉ đo derivative tanh chưa cho toàn bộ actor gradient. Cần phân biệt critic action-gradient, hidden Jacobian và output tanh derivative. Nếu thay critic activation cùng lúc, `∇aQ` cũng đổi. Sat99 chỉ là `|a|>0.99`; nó không đồng nghĩa derivative đúng0. Một số0 của hidden ReLU cũng có thể là sparsity bình thường, không đủ gọi neuron chết trên toàn phân phối.

Input scaling hoặc LN không tạo hard output bound. Ví dụ một hidden vector bị chặn vẫn cho `|z_k| ≤ ||w_k|| ||h|| + |b_k|`; nếu head/bias không bị chặn thì vế phải không có cận cố định. Đây cũng là lý do không lấy LayerNorm/hypersphere làm chứng minh sat99=0 cho mọi training step.

## 7. Cách diễn giải các lượt CPU do tác tử chính thực hiện

Đề xuất đối chiếu, không phải kết quả đã chạy bởi reviewer:

1. Giữ baseline hidden Tanh; thử hidden ReLU với cùng seed, replay schedule, initialization tensors, optimizer, reward scale, L2 và budget. Actor output vẫn tanh; critic output linear.
2. So normalization off/on trong cùng activation để tách hiệu ứng input. Ghi rõ fit-once hay adaptive, mask thống kê, epsilon, clipping và thời điểm update. Không dùng evaluation data để fit.
3. LN thử riêng với vị trí cụ thể; không đổi input normalization/reward scale/L2 cùng lúc rồi quy hết cho LN.
4. Nếu cả actor/critic đổi activation, gọi đúng là joint-network change. Chỉ cần actor-only/critic-only khi câu hỏi causal còn chưa rõ sau các control đầu tiên.

Nên giữ output sat95/sat99, exact endpoints và mean derivative theo channel/agent; thêm hidden preactivation statistics, hidden Tanh saturation hoặc ReLU inactive fraction, head weight/bias norms và actor gradient theo layer nếu cần xác định đường nghẽn. Với input norm, lưu mean/std, các dimension variance gần0 và tỷ lệ clipping. Với online, kiểm return/coverage bên cạnh saturation; dùng chung warmup khi khả thi và tránh evaluation làm đổi RNG/statistics.

Không chọn kết luận chỉ từ một số sat99 thấp: việc action sát biên có thể phù hợp nhiệm vụ, còn một kênh RF100% có thể bị che bởi mean toàn action thấp. Một seed thích hợp để thử thiết kế theo yêu cầu hiện tại, nhưng không xác nhận độ bền đa seed. Paper chỉ hỗ trợ cơ sở thử; kết luận “nguyên nhân chính là input/hidden activation” phải dựa vào ablation và diagnostics của chính code UAV.

## 8. Provenance và giới hạn đọc nguồn

Commit/blob pins, URL, nơi kiểm venue, phiên bản và phạm vi claims nằm trong [sources.json](sources.json). Chỉ hai file nghiên cứu này được tạo; không vendoring thêm source upstream, không tải/cài môi trường thực thi của các paper.

PMLR PDF SimbaV2 trỏ sang raw GitHub không mở được bằng công cụ đọc web ở lượt này; chi tiết được đối chiếu bản arXivv2 và source tác giả, còn acceptance lấy từ PMLR. Không khẳng định bản arXivv2 byte-identical với proceedings PDF. Các trang ranking không được kiểm, nên không gán Q1/A\* hoặc spotlight dựa vào suy đoán.
