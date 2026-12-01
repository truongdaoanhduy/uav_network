# V210 Proposed Method — kiểm tra liệu `pre_tanh_reg` hoặc actor-final init có khắc phục MATD3 bị tanh saturation?

**Phải gọi là `MATD3 + pre-tanh logit L2 regularization`, KHÔNG phải MATD3 vanilla.** Source V210 là một branch độc lập trên V209; branch V208 vẫn giữ nguyên. Canonical V157 actor và scenario SHA256 vẫn byte-identical. Chỉ BMM Independent khi chọn `--v210-proposed-pre-tanh-reg` mới cộng loss mới.

## Cơ chế toán học

Trong V208 MATD3: `L=-E[Q(s,tanh(z))]`, nên `∂L/∂z = -(∂Q/∂a)*(1-tanh(z)^2)`. Tanh saturation gây gradient nghẽn.

V210 **modified**: `L_new = -E[Q(s,tanh(z))] + λ E[z^2]`, trong đó `z` là output Linear cuối trước tanh. Do `∂L_reg/∂z=2λz`, regularizer có gradient ngay cả khi `tanh(z)=±1` bị làm tròn trong FP32. Đây là lựa chọn có căn cứ từ nguyên lý regularize policy outputs và code `openai/maddpg` (có `p_reg × 1e−3`), **nhưng không đồng nhất hoàn toàn**: mã MADDPG penalize `act_pd.flatparam()` (tham số phân phối), không mặc nhiên cùng tham số `z` của MATD3 deterministic. Cần dẫn thích ứng rõ trong paper.

### Bằng chứng trực tiếp

Tất cả GPU smoke trên RTX3060 12GiB, `E1024 B2048 U4 R262144`, FP32 no TF32, seed44, 240 vector steps, 452 optimizer updates. Actor step200 kiểm tra 64 Warp worlds seed44 (`|a|>0.99`), sau đó đánh giá checkpoint step200 với **100 trọn vẹn** episode V157 H1000 seed144044 (paired, deterministic), tất cả không train 20k.

| Biến thể | pre-tanh step200 | bão hòa | `d tanh` trung bình | actor grad L2 step240 | Val100 Return | Delivery | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla V208 (baseline) | 7.0339 | 100.0% | 1.44e-05 | 2.05e-05 | -159.737 | 32.73% | 38.25% |
|proposed_preg_1e3|2.3382|0.0%|0.0393|0.0148|-156.311|33.20%|38.78%|
|proposed_preg_1e4|3.3404|100.0%|0.00522|0.00207|-157.696|33.00%|38.25%|
|proposed_init_only|6.7973|100.0%|1.02e-05|1.19e-05|-159.962|31.87%|38.25%|
|proposed_preg_1e3_lr1e4|2.2774|0.0%|0.0461|0.012|-170.640|30.73%|37.08%|
|proposed_preg_1e3_plus_init|2.0157|0.0%|0.0831|0.0177|-198.137|27.27%|31.40%|

**Quan sát:** λ=0.001 có 0% saturated và Return Val100 −156.31 vs −159.74 vanilla, nhưng full15_success=0/100 ở mọi cấu hình, chênh lệch Return nhỏ. λ=0.0001 vẫn 100% saturated. Init cuối đơn lẻ vẫn 100%. Kết hợp λ=0.001 với LR1e-4 hoặc final init có 0% saturation nhưng Return kém hơn đáng kể. Vậy giảm bão hòa **không đủ** bảo đảm policy tốt; phải so sánh delivery, coverage, safety, return trên nhiều seeds và full training.

**Thử nghiệm MASAC vanilla** (khác họ thuật toán): MASAC Independent Val100 step200 Return +54.536, Delivery18.867%, Coverage19.275%; MASAC Shared Val100 +180.659, Delivery29.533%, Coverage28.54%. Chưa đạt full15. Reward khác biệt không thể chỉ dựa Return để tuyên bố MASAC thắng, và 0% bão hòa tại step200 không bảo đảm cả 20k vẫn ổn.

## Đúng với yêu cầu “baseline nguyên gốc”

- **Baseline A:** V208/V209 original MATD3, actor LR3e-4, delay2, không BN, không Reg, default PyTorch init. Nếu nghiên cứu hyperparameter, V209 `(actor_lr=1e-4, critic_lr=3e-4, delay=2)` vẫn là TD3 vanilla, nhưng cần ghi thông số khác.
- **Baseline B:** V208 MASAC, stochastic squashed Gaussian với entropy correction, không BN/reg.
- **Proposed comparison only:** V210 actor-logit L2 λ=1e-3 (và optional init). KHÔNG trộn đường train/ngân sách/test1000 với baseline.

## Những gì log KHÔNG chứng minh

`critic_grad_norm_l2` là norm gradient của **tham số critic**, không phải `||∂Q/∂a||`; một spike tại opt100 không đủ để kết luận critic *gây ra* logit actor tăng. Replay action raw/shield, Q-value bias, Q slope, reward scale hay optimizer momentum vẫn chưa tách nhân-quả. Dùng cùng một seed44 và Val100 step200 là đối chứng sơ bộ, KHÔNG phải kết luận Q1/A* hoặc convergence.

Các số ở trên là **sớm sau 240 vector steps** với replay R262144 trên Vast RTX3060, còn Kaggle planned replay R524288, E1024 B2048 U4, 20.000 episodes trên hai T4. Không có phép đo full 20k, V210 chưa có heldout Test1000; đừng suy diễn smoke PASS là cải tiến hoàn chỉnh.

## Tài liệu

1. Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods*, ICML 2018, https://proceedings.mlr.press/v80/fujimoto18a.html
2. Wang et al., *Striving for Simplicity and Performance in Off-Policy DRL*, arXiv 1910.02208, nghiên cứu SAC entropy và saturation, https://arxiv.org/abs/1910.02208
3. openai/maddpg, `p_reg = mean(square(act_pd.flatparam()))`, `loss = pg_loss + 1e-3*p_reg`, https://github.com/openai/maddpg/blob/master/maddpg/trainer/maddpg.py
4. Bjorck et al., *Is High Variance Unavoidable in RL?*, ICLR 2022, nghiên cứu saturating nonlinearities và penultimate-feature normalization; **không tuyên bố bài báo chứng minh chính xác λz² của V210**, https://arxiv.org/abs/2110.11222
5. OpenAI Spinning Up, TD3 policy_delay and separate pi_lr/q_lr: https://spinningup.openai.com/en/latest/algorithms/td3.html
