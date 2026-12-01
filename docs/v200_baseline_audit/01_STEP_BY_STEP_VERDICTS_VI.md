# 31 khẳng định kiểm toán, kết quả và nguyên nhân

**Nhãn:** `PASS (code/test)` = so source và test; `MEASURED GPU` = đo RTX3060 thật (không phải T4); `FALSE` = sai về code hoặc không thể khẳng định; `UNVERIFIED` = thiếu thí nghiệm/full run. Nhận định đầu vào trích từ bản kiểm toán V199 ZIP do người dùng cung cấp, được phản biện chứ không mặc định đúng.

| ID | Nhận định và bằng chứng | Nhãn |
|---|---|---|
| A01 | MATD3 V157 có 6 actor riêng và mỗi UAV Q1+Q2 critic, plain ReLU, MSE, target smoothing, delay: `canonical_continuous.py` | PASS (code) |
| A02 | MASAC V157 có 6 stochastic actor, twin centralized Q, squashed Normal log-Jacobian, vector alpha optimizer: source | PASS (code) |
| A03 | `sfujim/TD3.py` TD3 có default 2×256 ReLU, gamma.99, tau.005, delayed actors, twin Q, Gaussian target smoothing: official GitHub source | PASS (external source) |
| A04 | Có 12 Adam optimizer tổng cộng cho cả MASAC: MASAC còn **1 alpha Adam vector**; 6 actor + 6 critic + alpha = **13 đối tượng optimizer** | FALSE (số lượng) |
| A05 | MASAC từ SAC v2 là cùng một implementation `vanilla MASAC` duy nhất: nhiều biến thể CTDE entropy và shared/independent, khai báo implementation quan trọng | FALSE (phổ quát) |
| A06 | `alive` mask trong Bellman next action ở cả bản canonical, V192/V199 là implementation choice: có; không suy từ paper TD3 đơn tác tử | PASS (code), phải công bố |
| A07 | `initial_alpha=0.2`, alpha loss `-(log_alpha*(logp+target_entropy))` trong MASAC: cần nêu rõ thay vì gọi là thuật toán định nghĩa duy nhất | PASS (code) |
| A08 | `v192_shared_actor.py` chia một actor/Adam, critic riêng; không phải *Independent MATD3 original* | PASS (code) |
| A09 | Shared Actor V192 thiếu one-hot agent ID tường minh; hai observation giống hệt → same deterministic action | PASS (code/test) |
| A10 | Thiếu ID luôn làm policy kém/không đạt Return tốt: obs còn tọa độ khác nhau, chưa có PS+ID vs PS test | UNVERIFIED |
| A11 | Gradient clip ở V192 nhưng không ở BMM V199 là nhiễu *trong baseline hiện tại*: `_assert_canonical_config` cấm `grad_clip_norm!=0`, cả hai luôn no-op | FALSE (nhiễu hiện tại) |
| A12 | PS V196 BMM được dùng như vanilla PS tương đương V192: V196 masks actor **và** alpha AND thay counterfactual action chết; thay toán loss | FALSE (đã phát hiện mới) |
| A13 | V200 Shared BMM tương đương loss V192 (kể cả UAV chết); `test_shared_v200_update_exactly_matches_v192_original_losses_and_weights`: so 2 updates | PASS (code/test) |
| A14 | V199 BMM independent ban đầu `act_batch()` thừa kế vòng Python 6; V200 thêm BMM actor và RNG cùng seed | PASS (code/test) |
| A15 | BMM MATD3 sinh noise trên tensor transpose non-contiguous khác canonical RNG, cho action chệch khi cùng seed; V200 `.contiguous()` sửa, test | PASS (root-cause test) |
| A16 | 1 seed **hợp lệ** để debug/so tốc độ/memory và phát hiện crash; dùng 1 seed làm kết luận vượt trội tổng quát | PASS thử nghiệm / UNVERIFIED kết luận |
| A17 | V199 fast CLI ép E1024/B2048/U4/Train10-12k, ngăn 20k, checkpoint/resume, 1GPU R524288 | PASS (code) |
| A18 | V200 opt-in mở 11k/20k E512/1024/2048 B1024/2048 U2/4 R524288/1024000; preflight giữ nguyên | PASS (code/test) |
| A19 | V199 `v176_deferred_eval.py` đã hỗ trợ 11k; trước đây hardcode train target 20k → V200 sửa 11k/20k và test end-to-end giả lập | FALSE cũ / PASS fix |
| A20 | Validation metadata `envs=1024` dù train E2048; V200 đọc envs từ source result và test E2048 | PASS fix |
| A21 | Bank stride bắt buộc 100; đổi 500 không thay chọn checkpoint: số candidate thay đổi, nhưng paired Val100/best-only Test1000 giữ nguyên | PASS metadata / lưu ý khoa học |
| A22 | Train/Val/Test tách seed train44 Val100044 Test200044, immutable test hash & actor bank SHA, pre-reset metrics & terminated/truncated: code và fake evaluation regression | PASS (design), chưa full run |
| A23 | Đã chạy đủ Train11k/20k→Val100→Test1000 và chứng minh policy hội tụ | FALSE |
| A24 | Per-step `episode_metrics_v87.py` `.cpu.numpy` 9 lần **mỗi** vector step: 2 copies (reward,done) mỗi step, các copies còn lại chỉ khi done, kiểm tra code lines183-216 | FALSE |
| A25 | Có thể bỏ fail-closed Warp overflow `.item()` an toàn bằng `torch._assert_async` mà không cần test: thiếu bằng chứng, thay semantics exception | UNVERIFIED / KHÔNG ÁP DỤNG |
| A26 | Gộp nhiều Adam vào 2 fused Adam đảm bảo **bit-identical FP32 100%**: optimizer param groups/state/checkpoint, order và kernels cần parity tests; chưa áp dụng | FALSE (cam kết tuyệt đối) |
| A27 | Overlap 2 CUDA streams đa GPU chắc chắn tăng E2E 1.4-1.75× không thay policy: thay ordering và sync dependencies, chưa test T4 | UNVERIFIED |
| A28 | Replay R/E>=H bắt buộc để off-policy học đúng; thực tế là rolling-history-window có thể ảnh hưởng sample diversity, không là định lý | FALSE |
| A29 | E1024/R1024000 = 1000 vector steps; E2048/R1024000=500; R/E tính từ code `compact_bytes`, **không** chứng minh quality | PASS arithmetic |
| A30 | T4 sm75 không có native BF16/TF32; dùng FP32 highest phù hợp; FP32 không đảm bảo return vượt BF16 trên task | PASS hardware / UNVERIFIED return |
| A31 | 100× acceleration và 100× mission accuracy đã đạt: RTX3060 đo actor speed +1.3..1.5×, 4 pilots 6 updates chưa train; KPI bounded ratio | FALSE |

## Nguồn paper/công nghệ xác minh nội dung

1. Fujimoto et al. TD3, ICML 2018: https://proceedings.mlr.press/v80/fujimoto18a.html ; code tác giả https://github.com/sfujim/TD3/blob/master/TD3.py
2. Ackermann et al. MATD3, **NeurIPS Deep RL Workshop 2019** (không phải main-track): https://arxiv.org/abs/1910.01465
3. Haarnoja et al. SAC, ICML 2018: https://proceedings.mlr.press/v80/haarnoja18b.html ; SACv2 https://arxiv.org/abs/1812.05905
4. Meta BenchMARL MASAC (mã tham chiếu có lựa chọn `share_param_critic`, `alpha_init`, target entropy): https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/algorithms/masac.py
5. Fu et al., **ICML 2022**, *Revisiting Some Common Practices in Cooperative MARL*: https://proceedings.mlr.press/v162/fu22d.html (PS có thể giới hạn biểu diễn; không chứng minh mọi UAV task)
6. Gorsane et al., **NeurIPS 2022 main conference**, cooperative MARL evaluation protocol: https://proceedings.neurips.cc/paper_files/paper/2022/hash/249f73e01f0a2bb6c8d971b565f159a7-Abstract-Conference.html
7. Agarwal et al., **NeurIPS 2021**, reliable RL / IQM / uncertainty intervals: https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html
8. Patterson et al., **JMLR 2024**, *Empirical Design in RL*: https://www.jmlr.org/papers/v25/23-0183.html
9. Pardo et al., *Time Limits in RL*, **ICML 2018**, episode truncation: https://proceedings.mlr.press/v80/pardo18a.html
10. PyTorch official FP32/TF32 matmul: https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html ; CUDA numerical accuracy: https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html
11. NVIDIA Ampere BF16/Turing FP16: https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html ; Kaggle session GPU 12h and T4×2: https://www.kaggle.com/docs/notebooks
12. FastTD3 (task-specific modified TD3, distributional critic, not vanilla): https://arxiv.org/abs/2505.22642
