# V208 — Kiểm toán vì sao gradient của MATD3 về gần 0, căn cứ code/log và cách dùng 20.000 episodes không BatchNorm

**Ngày lập báo cáo: 2026-12-02.** Dựa trên full source từ V206 commit `c39a64f52178110845844cd507b890fa5a69956d`, được phát triển thành V208; source V157 scenario, `canonical_continuous.py`, reward, network, shield, replay algorithm, loss MATD3/MASAC **không sửa**. V207 BatchNorm là một nhánh thử nghiệm riêng **không được dùng trong V208**. Đã kiểm tra Vast RTX3060 không có tiến trình V207 BatchNorm hay training GPU nào còn chạy.

## I. Kết luận theo đúng mức độ chứng minh

- **Cơ chế toán học đã chứng minh:** cuối actor MATD3 dùng `tanh(z)`. Đạo hàm qua logit là `1−tanh(z)²`; nếu action tiến đến ±1, gradient đi qua đầu ra về ~0; FP32 có thể làm tròn tanh thành chính xác ±1, khiến đạo hàm tính bởi autograd thành **0 chính xác**. Có thể tái hiện CPU/CUDA bằng `scripts/gpu/v208_verify_tanh_chainrule.py` (log được kèm ngoài source).
- **Hiện tượng thực nghiệm xác minh:** checkpoint V157 trước học action saturation 0%, sau học best/final 100% trên observation 64 world V157. Checkpoint cuối `pre_tanh_abs_mean=10.0945`, `mean_tanh_derivative=0.0`. MATD3 U4/U8 tại vector step200 cũng có saturation 100% dù bắt đầu giống nhau. MATD3 U4 cuối 240 world steps, gradient L2 actor nhỏ (Independent 2.0543e−5; Shared 5.2147e−6) nhưng **KHÔNG bằng 0 tuyệt đối** trên minibatch training.
- **Căn nguyên khiến logits bị đẩy tới 7–10:** **CHƯA CHỨNG MINH** được do riêng critic, reward, replay reuse, shield mismatch, initialization hay gamma. Những yếu tố đó là giả thuyết cần ablation một-biến-một-lần. Không được viết “gradient =0 là do critic bị lỗi” hoặc “cứ giảm U, tăng Replay hay bật BN là hết” như một kết luận khoa học.
- **Mức độ fail:** V157 hoàn tất 20.418 training episodes và 19.872 optimizer updates, có Test1000, nhưng Best Test1000 Return −147.03, Delivery 34.62%, Coverage 38.5%, full15_success 0/1000. Đây là **fail chất lượng học**; không có đủ log Kaggle để khẳng định lý do một UI job Kaggle có/không có status Failed khác.

## II. Đường lan truyền gradient và source cụ thể

### 1. Actor MATD3 đầu ra `tanh`

`FULL_SOURCE_V208/uav_network/algorithms/baselines/canonical_continuous.py`: `_plain_relu_mlp(...)` dùng `Linear → ReLU` cho từng hidden layer và `Linear` cuối; `CanonicalContinuousMATD3.act_batch` tạo `torch.tanh(self.actors[i](obs[:, i]))`. Trong `update`, actor loss tạo `joint_i[:,i] = torch.tanh(self.actors[i](obs[:,i]))`, rồi tối ưu `loss_a=−Q(s,a_pred).mean()` (twin critics và delayed policy updates theo TD3). Đường V199 Independent-BMM và V200 Shared-BMM vẫn dùng `tanh` trong actor loss, **không có hidden BN**, không có `pre_tanh_reg`.

Gọi `z_θ(o)` là logit actor, `a=tanh(z)`. Theo chain rule:

\[ \nabla_\theta L = \frac{\partial L}{\partial a} \underbrace{\left(1-\tanh^2(z)\right)}_{\text{tanh Jacobian}}\, \nabla_\theta z_\theta(o). \]

Khi `|z|` lớn, `1−a²≈0`: dù critic có gradient `∂Q/∂a` khác 0, gradient truyền về trọng số actor bị nhân bởi số cực nhỏ. Khi `tanh(z)` tròn đến `±1.0` trong FP32, factor `1−a²` thành `0.0` **chính xác**. Điều này không đồng nghĩa toàn bộ `actor_grad_norm_l2` của một minibatch nhất thiết là 0 (có nhiều observation, nhiều chiều và nhiều parameter).

### 2. Đo bằng `torch.float32` và autograd thực

`EVIDENCE/TANH_FP32_CPU_CHAINRULE.json` và `EVIDENCE/TANH_FP32_CUDA_CHAINRULE.json` là dữ liệu chạy Python/PyTorch thật với `dL/da=1`. Với `z=10`, `tanh(z)=1.0` và PyTorch tính `dL/dz=0.0` cả CPU lẫn CUDA FP32. Đây là phép xác minh toán học độc lập, **không phải mô phỏng training**.

### 3. Log checkpoint V157 từ Hugging Face (gốc)

`EVIDENCE/V157_ORIGINAL_HF_PRIMARY/` chứa data từ dataset [duy95/uav-search-diagnostics](https://huggingface.co/datasets/duy95/uav-search-diagnostics/tree/main/runs/v1767ad3ed22d163/v157/matd3/seed-44). Diễn giải được đối chiếu trong `EVIDENCE/V157_OLD_VS_V204_ACTION_SATURATION_REAL_WARP.json`:

| Checkpoint V157 | Optimizer updates | `pre_tanh_abs_mean` | Fraction `|a|>0.99` | `mean(1−a²)` |
|---|---:|---:|---:|---:|
| Step0 | 0 | 0.059041 | 0% | 0.9949185 |
| Best (snapshot step3800) | 15076 | 9.695075 | **100%** | 9.903×10⁻⁸ |
| Final (snapshot step4999) | 19872 | 10.094479 | **100%** | **0.0** |

Đây là phép đo **64 world initial observations sinh từ Warp V157** cùng seed44, không phải toàn bộ state trong Replay hay thống kê Val100. Source của chính actor V157 tải từ HF và dùng checksum trong `V157_ORIGINAL_HF_PRIMARY/`.

### 4. Đối chứng U4 và U8, cùng E1024 B2048 R262144 FP32 trên RTX3060

| Thử nghiệm | step200 updates | step200 `pre_tanh_abs_mean` | Saturation | Tanh derivative | step240 actor_grad_norm_l2 | step240 critic_grad_norm_l2 |
|---|---:|---:|---:|---:|---:|---:|
| MATD3 Independent U8 | 584 | 7.957538 | 100% | 1.071e−6 | 3.059e−6 | Xem raw JSONL |
| MATD3 Independent U4 | 292 | 7.033884 | 100% | 1.441e−5 | **2.054e−5** | **13.4208** |
| MATD3 Shared U4 | 292 | xem V206 raw actor probe | 100% | ~1.33e−6 | **5.215e−6** | **38.9607** |
| MASAC Independent U4 | 292 | xem V206 raw actor probe | 0% | ~0.9918 | **0.04554** | **18.8484** |
| MASAC Shared U4 | 292 | xem V206 raw actor probe | 0% | ~0.9986 | **0.01638** | **13.5165** |

Tất cả run ngắn trên GPU RTX3060 12 GB, seed44, E1024 B2048, FP32 `highest`, 240 vector steps = 245760 transitions, 452 optimizer updates với U4 (904 với U8). Dùng **R262144** do card 12GiB; Kaggle 2×T4 yêu cầu R524288 là **khác capacity**, chưa có kết quả full Kaggle. Guard overflow 240/240 PASS. `Training episode goal unmet` trong smoke là dừng có chủ đích vì một horizon dài 1000 steps, không phải lỗi crash.

Quan sát bổ sung: `critic_grad_norm_l2` còn **13.4208** và **38.9607** (không bằng 0), trong khi actor gradient nhỏ hơn hàng triệu lần. Đây là bằng chứng gradient nghẽn cục bộ ở actor/gradient policy; **không có bằng chứng toàn mạng hoặc critic bị đóng băng**.

### 5. Safety shield và replay action: giả thuyết, chưa chứng minh

- Shield có thể thay đổi action khi thực hiện, nhưng Replay trong baseline dùng `--replay-action-mode raw`; gradient actor đánh giá trên hành động dự đoán và Q critic từ dữ liệu off-policy. Sự khác biệt giữa action thô và action shield thực thi **có thể** tạo mismatch; cần thử raw/executed trong một nhánh khác mà vẫn giữ benchmark raw làm đối chứng.
- Shield cost `mean` ở step240 MATD3 Independent U8≈0.6708, U4≈0.6956. Nó tăng đồng thời với saturation; tương quan chưa chứng minh chiều nhân-quả.
- Error critic / Q-overestimation là rủi ro đã nghiên cứu trong [Fujimoto et al., ICML 2018](https://proceedings.mlr.press/v80/fujimoto18a.html), nhưng không chứng minh critic trong V157 là nguyên nhân duy nhất. Primacy bias/high replay reuse có nghiên cứu [Nikishin et al., ICML 2022](https://proceedings.mlr.press/v162/nikishin22a.html) nhưng không thiết lập ngưỡng phổ quát U4 hay U8.

## III. Dữ liệu chất lượng policy, vì sao gradient này đáng lo

V157 original HF:

| Benchmark | Return trung bình | Delivery | Coverage | full15_success |
|---|---:|---:|---:|---:|
| Val100 step0 | +119.786 | 29.67% | 28.78% | 0% |
| Val100 step4999 | −223.573 | 23.27% | 28.50% | 0% |
| Best selected Test1000 | −147.031 | 34.62% | 38.50% | **0/1000** |

Đây là thất bại về policy quality, chứ không phải bộ GPU không thực thi được tính toán. Giảm U8→U4, tăng Replay lên 500k, dùng Full FP32 hay tăng episodes không thể tự đảm bảo policy cải thiện nếu actor đã rơi vào vùng `tanh` gần như không có gradient.

### Ghi chú lý do không sử dụng BatchNorm thí nghiệm V207

Bốn phép thử V207 có BN chỉ ở actor cho kết quả step200 saturation: MATD3 Independent 83.33%, MATD3 Shared 16.67%, MASAC Independent/Shared 0%. Trong phép đo Val100 **ở checkpoint step200** trên seed validation giống nhau, MATD3 Independent vanilla vs BN return −159.74 vs −134.58; MATD3 Shared vanilla vs BN −206.14 vs −122.21. Dù có cải thiện Return ở phép đo quá sớm, **cả hai cấu hình MATD3 vẫn có full15_success=0% tại Val100 step200**, và BN Independent còn 83.33% action bão hòa. Không có kết quả train20k chứng minh BN chữa dứt điểm. Vì vậy **đã tắt BN trong V208**, giữ V207 chỉ là chứng cứ thí nghiệm cũ (JSON tóm tắt trong `EVIDENCE/DISCARDED_V207_BN_STEP200_VAL100_COMPARISON.json`, không chứa mã thực thi BN).

## IV. Những thay đổi V208, BatchNorm đã tắt

**V208 thực sự không chứa các chỉnh sửa V207 BatchNorm trong đường train.** Từ V206 sạch, chỉ thêm 20k default plan/runner/2 notebooks Kaggle, bài kiểm toán này và script đo chain rule. Không nới lỏng `_assert_canonical_config` vốn từ chối `actor_batch_norm`/`critic_batch_norm`. Không thêm BN vào actor hay critic; nếu muốn BN trong tương lai phải tạo branch `PROPOSED` riêng chứ không là baseline này. V207 BN được giữ riêng trong một worktree lịch sử nhưng **không có GPU job nào đang chạy**, và không đóng gói V207 code trong V208.

**Cấu hình default Kaggle V208**: E1024, B2048, U4, replay R524288 FP32 trên `cuda:1`, Warp `cuda:0`, seed44, Val100/checkpoint và Test1000 best, **20.000 episodes**, horizon1000; snapshot stride2000 vector steps. Các shell command không `--execute` đều dry-run; Kaggle notebook `RUN_MODE='preflight'` để tránh tự động tiêu quota. Chọn `PARAM_VARIANT='independent'` hoặc `'shared'` và chạy một notebook một lượt.

**Giới hạn VRAM**: R524288 GPU1 FP32 ~7.36GiB + 4GiB reserve, vừa một T4 16GiB dự toán; R1,024,000 FP32 ~13.59GiB +4GiB >16GiB, không vừa. Vast 1× RTX3090/4090 24GB có cấu hình single R1M FP32 trong V208; RTX3060 12GB dùng R262144 FP32. Đây là capacity estimate, không phải peak telemetry Kaggle.

**20k episodes là ngân sách thí nghiệm, không phải 20k vector steps:** 1024 env × horizon1000 ⇒ có thể cần khoảng 20 horizon rounds, 20.000 vector steps và ~79.5k optimizer updates sau warmup nếu phần lớn tập kết thúc ở H1000; số thực tế tùy dynamics/termination. 20k có thể chậm hơn 11k và vượt quota Kaggle tùy môi trường; đừng xem train20k đã PASS nếu chưa chạy full.

## V. Kiểm chứng và bước kế tiếp

- Kiểm tra SHA frozen canonical actor + scenario; tất cả bài test nguồn phải PASS, cold-extracted zip PASS. Bài đo chain rule CPU/CUDA xác minh `z=10 → tanh=1.0 → grad=0.0`.
- Nếu cần biết **lý do *vì sao* logits tăng đột biến** cần một phép đo theo thời gian của `(pre_tanh, actor_grad_norm, critic_grad_norm, critic_loss, Q(s,a), Q(s,π), shield_override_rate, raw/executed)` và ablation tách biệt. V208 ghi nhận *bằng chứng gradient*, không tự xưng đã sửa lỗi.
- **Giữ nguyên MATD3 vanilla làm baseline failure reference**; MASAC vanilla phải có Val100/Test1000 mới để so sánh. Nếu bắt buộc có MATD3 hội tụ, chỉ thử thay đổi kiến trúc/normalization/reward ở nhánh Proposed Method riêng và báo cáo khác biệt khách quan.

### Tài liệu gốc

- Fujimoto, van Hoof, Meger, ICML 2018: https://proceedings.mlr.press/v80/fujimoto18a.html
- Nikishin et al., ICML 2022: https://proceedings.mlr.press/v162/nikishin22a.html
- HF V157: https://huggingface.co/datasets/duy95/uav-search-diagnostics/tree/main/runs/v1767ad3ed22d163/v157/matd3/seed-44

**Không có chứng cứ kết quả 20k Kaggle mới trong gói này; đó là trạng thái chưa kiểm tra, không phải PASS.**
