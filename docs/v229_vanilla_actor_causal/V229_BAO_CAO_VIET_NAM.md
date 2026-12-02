# V229 — Kiểm toán MATD3 & MASAC vanilla: nguyên nhân Tanh Saturation

## Phạm vi đã chạy thật

- Vast NVIDIA GeForce RTX 3060 Ti 8 GiB, CUDA FP32 PyTorch 2.7.1+cu118, NVIDIA Warp 1.18.0+cu12, Python 3.10.22.
- Freeze source UAV V227, commit `63974146f48babbe51e8fc06786344e76066d056`.
- Scenario V157 và learner gốc byte-identical; không LayerNorm, Huber, clipping gradient, pre-tanh L2, output normalization hoặc SGD trong baseline vanilla.
- Seed 44, 256 môi trường, batch 2048, replay FP32 trên GPU 65536 rows. 240 vector step là pilot chẩn đoán; T1000 hoàn thành 256 episode training. Chưa chạy 20.000 episode hoặc held-out Val100/Test1000.
- Mỗi vector step: U4 lấy 8192 mẫu learner với 256 transition mới, replay sampling ratio 32. Recipe E1024 U4 có ratio 8. Vì thế KHÔNG suy diễn chắc chắn định lượng từ E256 sang E1024.

## Mạng actor và bản chất lỗi

- MATD3: obs553 → Linear553×256 → ReLU → Linear256×256 → ReLU → Linear256×2 (logits z) → tanh(z) → 2 action XY.
- MASAC: obs553 → Linear/RELU 256 → Linear/ReLU 256 → Linear256×4, tách μ 2 chiều và logσ 2 chiều; Normal.rsample() rồi tanh; log-prob có Jacobian correction, actor loss có entropy α.
- Forward: Linear cộng/trộn và khuếch đại logits theo trọng số, ReLU triệt tiêu phần âm nhưng không giới hạn phần dương, tanh bão hòa khi |z|>atanh(0.99)=2.64665.
- Backward: MATD3 tối ưu -E[Q1(s,a_π,a_replay_other)]. Gradient theo logits = dL/da*(1−tanh² z), nên khi |z| lớn, đạo hàm về actor gần zero.
- Adam cập nhật W, b trong tất cả các tầng Linear, không chỉ Linear cuối; các phép đo counterfactual từng lớp ở update2: Linear1 0.05357, Linear2 0.02329, Linear3 0.00453 (không cộng được vì có ReLU).
- Q1 action gradient liên tục có thành phần hướng ra biên. Ở Raw update448: mean abs gradient loss theo action 0.0016828, theo logits chỉ 1.7105e-9; chain rule sai số tối đa 2.15e-11.
- Với raw vanilla, tỷ lệ action |a|>0.99 100% tại update96 trong pilot E256 và action nằm ngoài unit disk 100%, safety shield can thiệp 100% ở vector step 240/1000.
- BMM và nn.Sequential độc lập trên checkpoint thật parity FP32: action chênh tối đa 1.19e-7, parameter gradient tối đa 6.05e-9. Không thấy lỗi cách gọi toán tử Linear/ReLU/tanh.

## Các can thiệp nhân quả, KHÔNG được đổi thành baseline

| Diagnostic tại update448 | Fraction |z| dẫn đến |action|>0.99 |
|---|---:|
| Critic đóng băng | 100% |
| Reward cho learner ép bằng 0 | 100% |
| Critic đóng băng + reward learner=0 | 100% |
| Actor không cho optimizer.step() | 0% |

Kết luận đúng phạm vi: một critic ReLU ngẫu nhiên cố định có gradient theo action cũng đủ đưa actor đến saturation dưới Adam đối với seed và dữ liệu này. Cần actor cập nhật trọng số thì logit mới tăng. Không có kết luận rằng mọi seed đều sụp hoặc critic/reward không quan trọng trong mọi trường hợp.

## Hyperparameter vẫn giữ công thức vanilla: đã thử trên GPU

- Actor LR 3e-4 (mặc định): saturation 100% tại update96 và448.
- Actor LR 1e-4 hoặc 5e-5: trì hoãn saturation nhưng cả hai 100% tại update448 (U4).
- Policy delay4: vẫn 100% saturation tại update448.
- U1 với LR3e-4: 83.3% saturation ở update96; giảm U không chữa theo số lần optimizer update.
- Adam eps=0.001: vẫn 100% saturation ở update448.
- Adam eps=0.01: saturation 8.46% tại update448, nhưng ở vector step1000 safety shield lại can thiệp 100%. Chỉ là tuning hyperparameter, KHÔNG phải Adam mặc định.
- LR5e-5 + U1: tại update448 saturation 75%, ở step1000 shield can thiệp 100%; chỉ là cấu hình ablation.

## Training T1000: 256 episode, một seed, KHÔNG phải đánh giá held-out

| Phương pháp | Return | Delivery (%) | Coverage (%) | Discovery (%) | Full15 |
|---|---:|---:|---:|---:|---:|
| MATD3 vanilla default | -72.283 | 40.313 | 41.233 | 40.234 | 0/256 |
| MATD3 Adam eps0.01 | +14.744 | 50.052 | 50.624 | 50.052 | 0/256 |
| MATD3 LR5e-5, U1 | +43.943 | 53.229 | 54.628 | 53.229 | 0/256 |
| MASAC vanilla | +451.510 | 75.156 | 74.179 | 75.182 | 6/256 |

MASAC sử dụng actor stochastic Gaussian, correction entropy và học α đúng cơ chế SAC. Tại update3200, mean abs μ≈0.525, α≈0.077, deterministic saturation 0% và xác suất Gaussian saturation khoảng 1%. Đây là **kết quả training**, chưa đủ chứng minh MASAC tốt hơn MATD3 bằng thống kê nhiều seed; MATD3 đã uniform warmup còn MASAC không dùng warmup tương tự.

## Định hướng đúng cho baseline học thuật

1. Giữ source vanilla của cả hai thuật toán nguyên trạng, FP32. Nếu paper nói *MATD3 theo Ackermann implementation* phải giải thích bản gốc của tác giả có pre-tanh regularization, còn baseline clean vanilla không có vì user khóa định nghĩa đó. Không được giả vờ là cùng một implementation.
2. Bảo đảm giới hạn action `[-1,1]²`, cách dùng shield, observed next state và replay action semantics được mô tả chính xác; không được đổi raw-action sang executed-action tùy tiện vì sẽ đổi định nghĩa policy/transition.
3. Với baseline trung thực, tune hyperparameter trong tập thử nghiệm đã khai báo trước (LR, UTD, learning starts, replay, policy delay, Adam epsilon) nhưng giữ lại default original control; không tuning bằng Test1000.
4. Chỉ chọn cấu hình theo Val100 held-out và một KPI nhiệm vụ được định nghĩa trước, sau đó Test1000 một lần trên best checkpoint. Ít nhất 5 seed cho paper cuối.
5. Không thêm SOP, pre-tanh L2, SGD actor, LayerNorm hoặc thay đổi action decoder nếu mục đích là giữ hai baseline vanilla theo đúng code đã khóa. Nếu cần dùng chúng, phải đặt tên ablation/variant riêng.
6. Hiện máy Vast là RTX3060Ti 8GB, không thể chứa recipe CUDA FP32 đầy đủ E1024 B2048 R524288 cùng mô hình/dự phòng. Cần GPU 24GB hoặc một recipe replay CPU khác có kiểm định đầy đủ; không tắt VRAM preflight.

## Dữ liệu và tái lập

- `V229_COMPLETE_GPU_ROOTCAUSE_REPORT.json`: toàn bộ metrics read-only, Q probe, actor anatomy, tỉ lệ saturation, return 256 episode theo env-id.
- `V229_FOUR_CAUSAL_ABLATIONS.json`: bốn can thiệp nhân quả có nhãn diagnostic.
- `V229_MATD3_NATIVE_VS_BMM_FP32_GRADIENT_PARITY.json`: số liệu đối chiếu BMM / Sequential.
- `V229_ACTOR_ONLY_CHECKPOINT_SHA256SUMS.txt`: checksum 69 checkpoint `.pt`, checkpoint giữ trên Vast, **không** commit lên GitHub.
- `diagnostic_source/`: tất cả runner/probe Python (đường dẫn thực thi phụ thuộc máy Vast).
- `figures/`: đồ thị dựng từ log thật; mọi hình đều là diagnostic pilot một seed.
