# Baseline vanilla MATD3 / MASAC: đối chiếu triển khai và giới hạn khoa học

**Nguồn chính**: chính file V201/V202 (không sửa) `uav_network/algorithms/baselines/canonical_continuous.py`. Thiết kế môi trường đóng băng `scenario_v157_ds_only_1km_step1000.yaml` và chỉ **hai action XY**. Truyền thông thực thi một rule MAC local `event_driven_comm_action_torch` (Silent/GCS/Peer) thuộc phần scenario fixed heuristic, **không có communication action được train**.

### MATD3
- 6 actor policy (Independent) `tanh(MLP_ReLU(o_i))` sinh XY, `Gaussian exploration std=0.1` trước khi clamp; policy target smoothing Gaussian std=0.2 clip=0.5, `gamma` và `tau` lấy canonical YAML; delayed actor update `policy_delay=2`.
- 6 **twin** centralized critics (12 networks online, 12 target), input là joint concatenated observations `6×553` và six XY raw actions `6×2`; target Bellman `y=r+γ(1-d)min(Q′1,Q′2)`, MSE, per-UAV actor loss `-Q_i(s,a_1,...,π_i(o_i),...,a_6)`.
- Centralized critic nhận **joint observation** chứ không phải full oracle state; phần shield vật lý nằm trong environment và tác động đầu ra. `replay_action_mode=raw` nghĩa MDP action là *commanded* action, được shield chuyển thành executed action ở dynamics; đó là một định nghĩa hợp lệ của MDP nếu được mô tả rõ, không phải bằng chứng vanilla unconstrained actuator.
- `--uniform-warmup-transitions 131072` có trong launcher khi MATD3; không tự thay target smoothing/grad loss hoặc dùng penalty mới.

### MASAC
- 6 Gaussian tanh stochastic actor, `log_std clamp[-20,2]`, reparameterization, correct tanh log-Jacobian; twin centralized soft-Q critics mỗi agent, policy objective `E[α_i logπ_i - min(Q_i1,Q_i2)]`; one log-alpha scalar per agent, target entropy `-2` each.
- MSE critic, Polyak target critics, per-agent alpha automatically learned; original `canonical_continuous.py` 13 optimizers: 6 actor, 6 critic, 1 alpha vector. Không entropy term cho communication vì không học communication.
- Giữ optimizer Adam gốc; `fused Adam` thử trên RTX3060 đã chậm hơn ~9.9% và không bật trong V202. Không thêm LayerNorm/Huber/gradient clip/regularization để tăng điểm giả baseline.

### Shared vs Independent: đang so sánh đúng điều gì?
- **Independent:** 6 actor MLP khác tham số/Adam và 6 twin critics, MATD3/MASAC chọn `--v199-independent-bmm` để vector hóa GEMM *nhưng không chia sẻ weights*. BMM parity với canonical reference đã có regression test.
- **Shared:** 1 actor/optimizer dùng cho cả sáu UAV; 6 twin critics vẫn riêng. `--parameter-sharing` + `--v196-batched-critics` + `--v200-flex-baseline` chọn `v200_shared_bmm_vanilla`, giữ dạng actor loss V192 (không bật actor alive mask bí mật). Không nên gọi đây là bản gốc Independent, mà là **parameter-sharing ablation**.
- Shared không có agent-ID explicit: hai UAV nhìn thấy đúng cùng observation sẽ sinh cùng deterministic action. Điều này có thể giới hạn specialization; thêm one-hot agent-ID là **một thí nghiệm khác**, không nên lén thêm cho Shared.
- Không thể chứng minh Shared/Independent thắng khi chỉ xét số parameter, thời gian inference, hoặc loss tại khởi tạo. Phải đo Val100 Delivery/Discovery/Coverage/Return/AUC + seed paired trong cùng budgets.

### Nguyên bản paper nào?
1. Fujimoto, van Hoof, Meger, **TD3**, ICML 2018 (A*-type top conference): https://proceedings.mlr.press/v80/fujimoto18a.html
2. Zhang et al., **MATD3**, *Neurocomputing* 411 (2020): https://doi.org/10.1016/j.neucom.2020.05.097
3. Ackermann et al., **double centralized critics MARL**, 2019 preprint: https://arxiv.org/abs/1910.01465
4. Haarnoja et al., **SAC**, ICML 2018: https://proceedings.mlr.press/v80/haarnoja18b.html
5. Haarnoja et al., **Soft Actor-Critic Algorithms and Applications** (temperature autotune SAC v2), 2018 preprint: https://arxiv.org/abs/1812.05905

**Cảnh báo phân loại học thuật:** ICML/NeurIPS là hội nghị hàng đầu, **không phải tạp chí JCR Q1**; Neurocomputing là journal, xếp hạng Q1 theo năm/chuyên ngành phải tra JCR/SCImago năm tương ứng, không tuyên bố tự động Q1. PQL/FlashSAC/FastTD3 trình bày kỹ thuật tăng throughput **có thể khác vanilla algorithm**, không được copy loss/network/normalization từ đó vào baseline nguyên bản.
