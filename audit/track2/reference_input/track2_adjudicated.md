# Báo Cáo Thẩm Định & Khóa Kiến Trúc Track 2: Kiểm Toán MATD3/MASAC Hiện Hành & Đặc Tả Baseline Chuẩn FP32 (BenchMARL + FastTD3 / FlashSAC)

**Vai trò:** Agent 2C (Adjudicator & Algorithm Verifier — Track 2)  
**Nguồn thẩm định:**
- Tham chiếu chuẩn thượng nguồn: `/working_dir/c_1576c711e877ab7e/audit_v2/upstream_refs.md` (BenchMARL, FastTD3 arXiv:2505.22642, FlashSAC arXiv:2604.04539)
- Báo cáo kiểm toán độc lập 2A: `/working_dir/c_1576c711e877ab7e/audit_v2/discovery/track2_A.md`
- Báo cáo kiểm toán độc lập 2B: `/working_dir/c_1576c711e877ab7e/audit_v2/discovery/track2_B.md`
- Xác minh trực tiếp mã nguồn: `/working_dir/c_1576c711e877ab7e/work_v394_v2/uav_network/algorithms/` và `scripts/gpu/train_one_hop_power_v365.py`

**Quy tắc thẩm định 2+1:**
- `CONSENSUS_CONFIRMED`: Phát hiện bởi cả 2A và 2B, khớp mã nguồn.
- `ADJUDICATOR_CONFIRMED`: Phát hiện riêng lẻ (chỉ 2A hoặc chỉ 2B) hoặc có tranh luận, đã được Agent 2C đọc trực tiếp mã nguồn và xác nhận đúng.
- `REJECTED`: Nhận định hoặc đề xuất không chính xác về mặt mã nguồn hoặc toán học thuật toán sau khi xác minh trực tiếp.

---

## 1. Bảng Tổng Hợp Thẩm Định Toàn Bộ Lỗi, Sai Lệch Thuật Toán & Nút Thắt Hiệu Năng

### 1.1 Các Hạng Mục Đồng Thuận (`CONSENSUS_CONFIRMED`)

| Mã | Mức độ | Danh mục | Tệp & Dòng Mã Nguồn Xác Thực | Nội Dung Lỗi / Sai Lệch / Nút Thắt | Trạng Thái |
|---|---|---|---|---|---|
| **T2-01** | **P0 (Nghiêm trọng)** | Alive-Masking | `baselines/vanilla.py:298-354`, `baselines/vanilla_masac.py:131-199` | Hoàn toàn thiếu mặt nạ UAV còn sống (`obs[..., 9] > 0.5`) trong `act()`, `target_actions`, `actor_loss`, `_joint_entropy_term_v382`, và `alpha_c_loss`. UAV đã cạn pin vẫn phát hành động khác 0, bơm nhiễu `log_pi_c` vào soft Bellman target và làm sai lệch `log_alpha_c`. | `CONSENSUS_CONFIRMED` |
| **T2-02** | **P0 (Nghiêm trọng)** | Terminated vs Truncated | `baselines/vanilla.py:101,115,186,327`, `baselines/vanilla_masac.py:142,152` | `GPUHybridReplayBuffer`, `VanillaMATD3`, và `VanillaMASAC` dùng `dones` thay vì `terminated` trong `1.0 - dones`, vô tình triệt tiêu giá trị bootstrap tại các bước cắt hết thời gian (time-limit truncation), vi phạm FlashSAC và Pardo et al. (2018). | `CONSENSUS_CONFIRMED` |
| **T2-03** | **P0 (Nghiêm trọng)** | Neighbor82 Hybrid ABI | `core/action_utils.py:21-38`, `matd3/learner.py:39,115,164,190`, `masac/learner.py:38,99,126` | `canonical_continuous()` và `joint_action()` chỉ coi chiều cuối `continuous[..., -1:]` là công suất RF (giả định `cont_dim ∈ {2, 3}`), `destinations = n + 1 = 7` (Neighbor82 cần `D = 8`: `0=SILENT, 1..6=UAV0..5, 7=GCS`). Gây lỗi nghiêm trọng cho Neighbor82 4D/5D (`[ax, ay, p_hello, p_data, (p_ack)]`) khi gán 0 cho `p_hello`/`p_data` của UAV chết thay vì $P_{\min} = -1$. | `CONSENSUS_CONFIRMED` |
| **T2-04** | **P0 (Nghiêm trọng)** | Lệch Vật Lý XY Disk | `matd3/learner.py`, `masac/learner.py`, `baselines/vanilla.py`, `baselines/vanilla_masac.py`, `baselines/canonical_continuous.py`, `baselines/benchmarl_matd3_reference.py` | Thiếu phép chiếu đĩa đơn vị $a_{xy} / \max(1, \|a_{xy}\|_2)$ ở tất cả các learner ngoại trừ `HybridMATD3V344` (`hybrid_matd3_v344.py:118-128`). Trong khi Warp thực thi gia tốc trên đĩa đơn vị, các critic này huấn luyện trên hình vuông $[-1, 1]^2$ (góc có chuẩn $\sqrt{2}$). *(Lưu ý: cần xử lý khác nhau giữa MATD3 và MASAC — xem Mục 2).* | `CONSENSUS_CONFIRMED` |
| **T2-05** | **P0 (Nghiêm trọng)** | Lỗi Toán Học MASAC | `baselines/canonical_continuous.py:413` | `CanonicalContinuousMASAC` dùng phần thưởng nhóm chung `rew` nhưng soft Bellman target chỉ trừ entropy của riêng agent `i` (`tq - alpha[i] * next_logps[i]`) thay vì tổng $\sum_{j=1}^N m'_j \alpha_j \log \pi_j$, làm thiếu hụt trọng số entropy $N=6$ lần và khiến $N$ critic bất nhất. | `CONSENSUS_CONFIRMED` |
| **T2-06** | **P0 (Nghiêm trọng)** | Đồng Bộ GPU→CPU & Thông Lượng | `baselines/hybrid_matd3_v344.py:107-347`, `core/masked_adam_v383.py:30,44`, `core/optimization.py:49-59,71,96-97,107,115`, `core/one_hop_replay_v383.py:15,27,29,46`, `core/parallel_critics.py:19-20` | **>70 điểm đồng bộ chặn GPU→CPU mỗi bước `update()`** ở `HybridMATD3V344` (`_as_obs`, `_validated`, `isfinite`, `float()`, `any()`); vòng lặp Python `for i in range(6)` tuần tự; 12 bộ `Adam` không fused; vòng lặp Polyak từng tham số; `MaskedAdamV383` dùng `bool(mask.any())` chặn GPU và ép kiểu `torch.float64` (tốc độ 1/32 trên T4); `JointTensorReplayV383` nằm cứng trên CPU (`device='cpu'`, 6 lệnh `isfinite`, `rng.choice(..., replace=False)`); `parallel_critics.py` gọi `torch.stack` lại toàn bộ tham số mỗi lần forward. | `CONSENSUS_CONFIRMED` |
| **T2-07** | **P1 (Cao)** | Alive-Masking & Hardcoded ABI | `baselines/benchmarl_matd3_reference.py:33,45-49,176-188` | `actor_loss = -q1(q_input).mean()` và `actor_pre_tanh_regularization * z.square().mean()` (mặc định `1e-3`) không che mặt nạ UAV chết; `opt.step()` vẫn chạy dù agent chết cả batch (trôi momentum Adam). Khóa cứng `N=6, obs_dim=95, act_dim=2` và `compact_3` (`event_driven_comm_action_torch`). | `CONSENSUS_CONFIRMED` |
| **T2-08** | **P1 (Cao)** | Sai Lệch TD3 Target & Double-Log | `matd3/learner.py:100-107,160,169`, `core/models.py:139` | `target_actions()` dùng ST-Gumbel-Softmax ngẫu nhiên (`tau=1.0`) trên nhánh rời rạc thay vì `argmax` tất định có mặt nạ, bơm phương sai định tuyến lớn vào Bellman target. `_relaxed_destination()` chạy chuỗi `log_softmax → exp → clamp_min(1e-12) → log → masked_fill(probs==0, -1e9) → gumbel_softmax`, gây mất gradient dưới `1e-12`, nguy cơ che nhầm tuyến hợp lệ khi underflow, và cộng nhiễu Gumbel *sau* khi điền `-1e9`. | `CONSENSUS_CONFIRMED` |
| **T2-09** | **P1 (Cao)** | Độ Chính Xác FP16 & VRAM | `baselines/vanilla.py:94-103,123-131` | `GPUHybridReplayBuffer` lượng tử hóa `obs, next_obs, state, next_state` sang FP16 (mất độ chính xác ~3 chữ số thập phân, vi phạm tiêu chuẩn baseline FP32), nhân đôi VRAM do lưu trùng `state = obs.flatten(1)`, và chạy **12 lệnh đồng bộ `isfinite`/giới hạn** trong `add_batch()`. | `CONSENSUS_CONFIRMED` |
| **T2-10** | **P1 (Cao)** | Pha Loãng Alpha Rời Rạc | `masac/learner.py:382,385-387,419-424` | Khi `mask_aware_discrete_entropy_target=True`, `hd` và `target_d` chia cho `count = active.sum()` bao gồm cả trạng thái chỉ có 1 lựa chọn (`SILENT`, `valid_count == 1`). Khi đa số bước chỉ có 1 lựa chọn, gradient `alpha_d` bị pha loãng gấp nhiều lần trong khi bộ đếm Adam vẫn tăng. | `CONSENSUS_CONFIRMED` |
| **T2-11** | **P1 (Cao)** | Ổn Định Số Học (`LOG_STD_MIN`) | `core/models.py:10`, `baselines/canonical_continuous.py:362` | `LOG_STD_MIN = -20.0` cho phép $\sigma \approx 2\times 10^{-9}$, gây bùng nổ đột biến `log_prob` và mất ổn định `alpha` (chuẩn BenchMARL / FlashSAC / `vanilla_masac.py:35` là `[-5.0, 2.0]`). | `CONSENSUS_CONFIRMED` |
| **T2-12** | **P1 (Cao)** | Bùng Nổ $N \times K$ & Lấy Mẫu Kép | `masac/learner.py:159-241,337,348-355` | Liệt kê vét cạn toàn bộ $K$ đích cho cả $N$ agent tạo tensor `(N, B, K, N, A)` = $48 \cdot B$ hàng critic mỗi bước. Đồng thời `update_actor()` gọi `_joint_sample()` (L337) rồi lập tức lấy mẫu lại từ `self.actors` (L348–355), gấp đôi chi phí forward actor. | `CONSENSUS_CONFIRMED` |
| **T2-13** | **P1 (Cao)** | Thứ Tự Che Mặt Nạ Gumbel | `baselines/hybrid_matd3_v344.py:154-155,290-291` | Điền `-1e9` vào logits *trước* khi truyền vào `F.gumbel_softmax`, khiến nhiễu Gumbel được cộng vào cả các ô bị cấm. Chuẩn an toàn (`vanilla.py:59-66`) phải cộng nhiễu Gumbel và chia `tau` trước, sau đó mới `masked_fill(~valid, -1e9)`. | `CONSENSUS_CONFIRMED` |
| **T2-14** | **P1 (Cao)** | Rò Rỉ Gradient Entropy Rời Rạc | `baselines/vanilla_masac.py:74-76` | `-(probs * torch.log(probs.clamp_min(1e-8))).sum(-1)` có đạo hàm $\ln(10^{-8}) = -18.42$ tại `probs = 0` thay vì 0, gây rò rỉ gradient qua softmax trên các tuyến bị che/xác suất tiệm cận 0. Phải dùng `F.log_softmax(masked_logits)` và `torch.where(valid, probs * log_probs, 0.0)`. | `CONSENSUS_CONFIRMED` |
| **T2-15** | **P2 (Trung bình)** | Lặp Forward Actor & Pha Loãng Clip | `matd3/learner.py:79,271-281,300-312,345-348,417`, `masac/learner.py:61,306` | (1) `_actor_output_regularization`, `pre_tanh_penalty`, và `_actor_output_diagnostics` chạy lại toàn bộ encoder actor nhiều lần; (2) dùng 1 `critic_optimizer` chung với `grad_clip_mode="global"` cho $N$ critic độc lập làm thu nhỏ ngưỡng clip hiệu dụng theo $1/\sqrt{N}$ và gây ảnh hưởng chéo giữa các UAV. | `CONSENSUS_CONFIRMED` |

---

### 1.2 Các Hạng Mục Riêng Lẻ & Tranh Luận Đã Xác Minh Trực Tiếp (`ADJUDICATOR_CONFIRMED` / `REJECTED`)

| Mã | Nguồn | Tệp & Dòng Mã Nguồn Xác Thực | Nội Dung Kiểm Chứng Trực Tiếp | Phán Quyết |
|---|---|---|---|---|
| **T2-16** | Chỉ 2A | `baselines/canonical_continuous.py:436-439` | `CanonicalContinuousMASAC.update()` dùng hành động đồng đội cũ từ replay (`joint_i = act_cont.clone()`) trong cập nhật actor thay vì hành động lấy mẫu từ chính sách hiện tại $\pi_{-i}(\cdot\|o_{-i})$, gây lệch off-policy so với soft Bellman target (L406 dùng `next_acts` từ chính sách hiện tại) và sai khác BenchMARL `Masac`. | `ADJUDICATOR_CONFIRMED` |
| **T2-17** | Chỉ 2A | `baselines/canonical_continuous.py:304,451-458` | `self.log_alpha` hoàn toàn không được kẹp (`clamp_`) trong suốt quá trình huấn luyện; kết hợp với `LOG_STD_MIN = -20.0` (L362) dễ gây tràn `inf`/`0.0`. | `ADJUDICATOR_CONFIRMED` |
| **T2-18** | Chỉ 2A | `baselines/canonical_continuous.py:251-261,433-447` (và `vanilla.py:339-350`, `vanilla_masac.py:162-176`) | Không bọc `critic.requires_grad_(False)` trong khối `try...finally`. Nếu xảy ra ngoại lệ khi backward actor, tham số critic bị đóng băng vĩnh viễn. | `ADJUDICATOR_CONFIRMED` |
| **T2-19** | Chỉ 2A | `matd3/learner.py:467-471` | `if self.actor_updates != actor_before: self.update_targets()` bỏ qua luôn việc cập nhật `target_critics` khi `update_actor` bị skip (batch toàn UAV chết ở L319 hoặc tràn FP16 ở L399), dù `critics` đã cập nhật. | `ADJUDICATOR_CONFIRMED` |
| **T2-20** | Chỉ 2A | `masac/learner.py:278-288` | Khi `share_critic_parameters=False`, `entropy_bonus` (giống hệt nhau cho mọi critic) bị tính lặp lại $N=6$ lần bên trong vòng lặp `for i, critic in enumerate(self.target_critics)`. | `ADJUDICATOR_CONFIRMED` |
| **T2-21** | Chỉ 2A | `masac/learner.py:466-471` | **Phản bác nhận định của 2A** rằng `update_targets()` chạy vô điều kiện khi `update_actor` return sớm là lỗi: dòng 468 đã kiểm tra `if self.updates == before: return critic`. Trong SAC, `target_critics` chỉ bám theo `critics` (không có `target_actors`), nên khi `critics` đã cập nhật (`self.updates != before`), việc cập nhật `target_critics` kể cả khi `update_actor` bỏ qua là **đúng về mặt thuật toán**. | `REJECTED` |
| **T2-22** | Chỉ 2A | `masac/learner.py:454-456` | Telemetry `hc.mean()`, `hd.mean()`, `tc.mean()` tính trung bình trên cả $N$ agent bao gồm cả agent chết hoàn toàn (có giá trị `0.0`), làm lệch chỉ số theo dõi entropy (trái với `actor_loss` ở L453 đã lọc `[active_mask.any(0)]`). | `ADJUDICATOR_CONFIRMED` |
| **T2-23** | Chỉ 2A | `masac/learner.py:97` | `logs = logs.masked_fill(probs == 0, 0)` phụ thuộc vào việc `exp(-3.4e38) == 0` thay vì che tường minh bằng `~mask`. | `ADJUDICATOR_CONFIRMED` |
| **T2-24** | Chỉ 2A | `baselines/hybrid_matd3_v344.py:93` | `torch.manual_seed(seed)` trong `__init__` làm thay đổi trạng thái RNG toàn cục của PyTorch mà không dùng `fork_rng`. | `ADJUDICATOR_CONFIRMED` |
| **T2-25** | 2A & 2B (tệp khác nhau) | `matd3/learner.py:274` vs `masac/learner.py:299`; `canonical_continuous.py:232` vs `416`; `vanilla_masac.py:155` | Bất nhất hệ số `2×` ở hàm mất mát critic: `matd3/learner.py`, `vanilla.py`, `vanilla_masac.py`, `CanonicalContinuousMATD3` dùng `mse1 + mse2`, còn `masac/learner.py` và `CanonicalContinuousMASAC` dùng `0.5 * (mse1 + mse2)`. Cần thống nhất 1 chuẩn duy nhất (`mse1 + mse2`) để so sánh công bằng cùng learning rate. | `ADJUDICATOR_CONFIRMED` |
| **T2-26** | Chỉ 2A | `core/precision.py:95,128,142`; `core/replay.py:85-88` | `MixedPrecision` dùng `cache_enabled=False` và 2 lệnh đồng bộ `torch.isfinite().all()` mỗi bước FP16; `TensorReplayBuffer.add_batch()` dùng fancy-indexing scatter `self.data[name][indices] = tensor` thay vì slice liên tục và lưu trùng 4 tensor `obs/next_obs/state/next_state`. | `ADJUDICATOR_CONFIRMED` |
| **T2-27** | Chỉ 2B | `masac/learner.py:198-199` | Tối ưu thưa `shared_critic_mode == "valid_routes"` loại trừ tường minh critic online (`and critic is not self.critics[0]`), khiến `update_actor` luôn phải chịu toàn bộ chi phí backward $N \cdot B \cdot K = 48 \cdot B$. | `ADJUDICATOR_CONFIRMED` |
| **T2-28** | Chỉ 2B | `baselines/vanilla_masac.py:182-188` | Khi `multi_opt.sum() == 0`, `alpha_d_loss = 0` (`grad = 0`) nhưng `self.alpha_opt.step()` (Adam thường) vẫn chạy và đẩy `log_alpha_d` trôi theo momentum cũ đã lưu. | `ADJUDICATOR_CONFIRMED` |
| **T2-29** | Chỉ 2B | `scripts/gpu/train_one_hop_power_v365.py:158-168,254-463` | Trainer hiện hành gọi `make_one_hop_world_v365(...)` không truyền `device='cuda:0'` (chạy Warp trên CPU dù learner ở GPU), thực hiện ~15 lệnh `.numpy()`/`.cpu()` mỗi bước môi trường. Điểm tốt cần giữ: **đã tách đúng `terminated` (L416, lưu vào replay ở L420) khỏi `done` (L417, dùng cho `auto_reset_gpu()` ở L456-460)**. | `ADJUDICATOR_CONFIRMED` |
| **T2-30** | Chỉ 2B | `baselines/vanilla.py:99,102,251,270`, `baselines/vanilla_masac.py:80,101` | `VanillaMATD3` / `VanillaMASAC` chỉ hỗ trợ `share_param=True` (không chạy được CTDE độc lập), đặt mặc định `grad_clip_norm=0.5`, lưu `act_disc` dạng FP32 one-hot thay vì chỉ số `uint8`, lưu trùng `mask = obs[..., -D:]`, không kế thừa `nn.Module` và không có `save()`/`load()`. | `ADJUDICATOR_CONFIRMED` |
| **T2-31** | Đề xuất của 2B (§4.3) | `track2_B.md:189` vs BenchMARL `Masac` & `masac/learner.py:337` | **Bác bỏ đề xuất của 2B** về việc dùng hành động đồng đội từ replay `(a_replay_{-i}, a_pi_i)` cho nhánh `share_actor=False` trong **MASAC**. Trong SAC/MASAC, hàm mềm $Q^\pi$ gắn với phân phối chính sách hiện tại $\pi$; do đó hành động đồng đội $\mathbf{a}_{-i}$ trong actor loss PHẢI là mẫu (detached) từ chính sách hiện tại $\pi_{-i}(\cdot\|\mathbf{o}_{-i})$, không phải từ replay cũ. (Ngược lại, dùng `a_replay_{-i}` là chuẩn của **MATD3** độc lập theo MADDPG Eq. 5 / Ackermann Alg. 1.) | `REJECTED` |

---

## 2. Hòa Giải Các Điểm Khác Biệt Kiến Trúc Giữa 2A và 2B

1. **Phép chiếu đĩa đơn vị XY (`||a_xy|| <= 1`) giữa MATD3 và MASAC:**
   - **Mâu thuẫn:** 2A yêu cầu áp dụng chiếu đĩa $a_{xy} / \max(1, \|a_{xy}\|_2)$ bên trong adapter chung cho *cả* MATD3 và MASAC. 2B chỉ ra rằng với MASAC, chiếu bán kính là ánh xạ nhiều-một (suy biến định thức Jacobian bên ngoài đĩa đơn vị), phá vỡ công thức `log_prob` chính xác của `TanhNormal`.
   - **Quyết định khóa:**
     - **MASAC:** `TanhNormal` xuất trực tiếp $a_c \in [-1, 1]^{C_{\text{policy}}}$ với Jacobian chéo chính xác `2*(ln 2 - u - softplus(-2u))` (tính `log_pi_c` trước khi nén biên công suất và không chiếu đĩa trong đồ thị mật độ). Replay lưu `exec_cont` (đã nén tuyến tính trần công suất RF + chèn hằng số kênh cố định + che UAV chết), còn phép kẹp bán kính đĩa đơn vị trên `(ax, ay)` nằm trong động lực học chuyển trạng thái của Warp.
     - **MATD3:** Bật mặc định `project_xy = True` bên trong adapter (khả vi, khớp 100% với `HybridMATD3V344` và vật lý Warp), đồng thời hỗ trợ cờ `project_xy = False` nếu cần đối xứng tuyệt đối ABI hình hộp $[-1, 1]^2$ khi chạy thí nghiệm đối chứng trực tiếp với MASAC.
2. **Tối ưu hóa `log_alpha` không đồng bộ (Zero-Sync) cho MASAC:**
   - Adam chuẩn (`vanilla_masac.py`) bị trôi momentum trên `log_alpha_d` khi `multi_opt.sum() == 0`. `MaskedAdamV383` lại chứa `bool(mask.any())` chặn GPU và phép lũy thừa FP64 chậm trên T4.
   - **Quyết định khóa:** Dùng **Branchless FP32 Masked Adam** cho `log_alpha_c` và `log_alpha_d` — cập nhật `m, v, step, p` theo phần tử bằng `torch.where(has_samples, new_val, old_val)` hoàn toàn ở `float32`, **0 lệnh host sync**, tương thích 100% `torch.compile` và CUDA Graph.
3. **Thống nhất hệ số mất mát Critic & Siêu tham số chung:**
   - Khóa chung cho cả MATD3 và MASAC: $\mathcal{L}_Q = \text{MSE}(Q_1, y) + \text{MSE}(Q_2, y)$, `gamma = 0.99`, `tau = 0.005`, `lr = 3e-4`, MLP `[256, 256]` ReLU (khởi tạo mặc định PyTorch, không BN/LN), `pre_tanh_reg = 0.0`, `grad_clip_norm = 10.0` (hoặc `0.0` có thể cấu hình, đặt giống hệt nhau giữa 2 baseline).

---

## 3. Đặc Tả Kiến Trúc Chuẩn FP32 Khóa Cứng (Canonical Baseline Spec)

### 3.1 Hợp Đồng Chung: `Neighbor82ActionAdapter` & GPU FP32 Replay (`FlashFP32RingBuffer`)

1. **`Neighbor82ActionAdapter` (Dùng chung cho `act`, `target_actions`, `update_actor`):**
   - Tham số cấu hình: `num_agents = 6`, `motion_dim = 2`, `power_dim ∈ {0, 1, 2, 3}`, `disc_dim ∈ {0, 3, 7, 8}` (Neighbor82: `disc_dim = 8`), `alive_obs_index = 9`.
   - Mặt nạ sống & đích hợp lệ:
     $$m_i = \mathbb{I}[\text{obs}_{i, 9} > 0.5], \qquad \mathcal{M}_i = (\text{obs}_{i, -D:} > 0.5) \land m_i, \quad \mathcal{M}_{i, 0} \leftarrow \text{True}\;(\text{SILENT})$$
   - Chuyển đổi công suất RF (khả vi, bảo toàn tọa độ critic): với mỗi chiều công suất học được $p \in [-1, 1]$, nén tuyến tính $p_{\text{exec}} = -1 + (p + 1) \cdot \frac{P_{\text{cap}} - 0.025}{0.5 - 0.025}$; các kênh công suất cố định (`fixed_hello_learn_data`, `fixed_both_learn_route`) được chèn hằng số chuẩn hóa (không nhiễu, không gradient).
   - Chuẩn hóa UAV chết (áp dụng cho **mọi** chiều RF `continuous[..., 2:]`):
     $$a_{i,xy} \leftarrow m_i \cdot a_{i,xy}, \qquad a_{i,\text{rf}} \leftarrow \text{where}(m_i, a_{i,\text{rf}}, -1.0), \qquad a_{i,\text{disc}} \leftarrow \text{where}(m_i, a_{i,\text{disc}}, e_{\text{SILENT}})$$
   - **Safe Masked ST-Gumbel-Softmax (FP32, che mặt nạ *sau* khi cộng nhiễu Gumbel):**
     ```python
     u = torch.rand_like(logits_f32).clamp_(1e-6, 1.0 - 1e-6)
     g = -torch.log(-torch.log(u))
     masked = ((logits_f32 + g) / tau).masked_fill(~valid, -1e9)
     y_soft = F.softmax(masked, dim=-1)
     y_hard = F.one_hot(masked.argmax(dim=-1), logits_f32.shape[-1]).float()
     y_st = y_hard - y_soft.detach() + y_soft
     ```
2. **GPU-Resident FP32 Ring Replay (`FlashFP32RingBuffer`, chuẩn FastTD3 + FlashSAC):**
   - **Độ chính xác:** 100% `torch.float32` cho `obs`, `act_cont`, `reward` (tuyệt đối không lượng tử hóa FP16); `torch.uint8` cho `act_disc_idx`, `terminated`, `done`.
   - **Tách rạch ròi `terminated` vs `done`:** lưu riêng `terminated` (chấm dứt thật — dùng cho `1 - terminated` trong Bellman) và `done = terminated | truncated` (chỉ dùng cho khử trùng lặp `next_obs` và reset).
   - **Bố cục chống trùng lặp VRAM `(E, T, ...)` trên `cuda:0`** (với `E = 1024`, `T = 977` $\approx 1{,}000{,}448$ bước):
     - Ghi lát cắt liên tục `buf[:, ptr] = batch` (0 scatter indexing, 0 `isfinite` host sync).
     - **Không lưu trùng `state`/`next_state`**: khi `state = obs.flatten(1)`, tạo ngay trên GPU lúc sample (tiết kiệm 4.56 GiB). Nếu có `privileged_state`, chỉ lưu `priv_state` (FastTD3 `playground_mode`).
     - **Khử trùng lặp `next_obs`**: với bước không reset (`done[e, t] == 0`), `next_obs[e, t] ≡ obs[e, (t + 1) % T]`; chỉ lưu `terminal_next_obs` vào vùng đệm phụ cho các bước reset (~0.5–1%).
     - **Không lưu trùng `mask`**: cắt trực tiếp `obs[..., -D:] > 0.5` khi sample.
     - **Tổng VRAM cho 1,000,000 bước FP32 đầy đủ (`N=6, O=95, C=4, D=8`):** **~2.41 GiB** (dư >12 GiB trên 1 GPU Tesla T4 15 GiB).
3. **Chế độ CTDE Thống Nhất (`share_actor`, `share_critic`):**
   - `share_actor=True`: 1 MLP `(O + N) → [256, 256] → heads` (ghép one-hot ID agent), 1 lần forward `(B*N, ...)`.
   - `share_actor=False`: `EnsembleMLP` với trọng số 3D `(N, out, in)` thực thi bằng `torch.bmm` (1 kernel CUDA duy nhất, 0 vòng lặp Python `for i in range(N)`).
   - `share_critic=True`: 1 Twin Critic `Q1, Q2: (S + N*A) → [256, 256] → 1`.
   - `share_critic=False`: Twin `EnsembleMLP` thực thi song song bằng `torch.bmm`, tính mất mát và cắt gradient độc lập theo từng critic (không pha loãng $1/\sqrt{N}$).

---

### 3.2 Đặc Tả Chuẩn FP32: **Baseline MATD3** (TD3 Mở Rộng BenchMARL `MADDPG` + FastTD3)

- **Kiến trúc mạng:** Plain FP32 MLP `[256, 256]` ReLU, đầu ra liên tục `tanh(z_c)` ($C_{\text{policy}}$ chiều) + đầu ra rời rạc `logits_d` ($D$ chiều, nếu `disc_dim > 0`).
- **Khám phá (Exploration — Zero-Sync FastTD3):**
  - Nhiễu Gaussian liên tục trên các chiều học được với độ lệch chuẩn theo từng env `noise_scales` (hoặc cố định $\sigma_{\text{expl}} = 0.1$) cập nhật không đồng bộ qua `torch.where(done, new_scales, noise_scales)`.
  - Rời rạc: $\epsilon$-greedy có mặt nạ hoặc `masked_st_gumbel_softmax(..., add_gumbel_noise=True)`, sau đó áp dụng `Neighbor82ActionAdapter` (`project_xy=True`, che UAV chết).
- **Cập nhật Critic (mỗi bước):**
  1. Target policy smoothing (`torch.no_grad()`):
     - Liên tục (trên $C_{\text{policy}}$ chiều học được): $\tilde{c}' = \text{clip}(\tanh(z'_c) + \text{clip}(\epsilon, -0.5, 0.5), -1, 1)$, $\epsilon \sim \mathcal{N}(0, 0.2^2)$, rồi qua `Neighbor82ActionAdapter` (`project_xy=True`, nén trần RF, che UAV chết).
     - Rời rạc (`disc_dim > 0`): **tất định bằng `argmax` có mặt nạ** $\tilde{d}' = \text{one\_hot}(\arg\max_{k \in \mathcal{M}'} \ell'_{k})$ (tuyệt đối không cộng nhiễu Gumbel vào Bellman target), ép về `SILENT` khi `~active'`.
  2. Clipped Double-Q Target (dùng `terminated`, không dùng `done`):
     $$y = r + \gamma (1 - d_{\text{term}}) \min_{j=1,2} Q_{\phi'_j}(s', \tilde{\mathbf{a}}')$$
  3. Mất mát Critic: $\mathcal{L}_Q = \text{MSE}(Q_{\phi_1}(s, \mathbf{a}), y) + \text{MSE}(Q_{\phi_2}(s, \mathbf{a}), y)$ (tính riêng từng critic khi `share_critic=False`).
- **Cập nhật Actor & Target trễ (`updates % policy_delay == 0`, `policy_delay = 2`):**
  1. Đóng băng critic trong `try...finally`: `critic.requires_grad_(False)`.
  2. Forward actor trên `obs`: liên tục qua `Neighbor82ActionAdapter`, rời rạc qua `masked_st_gumbel_softmax(logits, valid, tau=1.0)` (che UAV chết về `SILENT`).
  3. Hàm mất mát Actor (không đồng bộ `bool(active.any())`):
     - **Chế độ hợp tác chia sẻ (`share_actor=True, share_critic=True`, mặc định tốc độ cao):** thay đồng thời $\hat{\mathbf{a}} = \mu_\theta(\mathbf{o})$, 1 lần forward $Q_1$:
       $$\mathcal{L}_\mu = -\frac{1}{B} \sum_{b=1}^{B} Q_{\phi_1}(s_b, \hat{\mathbf{a}}_b)$$
     - **Chế độ độc lập / phản thực BenchMARL-Ackermann (`share_actor=False` hoặc `counterfactual_actor=True`):** giữ nguyên hành động đồng đội từ replay $\mathbf{a}_{b,-i}^{\text{replay}}$, chỉ thay $\hat{a}_{b,i}$, đánh giá cả $N$ hoán vị trong 1 lần gọi gộp (`forward_shared_state` hoặc `bmm` Ensemble), có trọng số mặt nạ sống:
       $$\mathcal{L}_{\mu, i} = -\frac{\sum_{b=1}^{B} m_{b,i} \, Q_{\phi_1, i}(s_b, \mathbf{a}_{b,-i}^{\text{replay}}, \hat{a}_{b,i})}{\max\big(1, \sum_{b=1}^{B} m_{b,i}\big)}$$
  4. Cập nhật Polyak (`tau = 0.005`) cho cả `target_actor` và `target_critic` bằng `torch._foreach_mul_(tgt, 1.0 - tau)` + `torch._foreach_add_(tgt, src, alpha=tau)` (luôn chạy theo chu kỳ critic/delay độc lập, không để skip actor làm treo `target_critic`).

---

### 3.3 Đặc Tả Chuẩn FP32: **Baseline MASAC** (BenchMARL `MASAC` + FlashSAC)

- **Kiến trúc mạng:** Plain FP32 MLP `[256, 256]` ReLU (đối xứng số tham số với MATD3):
  - Nhánh liên tục (`TanhNormal`): `mean`, `log_std = clamp(raw_log_std, -5.0, 2.0)`, tái tham số hóa $u = \mu + \sigma \odot \epsilon$, $c = \tanh(u)$, mật độ ổn định số học:
    $$\log \pi_c(c_i | o_i) = m_i \sum_{d=1}^{C_{\text{policy}}} \Big(\log \mathcal{N}(u_{i,d}; \mu_{i,d}, \sigma_{i,d}) - 2\big(\ln 2 - u_{i,d} - \text{softplus}(-2 u_{i,d})\big)\Big)$$
    Sau đó chuyển $c_i \to a_{i,\text{exec}}$ qua `Neighbor82ActionAdapter(project_xy=False)` (nén trần RF, chèn kênh cố định, che UAV chết).
  - Nhánh rời rạc (`disc_dim > 0`): `masked_logits = logits.masked_fill(~valid, -1e9)`, `log_probs = F.log_softmax(masked_logits, dim=-1)`, `probs = log_probs.exp().masked_fill(~valid, 0.0)`, entropy Shannon chính xác (0 rò rỉ gradient):
    $$\mathcal{H}_d(o_i) = -m_i \sum_{k=0}^{D-1} \mathbb{I}[\mathcal{M}_{i,k}] \, p_{i,k} \log p_{i,k}$$
    Mẫu hành động rời rạc qua `masked_st_gumbel_softmax(logits, valid, tau=1.0)` (chế độ FlashSAC) hoặc lấy mẫu `Categorical` (chế độ exact).
- **Cập nhật Critic (mỗi bước):**
  1. Lấy mẫu hành động kế tiếp $\mathbf{a}' \sim \pi_\theta(\cdot|\mathbf{o}')$ (không grad).
  2. Thành phần entropy nhóm có mặt nạ sống (nhất quán với phần thưởng nhóm chung $r$, áp dụng cho cả `share_critic=True` và `False`):
     $$\mathcal{E}(\mathbf{o}', \mathbf{a}') = \sum_{i=1}^{N} m'_i \Big(\alpha_{c,i} \log \pi_c(a'_{i,c} | o'_i) - \alpha_{d,i} \mathcal{H}_d(o'_i)\Big)$$
  3. Soft Bellman Target (dùng `terminated`):
     $$y = r + \gamma (1 - d_{\text{term}}) \Big(\min_{j=1,2} Q_{\phi'_j}(s', \mathbf{a}') - \mathcal{E}(\mathbf{o}', \mathbf{a}')\Big)$$
  4. Mất mát Critic: $\mathcal{L}_Q = \text{MSE}(Q_{\phi_1}(s, \mathbf{a}), y) + \text{MSE}(Q_{\phi_2}(s, \mathbf{a}), y)$.
- **Cập nhật Actor (mỗi bước, bọc `critic.requires_grad_(False)` trong `try...finally`):**
  - **Chế độ FlashSAC (`discrete_grad_mode="st_gumbel"`, mặc định tốc độ cao, 1 lần forward critic):**
    - Lấy mẫu hiện tại $\mathbf{a} = (\mathbf{a}_c, \mathbf{a}_d^{\text{ST-Gumbel}}) \sim \pi_\theta(\cdot|\mathbf{o})$ (chỉ 1 lần forward actor).
    - Với `share_actor=True, share_critic=True`: $Q_\pi = \min(Q_1(s, \mathbf{a}), Q_2(s, \mathbf{a}))$, tối thiểu hóa $\mathcal{L}_\pi = \frac{1}{B} \sum_b (\mathcal{E}(\mathbf{o}_b, \mathbf{a}_b) - Q_\pi(s_b, \mathbf{a}_b))$.
    - Với `share_actor=False`: giữ nguyên hành động đồng đội **từ chính sách hiện tại** $\mathbf{a}_{-i}^{\text{curr}}.\text{detach}()$ (tuyệt đối không dùng hành động replay cũ), chỉ cho gradient chảy qua $\mathbf{a}_i$, tính gộp $N$ lần thay thế bằng `bmm` Ensemble và che mặt nạ sống $m_{b,i} / \max(1, \sum_b m_{b,i})$.
  - **Chế độ Exact Hybrid-SAC (`discrete_grad_mode="exact"`, tùy chọn không thiên lệch ST):** Dùng `TwinCritic.forward_shared_state` tính kỳ vọng chính xác $\sum_k p_{i,k} [\alpha_{d,i} \log p_{i,k} - \min_j Q_{\phi_j}(s, \mathbf{a}_{-i}^{\text{curr}}.\text{detach}(), (a_{i,c}, e_k))]$ có mặt nạ sống $m_{b,i}$ từ **cùng 1 lần lấy mẫu actor**.
- **Cập nhật Tự Động Nhiệt Độ Kép (`log_alpha_c`, `log_alpha_d`) bằng Branchless FP32 Masked Adam:**
  - Kẹp an toàn trong `[-10.0, 2.0]` (cấu hình được).
  - Mục tiêu liên tục $\bar{\mathcal{H}}_c = -C_{\text{policy}}$, che mặt nạ theo `alive` ($m_{b,i}$):
    $$\mathcal{L}_{\alpha_c, i} = -\frac{\sum_{b=1}^{B} m_{b,i} \, \log\alpha_{c,i} \, \big(\text{sg}[\log \pi_c(a_{b,i,c}|o_{b,i})] + \bar{\mathcal{H}}_c\big)}{\max(1, \sum_b m_{b,i})}$$
  - Mục tiêu rời rạc $\bar{\mathcal{H}}_d(o_{b,i}) = \rho \ln |\mathcal{M}(o_{b,i})|$ ($\rho = 0.5$), che mặt nạ nghiêm ngặt theo `multi_opt` $= m_{b,i} \land (|\mathcal{M}(o_{b,i})| > 1)$:
    $$\mathcal{L}_{\alpha_d, i} = -\frac{\sum_{b=1}^{B} \mathbb{I}[\text{multi\_opt}_{b,i}] \, \log\alpha_{d,i} \, \big(\bar{\mathcal{H}}_d(o_{b,i}) - \text{sg}[\mathcal{H}_d(o_{b,i})]\big)}{\max(1, \sum_b \mathbb{I}[\text{multi\_opt}_{b,i}])}$$
  - Cập nhật `m, v, step, log_alpha` không phân nhánh bằng `torch.where(has_samples, new_val, old_val)` trong FP32 (chặn triệt để trôi momentum khi `multi_opt` rỗng mà không tốn host sync).
- **Cập nhật Polyak (mỗi bước sau khi critic cập nhật):** `torch._foreach_mul_` + `torch._foreach_add_` trên `target_critic`.

### 3.4 Quy Chuẩn Thực Thi GPU Không Đồng Bộ (FastTD3 + FlashSAC)

1. `torch.optim.Adam(..., fused=True)` trên CUDA cho actor và critic; Branchless FP32 Masked Adam cho `log_alpha`.
2. `optimizer.zero_grad(set_to_none=True)` ở mọi bước.
3. **0** lệnh `.item()`, `float()`, `bool()`, `torch.isfinite().all()`, `.nonzero()` trong `act()`, `add_batch()`, `update_step()`.
4. Gom toàn bộ chỉ số telemetry dưới dạng tensor 0-D trên CUDA; chỉ gọi `torch.stack(metrics).cpu().tolist()` định kỳ mỗi `log_interval` bước (ví dụ 100–500 bước).
5. Biên dịch toàn bộ bước cập nhật bằng `torch.compile(update_step, mode="reduce-overhead")` kèm `torch.compiler.cudagraph_mark_step_begin()`.
6. Chuyển `OneHopWorldV365` sang `device='cuda:0'` để rollout + replay + learner ở 100% trên GPU; trên Kaggle 2×T4 (PCIe Gen3, không NVLink), chạy song song độc lập 2 seed (1 seed/GPU) hoặc GPU0=train + GPU1=async-eval.

---

## 4. Bảng So Sánh: Các Learner V394 Hiện Hành vs. Canonical Baseline MATD3 / MASAC

| Tiêu Chí | `HybridMATD3V344` (Trainer V365 hiện hành) | `matd3/learner.py` & `masac/learner.py` (Legacy V394) | `VanillaMATD3` & `VanillaMASAC` (`baselines/vanilla*.py`) | **Canonical Baseline MATD3 & MASAC (Khóa Mới)** |
|---|---|---|---|---|
| **Hỗ trợ Neighbor82 ABI (`D=8, C ∈ {4,5}`, RF cap, kênh cố định)** | Có (`4D/5D, D=8`) | **Không** (`D=7`, chỉ che chiều cuối `-1:`) | **Không** (thiếu RF cap, cố định kênh, chết = 0) | **Đầy đủ 100%** qua `Neighbor82ActionAdapter` thống nhất |
| **Alive-Masking (`obs[..., 9] > 0.5`)** | Có (tốt, che cả loss & reg) | Có (nhưng lỗi pha loãng `alpha_d` & telemetry chết) | **Không có** (lỗi P0 làm hỏng Q-target & `alpha_c`) | **Đầy đủ & Không Đồng Bộ** (che hành động, loss, entropy, `alpha`) |
| **Terminated vs. Truncated** | Đúng (`terminated`) | Đúng (`terminated`) | **Sai** (dùng `dones`, mất bootstrap khi truncation) | **Đúng** (`1 - terminated` cho Bellman; `done` riêng cho reset) |
| **Phép Chiếu Đĩa XY (`||a_xy|| <= 1`)** | Có (khả vi) | **Không** (lệch vật lý Warp) | **Không** (lệch vật lý Warp) | **MATD3:** chiếu đĩa khả vi (`project_xy=True`); **MASAC:** giữ nguyên `TanhNormal` bảo toàn Jacobian |
| **Độ Chính Xác Số Học** | FP32 | FP32 / AMP FP16 (phức tạp, lệch clock) | **FP16 replay** (mất chính xác ~3 chữ số) | **100% FP32 thuần** (mô hình, tối ưu, replay) |
| **Toán Học Thuật Toán Chuẩn** | MATD3 độc lập; lỗi thứ tự mask Gumbel; cứng `reg=0.001` | MATD3: Gumbel ngẫu nhiên trong target; MASAC: $48B$ critic + double sample + pha loãng `alpha_d` | MASAC: rò rỉ gradient `log(clamp_min)`, trôi momentum `log_alpha_d`; MATD3: chỉ shared-joint | **Chuẩn BenchMARL + TD3/SAC v2**: target argmax (MATD3), safe ST-Gumbel, exact masked entropy, `log_std ∈ [-5, 2]`, cùng hệ số `mse1+mse2` |
| **Chế Độ CTDE (`share_param`)** | Chỉ `False` (6 vòng lặp Python) | Cả 2 (nhưng `vmap` stack lại mỗi bước) | Chỉ `True` (không chạy được độc lập) | **Cả `True` & `False`** (`bmm` `EnsembleMLP`, 0 vòng lặp Python) |
| **Replay Buffer & VRAM (1M bước)** | CPU `JointTensorReplayV383` (chậm, H2D/D2H mỗi bước) | CPU/GPU `TensorReplayBuffer` (scatter write, ~9+ GiB FP32) | GPU FP16 `GPUHybridReplayBuffer` (~3.4 GiB, trùng `state`, 12 sync) | **GPU FP32 `FlashFP32RingBuffer`** (~2.41 GiB, khử trùng `state`/`next_obs`, ghi lát cắt liên tục, 0 sync) |
| **Bộ Tối Ưu & Polyak** | 12 Adam không fused; vòng lặp `lerp_` | 7 Adam + `MaskedAdamV383` (FP64, sync); vòng lặp `lerp_` | 2–3 Adam fused; `_foreach_lerp_` | **2–3 Adam `fused=True`** + Branchless FP32 Masked Adam (`alpha`); `_foreach_mul_/add_` |
| **Số Điểm Đồng Bộ GPU→CPU / Update** | **>70 sync/bước** (+ Warp chạy trên CPU) | **~25–45 sync/bước** | **12 sync (`add_batch`) + 3–5 sync (`update`)** | **0 sync** trong vòng lặp nóng (`torch.compile` + CUDA Graph) |
