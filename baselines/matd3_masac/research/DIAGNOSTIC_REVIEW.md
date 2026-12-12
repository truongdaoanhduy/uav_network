# Review tĩnh đường đo activation và gradient

Người review đọc `config.py`, `networks.py`, `activation_diagnostics.py`, phần tích hợp `experiment.measure()` và các contract tests liên quan; không chạy test, training, cài đặt hoặc sửa learner. Review đầu tiên bao phủ A0–A5. Bản cập nhật này kiểm phạm vi dùng chung của A0–A8: tất cả dùng shared actor/critic và CPU; A6 chỉ thêm LayerNorm, A7/A8 đổi objective/hệ số chứ không thêm module có running statistics hoặc randomness vào probe.

**Chưa thấy blocker qua đọc code trong phạm vi đó.** Đây là kết luận static review, không thay cho test noninterference hay receipt của các lượt chạy. Kết quả thực thi do runner/root ghi riêng trong evidence và báo cáo.

## Các thuộc tính đã đối chiếu

- `q_gradient_report()` dùng `torch.enable_grad()` nên vẫn dựng graph khi được gọi từ `measure()` dưới `no_grad`. Nó dùng `autograd.grad`, không gọi backward/optimizer và không cộng vào `.grad` của parameters.
- `frozen(agent.critic)` lưu rồi khôi phục `requires_grad` trong `finally`; vẫn có gradient từ Q về action/actor. Hai phép `autograd.grad` dùng `retain_graph=True` đúng ở lần đầu.
- Routing trong probe là deterministic. Đường đo MATD3 không lấy mẫu ngẫu nhiên, không gọi `obs_stats.observe()`, không đổi optimizer hoặc target networks. Các body modules đang xét là Linear/LayerNorm/Tanh/ReLU, không có dropout hoặc BatchNorm running statistics.
- Với shared actor, gom valid/alive observations trước forward giữ cùng phép biến đổi theo sample cho các module này. Tách `actor_activation` và `critic_activation` đúng phạm vi hidden layers; continuous output tanh và Q Linear head không bị thay.
- Contract test được đọc có kiểm state/RNG/`.grad` trước và sau đo. Review này không báo test PASS vì người review không thực thi nó.

## Giới hạn khi diễn giải số liệu

1. `input_at_clip_pct` là tỷ lệ input của mạng tại/vượt `obs_clip`. Khi normalization tắt, raw branch không thực hiện clipping; tên trường không phải bằng chứng đã clip observation.
2. Q-probe dùng tối đa64 hàng replay đầu, counterfactual Q1, masked mean và routing deterministic. Nó bỏ qua ST-Gumbel routing gradient, logit regularizer, gradient clipping và Adam. Với A8, gradient probe vẫn là **Q-only**, không phải gradient của tổng actor loss có L2.
3. Gradient magnitude phụ thuộc mẫu số batch/valid count. Với independent actors, cách giảm loss trong probe không tái hiện đầy đủ normalization per-agent của update; kết luận hiện tại giới hạn ở shared configs A0–A8.
4. `outward_q_pressure_pct` chỉ đếm dấu `dL/da × a < 0`, không đo tổng độ mạnh của lực kéo hay chứng minh nguyên nhân duy nhất. Hai means `|dL/da|` và `|dL/dz|` là trên probe64; không ghép chúng với mean derivative trên512 mẫu như một đẳng thức.
5. Hidden local derivatives không phải full Jacobian. Đạo hàm qua actor còn chứa trọng số, đường dẫn và phép nhân ma trận. `sat99` ở hidden/output cũng khác tỷ lệ endpoint FP32 đúng±1.
6. `inactive_on_entire_probe_unit_pct` của ReLU chỉ nói về tập observation đang đo. Không gọi những units này “chết trên mọi trạng thái”.
7. So sánh seed/schedule/hash hỗ trợ kiểm soát thử nghiệm. Hash actor A0 khớp một lượt cũ, nếu được receipt xác nhận, chỉ là bằng chứng noninterference cho lượt đó; không chứng minh mọi cấu hình/seed đều không bị ảnh hưởng.

Không có kết luận rằng ReLU hay normalization luôn sửa được tanh saturation từ review tĩnh này. Cần đọc kết quả từng profile cùng task metrics và trace thất bại trong `REPORT_ACTIVATION_OBSNORM_VI.md`.
