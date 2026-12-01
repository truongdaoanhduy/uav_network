# Paper và khung kiểm định baseline: hội nghị A*, tạp chí Q1 và điều kiện nghiên cứu

| Công trình | Venue | Liên hệ tới V202 | Không nên suy diễn |
|---|---|---|---|
| Fujimoto et al. (2018), Addressing Function Approximation Error in Actor-Critic Methods, https://proceedings.mlr.press/v80/fujimoto18a.html | ICML 2018, top conference | TD3 twin critic, target smoothing, delayed policy update, replay off-policy | Không phải định nghĩa riêng MATD3 multi-agent |
| Haarnoja et al. (2018), Soft Actor-Critic: Off-Policy Maximum Entropy DRL, https://proceedings.mlr.press/v80/haarnoja18b.html | ICML 2018 | stochastic tanh Gaussian, soft critics, entropy-regularized objective | Temperature autotuning được mô tả rõ hơn ở SAC algorithms and applications |
| Haarnoja et al., Soft Actor-Critic Algorithms and Applications, https://arxiv.org/abs/1812.05905 | arXiv 2018 | SAC automatic temperature, target entropy | Paper preprint không có quartile journal |
| Ackermann et al., Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics, https://arxiv.org/abs/1910.01465 | preprint 2019 | Double centralized critics, basis MATD3 CTDE | Không gọi Q1 chỉ vì tên paper |
| Fengjiao Zhang, Jie Li, Zhi Li (2020), A TD3-based multi-agent deep reinforcement learning method in mixed cooperation-competition environment, https://doi.org/10.1016/j.neucom.2020.05.097 | Neurocomputing 411 (2020), 206–215 | MATD3 with double centralized critics for multi-agent settings | Xếp hạng Q1 của journal cần đúng năm/cơ sở JCR/SCImago |
| Fedus et al. (2020), Revisiting Fundamentals of Experience Replay, https://proceedings.mlr.press/v119/fedus20a.html | ICML 2020 | Replay capacity & replay ratio effects differ by algorithm | **Không** suy ra R phải >= E×H để hội tụ |
| PQL, https://proceedings.mlr.press/v202/li23f.html | ICML 2023 | highly parallel off-policy updates, experience throughput | Tối ưu của paper PQL không phải bắt buộc với vanilla SAC/TD3 |
| FastTD3, https://arxiv.org/abs/2505.22642 | arXiv 2025 | example of hardware optimized GPU TD3 | Không copy các thay đổi thuật toán để gọi baseline canonical |
| FlashSAC, https://www.roboticsproceedings.org/rss22/p099.pdf | RSS 2026 | GPU replay/parallel environments/batch tuning; SAC throughput | Architecture/training tricks khác vanilla; tỷ lệ E/B cụ thể không là định lý |
| Agarwal et al. (2021), Deep RL at the Edge of the Statistical Precipice, https://openreview.net/forum?id=uqv8-U4lKBe | NeurIPS 2021 | rliable/stratified bootstrap, 95% CI, performance profiles across seeds/tasks | 1 seed chỉ pilot, không tin cậy để kết luận thắng |

**Q1 là quartile theo journal/năm/subject area**, và **A* là cách xếp hạng hội nghị tùy hệ thống (ví dụ CORE)**. Không gán nhãn Q1 cho ICML hoặc RSS chỉ vì prestige cao; không khẳng định xếp hạng A* nếu chưa truy vấn CORE năm tương ứng.

## Bộ câu hỏi paper cần trả lời sau pilot
- Cùng environment V157 XY-only + fixed event-driven communication, Shared actor có tăng held-out Delivery/Discovery/Coverage/Return/AUC không, ở train budgets và seed pairing tương đương?
- Tốc độ phải báo riêng `world transitions/s`, `optimizer updates/s`, `Train11k wall time`, `Val100+Test1000 wall time`, `peak_mem_per_GPU`, không lấy synthetic actor speedup thay E2E.
- R262k/R524k/R1M khác **tuổi data**, `C_H`, VRAM, sampling cost; cần đối chứng cùng E/B/U để tách nguyên nhân.
- FP32 replay vs FP16 replay là **precision ablation** khác với parameter-sharing ablation; nếu đổi cả precision và parameter sharing cùng lúc sẽ không cô lập yếu tố.
- One seed pilot tốt để chọn hạ tầng/giảm crash. Báo cáo hiệu năng khoa học tối thiểu nên dùng nhiều seed và interval; thống kê chưa có = không kết luận.
