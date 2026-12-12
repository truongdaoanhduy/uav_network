# Ghi chú kiểm chứng nguồn, 2026-12-12

Các ghi chú này phân biệt chứng cứ bên ngoài với số đo trong dự án. Không đổi
phương trình vật lý hoặc reward vì một phương pháp có bài báo uy tín.

- PyTorch 2.7, `torch.use_deterministic_algorithms` và source tag v2.7.1:
  `scatter_add_` trên CUDA nằm trong nhóm có implementation deterministic khi
  bật cờ. Nhận định V399 rằng toán tử này luôn ném RuntimeError khi bật cờ là sai
  với version đã pin. Chưa chạy CUDA nên chưa định vị nguồn sai khác V398.
  https://docs.pytorch.org/docs/2.7/generated/torch.use_deterministic_algorithms.html
  https://docs.pytorch.org/docs/2.7/notes/randomness.html
- BenchMARL `benchmarl/models/mlp.py` có `norm_class` cấu hình được và mặc định
  `None`. Không có một chuẩn mang tên “Q1 baseline” bắt buộc mọi actor/critic dùng
  LayerNorm. Phải công bố đầy đủ cấu hình, phép biến đổi và ngân sách so sánh.
- FastTD3 `fast_td3/fast_td3_simbav2.py`: predictor là HyperDense -> Scaler ->
  HyperDense + mean_bias. Actor của dự án là bản thích nghi, không đồng nhất
  upstream; cận joint weight+bias 2.5 là lựa chọn của dự án.
- FlashSAC: README upstream ghi arXiv, nhưng trang chính thức RSS 2026 p099 đã
  xác nhận bài được công bố. Không dùng dòng README cũ để bác bỏ venue.
  https://roboticsproceedings.org/rss22/p099.html
- SimbaV2: ICML 2025 xác nhận hyperspherical normalization + distributional
  value + reward scaling. Kết quả ở benchmark đó không chứng minh hội tụ UAV.
  https://proceedings.mlr.press/v267/lee25u.html
- RLPD: dùng LayerNorm trong bối cảnh dữ liệu offline + online; bằng chứng này
  không bảo đảm preset của dự án đạt sat99=0 hoặc cải thiện mission return.
  https://proceedings.mlr.press/v202/ball23a.html
- Zhang (PDF đính kèm), Eq.26: relative position dùng UAV trừ đối tượng;
  đối tượng ngoài FoV có giá trị cực đại cố định. Eq.27-31 là reward tìm kiếm;
  Eq.40 kết hợp centralized/local critic, không phải quy tắc min-twin TD3.
  Không thấy một bằng chứng chống bão hòa hoặc hội tụ cho V399 trong bài này.
- Xue (PDF đính kèm), Eq.13-19: reward kết hợp verification, evidence gain,
  freshness và step cost; C3 không cho verification trong blackout. Các thuật
  toán thử nghiệm PPO/MAPPO/QMIX không kiểm chứng MATD3 của dự án.

Hệ quả toán học: với ||h||<=1 và ||w||+|b|<=2.5, |z|<=2.5 nên
|tanh(z)|<=0.9866143 và đạo hàm tanh >=0.0265922. Đây là cận của ánh xạ
tanh tại logit, không phải cận toàn bộ Jacobian thực thi sau chiếu XY, cũng
không phải bằng chứng task tốt. Nhiễu exploration có thể đẩy action vượt0.99
ngay cả khi deterministic actor được chặn. LayerNorm affine không chặn logit
nếu head/gain còn tăng. Một critic ngẫu nhiên gây bão hòa trong một thử nghiệm
không chứng minh một cơ chế là điều kiện “cần và đủ” trên mọi critic/seed.
