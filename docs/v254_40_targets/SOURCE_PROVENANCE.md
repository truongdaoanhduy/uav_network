# Kiểm tra đối chiếu nguồn (05/12/2026)

Nguyên tắc: kiểm tra và đọc nguồn gốc trực tiếp; không suy luận rằng các thông số tùy chọn V254 đều là số liệu do các paper cung cấp, và không đánh đồng thuật toán surrogate trong repo với mã gốc ở nguồn khác.

| Thành phần | Nguồn gốc đọc được | Kết luận cho code V254 |
| --- | --- | --- |
| Tầng PHY, MAC, routing, mobility, energy trong UAV simulation | UavNetSim-v1 README và module: https://github.com/Zihao-Felix-Zhou/UavNetSim-v1 (điều hướng sang repo UavNetSim hiện tại) | README xác nhận kiến trúc, không xác nhận implementation mạng/PHY đã port chính xác. Muốn claim parity phải kiểm tra từng phương trình/thuật toán. |
| Bản đồ tin cậy DS với uncertainty và hai target maps | Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles, DOI https://doi.org/10.1109/TIV.2024.3352581 | Abstract xác nhận concept; không chứng minh mọi công thức DS trong V254 khớp bài báo. |
| Vùng mất liên lạc theo địa lý, buffer cục bộ, AoI | Lingtao Xue et al., *AoI- and DS-Enhanced Cooperative Search for Multi-UAV Systems Under Spatially Structured Communication Constraints*, *Electronics* 2026, DOI https://doi.org/10.3390/electronics15091875 | Bài báo bàn về blocked zones, local buffering và AoI. Không chứng minh đây chính là 'paper no network' được người dùng tham chiếu nếu không có link gốc. |
| Pd=0.9, Pf=0.1 | Jiaqi Zhan et al., *Multi-UAV Cooperative Search for Moving Targets With Impaired Communication Using Improved Gray Wolf Optimizer*, DOI https://doi.org/10.1155/2024/5876393 | Experiment 3 có thí nghiệm cặp (0.9,0.1) trong một dải thông số, không đủ chứng minh đây là 'paper cuối' mà người dùng muốn chỉ định. |
| 40 target, 20 buildings hình chữ nhật, 7 blackout hình tròn 100–140m, mái 110m, UAV 100m, fixed 12dB mỗi tòa | Không tìm thấy chính tổ hợp số liệu này trong những nguồn trên | Phải công bố là **thiết lập thí nghiệm tự chọn**; không nói đây là mô hình đã được kiểm định ngoài thực địa hay thông số chép nguyên từ Q1/A*. |
| Safety shield 66 candidates, fail-closed, MAC surrogate và blackout zero-gain theo endpoint | Không thể khẳng định từ các tài liệu nguồn trên | Đây là design/implementation cụ thể của repo, cần kiểm toán trực tiếp từng invariant và nghiệm thức mô phỏng. |

Lưu ý về loại hình tạp chí: không kết luận Q1/A* chỉ dựa trên tên hoặc tóm tắt; phân hạng có thể phụ thuộc năm và cơ sở xếp hạng. Những DOI trên được kiểm tra ở cấp abstract/full-page metadata; không có xác nhận toàn bộ code của các tác giả đã được đọc, chạy hoặc chứng minh tương đương với code UAV này.

## Tài liệu chuyên ngành/lab để đối chiếu các thành phần chưa có nguồn riêng

- Zeng, Xu, Zhang (2019), *Energy Minimization for Wireless Communication With Rotary-Wing UAV*, IEEE Transactions on Wireless Communications: https://ieeexplore.ieee.org/document/8663615/ — nguồn gốc mô hình năng lượng động cơ rotary-wing theo vận tốc (theo abstract). **Không** xác thực giá trị pin 220 kJ hoặc tất cả hệ số trong code.
- NVIDIA Sionna RT, tài liệu gốc tại https://nvlabs.github.io/sionna/rt/index.html — hệ thống mô phỏng truyền sóng dùng ray tracing, vật liệu, radio map. Đây là lộ trình **khác** nếu muốn cải thiện mô hình suy hao 12 dB cố định; V254 chưa tích hợp.
- IEEE Transactions on Automation Science and Engineering, *Reinforcement Learning-Based Dynamic Coverage Control of Multi-Rotor UAVs With Safety Priority*, https://ieeexplore.ieee.org/document/10579936 — theo abstract, có safety shield dựa trên discrete-time CBF để tránh va chạm và duy trì kết nối. Đây là tiền lệ khái niệm, **không** chứng minh shield ứng viên rời rạc 66 actions của code tương đương/đã được công bố.
