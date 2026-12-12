# Đối chiếu các khẳng định được gửi trong yêu cầu

Ngày 12/12/2026. Bảng đo cuối cùng nằm trong `audit/v398_method_trials/EXPERIMENTS_V398.csv`; báo cáo V397 và raw evidence được giữ nguyên, trừ sửa lỗi đếm tổng feature hằng 25→24 trong bản nháp.

## Những gì dữ liệu thật xác nhận

Replay 512 có SHA256 `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`. Có **24** chiều hằng bằng +1: 9, 26–46, 77 và 82. Mean toàn bộ observation khoảng 0,5268456, std 0,5331273. Đây là dữ liệu có cờ/padding và đầu vào hữu hạn, không phải bằng chứng data bị hỏng. Reward của đúng bộ này là −200,1466 đến +1.312,2681, khác khoảng trong đoạn nhận định được gửi.

V397 đã đo gradient trên backward actor thật và tìm thấy gradient Q thường đẩy logit ra ngoài. Critic ngẫu nhiên bị đóng băng cũng gây saturation. V398 thêm các đối chứng riêng: centering, observation normalization, reward scaling, optimizer, trunk và action mapping. Kết quả của một đối chứng có thể bác bỏ giả thuyết “đây là nguyên nhân duy nhất”; không tự xác lập nguyên nhân duy nhất khác.

Code bàn giao đã có `pre_tanh_l2_weight` từ V396, mặc định bằng 0. Vì vậy “vanilla không dùng penalty” đúng với cấu hình mặc định, còn “source hoàn toàn không có p_reg” không đúng với snapshot hiện tại. Không trình bày việc bật option cũ như phát minh một thuật toán mới.

Không xác nhận từng số của bảng được gửi nếu không có nguyên data hash, seed và lịch minibatch của bảng đó. V398 ghim bộ dữ liệu và lịch riêng để so sánh nội bộ. Trong baseline CPU V398, tại update 100, kênh Y và RF thứ nhất đều 100% sat99, RF thứ hai còn 0%; không đúng khi suy rộng rằng cả hai RF luôn chạm trần đầu tiên trong mọi lượt.

## Các bảo đảm toán học cần sửa

### 1. Nested tanh không có cận dưới dương toàn cục cho gradient theo raw logit

Với `a = tanh(c*tanh(z/c))`:

\[
\frac{da}{dz}=\operatorname{sech}^2(c\tanh(z/c))\operatorname{sech}^2(z/c).
\]

Thừa số ngoài có cận dưới `sech²(c)`, nhưng thừa số trong tiến tới 0. Với c=2,5, `|a|≤tanh(2,5)≈0,986614`, nên sat99 bằng 0 theo thiết kế kể cả khi raw z tiếp tục tăng. Cần xem Jacobian của **toàn bộ mapping**, không chỉ `1-a²`.

### 2. Head có bias phải tính cả bias

Với `z_k=w_k^T h+b_k`, cận đúng là `|z_k|≤||w_k||₂||h||₂+|b_k|`. Nếu `||h||≤1`, chỉ chặn `||w||≤2,5` chưa đủ để bảo đảm `|z|≤2,5`. Trial sửa cận bằng chiếu đồng thời w và b theo hệ số `min(1, R/(||w||+|b|))`; giữ nguyên hàng discrete và mask inactive.

Khi cận này được duy trì và feature norm ≤1, đạo hàm tanh theo z có cận `sech²(2,5)≈0,026592`. Cận này không phải bảo đảm gradient toàn mạng: gradient critic có thể bằng 0, phép chiếu XY vẫn có hướng phẳng, và optimizer có thể chạm biên tập trọng số. Exploration/target noise sau actor vẫn có thể bị clip ở action boundary.

### 3. C51 không tự chặn gradient theo action

Support `[-10,10]` bảo đảm expectation Q nằm trong khoảng này khi probabilities hợp lệ. Với hai atom và logits `[-1000a,1000a]`, Q vẫn nằm trong support nhưng `dQ/da=10000` tại a=0. Vì thế “C51 chặn ||∇aQ||” là bảo đảm quá mạnh. Reward scaling, chuẩn hóa mạng và gradient clipping có thể ổn định thực nghiệm; cần đo riêng.

### 4. SOP chỉ chặn trung bình độ lớn logit

SOP dùng `z/max(1, mean(abs(z)))`. Với bốn kênh và z=(100,0,0,0), logit sau chuẩn hóa là (4,0,0,0), nên một action vẫn vượt 0,99. Đây là chống tăng đồng loạt, không phải cận sat99 từng chiều. Nó cũng ràng buộc tập vector action biểu diễn được, dù output vẫn nằm trong box. Trial giữ target actor, policy delay, replay sampling và vị trí noise của MATD3; đây là **MATD3 thêm output normalization**, không tái lập toàn bộ SOP/ERE.

Khi G>1, tăng z theo cùng một tỷ lệ dương không đổi z/G, nên hướng chung đó nằm trong null space của Jacobian (`J z = 0`). Mỗi hàng có norm dương vẫn không bảo đảm Jacobian đầy đủ có singular value nhỏ nhất dương. Các số row norm của telemetry không được diễn giải thành mọi hướng gradient đều còn tốt.

### 5. Radial tanh và disk projection

Với r=||z_xy||, radial tanh có eigenvalue hướng tâm `sech²(r)` và tiếp tuyến `tanh(r)/r`. Hướng tâm vẫn mất độ nhạy ở r lớn; hướng tiếp tuyến giảm xấp xỉ 1/r. Phép chiếu đĩa cũ cũng giữ thành phần tiếp tuyến ngoài đĩa, còn thành phần hướng tâm bằng 0. Vì vậy không đúng khi nói phép chiếu cũ mất toàn bộ gradient xoay hướng.

### 6. Inverting Gradients

IG sửa dấu/độ lớn gradient theo khoảng cách đến biên, kể cả đảo dấu khi raw output vượt biên. Đây là **surrogate gradient**. Dấu điều kiện cần đổi khi code tối thiểu hóa `-Q` thay vì tối đa hóa Q. Trial kiểm cả hai dấu và điểm ngoài box.

Repo SOP-IG cho critic nhận raw output không bị clip, environment tự clip. Port thử ở đây giữ critic/action World cùng giá trị hợp lệ qua adapter; nó dùng gradient Q tại action đã clip rồi áp tỷ lệ IG trên raw p. Khác biệt này được ghi rõ. Jacobian thật của clamp có thể bằng 0 trong khi surrogate IG vẫn truyền tín hiệu; không gọi surrogate là đạo hàm thật.

### 7. Adam

Bước Adam là `-lr*m_hat/(sqrt(v_hat)+eps)`. Độ bất biến với scale gradient chỉ xấp xỉ và phụ thuộc lịch sử moment, eps và clipping. Không phải mọi gradient cùng dấu đều tạo bước đúng ±lr. Các đối chứng epsilon chỉ đổi optimizer actor, giữ critic optimizer như baseline. Một kết quả của V229 không được gán trực tiếp cho V398 có dữ liệu/lịch lấy mẫu/kiến trúc khác.

Head decay thử ở đây là decoupled AdamW-style decay, vẫn giữ optimizer masked zero-drift. Riêng phần decay nhân hệ số `(1-lr*wd)` mỗi actor update. Với lr=0,0003 và 500 actor updates, wd=0,01 chỉ tạo hệ số tích khoảng 0,9985 nếu bỏ qua gradient; wd=0,001 khoảng 0,99985. Vì vậy hai hệ số này không tự tạo ra một ràng buộc cứng chống head tăng, và tác động nhỏ trong lượt ngắn là hợp lý. Không đổi toàn bộ optimizer thành AdamW thiếu mask inactive.

### 8. Entropy SAC là lực regularization, không phải cận logit cứng

SAC tối ưu cả reward và entropy. Theo công thức đổi biến tanh ở [phụ lục C của paper SAC](https://proceedings.mlr.press/v80/haarnoja18b/haarnoja18b-supp.pdf), phần hiệu chỉnh log-density có đạo hàm `+2*tanh(u)`. Với loss actor `alpha*log_pi-Q`, riêng thành phần này tạo hướng descent vào trong `-2*alpha*tanh(u)`. Đây là phép suy ra từ công thức, không phải toàn bộ gradient SAC: còn Gaussian density, Q, reparameterization và hệ số alpha. Nó không bảo đảm SAC/MASAC không bao giờ bão hòa. MATD3 không có entropy term là khác biệt mục tiêu thuật toán, không tự thân là lỗi implementation; một optimum hợp lệ vẫn có thể nằm ở biên action.

## So sánh nguồn chuẩn

- [SOP, ICML 2020](https://proceedings.mlr.press/v119/wang20x.html), paper 1910.02208v4; repo tác giả commit `e2df8d86e20cb6b55733b7b5b3ba53e671c51793`.
- [IG, Hausknecht & Stone](https://arxiv.org/abs/1511.04143); công thức và chi tiết dấu được đối chiếu thêm với repo SOP-IG.
- [FastTD3 + SimbaV2 source](https://github.com/younggyoseo/FastTD3/blob/229ed59bbf43ea2f7a2d5d90d1076314839944d7/fast_td3/fast_td3_simbav2.py): predictor gồm hai HyperDense, scaler và bias; khác `Linear` head của port hiện tại.
- [SimbaV2 paper](https://arxiv.org/abs/2502.15280v2): paper nền dùng SAC. Không được coi bản hybrid MATD3 local là tái lập nguyên xi paper.
- [Adam, PyTorch 2.7](https://docs.pytorch.org/docs/2.7/generated/torch.optim.Adam.html).
- Nguồn MADDPG/MATD3/BenchMARL/TorchRL và giới hạn tái lập được ghi đầy đủ trong báo cáo V397 và hai file provenance.

## Đọc các số kết quả đúng phạm vi

V398 dùng lịch minibatch riêng có SHA để các phương pháp lấy đúng cùng dữ liệu. Không trộn số baseline V397 vào bảng V398. Warmup làm số actor updates khác nhau và thay đổi thứ tự tiêu thụ Gumbel/noise RNG; cả hai được công khai trong JSON. Offline normalizers fit theo trình tự thời gian một lần rồi đóng băng, trong khi online cập nhật từ World ở mỗi bước.

Mọi kết luận saturation là theo population/checkpoint được ghi. `sat99=0`, một return tốt hơn ở một seed hoặc bốn eval worlds không chứng minh hội tụ, tính tối ưu, hay hiệu quả thống kê nhiều training seeds.
