# V397 — điều tra nguyên nhân tanh saturation, BatchNorm và kiểm chứng CPU/CUDA

Ngày: **12/12/2026 — Asia/Ho_Chi_Minh**. Nguồn đầu vào là toàn bộ snapshot V396, SHA256 ZIP `b8ba5ca4cde72266b2cf962f21761c237b628f94c5a0277cf7e9191b68ac0d40`.

## 1. Kết luận trả lời trực tiếp

**Baseline hiện tại vẫn bị tanh saturation. BatchNorm một mình chưa giải quyết được.** Trên replay thật gồm 512 transition, sau 1.000 lượt cập nhật critic, baseline CPU đạt 68,8965% và hidden BatchNorm đạt 65,4622%; trên RTX 3060 tương ứng là 73,1527% và 60,1644%. Đây là kết quả chạy trong V397, không phải lấy số liệu của phiên cũ.

**Nguyên nhân gần nhất đã đo được là quá trình tối ưu actor làm đặc trưng và logit trước tanh lớn lên, trong khi mục tiêu tối đa Q chưa có lực khống chế logit đủ mạnh.** Gradient đi qua tanh bị suy giảm khi logit lớn. BatchNorm không chặn được độ lớn của lớp tuyến tính đầu ra. Dữ liệu không có dấu hiệu NaN, sai shape, route ngoài mask hay lệch cặp transition trong các phép kiểm tra đã chạy; điều đó chưa chứng minh replay đủ phong phú hoặc reward/kịch bản đã đúng tuyệt đối.

**Pre-tanh L2 với hệ số 100 giữ saturation ở 0% tại mọi điểm ghi nhận trong các lượt stress GPU 10.000 update, cả có và không có BatchNorm.** Các lượt online ngắn cũng đạt 0% tại những minibatch được đo. Đây là ứng viên đã có bằng chứng thực nghiệm, chưa phải hệ số tối ưu hay bằng chứng hội tụ. Penalty này thay đổi mục tiêu actor, có thể làm policy thiên về action gần giữa khoảng.

Đường pre-tanh L2 đã có trong V396. V397 bổ sung đối chứng và phép đo nguyên nhân, thử các hệ số, sửa mask chiều RF không học, và thêm các nhánh thử BN/SafeTanh. Vì vậy thành công của cấu hình λ=100 không được ghi thành một thuật toán mới vừa phát minh hoặc một thay đổi mặc định đã triển khai.

**Chưa xác nhận nguyên nhân cuối cùng của chất lượng policy là critic overestimation.** Q của action do policy chọn cao hơn Q của replay là dấu hiệu cần điều tra, nhưng không phải sai số Q so với return thật. Chưa có phép Monte Carlo từ cùng trạng thái đầy đủ để kết luận này.

**Chưa đóng toàn bộ lỗi trong kho.** Gate liên quan đạt 491 passed, 22 skipped; kiểm tra causal mới đạt 10 passed và bảo vệ output đạt 2 passed. Lượt chạy lại những node thất bại của toàn kho còn 264 failure elements trên 259 testcase identities. Tất cả traceback và các trường hợp chưa phân xử được được giữ trong gói.

## 2. Phạm vi thực nghiệm và cách đọc số liệu

Mỗi thời điểm chỉ có một thí nghiệm chạy. CPU chạy trên Sandbox của người dùng trước; CUDA learner chạy trên RTX 3060 hiện có tại Clore. Không thuê máy mới, không reset hay push Git. Bản đầu được giữ nguyên trong ZIP gốc và các bản sao trước khi sửa nằm dưới `audit/v397_followup/before/`.

Các phép đo learner dùng PyTorch 2.7.1, FP32, tắt TF32/AMP, seed 44, batch 128, actor/critic LR mặc định 3e-4. Những lượt cố ý thay LR hoặc reward scale được ghi riêng trong JSON. Với policy delay 2, 1.000 critic update tương ứng 500 actor update; 10.000 tương ứng 5.000.

Replay 512 được thu từ World Neighbor82 thật: 64 bước × 8 môi trường, 6 UAV, observation 90 chiều, 4 action continuous và 8 lựa chọn route. Các phép offline đo saturation trên toàn bộ observation trong replay cố định. Các phép online đo trên những minibatch được lấy tại các mốc ghi log; không phải trên mọi trạng thái hay mọi update.

Online dùng 8 môi trường, 320 outer steps, warmup 32, horizon 128: 2.560 transition và 288 critic update. Đánh giá cuối dùng 4 môi trường với seed 10044. **Bốn môi trường đánh giá không phải bốn seed huấn luyện độc lập.** Kịch bản thật ghi trong JSON là **15 target, 10 building, 3 blackout**. Hướng dẫn AGENTS lịch sử còn nói 40/20/7; không âm thầm thay kịch bản để làm đẹp so sánh. Số liệu ở đây không được gán cho kịch bản 40/20/7.

Định nghĩa saturation:

\[
S=100\,\mathrm{mean}_{\text{alive, valid, learned}}\left[|\tanh(z)|>0.99\right].
\]

Ngưỡng này tương đương \(|z|>2.6466524\). Đây là chỉ báo độ nhạy của actor, không tự nó chứng minh action ở biên là sai. Nếu nghiệm nhiệm vụ nằm ở công suất hoặc tốc độ tối đa, một phần action ở biên có thể hợp lý. `abs_z_max` trong JSON đo tất cả chiều continuous; saturation chính dùng mask learned. Trong replay chuẩn của thí nghiệm này cả bốn chiều đều được học.

Danh mục máy đọc được: [36 lượt learner và cấu hình](../../audit/v397_followup/EXPERIMENTS_V397.json), [bảng CSV](../../audit/v397_followup/EXPERIMENTS_V397.csv), [mọi lần chạy pytest](../../audit/v397_followup/TEST_EXECUTIONS_V397.json). Hai lượt gradient mới lặp lại baseline/L2 để kiểm tra phép đo, không phải hai seed độc lập.

## 3. Phân biệt data, code, kịch bản và thuật toán

| Giả thuyết | Bằng chứng đã chạy | Kết luận hợp lệ |
|---|---|---|
| Đầu vào đã nổ số hoặc lệch transition | Obs finite, abs max 1,81338; không route sai; continuity chính xác; actor lúc khởi tạo 0% saturation | Không tìm thấy kiểu hỏng dữ liệu này trong hai replay được kiểm tra |
| Chỉ do replay 512 quá nhỏ | Tạo replay thật 8.192 transition; prefix trùng chính xác bộ cũ; baseline vẫn saturation 97,7554% | Tăng số mẫu theo cách đã thử không đủ chữa; chưa chứng minh độ phủ state/action đã đủ |
| Chỉ do critic đã học Q quá lớn | Đóng băng critic ngẫu nhiên với critic LR 0: saturation 61,7025% sau 1.000 update | Critic có học và Q học lớn không phải điều kiện cần để xảy ra hiện tượng |
| Do reward scale làm mất cân bằng loss | Reward ×0,01 giảm còn 55,2734%; kết hợp L2 0,1 còn 4,4922% | Scale ảnh hưởng rõ; riêng rescale chưa giải quyết hết |
| Do actor/critic dùng action XY khác miền | Đọc đường `apply_continuous`: phép chiếu đĩa có trong actor, target và rollout; replay không vượt đĩa ngoài tolerance | Không thấy lỗi square-versus-disk trong đường hiện tại; chưa phải chứng minh toàn bộ MDP |
| Do tanh thiếu SafeTanh | Thử đúng transform TorchRL 0.10.1: vẫn 69,3604% | SafeTanh chống exact boundary/zero gradient số học, không chống gần biên 0,99 |
| Do thiếu BatchNorm | Hai placement CPU và hidden BN CUDA vẫn saturation | Hai cách BN đã thử chưa đủ; không suy rộng thành mọi cấu hình BN đều vô ích |
| Do dùng joint-policy thay replay teammate | Bật counterfactual có sẵn: còn 59,5622% | Cách này không loại bỏ hiện tượng trong phép thử |
| Đặc trưng/head tăng và gradient đẩy ra biên | Feature norm 2,2727→28,4615; max logit 0,2558→10,4991; kiểm tra chain rule trực tiếp | Cơ chế gần nhất được xác nhận bằng đo trên lượt cập nhật thật |
| Critic thật sự overestimate hoặc scenario thưởng sai | Có policy/replay Q gap lớn, nhưng chưa có return thật từ cùng trạng thái và cùng mục tiêu policy | Còn mở; không ghi thành nguyên nhân đã chứng minh |

### 3.1. Kiểm tra replay thật

Với bộ 512: obs/next_obs có shape `(64,8,6,90)`, float32, không NaN/Inf; 512 world observation rows duy nhất; 504/504 cặp không kết thúc thỏa `next_obs[t] == obs[t+1]` chính xác. XY norm lớn nhất 1,000000119 nằm trong sai số FP32, không có điểm vượt 1,000001. Có 0 route vi phạm mask. Reward từ −200,1466 đến 1.312,2681, mean −19,2926, std 169,1846. Có 24 feature hằng trong tập ngắn này, đều bằng +1.0. Số 25 trong bản nháp đã được đếm lại và sửa theo chính danh sách index trong JSON.

Với bộ 8.192: 1.024 bước × 8 môi trường, horizon 128, cùng seed và quy tắc warmup. Cả 8 array của prefix 64 bước **trùng từng phần tử** với replay 512. Có 8.192 observation rows duy nhất, 8.128/8.128 cặp không kết thúc liên tục chính xác, 64 truncation, không termination thật, 0 route sai và 0 vi phạm miền XY ngoài tolerance. Reward từ −250,0931 đến 1.848,1838; có 21 feature hằng.

Các kết quả này loại được những lỗi cấu trúc đã kiểm tra. Chúng không bảo đảm Markov sufficiency của observation, độ phủ hành vi, công bằng của reward hoặc tính đúng của mọi mô hình vật lý. Tỷ lệ saturation giữa bộ 512 và bộ 8.192 đo trên hai quần thể khác nhau; không dùng chênh lệch đó để kết luận thêm dữ liệu làm nhiệm vụ tệ đi.

Nguồn: [audit cấu trúc](../../audit/v397_followup/evidence/REAL_REPLAY_INPUT_AUDIT.json), [audit ngữ nghĩa](../../audit/v397_followup/evidence/REAL_REPLAY_SEMANTIC_AUDIT.json), [metadata bộ 8.192 và prefix](../../audit/v397_followup/fixtures/random_neighbor82_seed44_1024x8.json). SHA256 replay 8.192: `468f8a2173634f60c21fddc3795fedd26d0f9064c9983e7be8cb1edeb5c86d94`.

### 3.2. Cơ chế gradient đã đo

Đối với action continuous trước adapter, \(a=\tanh(z)\). Thành phần actor loss từ Q có gradient qua tanh theo quy tắc dây chuyền:

\[
\frac{\partial L_Q}{\partial z}=\frac{\partial L_Q}{\partial a}(1-a^2).
\]

Nếu tối ưu Q tiếp tục ưu tiên ra biên, logit có thể tăng dù action đã thay đổi rất ít. Feature norm tăng làm vấn đề dễ xuất hiện. Feature normalization giới hạn norm đầu vào head, nhưng head vẫn có thể tăng norm; BatchNorm cũng có affine parameters và lớp đầu ra không bị chặn. Vì vậy hai phương pháp này không cung cấp chặn cứng cho logit.

L2 được tính trực tiếp trên **logit thật trước tanh**, không lấy `atanh(tanh(z))`:

\[
L_\pi=L_Q+\lambda\frac{\sum m z^2}{\max(1,\sum m)},\qquad
\frac{\partial L_{reg}}{\partial z}=\frac{2\lambda m z}{\max(1,\sum m)}.
\]

Mask \(m\) chỉ gồm chiều alive/valid/learned. Gradient của penalty vẫn kéo logit về khi tanh đã gần phẳng. Đây là lý do cơ học mà cách sửa này có tác dụng; không phải bằng chứng actor đang chọn action tối ưu.

Tại critic update 1.000 trên cùng replay và seed:

| Phép đo trên actor minibatch trước optimizer | Baseline λ=0 | λ=100, không BN |
|---|---:|---:|
| Tỷ lệ gradient Q hướng ra xa 0, trên mọi giá trị active | 62,1745% | 94,1081% |
| Tỷ lệ đó trên gradient Q có abs >1e-10 | 67,9004% | 94,1081% |
| Mean abs gradient từ Q theo z | 0,00130996 | 0,03842926 |
| Mean abs gradient regularizer theo z | 0 | 0,04175345 |
| Sai số max khi kiểm tra chain rule | 7,45e-9 | 2,24e-8 |
| Saturation sau update, trên toàn replay | 68,8965% | 0% |

Tỷ lệ 94,11% cho thấy Q vẫn thường muốn đẩy ra biên ở policy có regularization; penalty đang cân bằng lực này. Không diễn giải thành Q đã đúng hơn. Lượt đo mới giữ **toàn bộ trường trajectory cũ khớp chính xác**; các hook không đổi RNG hay diễn biến cập nhật quan sát được. Chi tiết: [baseline gradient](../../audit/v397_followup/evidence/CPU_CAUSAL_BASELINE_GRADIENT_1000.json), [L2 gradient](../../audit/v397_followup/evidence/CPU_CAUSAL_L2_100_GRADIENT_1000.json) và hai receipt tương ứng.

Phân bố baseline cuối trên bốn chiều là **X 0%; Y 80,7943%; RF thứ nhất 94,7917%; RF thứ hai 100%**. Vì vậy không mô tả kết quả này thành cả bốn chiều đều kẹt giống nhau. Hai RF đạt sát giới hạn cũng cần được đánh giá cùng tradeoff năng lượng/liên lạc của nhiệm vụ.

Các thống kê saturation này dành cho đầu continuous. Chúng chưa kiểm chứng entropy hoặc khả năng thích nghi của đầu route rời rạc. Counterfactual trial sử dụng cả cách tổng hợp per-agent loss có sẵn trong implementation; đó là thử cấu hình hiện hữu, không phải phép tái lập trọn vẹn source MADDPG gốc.

![Feature và logit growth](V397_FEATURE_AND_LOGIT_GROWTH.png)

### 3.3. Q gap chưa phải overestimation

Sau 1.000 update, Q1 trung bình của deterministic joint policy là 586,5273, của action replay là 160,9595, gap 425,5678. Với λ=100, gap vẫn 394,0623 dù saturation bằng 0. Trên bộ 8.192, λ=100 cũng còn gap 137,1586.

Đây là so sánh hai action dưới **cùng critic**, trên minibatch replay hiện tại. Nó không có nhãn return thật. Muốn đo bias cần khôi phục cùng trạng thái đầy đủ của World, thống nhất policy/target smoothing, horizon và tail bootstrap, rồi so Q với discounted rollout return; nhiều rollout/seed mới cho sai số có ý nghĩa. Không thay thế phép đo đó bằng việc nhìn Q1 và Q2 gần nhau, vì hai critic có thể cùng sai.

## 4. MADDPG, MATD3, BenchMARL: phần nào liên quan saturation?

Ở câu “MATD3 nâng cấp của MATD3”, bản so sánh phù hợp ở đây là **MADDPG → MATD3**. MADDPG dùng critic tập trung khi huấn luyện và actor cục bộ khi thực thi. MATD3 bổ sung các ý tưởng TD3: lấy min hai target critic, làm trơn target action và cập nhật actor/target chậm hơn. Những thay đổi đó xử lý sai số value và tương tác cập nhật, không đưa ra bảo đảm logit trước tanh bị chặn. [S1, S3, S5]

| Nguồn đã đọc | Chi tiết code quan trọng | Ý nghĩa trong dự án này |
|---|---|---|
| OpenAI MADDPG, commit `3ceefa0...` | Actor loss có `1e-3 * mean(square(act_pd.flatparam()))` | Có regularization trên **tham số phân phối action**; không đồng nhất với weight decay hay đúng nguyên xi penalty continuous pre-tanh của V397 |
| MATD3 của tác giả, commit `fd6c7d0...` | Giữ penalty trên distribution parameters; có hai critic, delay, lựa chọn noise | Box distribution trong code này là Gaussian mean/logstd, không phải actor tanh hybrid hiện tại; không chép hệ số mà bỏ qua biểu diễn và reduction |
| BenchMARL, commit `65d649d...` | MADDPG dùng TorchRL DDPGLoss và TanhDelta khi bật tanh mapping; MLP mặc định không đặt norm class | Không tìm thấy pre-tanh L2 trong module MADDPG đó; tên “BenchMARL-inspired” không có nghĩa dự án là bản sao nguyên trạng |
| TorchRL 0.10.1 | DDPG actor loss là negative Q; TanhDelta mặc định SafeTanh | SafeTanh giữ output tránh đúng ±1 và có gradient floor rất nhỏ; vẫn có thể vượt ngưỡng saturation 0,99 |
| DDPG paper | Dùng BN trong một số đường state/actor/critic, cùng các lựa chọn khởi tạo và optimizer | Không thể suy ra thêm một lớp BN tùy ý sẽ chữa mọi trường hợp off-policy |
| PNorm, ICLR 2022 | Nêu quan hệ giữa feature growth, tanh và gradient; chuẩn hóa feature trước head | Hỗ trợ giả thuyết đã đo; vẫn cần kiểm tra head growth và stress dài hơn |
| MA-BN, 2025 | Phân biệt mode BN ở các lần gọi actor/critic | Trial hiện tại chỉ actor BN; chưa triển khai hay tái lập toàn bộ MA-BN |

Các kết luận về code dựa vào commit/tag xác định, không dựa vào README tổng quát. BenchMARL được đọc ở release 1.5.2; source TorchRL được ghim **v0.10.1**. Context7 có lần trả documentation 0.14.1 gần nhất nên bản đối chiếu chi tiết dùng source GitHub v0.10.1. MATD3 paper được đọc ở **v2**, có ghi chú sửa lỗi triển khai của bản cũ; không dùng hình của v1 làm bằng chứng cho kết quả hiện tại. [S2–S7]

BCQ và TD3+BC giúp nhận diện rủi ro tối ưu actor trên dữ liệu cố định ngoài phân bố hành vi. Đó là cơ sở để xem xét policy/replay gap, không phải bằng chứng V397 đã tái lập hai thuật toán offline RL này. Pre-tanh L2 ở đây **không phải** behavior cloning loss. PopArt mới là hướng đọc thêm về scale target; chưa được triển khai hoặc đo trong V397. [S11, S12]

## 5. Các cách đã thử và kết quả

### 5.1. Cùng replay 512, CPU, 1.000 critic update

| Thay đổi | Saturation cuối | Kết luận giới hạn trong phép thử |
|---|---:|---|
| Baseline | 68,8965% | Còn saturation |
| Pre-tanh L2 0,001 | 70,0602% | Hệ số lấy cảm hứng từ source gốc chưa đủ |
| Pre-tanh L2 0,1 | 54,8014% | Giảm, chưa hết |
| Reward ×0,01 | 55,2734% | Scale riêng chưa đủ |
| Reward ×0,01 + L2 0,1 | 4,4922% | Có tương tác scale/penalty, vẫn còn |
| Critic LR 0 | 61,7025% | Critic học không phải điều kiện cần |
| TorchRL SafeTanh | 69,3604% | Không xử lý near-boundary saturation |
| Counterfactual replay teammate | 59,5622% | Chưa đủ |
| Feature normalization | 0% | Chỉ thành công ngắn; xem stress 10.000 |
| BN penultimate | 62,8418% | Chưa đủ |
| BN hai hidden layer | 65,4622% | Chưa đủ |
| Hidden BN + L2 20 | 0% | Chỉ thành công ngắn; stress còn saturation |
| Hidden BN + L2 100 | 0% | Ứng viên cần đối chứng không BN |
| L2 100, không BN | 0% | Chứng minh BN không cần để đạt 0% trong ca này |

Trên bộ 8.192 transition: baseline 97,7554%, L2 100 là 0%; mỗi lượt vẫn 1.000 critic update. Hai bộ replay đo trên quần thể khác nhau. Đây là kiểm tra tính lặp lại của hiện tượng và cách khống chế, không phải đánh giá hiệu suất nhiệm vụ khi tăng dữ liệu.

### 5.2. Stress CPU 10.000 critic update

| Thay đổi | Saturation cuối | Điều cần giữ lại |
|---|---:|---|
| Feature norm | 35,3760% | 0% ở 1.000 update không duy trì |
| Feature norm + L2 0,1 | 41,0400% | Penalty yếu không đủ trong lượt này |
| Feature norm + L2 20 | 0% | Có mốc đo từng đạt 0,024414%; không gọi toàn bộ lượt là tuyệt đối 0 |
| Hidden BN + L2 20 | 0,61035% | Vẫn xuất hiện sau chạy dài hơn |

### 5.3. Chạy learner thật trên RTX 3060

| Thay đổi | Critic update | Saturation cuối | Max abs logit cuối |
|---|---:|---:|---:|
| Baseline | 1.000 | 73,1527% | 11,9811 |
| Hidden BN | 1.000 | 60,1644% | 11,1151 |
| L2 100, không BN | 10.000 | 0% | 2,04313 |
| Hidden BN + L2 100 | 10.000 | 0% | 1,94401 |

Hai lượt 10.000 update có 0% tại tất cả **mốc đã ghi nhận**, không phải một chứng minh cho mọi bước không được lấy mẫu. Với BN GPU, saturation của training minibatch khoảng 60,0911% và của toàn replay ở eval mode khoảng 60,1644% tại cuối lượt 1.000; hiện tượng đó không chỉ là nhầm `train()`/`eval()`.

![Đối chứng saturation CPU/GPU](V397_SATURATION_ABLATIONS.png)

### 5.4. Online với World thật

| Learner / World | Cấu hình | Sat cuối trên minibatch đo | Return đánh giá | Coverage GCS | Energy J | Matured PDR |
|---|---|---:|---:|---:|---:|---:|
| CPU / CPU | Baseline | 75% | −34.715,88 | 5,00% | 214.399,05 | 100,00% |
| CPU / CPU | Hidden BN | 38,2813% | −25.590,23 | 21,67% | 240.926,83 | 89,97% |
| CPU / CPU | BN + L2 20 | 0% | −22.412,73 | 36,67% | 219.219,28 | 98,20% |
| CPU / CPU | BN + L2 100 | 0% | −15.424,54 | 35,00% | 184.388,06 | 97,34% |
| CPU / CPU | L2 100, không BN | 0% | −16.684,87 | 35,00% | 175.760,41 | 98,55% |
| CUDA / CPU | Baseline | 100% | −35.055,68 | 3,33% | 216.725,48 | 100,00% |
| CUDA / CPU | Hidden BN | 28,0273% | −25.119,70 | 25,00% | 211.217,58 | 83,70% |
| CUDA / CPU | BN + L2 100 | 0% | −13.013,43 | 16,67% | 165.751,67 | 99,12% |
| CUDA / CPU | L2 100, không BN | 0% | −15.368,64 | 18,33% | 155.242,63 | 98,90% |

Return cao hơn tức là ít âm hơn. Cùng một cấu hình giảm saturation nhưng coverage chưa chắc cao hơn: trên GPU, BN + L2 100 có return tốt hơn BN đơn thuần nhưng coverage 16,67% so với 25%. Đây là lý do không chọn mô hình chỉ bằng saturation.

Các lượt này dùng một training seed và ngân sách nhỏ, không đủ kết luận ưu thế thống kê hoặc hội tụ. CPU/GPU có thể đi vào trajectory khác vì số học và lấy mẫu; không so từng giá trị để suy ra lỗi CUDA. `collision_rate=1` trong JSON là cờ nguy cơ hình học, không phải tỷ lệ va chạm vật lý đã quan sát. AoI là tuổi UAV trong blackout theo bước, không phải GCS data AoI. PDR chỉ tính các cohort hợp lệ đã đủ TTL, không đại diện tất cả packet chưa chín. Các scope này được ghi ngay trong `run_summary.last_eval`.

## 6. BatchNorm đã triển khai như thế nào?

Đây là **nhánh thử nghiệm có cờ tường minh**, không đổi mặc định production. Có hai placement: penultimate sau ReLU cuối trước head, và hidden sau mỗi Linear trước ReLU. BN chỉ dùng hàng alive/valid. Khi ít hơn hai hàng hợp lệ, dùng running statistics; hàng invalid được đưa về zero. All-invalid/dead không làm trôi statistics. Actor ở train mode khi update, eval mode khi rollout; target actor luôn eval. Optimizer được dựng lại có tham số BN; target được deepcopy và frozen. Running buffers được copy chính xác tại delayed target update. [S13]

Save/load bằng checkpoint production bị chặn để không lưu một kiến trúc trial rồi nạp nhầm. Test tái hiện một lỗi nội bộ của harness SafeTanh: cờ cấp class bị reset làm mất guard của instance. Đã sửa bằng giữ cờ trên từng instance; RED 1 failed/9 passed → GREEN 10 passed. Đây là lỗi của công cụ thử mới, không gán thành lỗi có từ production cũ.

Một lỗi khác của wrapper BN là không từ chối output đã tồn tại trước khi gọi training. Test dùng training spy chứng minh đường đó có thể ghi đè file kết quả cũ; RED 1 failed/1 passed → GREEN 2 passed sau khi thêm guard. Thay đổi này không chạm vào mạng/loss. Phiên bản wrapper đã dùng để đo BN vẫn có bản sao đúng hash trong `before/HIDDEN_V2_measure_batch_norm_v397.py`.

BN ban đầu ngây thơ có RED 6 failed/2 passed; bản xử lý mask/mode/target có 8 pass cho mỗi placement CPU và 8 pass cho mỗi placement trên CUDA. Không gọi implementation này là zero-sync: boolean indexing và các phép đo có thể cần host shape/synchronization. Cấu hình này không phải toàn bộ MA-BN actor/critic mode-aware của paper; critic hiện không có BN. [S10]

Code: [actor_batch_norm_trial.py](../../audit/v397_followup/actor_batch_norm_trial.py), [wrapper đo BN](../../audit/v397_followup/measure_batch_norm_v397.py), [causal probe](../../audit/v397_followup/measure_causal_v397.py), [test BN](../../tests/test_v397_actor_batch_norm_trial.py), [test causal](../../tests/test_v397_causal_trials.py).

## 7. Các lỗi code/oracle đã sửa trong V397

| Phần | Nguyên nhân và sửa đổi | Bằng chứng |
|---|---|---|
| Adapter RF dùng chung | Range RF bằng 0 vẫn bị tính là chiều học; bổ sung `power_scale > 0` vào learned mask. Chiều constant không đóng góp penalty/objective dành cho learned control | RED 19 failed/2 passed → nhóm GREEN 83 passed CPU; Clore 40 passed gồm tổ hợp CPU/CUDA |
| Default pytest collection | Quét vào test lưu trữ gây lỗi import/collection; đặt testpaths cho ba cây test hiện hành. Test lưu trữ vẫn gọi trực tiếp được | `DEFAULT_COLLECTION_BEFORE.log`, inventory sau sửa |
| V101 energy test | Kiểm tra substring không chứng minh hành vi; thay bằng chạy kernel và oracle năng lượng | `GREEN_ENERGY_BEHAVIOR_CPU.log`: 10 passed |
| V389 ACK coalescing test | Fixture gộp PID làm sai bài toán cần kiểm tra; giữ PID 17/23 và đo RF exposure thực | RED 1 failed/1 passed → GREEN 16 passed |
| V149 DS reference | Oracle không phản ánh underflow FP32; dùng reference Decimal độ chính xác cao rồi đối chiếu FP32 | GREEN 8 passed |
| V122/V134 DS tests | Test sum dùng default MAX; test uncapped lại dùng cap mặc định | Sum được chọn tường minh; uncapped dùng None, default cap 0,8 được kiểm riêng. GREEN 2 và 9 passed |
| V135 alive fixture | Ghi sai chỉ số alive; fixture đúng index 9, dead phải SILENT | GREEN 3 passed, 1 skipped |
| V103 DS stability | Oracle không ổn định ở lượng evidence lớn | FP64 reference ổn định; GREEN 6 passed |
| DS callers V178/V363/V89 | Caller tạo log mass float32 trong khi kernel nhận float64 | Đổi đúng dtype tại caller; test ABI. RED 10 failed |
| V363 reward audit | Sau sửa dtype vẫn còn lệch scope reward; oracle chưa phản ánh gating blackout/C3 và GCS hiện hành | Sửa scope/mask độc lập; profile ghi rõ fixed-trajectory post-hoc comparison. GREEN cuối 11 passed |
| V374 RF audit | Slice backoff đi vào vùng metadata ACK/PID | Chỉ lấy n_radio phần tử; RED 5 failed/12 passed → GREEN 17 passed |
| V372 energy audit | Sai tên ACK TX và đếm trùng alias, thiếu các cột ledger mới | Dùng schema hiện hành, kiểm tổng vật lý độc lập và battery debit. RED 7 failed/7 passed → GREEN 20 passed |
| Replay memory oracle | Ước lượng cũ 41.376 byte thấp hơn layout thật 4.120 byte | Ghi đúng 45.496 byte trong `REPLAY_ESTIMATOR_ORACLE.json` |
| Wrapper BN V397 | Output cũ có thể bị ghi đè khi tái chạy cùng tên; chặn trước khi vào training | `RED_TRIAL_OUTPUT_GUARDS_CPU.log`: 1 failed/1 passed → `GREEN_TRIAL_OUTPUT_GUARDS_CPU.log`: 2 passed |

Các sửa oracle/audit không được mô tả thành thuật toán học đã tốt hơn. Lỗi RF zero-range không giải thích baseline saturation ở thí nghiệm chuẩn có power range dương. Nó là lỗi riêng đã tái hiện và sửa đúng phạm vi.

Tên file log không thay thế kết quả: `GREEN_DS_CALLER_ABI_CPU.log` thực tế còn **1 failed, 10 passed**. Log đó được giữ nguyên; sau khi tìm tiếp lỗi reward scope mới có `GREEN_DS_CALLER_AND_REWARD_SCOPE_CPU.log` với **11 passed**. Không xóa lượt thất bại trung gian.

## 8. Những phần chưa sửa hoặc chưa được chứng minh

Inventory toàn kho đầu tiên: **292 failed, 3.543 passed, 227 skipped**, thêm 265 subtests passed. Sau các sửa, chạy lại chính các node thất bại ban đầu: **264 failed, 32 passed**. Đây không phải chạy lại trọn bộ lần hai; không cộng hai số passed để tạo một tổng test thành công mới. Số failure element có thể khác số testcase identity do subtest.

Gate liên quan: **491 passed, 22 skipped**. Causal contracts mới: **10 passed**. Output guard contracts: **2 passed**. Clore: **56 lượt test passed** trong ba file log, gồm 21 trường hợp CPU và 35 trường hợp CUDA, không gọi tất cả 56 là test CUDA. Những lần chạy này có phần trùng nội dung với gate CPU, nên không cộng thành số lượng test độc nhất.

Phân nhóm 264 failure còn lại chỉ là loại lỗi quan sát được:

| Nhóm | Failure elements | Trạng thái |
|---|---:|---|
| Hành vi hoặc loại khác cần phân xử | 54 | Đã tái hiện; chưa đủ bằng chứng xác định oracle hay implementation đúng |
| Frozen source guard lịch sử | 50 | Không tự sửa hash kỳ vọng để biến thành PASS |
| Cần CUDA trên lượt CPU | 39 | Không thể coi lỗi môi trường này là đã sửa bằng gate learner CUDA |
| Hash/pin assertion | 33 | Cần đối chiếu từng lineage; chưa kết luận toàn bộ là obsolete |
| Metadata checkout upstream | 33 | Snapshot/checkout thiếu metadata mà test đòi hỏi; chưa thay đổi nguồn upstream |
| Layout/size lịch sử | 13 | Cần xác định hợp đồng phiên bản đúng |
| Kiểm tra chuỗi source | 13 | Không tự suy ra sai hành vi từ khác chuỗi |
| Thiếu evidence ngoài snapshot | 9 | Không tạo bằng chứng thay thế cho artifact chưa có |
| Khóa cấu hình cũ | 8 | Cần phân biệt kịch bản hiện hành với benchmark lịch sử |
| Kernel call ABI cũ | 7 | Các caller cũ chưa được chuyển hết sang signature mới |
| Git object lịch sử không có | 3 | Không khôi phục được từ chỉ snapshot đang có |
| Manifest/inventory contract | 2 | Kết quả tại thời điểm recheck; manifest gói phát hành được kiểm riêng |

Mỗi node, expected/actual và traceback nằm trong [REMAINING_CPU_FAILURES_V397.json](../../audit/v397_followup/REMAINING_CPU_FAILURES_V397.json) và CSV cùng tên. Không có kết luận rằng 54 case hành vi đều vô hại. Ví dụ còn có kiểm tra FOV, CCA, route expiry, timestamp, energy reserve, reward và dead communication. Cần phân xử theo MDP/hợp đồng hiện hành trước khi sửa semantics của World.

Kho có **163 record lịch sử, 142 issue ID độc nhất**; Track1 có ID chồng với bảng Domain. Đã kiểm tra tồn tại/hash của **133 đường dẫn evidence** được trỏ tới, không thiếu đường dẫn nào. Tồn tại file không chứng minh kết luận lịch sử đúng. Bảng [AUDIT_RECORDS_163_RECHECK_V397.json](../../audit/v397_followup/AUDIT_RECORDS_163_RECHECK_V397.json) giữ nguyên record gốc, ghi test hiện tại khớp tên khi có, và không đóng hàng loạt những ID chưa có bằng chứng một-một.

Các điểm khoa học còn mở: true Q bias; multi-seed; hội tụ lâu dài; lựa chọn λ theo return/coverage/energy; toàn bộ mode-aware critic BN; tính đủ của observation/state; parity và hiệu năng toàn CUDA World. Khống chế saturation không tự giải quyết các điểm này.

## 9. CUDA World và môi trường chạy

Learner MATD3 đã thực sự chạy trên RTX 3060, không chỉ kiểm `cuda.is_available()`. Các lượt online CUDA dùng **CPU World + CUDA learner, có transfer tường minh**. CPU host của Clore là Celeron G3900 thiếu AVX/AVX2/FMA/F16C; đường CPU World dùng guard thử nghiệm và cache riêng đã ghi hash. Không gán kết quả đó cho full GPU World.

Điều tra full CUDA World dùng bản noinline-all V396 cô lập, không chép các thử nghiệm compiler vào production. Lượt 600 giây đầu đã hoàn tất NVRTC build kernel MAC trong khoảng 113,25 giây, nhưng vẫn kẹt ở `load_cuda`/driver JIT; 0 bước mô phỏng. Source CUDA khoảng 1,07 MB sinh PTX 57,65 MB. Tên lượt có chữ WARM chỉ có nghĩa cho phép cache; cache thực tế có thêm thư mục `1.18.0`, nên lượt đầu có cache miss và không được gọi là phép đo warm cache thuần túy.

Lượt `forward-only` toàn cục được dừng có lý do: kernel MAC đã có `module_options={enable_backward: False}` từ trước, hash/PTX của nó không thay đổi. Cờ này chỉ đổi các module khác, không kiểm tra được lời giải cho nút thắt MAC. Receipt giữ cả exit code do dừng chủ động và lý do.

Trạng thái cuối các thử nghiệm compiler được ghi trong [GPU_WORLD_STATUS_V397.md](GPU_WORLD_STATUS_V397.md), kèm raw log/receipt. Không coi build xong là World chạy xong; không coi 8 bước smoke, nếu có, là parity hay hội tụ. Hướng dẫn NVIDIA phân biệt compile, cache và driver JIT; những lựa chọn compiler cần được đo riêng. [S14]

Clore đã có môi trường đúng profile và `pip check` sạch: torch 2.7.1+cu126, numpy 2.2.6, Warp 1.18.0, driver 580.196.07. File phù hợp là `requirements/clore-cu126.txt`; `requirements.txt` gốc còn là profile Vast/cu118. Không cài đè môi trường đang chạy đúng bằng profile khác.

## 10. Sử dụng bản sửa và tái chạy

Mặc định production vẫn `pre_tanh_l2_weight=0` và `actor_feature_norm=False`. Muốn thử ứng viên đã đo phải đặt cờ rõ ràng. Không khẳng định λ=100 là cấu hình khuyến nghị cuối cho huấn luyện nhiệm vụ dài.

Tại thư mục gốc source, với Python trong môi trường đã cài requirements CPU hoặc Clore phù hợp:

```bash
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH=.:research/zhang_xue/src
python -m pytest -q tests/test_v397_zero_range_rf.py tests/test_v397_actor_batch_norm_trial.py tests/test_v397_ds_caller_precision.py tests/test_v397_causal_trials.py tests/test_v397_trial_output_guards.py
```

Lượt đối chứng CPU không BN, output mới để giữ evidence cũ:

```bash
python audit/v397_followup/measure_causal_v397.py \
  --mode offline --device cpu \
  --dataset audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz \
  --data-origin real_neighbor82_cpu_warp_seed44_random_actions \
  --seed 44 --batch 128 --updates 1000 --every 100 --weight 100 \
  --out reproduced/cpu_l2_100.json
```

Để so baseline, dùng output khác và `--weight 0`. Để kiểm SafeTanh, thêm `--torchrl-safe-tanh`; counterfactual dùng `--counterfactual`, hai structural flag loại trừ nhau. Thử GPU trên máy Clore hiện có bằng `--device cuda:0`; stress đã đo dùng 10.000 update và every 1.000. Chạy từng lệnh một và kiểm exit code trước khi sang lượt tiếp.

BN được bật qua wrapper riêng:

```bash
python audit/v397_followup/measure_batch_norm_v397.py \
  --mode offline --device cpu \
  --dataset audit/v396_matd3_followup/fixtures/neighbor82_seed44_64x8.npz \
  --seed 44 --batch 128 --updates 1000 --every 100 --weight 100 \
  --bn-placement hidden --out reproduced/cpu_bn_l2_100.json
```

Các wrapper tạo thư mục output; từ chối ghi đè file kết quả đã tồn tại. Trial BN/SafeTanh không hỗ trợ production checkpoint. Để train/save production với penalty, dùng cấu hình checkpoint-aware của `CanonicalMATD3FP32`; giữ nguyên kiến trúc baseline và ghi effective config cùng checkpoint.

Bước cần làm trước khi chọn ứng viên dài hạn: chạy nhiều seed huấn luyện, thống nhất reward/scale, đo bias Q bằng rollout cùng trạng thái, theo dõi mỗi chiều action và return/coverage/energy. Nếu muốn thử MA-BN đầy đủ, phải tách các lần gọi critic và kiểm statistics của từng mode, không chỉ thêm BN vào mọi layer. Những bước này là công việc còn mở, không được ghi là đã hoàn thành trong V397.

## 11. Đối chiếu lịch sử và công cụ nghiên cứu

Đã đọc lại báo cáo V255 hidden BN và V296 longrun. V255 có saturation khác nhau giữa hai seed; V296 vẫn saturation cao sau nhiều update. Hai bản có kiến trúc/kịch bản khác hiện tại và một số artifact nằm ngoài snapshot; các số lịch sử được giữ riêng, không trộn vào bảng kết quả V397.

Sandbox/Clore dùng cho thực thi; GitHub và Context7 dùng đối chiếu source/version; alphaXiv và các công cụ tìm kiếm Exa, websearch, Octen, Parallel, Consensus, Tavily, SciSpace, Firecrawl, Undermind dùng tìm/đọc nguồn. Superpowers systematic-debugging/TDD/verification hướng dẫn RED→GREEN; NVIDIA hỗ trợ điều tra compiler; EGM dùng cho review độc lập cuối. Liner bị chặn bởi yêu cầu gói dịch vụ trong phiên, nên không có kết quả từ công cụ đó được dùng làm chứng cứ. Không dùng số lượng plugin hay số paper làm tiêu chuẩn kết luận; kết luận dựa trên source ghim phiên bản và log chạy thật.

## 12. Nguồn chính

- **S1 — MADDPG paper:** Lowe et al., [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275).
- **S2 — OpenAI MADDPG source:** [trainer ở commit 3ceefa0ada3ff31d633dd0bde8ff95213ce99be3](https://github.com/openai/maddpg/blob/3ceefa0ada3ff31d633dd0bde8ff95213ce99be3/maddpg/trainer/maddpg.py). Bản sao MIT và license trong `research_sources/openai_maddpg`.
- **S3 — MATD3 paper v2:** Ackermann et al., [Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics](https://arxiv.org/abs/1910.01465v2).
- **S4 — Source của tác giả MATD3:** [trainer ở commit fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1](https://github.com/JohannesAck/MATD3implementation/blob/fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1/matd3/matd3/trainer/matd3.py). Không tìm thấy license trong repo tại lượt kiểm tra, nên gói chỉ giữ liên kết/nhận xét, không chép toàn bộ source đó.
- **S5 — TD3:** Fujimoto et al., [Addressing Function Approximation Error in Actor-Critic Methods, ICML 2018](https://proceedings.mlr.press/v80/fujimoto18a.html).
- **S6 — BenchMARL:** [MADDPG](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/maddpg.py), [configuration](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/conf/algorithm/maddpg.yaml), [MLP](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/models/mlp.py). MIT source/license được giữ trong gói.
- **S7 — TorchRL v0.10.1:** [DDPG loss](https://github.com/pytorch/rl/blob/v0.10.1/torchrl/objectives/ddpg.py), [TanhDelta](https://github.com/pytorch/rl/blob/v0.10.1/torchrl/modules/distributions/continuous.py), [SafeTanh utility](https://github.com/pytorch/rl/blob/v0.10.1/torchrl/modules/distributions/utils.py). Class transform thử nghiệm được trích đúng source có license MIT.
- **S8 — DDPG:** Lillicrap et al., [Continuous Control with Deep Reinforcement Learning](https://arxiv.org/abs/1509.02971).
- **S9 — PNorm:** Bjorck et al., [Is High Variance Unavoidable in RL? A Case Study in Continuous Control](https://arxiv.org/abs/2110.11222), [repo tác giả](https://github.com/nilsjohanbjorck/Is-high-variance-unavoidable-in-RL-).
- **S10 — Mode-aware BN:** [arXiv:2509.23750](https://arxiv.org/abs/2509.23750), [repo tác giả](https://github.com/monster476/ma-bn). Nội dung primary paper được đọc qua alphaXiv; không gán trial actor-only cho toàn bộ phương pháp paper.
- **S11 — BCQ:** Fujimoto et al., [Off-Policy Deep Reinforcement Learning without Exploration](https://proceedings.mlr.press/v97/fujimoto19a.html).
- **S12 — TD3+BC:** Fujimoto and Gu, [A Minimalist Approach to Offline Reinforcement Learning](https://arxiv.org/abs/2106.06860).
- **S13 — BN semantics:** [PyTorch 2.7 BatchNorm1d](https://docs.pytorch.org/docs/2.7/generated/torch.nn.BatchNorm1d.html), [SB3 TD3 target running-stat copy](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/td3/td3.html).
- **S14 — Warp 1.18:** [Reducing Compilation and Startup Time](https://nvidia.github.io/warp/v1.18/user_guide/execution_and_performance/reducing_compilation_and_startup_time.html).

Các paper giải thích cơ chế và gợi ý giả thuyết. Bằng chứng một cách sửa có hiệu quả trong dự án này nằm ở các JSON/log đi kèm, không nằm ở việc paper báo kết quả tốt trên môi trường khác.
