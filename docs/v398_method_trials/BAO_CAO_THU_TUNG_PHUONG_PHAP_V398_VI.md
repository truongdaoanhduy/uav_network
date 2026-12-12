# V398 — nguyên nhân và kết quả thử từng phương pháp chống bão hòa

Ngày 12/12/2026, Asia/Ho_Chi_Minh. Báo cáo tiếp nối [V397](../v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md). Các số ở hai đợt có lịch minibatch khác nhau; mỗi bảng chỉ so với baseline của chính đợt đó.

## 1. Kết luận cần giữ riêng

**Dữ liệu đã kiểm tra không nổ biên độ hoặc chứa NaN/Inf. Cơ chế bão hòa quan sát được là actor tiếp tục nhận gradient từ critic đẩy ra biên trong khi đặc trưng/head không có cận phù hợp.** Dữ liệu có DC bias, scale reward lớn, optimizer, nhánh discrete dùng chung trunk và mapping hành động đều có thể ảnh hưởng tốc độ/biểu hiện. Chưa có bằng chứng để gán toàn bộ vấn đề cho một yếu tố duy nhất hoặc chứng minh critic thật sự overestimate return.

**Giảm tỷ lệ action sát ±1 không đồng nghĩa sửa policy.** Ví dụ online Canonical + SOP đạt sat99 bằng 0 nhưng return và coverage ở lượt seed 44 thấp hơn baseline. Do đó không chọn phương pháp chỉ vì một cột saturation đẹp.

**Cận head Fast tính cả bias là một sửa đổi có cơ sở hình học rõ ràng.** Nó chặn logit deterministic continuous khi feature norm ≤1, không phải bảo đảm gradient toàn mạng hoặc tối ưu nhiệm vụ. Kết quả dài và online được giữ nguyên trong [bảng đầy đủ](RESULT_TABLES_V398.md), kể cả khi phương pháp không giúp return.

## 2. Protocol và bằng chứng có thể tái lập

Đã chạy lần lượt 25 cấu hình Canonical và 9 cấu hình Fast trên CPU, mỗi cấu hình 1000 critic updates. Chỉ sau CPU mới dùng RTX 3060 của Clore hiện có. Mỗi job có log/result/receipt độc lập; không thuê GPU mới. Thử nghiệm duy nhất tại một thời điểm, mỗi thí nghiệm dùng cùng 8 môi trường khi cần thu rollout. Bộ thực thi có file lock chống hai trial chạy đồng thời trên cùng host.

Tổng cộng V398 có **47 lượt learner đã hoàn tất**: 34 lượt replay CPU, 6 lượt stress replay CUDA tới 10000 critic updates, 4 lượt World online CPU và 3 lượt World online CUDA learner/CPU World. Ba lượt cuối gồm hai lần Fast baseline cùng seed và một lần có cận; không phải ba training seed độc lập. Gói còn giữ 36 lượt learner V397, với lịch minibatch riêng của V397.

Replay 512 transition thật từ Warp World: `(64,8,6,90)`, SHA256 `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`. Seed learner 44, minibatch 128. Với 1000 updates, SHA lịch lấy mẫu V398 là `dae5188fcfb31652b1194b2adf722549be061daed93932d66760d5e2b5ce07bc`. Lịch được sinh bằng generator riêng, không phụ thuộc thay đổi kiến trúc. Warmup vẫn thay đổi số lần actor/Gumbel/noise được dùng; không tuyên bố đồng nhất mọi random draw giữa các phương pháp.

Normalizer offline fit một lần theo đúng thứ tự thời gian rồi đóng băng. Return scaler không lấy mean reward ra trừ và không cập nhật discounted return trên minibatch xáo trộn. Raw observation vẫn dùng để lấy alive/route masks. Normalizer online cập nhật từ World ở mỗi bước, nên scale khác offline là hành vi dự kiến.

Các trường quan trọng trong JSON gồm số critic/actor updates, sat95/sat99 từng kênh, raw logits, norm đặc trưng/head, bias, entropy route, Q policy/replay gap, Jacobian của mapping thực thi và gradient trên backward actor thật tại mốc offline. Tất cả đều là strict FP32. Telemetry có đồng bộ host; không gán nhãn zero-sync.

Counter actor trong adapter đếm lần gọi optimizer; một batch hoàn toàn invalid vẫn phải giữ nguyên parameters/moments theo hợp đồng zero-drift. Các lượt replay đã báo có mẫu active/valid, nên số counter phản ánh số lần cập nhật theo lịch actor trong những đối chứng này.

Entropy route ở đây tính từ masked softmax logits, không phải entropy của deterministic argmax lúc eval. Jacobian dùng autograd của forward mapping, với quy ước PyTorch tại điểm không khả vi. FP32 và seed cố định không tự bảo đảm mọi lần chạy GPU dài trùng từng bit; SHA dữ liệu/lịch mẫu xác nhận cùng đầu vào, không thay thế đánh giá nhiều training seed.

Jacobian được đo đến vector continuous do adapter chuyển cho critic/environment, trong đơn vị của vector action đó. Nó không bao gồm đạo hàm của toàn bộ codec/physics World, return theo công suất RF vật lý, hay actor theo observation.

Saturation offline đo trên tất cả observation của replay; online đo trên minibatch training hiện tại. Return/coverage online là 4 eval worlds của **một** training seed. Peak trên biểu đồ là peak tại mốc lấy mẫu, không phải max của mọi update chưa đo.

## 3. Kiểm tra nguyên nhân gốc

### 3.1. Dữ liệu hữu hạn và DC bias

Đúng replay của phiên này có obs range −1,81338 đến +1,683959, mean 0,5268456, std 0,5331273; 24 chiều hằng +1. Reward range −200,1466 đến +1312,2681, std 169,1846. Các khoảng này khác con số trong nhận định người dùng gửi. Có 504/504 cặp nối transition khớp chính xác, 0 route sai mask, 0 vi phạm XY ngoài tolerance FP32. [Bằng chứng audit dữ liệu](../../audit/v397_followup/evidence/REAL_REPLAY_INPUT_AUDIT.json), [ngữ nghĩa transition](../../audit/v397_followup/evidence/REAL_REPLAY_SEMANTIC_AUDIT.json).

Centering riêng đưa sat99 V398 từ 85,6038% xuống 71,6878%; ObsNorm riêng xuống 53,7679%. Hai đối chứng này cho thấy scale/offset có ảnh hưởng nhưng không phải nguyên nhân duy nhất. Đặc trưng hằng có ý nghĩa padding/mask; không xóa hoặc đổi chúng trong World chỉ để làm đẹp phân phối.

Replay 8192 transition ở V397 cũng không loại hiện tượng: baseline 97,7554%, trong khi penalty đủ mạnh đưa về 0% ở budget đã thử. Đây là hai quần thể khác nhau; không suy ra dữ liệu nhiều hơn làm RL xấu đi. Độ phủ hành vi, partial observability, reward tradeoff và chất lượng critic vẫn là các câu hỏi riêng.

### 3.2. Áp lực gradient và norm tăng

V397 đã đo chain rule trên backward thật. Tại update 1000, 62,1745% giá trị active có gradient Q hướng ra xa 0 (67,9004% nếu chỉ tính gradient có abs >1e−10); feature norm tăng 2,2727→28,4615, max raw logit lên 10,4991. [Raw gradient evidence](../../audit/v397_followup/evidence/CPU_CAUSAL_BASELINE_GRADIENT_1000.json).

Đóng băng critic ngẫu nhiên bằng critic LR=0 vẫn cho 61,7025% saturation. Nó loại giả thuyết rằng critic phải học Q lớn mới gây bão hòa. Không gọi đây là phép tái lập đúng từng con số V229 hoặc điều kiện reward=0 trong nhận định được gửi: đối chứng V397 có cấu hình riêng được ghi trong raw JSON.

V398 baseline có feature norm 32,1421, max raw logit 16,9403 và sat99 85,6038%. L2 0,001 còn 70,7031%; deadzone weight 0,01 còn 70,4102%. Như vậy hệ số nhẹ đã thử không đủ cân bằng gradient Q. Không đồng nhất penalty lên logit với weight decay hoặc với penalty lên toàn bộ distribution parameters của source MADDPG.

Source bàn giao đã có option `pre_tanh_l2_weight` từ V396, mặc định bằng 0; “không dùng penalty ở vanilla” khác với “source hoàn toàn không có penalty”. Tại update 100 của baseline CPU V398, kênh Y và RF thứ nhất đều 100% sat99 còn RF thứ hai 0%. Tại update 1000, bốn tỷ lệ là 66,5039%, 77,4089%, 100% và 98,5026%. Vì vậy không khẳng định hai RF luôn bão hòa đầu tiên trong mọi lượt. [Raw baseline](../../audit/v398_method_trials/evidence/CPU_CANONICAL_BASELINE_1000.json).

Adam có bước `-lr*m_hat/(sqrt(v_hat)+eps)`. Độ bất biến theo scale chỉ gần đúng, phụ thuộc lịch sử moment, epsilon và clipping. Riêng eps=1e−4/1e−3 còn lần lượt 74,3896%/64,5101%; không tái lập mức 8,5% của cấu hình lịch sử được trích trong yêu cầu. Chưa thực hiện một nghiên cứu optimizer có chuẩn hóa hiệu quả bước học để tuyên bố Adam là nguyên nhân duy nhất. [Công thức chính thức PyTorch 2.7](https://docs.pytorch.org/docs/2.7/generated/torch.optim.Adam.html).

### 3.3. Reward, critic, nhánh discrete và scenario

Return normalization riêng còn 62,7767%; ObsNorm + return normalization còn 51,5788%. Reward scale ảnh hưởng mạnh nhưng không đủ chữa. C51 support hữu hạn chặn giá trị expectation Q, **không chặn đạo hàm Q theo action**; phản ví dụ hai atom có gradient 10000 được kiểm trong test.

Tách trunk riêng vẫn còn 73,2585%. Nó loại ảnh hưởng trực tiếp giữa hai trunk sau khi tách, nhưng không đủ đưa toàn actor về chế độ không bão hòa. Khởi tạo các trunk bằng bản sao giống nhau giữ policy ban đầu trùng chính xác. Kết quả không xác nhận các tỷ lệ gradient 0,48–0,54 hoặc tăng +65% trong đoạn nhận định nếu chưa đo lại đúng phép phân rã đó.

Q(policy) − Q(replay action) chỉ là hai dự báo của cùng critic, không phải Q − true return. Muốn kết luận overestimation cần restore cùng trạng thái đầy đủ World, rollout cùng policy/mục tiêu, discounted return và tail bootstrap phù hợp. Các số Q gap trong gói được ghi `true_q_bias_measured=false`.

Phạt năng lượng/khám phá có scale khác nhau có thể làm policy thích công suất lớn, nhưng action ở biên có thể là nghiệm hợp lệ của nhiệm vụ. Chưa đo counterfactual return theo từng RF action từ cùng trạng thái, nên không gọi reward scenario sai chỉ từ dấu gradient critic. Hai cờ unsafe geometry/coverage online vẫn phải đánh giá riêng.

## 4. Kết quả thử riêng trên Canonical

Nguồn cho mọi hàng là [CSV](../../audit/v398_method_trials/EXPERIMENTS_V398.csv) và [bảng mở từng raw JSON](RESULT_TABLES_V398.md). Cùng replay/seed/lịch minibatch V398, 1000 critic updates; 500 actor updates nếu không warmup.

| Phương pháp | sat99 cuối (%) | Cách đọc kết quả |
|---|---:|---|
| Baseline | 85,6038 | Bão hòa rõ |
| L2 0,001 | 70,7031 | Chưa đủ |
| Deadzone 0,01 ngoài abs(z)=2 | 70,4102 | Chưa đủ |
| Centering | 71,6878 | DC bias không phải nguyên nhân duy nhất |
| ObsNorm | 53,7679 | Giảm, chưa hết |
| ReturnNorm | 62,7767 | Giảm, chưa hết |
| ObsNorm + ReturnNorm | 51,5788 | Vẫn còn |
| LayerNorm | 27,0264 | Giảm đáng kể, chưa hết |
| SiLU / ELU | 57,6579 / 70,6950 | Đổi activation riêng chưa đủ |
| LayerNorm + SiLU | 24,6419 | Chưa hết |
| Head nhỏ | 60,7178 | Có lúc tại mốc đo lên 100% |
| Critic warmup 200 / 500 | 61,5153 / 60,6934 | Chỉ còn 400 / 250 actor updates |
| Actor LR=1e−4 | 44,1406 | Chậm hơn, vẫn còn |
| Adam eps=1e−4 / 1e−3 | 74,3896 / 64,5101 | Không xác nhận lời hứa chữa bằng eps |
| Tách continuous/discrete trunk | 73,2585 | Chưa đủ |
| SOP output normalization | 0 | Có hiệu quả với metric ở lượt này; không có cận từng chiều |
| Soft nested tanh c=2,5 | 0 | Không thể vượt 0,99 theo thiết kế; raw logit vẫn lên 15,9205 |
| Soft nested tanh c=3 | 54,2887 | Vẫn bão hòa |
| Inverting gradients | 40,0960 sát biên | Không có tanh; không gọi con số này là tanh saturation |
| Radial tanh XY | 52,4007 | RF vẫn tanh; radial gradient vẫn có thể nhỏ |
| Fix C được đề xuất | 47,0052 | 480 actor updates; chưa đủ |
| Tổ hợp Tier 1 | 2,3763 | 400 actor updates; cải thiện nhưng chưa hết |

Fix C = L2 0,001 + ObsNorm + LayerNorm + head nhỏ + warmup 40. Tier 1 = ObsNorm + ReturnNorm + LayerNorm + SiLU + head nhỏ + warmup 200 + LR1e−4 + eps1e−4 + tách trunk. Đây là thử tổ hợp sau các đối chứng riêng, không gán hiệu quả cho một thành phần chưa được tách.

## 5. FastMATD3SimbaV2 và cận head

Trong 9 lượt CPU 1000 updates, tất cả có sat99=0. Vì baseline cũng bằng 0, **không thể dùng budget ngắn này để tuyên bố một sửa đổi hơn baseline về sat99**. Baseline head norm cuối 5,0460; weight decay 0,001/0,01 cho 5,0444/5,0396, gần như không khác. Head nhỏ cho 4,0616; tổ hợp small head + warmup200 + cận bias-aware cho 3,5293 nhưng ít hơn 100 actor updates.

Row norm cap 2,5 vẫn có max `||w||+|b|=2,5897`. Bản có bias giữ cận 2,5. Với `z_k=w_k^T h+b_k`, `||h||≤1`:

\[
|z_k|\le ||w_k||_2+|b_k|\le 2.5.
\]

Phép chiếu nhân cả w và b bởi `min(1,2.5/(||w||+|b|))`, chỉ trên bốn hàng continuous. Điều này cho `|tanh(z)|≤0,986614` và đạo hàm tanh theo z ít nhất khoảng 0,026592, trong sai số FP32. Khác với nested tanh, ở đây raw z thật bị giới hạn. Tuy nhiên optimizer bị ràng buộc, tập policy biểu diễn được thay đổi, noise thêm sau actor có thể bị clip và phép chiếu XY vẫn có hướng phẳng. Không có bảo đảm gradient Q hoặc gradient toàn actor luôn khác 0.

Projection và decay tôn trọng mask all-invalid, giữ nguyên bitwise parameters khi không có mẫu học. Bản weight decay là decoupled AdamW-style trên head, giữ optimizer zero-drift; không đổi toàn optimizer sang AdamW thiếu mask. Cận head ở harness là thay đổi opt-in, không sửa ngầm baseline.

Đường dài GPU và đánh giá online: xem [bảng đầy đủ](RESULT_TABLES_V398.md). Canonical baseline GPU ở 10000 critic / 5000 actor updates còn sat99=82,3975%, max raw logit 60,5990, feature norm trung bình 41,9322; 63,7126% hàng Jacobian mapping có norm <1e−6. Q gap 847,9248 vẫn không phải nhãn overestimation. Các lượt dài khác phải được đọc cùng baseline GPU mới này, không thay bằng số CPU.

### Stress Fast baseline trên GPU: unit feature norm vẫn chưa đủ

Sau 10000 critic / 5000 actor updates, Fast baseline có sat99=51,4648%, sat95=65,6169%, max raw logit 8,0475 và head norm 15,3191. Feature norm vẫn 1,0. Hai RF lần lượt 85,9701% và 84,3425% sat99, hai kênh chuyển động 17,0898% và 18,4570%. Khoảng 0,09766% hàng mapping Jacobian nhỏ hơn 1e−6. Đây là bằng chứng head growth có thể đưa actor trở lại saturation dù trunk hyperspherical. Không dùng 0% ở 1000 updates để tuyên bố Fast đã giải quyết lâu dài.

### Stress giới hạn weight nhưng bỏ bias: giảm mạnh, cận logit vẫn bị vượt

Giới hạn từng hàng weight ở 2,5 giữ tổng Frobenius norm continuous head bằng 5,0. Tuy vậy sau 10000 critic / 5000 actor updates, bias lớn nhất là 0,3282; cận `max(||w||+|b|)` lên 2,8282 và raw logit đạt 2,6714. Kết quả sat99=0,008138%, sat95=6,4209%. Đây là một giá trị trong 12288 action components đo trên replay vượt 0,99, không phải 0,008138% số episode. Mean mapping Jacobian row norm là 0,38159, min 0,018949; không có hàng <1e−6 tại mốc cuối. Phương pháp giảm saturation rất mạnh so với Fast baseline nhưng không cho bảo đảm logit ≤2,5 như đề xuất bỏ bias. [Raw kết quả](../../audit/v398_method_trials/evidence/GPU_FAST_HEAD_ROW25_10000.json).

### Stress head decay 0,01: không đủ giữ head trong miền không bão hòa

Sau 10000 critic / 5000 actor updates, head decay 0,01 có sat99=47,2412%, sat95=63,2080%, max raw logit 7,6530 và head norm 14,6670. Baseline tương ứng là 51,4648%, 65,6169%, 8,0475 và 15,3191. Hiệu quả trong lượt này nhỏ và chưa giải quyết saturation. Hai RF còn 74,5443% và 77,2461% sat99. Kết quả không chứng minh mọi hệ số weight decay đều thất bại, nhưng bác bỏ việc dùng hệ số 0,01 đã đề xuất như một bảo đảm đủ mạnh trong setup này. [Raw kết quả](../../audit/v398_method_trials/evidence/GPU_FAST_HEAD_WD01_10000.json).

### Stress cận có bias: giữ được cận logit qua 10000 updates đã thử

Chiếu cả weight và bias với bán kính 2,5 cho sat99=0% tại tất cả các mốc đã ghi đến 10000 critic / 5000 actor updates. Cuối lượt, sat95=2,90527%, raw logit lớn nhất 2,40474, head norm 4,79213 và max `||w||+|b|` là 2,50000024 (sai số FP32). Peak raw logit tại các mốc là 2,41168. Mean mapping Jacobian row norm cuối là 0,400086, min 0,032083; không có hàng <1e−6. Feature norm vẫn 1,0. [Raw kết quả](../../audit/v398_method_trials/evidence/GPU_FAST_HEAD_BOUND25_10000.json).

Đây là ứng viên có bằng chứng rõ nhất trong nhóm head remedies đã thử cho mục tiêu khống chế **tanh saturation ở ngưỡng 0,99**, vì tác động lên raw logit thật và đáp ứng cận có điều kiện đã nêu. Không gọi sat95=2,90527% là 0%; không suy ra return tốt hơn, cả Jacobian có hạng đầy đủ, hoặc gradient Q luôn hữu ích. Phần penalty L2 100 đã thử ở V397 cũng giữ sat99=0 trên stress riêng của đợt đó, nhưng không cùng baseline/lịch mẫu V398 và thay đổi actor objective.

### Stress Canonical trên GPU: SOP có thể tái xuất hiện saturation

SOP ở 10000 critic / 5000 actor updates có sat99=0,03255%, sat95=2,98665%, sampled peak sat99=0,92773% tại update 6000, max raw logit 6,2512. Baseline cùng GPU/budget có sat99=82,3975%. Đây là cải thiện lớn về metric, nhưng bác bỏ bảo đảm “SOP luôn 0% từng chiều”. Mean mapping Jacobian row norm cuối là 0,25369, không có hàng <1e−6 tại mốc cuối; hướng scaling chung vẫn là null direction theo công thức. Cả hai dùng lịch minibatch 10000 có SHA256 `65fb8f9e5b2a6694eea76e2d10454e80324a2f2a7d480f0e8e1a632f7d0bae5a`.

## 6. Online: sự khác nhau giữa sửa saturation và sửa nhiệm vụ

CPU Canonical baseline ở 1000 critic updates có sat99=87,5%, return −27795,996 và coverage 0,3333. SOP có sat99=0%, return −29182,439 và coverage 0,1667. Raw logit SOP vẫn lên 9,0414; mean feature norm 34,2206; route entropy 0,00736. Jacobian hàng trung bình của mapping là 0,06513, dù `1-action²` trung bình là 0,42889. Dùng riêng số thứ hai sẽ đánh giá quá cao độ nhạy của toàn mapping.

Fast baseline CPU có sat99=0%, return −14141,988 và coverage 0,6167 trong lượt này; head norm vẫn tăng tới 3,7650. Không gán mức return này cho cận head khi baseline chưa bật cận. Bảng online giữ riêng các lượt baseline/cận và CPU/CUDA; không dùng một seed để tuyên bố hơn về thống kê.

Fast có cận bias-aware trên CPU cho toàn bộ trajectory đã ghi và mọi eval metric không liên quan thời gian **trùng chính xác baseline**. Max `||w||+|b|` của baseline tại các mốc đo chỉ là 2,01024, thấp hơn radius 2,5. Không thấy lợi ích hoặc khác biệt do cận trong các số đã ghi của lượt ngắn này; lợi ích khống chế saturation dài hạn phải xem stress riêng. Harness không ghi bộ đếm kích hoạt projection ở mọi optimizer step, nên không dùng các mốc rời rạc để khẳng định tuyệt đối rằng projection chưa từng tác động giữa hai mốc. [Kiểm tra hai JSON](../../audit/v398_method_trials/CPU_ONLINE_BOUND_IDENTITY_CHECK.json).

Trên CUDA learner + CPU World, Fast baseline có sat99=0%, return −6891,318, coverage 0,55 và energy 351899,625 J. Bản có cận cũng sat99=0% nhưng return −17998,078, coverage 0,30 và energy 230062,891 J. Sat95 lần lượt 0,74870% và 0,48828%; max raw logit 2,06875 và 2,11542. **Kết quả online này không hỗ trợ tuyên bố bản có cận cho policy tốt hơn.** Max `||w||+|b|` ở các mốc của hai lượt dưới radius 2,5, và đã có sai khác số học nhỏ tại mốc 200, khi cận ở các mốc còn quanh 1,0. Không gán chênh lệch return lớn này hoàn toàn cho projection hay cho một nguyên nhân GPU chưa được chứng minh.

Do khác biệt này, thêm một lượt lặp baseline cùng seed 44, sau khi bản có cận đã hoàn tất. Lượt lặp cho sat99=0%, sat95=8,46354%, return −17828,039, coverage 0,18333 và energy 257430,313 J. Method, learner config, World config, source hashes, phiên bản runtime và CLI trừ output path khớp chính xác với baseline đầu. Hai trajectory baseline trùng ở mốc 0/1, khác từ mốc đã ghi 200. Như vậy đường online này chưa lặp lại từng bit; nguyên nhân sâu của sai khác chưa được định vị đến kernel hay RNG cụ thể. Hai lần chạy cùng seed không đủ ước lượng phương sai huấn luyện hoặc xác lập ưu thế/nhược thế của cận. [Đối chiếu lặp lại và ba raw kết quả](../../audit/v398_method_trials/GPU_ONLINE_REPEATABILITY_V398.json).

Giữ cận head như một lựa chọn audit cho mục tiêu chặn logit. Việc chọn cấu hình huấn luyện chính cần đánh giá nhiệm vụ nhiều training seed và log kích hoạt projection từng update. So sánh CPU với CUDA cũng có đường RNG/tính toán khác; số return khác nhau giữa hai device không phải bằng chứng GPU cải thiện thuật toán.

`eval_collision_rate` trong runner là **unsafe geometry risk flag**, không phải tỷ lệ va chạm vật lý. `eval_aoi_mean` là blackout UAV age theo step, không phải AoI dữ liệu GCS. Coverage là GCS true-target coverage, energy gồm flight + radio battery debit, PDR chỉ cohort hợp lệ đã đủ TTL. Scope được ghi trong raw JSON để không đổi nghĩa metric khi báo cáo.

## 7. Những khẳng định trong đề xuất phải sửa

1. Nested tanh có đạo hàm tích hai sech²; thừa số trong tiến về 0. Không có cận dưới dương toàn cục theo raw z.
2. Cận weight norm bỏ sót bias. Phải tính `||w||*||h||+|b|`.
3. C51 support hữu hạn không tự chặn action gradient.
4. SOP chặn mean abs logit, không chặn từng chiều. Ví dụ (100,0,0,0) thành (4,0,0,0), một action vẫn >0,99. Ngoài G>1, hướng tăng đồng loạt raw z có `Jz=0`; row norm dương không bảo đảm mọi hướng gradient còn tốt.
5. Radial tanh giữ cấu trúc hướng nhưng radial derivative vẫn tiến về 0, tangential gain giảm như 1/r. Disk projection cũ vốn vẫn giữ gradient tiếp tuyến.
6. IG là surrogate backward. Port audit dùng critic tại executed/clipped action, khác repo SOP-IG cho critic thấy raw unbounded action. Không gọi đây là tái lập nguyên xi SOP-IG.
7. Adam không luôn bước đúng ±lr; warmup 500 không tương đương cùng số lần học actor với baseline.

Chi tiết công thức, test phản ví dụ và nguồn: [CLAIM_CHECK](CLAIM_CHECK_V398_VI.md). Không có bằng chứng để xác nhận câu “đã đối chiếu bởi 5 subagent độc lập” trong đoạn người dùng đưa. Báo cáo review của chính gói này, nếu có, phải là kết quả thực tế riêng.

## 8. MADDPG, MATD3, BenchMARL và paper

MATD3 mở rộng hướng MADDPG bằng các ý tưởng TD3 về hai critic, target smoothing và delayed policy updates. Chúng giảm một số nguồn sai số value, không cung cấp bảo đảm logit bị chặn. Paper MATD3 **v2** ghi rõ sửa lỗi implementation và thay hình 3/4; dùng v2 để đối chiếu. [MATD3 v2](https://arxiv.org/abs/1910.01465v2), [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html).

Source MADDPG OpenAI có `1e-3 * mean(square(act_pd.flatparam()))`. Đây là penalty lên distribution parameters, có thể gồm logits hoặc mean/logstd tùy distribution. Source MATD3 của tác giả cũng không đồng nhất với hybrid tanh actor local. [MADDPG source đã ghim commit](https://github.com/openai/maddpg/blob/3ceefa0ada3ff31d633dd0bde8ff95213ce99be3/maddpg/trainer/maddpg.py).

BenchMARL MADDPG tại commit đã kiểm tra dùng TorchRL DDPGLoss và TanhDelta/SafeTanh; không tìm thấy pre-tanh L2 trong module đó. SafeTanh giúp tránh đúng ±1 do số học nhưng không cấm |action|>0,99; V397 thử transform và vẫn saturation. [BenchMARL module](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/maddpg.py).

[SOP, ICML 2020](https://proceedings.mlr.press/v119/wang20x.html) trực tiếp nghiên cứu saturation và output normalization/IG. Trial này chỉ thêm mapping vào MATD3, giữ target actor/delay/noise của MATD3; không gọi là tái lập toàn bộ SOP/ERE. [SimbaV2](https://arxiv.org/abs/2502.15280v2) và [FastTD3](https://arxiv.org/abs/2505.22642) là nguồn đối chiếu normalization/architecture; local Linear head khác predictor HyperDense của FastTD3 chính thức. Tên thuật toán không đủ chứng minh port giống paper.

Không gán nhãn chung “Q1/A*” cho mọi nguồn: MATD3 được ghi accepted tại Deep RL Workshop NeurIPS 2019. Nguồn được chọn theo nội dung liên quan và mã có thể kiểm tra, không dùng hạng venue thay cho thử nghiệm.

## 9. BatchNorm đã thử như thế nào?

V397 có cả BN trước head và BN ở hidden layers, kiểm tra train/eval mode, running statistics và masks. Trên CPU 1000 updates, penultimate BN còn 62,8418%, hidden BN còn 65,4622%; baseline V397 là 68,8965%. GPU hidden BN riêng còn 60,1644%. Đây là kết quả riêng của V397, không so chéo với baseline V398 85,6038%.

Hidden BN + L2 100 đạt 0% ở 10000 GPU updates, nhưng **L2 100 không BN cũng đạt 0%** trong đối chứng. Feature normalization riêng đạt 0% ở 1000 nhưng lên 35,3760% ở 10000 CPU updates. BN/feature normalization không tạo cận head; affine scale và output weights vẫn có thể tăng. [Bảng và raw evidence V397](../v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md), [BatchNorm PyTorch 2.7](https://docs.pytorch.org/docs/2.7/generated/torch.nn.BatchNorm1d.html).

## 10. Phần code sửa được và phần chưa đóng

Các sửa production V397 gồm learned RF mask khi power range bằng 0, RF backoff slice không chạm ACK/PID, ledger ACK không đếm đôi, DS monitor/reference dùng đường log FP64 và test oracle theo hợp đồng hiện tại. Những thay đổi này có RED/GREEN và regression giữ trong gói, không được gán là nguyên nhân duy nhất của saturation.

V398 thêm [adapter thử nghiệm](../../audit/v398_method_trials/methods.py), [runner replay](../../audit/v398_method_trials/run_one.py), [runner World](../../audit/v398_method_trials/run_online.py), [test CPU](../../tests/test_v398_method_trials.py), [test CUDA thật](../../tests/test_v398_cuda_contracts.py), telemetry Jacobian và kiểm provenance. Kiến trúc thử từ chối checkpoint production; không phát hành checkpoint được quảng cáo là đã hội tụ. Mặc định production được giữ để so sánh khoa học.

Bộ hợp đồng mới cuối cùng có **19 passed trên CPU** và **9 passed trên tensor CUDA thật**, không có skipped trong hai lượt đó. Có cả kiểm tra baseline native/wrapped trùng trajectory, inactive mask sau khi Adam có momentum, warmup, gradient IG, giới hạn head có bias, normalization không hỏng alive/route mask và các phản ví dụ toán học. Lượt đầu khi harness chưa tồn tại có lỗi import/collection; đây là RED dựng harness, không phải lỗi production. Lượt V1 có một test đòi `grad is None` quá chặt, trong khi `torch.cat` có thể tạo tensor gradient đúng bằng 0; sửa assertion sang điều kiện không có ảnh hưởng gradient, giữ kiểm tra nhánh còn lại thật sự nhận gradient. V2 18 passed và V3 19 passed là các lượt chồng lặp, không cộng thành 37 test độc lập. [Index tất cả lượt pytest V398](../../audit/v398_method_trials/TEST_EXECUTIONS_V398.json).

Review độc lập vòng đầu đọc đủ 50 file code/config thay đổi, patch, báo cáo và bằng chứng, xác nhận các số liệu của 47 trial nhưng phát hiện **một P2 về provenance startup probe**: gói thiếu đúng phiên bản probe f18 đã chạy trong năm lượt full CUDA World. Đã lấy lại đúng byte từ cây Clore cô lập, giữ nguyên probe b191 lịch sử, bổ sung kiểm hash trước khi launcher tạo child và mở rộng verifier. [Review vòng đầu nguyên văn](INDEPENDENT_REVIEW_V398_ROUND1.md), [phân tích và bản sửa](REVIEW_FIX_V398_VI.md).

Ba test CPU riêng cho bản sửa provenance hiện **3 passed/0 skipped**. RED hợp lệ dùng launcher cũ trong thư mục tạm cô lập, có 2 failed/1 passed; launcher chính không bị rollback. Các lần thiết lập test trước đó thiếu fixture và một wrapper không ghi được receipt đều được giữ, không đổi nhãn thành PASS. Child của ba test này được giả lập; tám bước fixture không phải evidence chạy CUDA World. Số learner trial vẫn là 47. [Reviewer đã xác nhận P2 được giải quyết](INDEPENDENT_REVIEW_V398.md), không còn finding đáng kể trong phạm vi đã review. Đây là follow-up của cùng một reviewer, không tính là agent độc lập thứ hai; không chứng nhận mọi source legacy hay mọi mục tiêu khoa học đã hoàn tất.

Toàn suite ban đầu V397 còn 292 failure elements; recheck đúng tập fail ban đầu sau sửa còn 264 failure elements, 32 passed. Gate được duy trì có 491 passed/22 skipped. Đây **không phải** lần chạy toàn suite thứ hai và không phải all-green. 54 failure elements thuộc nhóm hành vi còn cần phân xử; các nhóm hash/source/manifest lịch sử cũng không được tự động gọi là vô hại. [Danh sách lỗi và phân loại V397](../v397_root_cause/BAO_CAO_NGUYEN_NHAN_V397_VI.md).

Full CUDA World chưa chạy qua được kernel compilation/load trong budget: năm thử nghiệm có log, gồm PTX/CUBIN, tối ưu và unroll. Bốn trial hết budget sau khoảng 600–602 giây; một trial forward-only dừng chủ động sớm sau khoảng 325 giây. Cả năm đều 0 World steps. Điểm bị kẹt đã xác định ở build/load; nguyên nhân sâu khiến compiler/driver không hoàn tất chưa được chứng minh dứt điểm. GPU learner có chạy thật nhưng online dùng CPU World với transfer tường minh. [Trạng thái GPU World](../v397_root_cause/GPU_WORLD_STATUS_V397.md).

Vì vậy những phần còn mở là chất lượng/convergence nhiều seed, calibration critic bằng return từ cùng state, tradeoff reward/scenario, full CUDA World và các lỗi legacy chưa phân xử. Không xóa bằng chứng fail, không sửa checksum mong đợi để tạo PASS, không đổi scenario âm thầm.

## 11. Tái lập và nguồn công cụ

Lệnh chạy một case, requirements CPU/Clore, prefix chống ghi đè và giới hạn checkpoint nằm ở [START_HERE](../../START_HERE_V398_METHOD_TRIALS_VI.md). [Provenance V398](../../audit/v398_method_trials/RESEARCH_PROVENANCE_V398.json) và [V397](../../audit/v397_followup/RESEARCH_SOURCE_PROVENANCE_V397.json) ghim commit, tag, blob và giấy phép source được kèm.

Các connector nghiên cứu dùng để tìm/đọc nguồn; kết luận dựa trên primary paper/source và log thực thi. Liner bị chặn bởi yêu cầu service plan, không có kết quả Liner nào được dùng làm bằng chứng. Không mua/nâng gói dịch vụ. Reviewer độc lập được thực hiện sau khi dừng mọi thí nghiệm; không thay thế bằng tác giả tự nói đã review.

Đồ thị sinh từ các JSON trong gói: [25 đối chứng Canonical trên CPU](V398_CPU_METHOD_COMPARISON.png), [stress GPU 10000 updates](V398_GPU_STRESS.png), [các lượt online](V398_ONLINE_OUTCOMES.png). Mỗi hình có bản SVG cùng tên để xuất/chỉnh kích thước; chín case Fast CPU nằm trong bảng đầy đủ.
