# MATD3: hidden ReLU, observation normalization và tanh saturation

**Phiên bản:** `MATD3_ACTIVATION_OBSNORM_SEED44_V1_20261212`. Báo cáo ngày 12/12/2026; 18 lượt learner mới, gồm chín fixed-replay và chín CPU World, chạy tuần tự với seed44. Phạm vi là package `src/uav_baselines`, không phải các class production `CanonicalMATD3FP32`/`FastMATD3SimbaV2FP32`. MASAC vẫn có trong code nền, nhưng không được chạy lại thành chín ablation ở đây. [Metadata](RELEASE_METADATA.json), [summary](evidence/SUMMARY.json).

## 1. Kết luận trực tiếp cho yêu cầu

**Đã thử hidden ReLU và giữ tanh chỉ ở continuous actor output. Thay activation đơn thuần không giải quyết bão hòa trong protocol này.** A2, dùng ReLU cho cả actor/critic, kết thúc replay với sat99=87.6953%; trên trajectory evaluation của CPU World, sat99=100%, trong đó chỉ 6.3395% continuous components có local derivative đúng0. “100% sat99” vì thế không đồng nghĩa mọi gradient đều bằng0.

Frozen observation normalization giúp giảm sat99 cuối trên ba cặp replay tương ứng, nhưng chưa đủ: A3/A4/A5 còn khoảng77–81%. Actor LayerNorm và reward scaling riêng cũng chưa xử lý hết. A8, thêm soft raw-logit L2=0.05 vào cấu hình ReLU + normalization + reward scale0.01, đạt sat99 cuối bằng0 ở replay và World evaluation. **Replay A8 từng có sat99=0.032552% tại mốc update200**, nên không gọi đây là giữ0 trong toàn bộ quá trình.

Về nhiệm vụ, A8 có return World −15552.0410 so với A7 −24225.1133, nhưng coverage giảm từ31.67% xuống26.67%. Một cấu hình Tanh-stable lịch sử còn có return/coverage tốt hơn A8. Kết quả hỗ trợ giữ A2 làm control ReLU và A8 làm biến thể thử nghiệm; chưa đủ để chọn ReLU làm baseline tốt nhất mọi mặt. [A2 replay](evidence/07_A2_BOTH_RELU_RAW/RESULT.json), [A2 World](evidence/16_WORLD_A2/RESULT.json), [A8 trace](evidence/13_A8_SOFT_LOGIT_L2/trace.jsonl).

## 2. Thiết kế so sánh và dữ liệu

Các mạng có hai hidden layers256, shared actor/critic, FP32. Actor phân tán nhận90 chiều observation của agent; twin critics nhận observation và joint action. Mỗi agent xuất bốn continuous commands trong box[-1,1] cùng tám routing logits. Routing dùng masked categorical/ST-Gumbel, là phần mở rộng UAV của thuật toán continuous. Critic Q head tuyến tính; không tanh ở Q hoặc routing head.

MATD3 giữ twin-min target, target-policy smoothing, delayed actor/target updates và actor objective thay riêng own action, giữ teammate actions từ replay. Đây là convention của source MATD3 tác giả; khác joint current-action actor objective của BenchMARL MADDPG. Các thành phần thuật toán này được giữ trong ablation và được pin tại [SOURCE_MAP](SOURCE_MAP.md); A8 thêm regularizer vào objective như được khai báo riêng bên dưới.

A0/A1/A2 lần lượt dùng Tanh/Tanh, ReLU/Tanh, ReLU/ReLU trên input thô. A3/A4/A5 là cùng lựa chọn với frozen observation normalization. A6 thêm actor LayerNorm vào A5. **A7 xuất phát từ A5**, chỉ đổi reward scale thành0.01; A8 thêm L2=0.05 vào A7. A7/A8 không có LayerNorm. Mọi cấu hình trước A8 có `logit_l2_weight=0`.

Replay chứa512 joint transitions, tương ứng3072 observations còn sống/hợp lệ, được dùng lại cho1.000 critic và500 actor updates; batch64. Sáu case chính A0–A5 có cùng hash actor/critic khởi tạo và minibatch schedule. A7/A8 cũng giữ các initial parameter hashes này. A6 có thêm state LayerNorm, nên không đưa vào khẳng định full actor state-hash giống nhau. Schedule và dữ liệu dùng chung cho cả chín case.

CPU World dùng512 collector steps ×4 environments, warmup64 steps, horizon200, batch64. Mỗi case thực tế có448 critic và224 actor updates. Evaluation dùng policy deterministic trên bốn environments cùng seed, horizon128; cả bốn episode đều được đo128 steps. Warmup replay hash và World source hash giống nhau ở chín case. Sau warmup, policy khác nhau thu trajectory khác nhau; online không còn là cùng training data như fixed replay.

Normalizer fit một lần trên `obs` của training replay; online chỉ fit64 warmup collector steps rồi đóng băng. Nó dùng mean/variance từng feature, variance floor1e-6 và clip normalized input trong[-10,10]. Masks sống/chết/routing lấy từ observation thô. Đây không phải adaptive RSNorm của SimBa. [Protocol A0](evidence/05_A0_TANH_RAW/PROTOCOL.json), [protocol World](evidence/14_WORLD_A0/PROTOCOL.json), [README](README_CPU_VI.md).

## 3. Input có đang làm hidden layers bão hòa ngay từ đầu?

Audit dữ liệu thực ghi range[-1.81338,+1.68396], mean0.526846, std0.533127, không có NaN/Inf. Có0.83008% giá trị ngoài[-1,1] và24 feature hằng+1 trong tập này. Trong đó index9 là alive flag; không gọi cả24 feature là “slot vật cản lỗi”. Input lệch tâm và feature hằng đáng kiểm tra, nhưng chưa tự chứng minh sai encoding hoặc nguyên nhân duy nhất. [INPUT_AUDIT.json](evidence/INPUT_AUDIT.json).

Ở mạng chưa học, hai hidden Tanh có mean local derivative0.85734 và0.95585; cả hai có sat99=0. Do đó giả thuyết “input hiện tại làm toàn bộ hidden Tanh mất gradient ngay khi khởi tạo” không phù hợp phép đo. Điều này cũng không chứng minh full Jacobian tốt: còn trọng số và tích các Jacobian giữa nhiều lớp.

Sau1.000 updates A0, hidden layer1 có sat99=0.00394%, derivative mean0.61357; layer2 có sat99=32.69170%, derivative mean0.15468. Trong khi đó continuous output có sat99=99.98372%, derivative mean0.00021006. Cần tách bão hòa hidden với output, thay vì thấy output gần±1 rồi kết luận mọi hidden units đã chết. [A0 RESULT](evidence/05_A0_TANH_RAW/RESULT.json).

Với \(a=\tanh z\), \(da/dz=1-a^2\). Ngưỡng \(|a|>0.99\) tương ứng \(|z|>\operatorname{atanh}(0.99)\approx2.64665\); ngay tại0.99, đạo hàm còn0.0199. Trong số thực, finite logits vẫn có đạo hàm dương; trong FP32, tanh có thể làm tròn thành đúng±1 và local derivative thành0. Đó là lý do báo cáo giữ riêng sat99, endpoint và derivative-zero.

Một tỷ lệ nhỏ gần biên có thể chấp nhận nếu hành vi cần action mạnh và gradient/task metrics vẫn phù hợp. Không có ngưỡng phần trăm phổ quát. Ngay cả tổng25% cũng có thể che một kênh bị100%, như DATA power của A0 World bên dưới. Khi một component đạt endpoint, cũng không được suy mọi parameter gradient bằng0: còn mẫu khác, routing và regularizer nếu bật.

## 4. Kết quả đủ chín case fixed replay

Bảng dùng chẩn đoán **cuối update1000**, trên cùng512 transitions. Cột derivative-zero là tỷ lệ `1−a²==0` trong FP32; trong các kết quả này nó bằng tỷ lệ endpoint đúng±1. Tất cả chẩn đoán cuối có0 nonfinite parameters/components. Mỗi ID liên kết trực tiếp tới RESULT, còn trace giữ diễn biến và thất bại trung gian.

| Case / cấu hình | sat99 (%) | Đạo hàm đúng0 (%) | max\|z\| | Mean(1−a²) |
|---|---:|---:|---:|---:|
| [A0](evidence/05_A0_TANH_RAW/RESULT.json) — Tanh / Tanh; raw | 99.9837 | 0.0000 | 7.4981 | 0.000210063 |
| [A1](evidence/06_A1_ACTOR_RELU_RAW/RESULT.json) — ReLU / Tanh; raw | 100.0000 | 93.8314 | 18.3840 | 1.89466e-08 |
| [A2](evidence/07_A2_BOTH_RELU_RAW/RESULT.json) — ReLU / ReLU; raw | 87.6953 | 29.1260 | 14.5088 | 0.0401519 |
| [A3](evidence/08_A3_TANH_OBSNORM/RESULT.json) — Tanh / Tanh; norm | 77.8483 | 11.6130 | 15.8016 | 0.0733008 |
| [A4](evidence/09_A4_ACTOR_RELU_OBSNORM/RESULT.json) — ReLU / Tanh; norm | 76.8799 | 13.3464 | 20.3609 | 0.0822525 |
| [A5](evidence/10_A5_BOTH_RELU_OBSNORM/RESULT.json) — ReLU / ReLU; norm | 80.8838 | 14.1927 | 23.0843 | 0.0547115 |
| [A6](evidence/11_A6_ACTOR_LAYERNORM/RESULT.json) — A5 + actor LayerNorm | 85.7747 | 2.4251 | 11.5951 | 0.0363445 |
| [A7](evidence/12_A7_REWARD_SCALE/RESULT.json) — A5 + reward ×0.01 | 70.5159 | 8.5612 | 25.6689 | 0.0951237 |
| [A8](evidence/13_A8_SOFT_LOGIT_L2/RESULT.json) — A7 + logit L2 =0.05 | 0.0000 | 0.0000 | 2.5497 | 0.47223 |

A1 chứng minh actor ReLU riêng lẻ có thể làm tình hình nặng hơn: cuối lượt100% sat99,93.8314% local derivative đúng0. ReLU không bị chặn ở phía dương, nên hidden output và Linear head vẫn có thể tạo logits lớn. Đổi thêm critic thành ReLU ở A2 giảm sat99 cuối, nhưng trace từng đạt100% và derivative-zero tối đa đã log71.2484%; không chỉ báo điểm cuối tốt hơn để bỏ qua đoạn đó.

Normalization giảm sat99 cuối trong cả ba cặp replay. Tuy vậy, ở cặp Tanh A0→A3, derivative-zero tăng từ0 lên11.6130% và max|z| tăng7.4981→15.8016. Mean derivative tốt hơn không loại trừ một đuôi logits xấu hơn. Ở các cặp ReLU, normalization cũng giảm derivative-zero so với raw, nhưng vẫn còn13–14%. Hiệu quả phụ thuộc cấu hình, không có chiều tác động duy nhất.

A6 giảm endpoint-zero so với A5, nhưng sat99 tăng80.8838→85.7747%. A7 giảm sat99 xuống70.5159% nhưng max|z| lên25.6689. Vì vậy LayerNorm hay scale reward riêng đều chưa phải lời giải đầy đủ ở budget này. A8 cuối có max|z|2.5497, mean derivative0.47223; trace chỉ ghi một mốc sat99 nhỏ0.032552% ở update200, derivative-zero0 tại mọi mốc đã log. Không đo mọi update nên không biến “max đã log” thành upper bound toàn bộ training.

A8 dùng \(L_\pi=L_Q+0.05\,\mathbb E[z^2]\) trên continuous logits hợp lệ. Penalty tạo gradient trực tiếp về raw logits, không phụ thuộc đi qua tanh đầu ra. Nó không phải hard clamp; có thể đánh đổi action gần biên và thay objective tối ưu. So sánh A7→A8 hỗ trợ tác dụng của thay đổi này **trong cấu hình được thử**, không chứng minh duy nhất nó có thể giải quyết vấn đề.

## 5. Kết quả CPU World: saturation và chất lượng nhiệm vụ

Return trong bảng là **reward thô của World**, không nhân0.01 khi báo cáo. Reward scaling chỉ áp dụng trong learner. Coverage là `mean_coverage` cuối evaluation, đổi sang phần trăm. sat99 đo trên states thu bởi **final evaluation policy** của từng case; khác fixed warmup probe trong training trace.

| Case | Return trước học | Return sau học | Coverage sau học (%) | sat99 (%) | Đạo hàm đúng0 (%) |
|---|---:|---:|---:|---:|---:|
| [A0](evidence/14_WORLD_A0/RESULT.json) | -25147.7520 | -35361.2070 | 1.67 | 25.0000 | 0.0000 |
| [A1](evidence/15_WORLD_A1/RESULT.json) | -28010.0469 | -24812.5664 | 15.00 | 99.4466 | 0.0000 |
| [A2](evidence/16_WORLD_A2/RESULT.json) | -28010.0469 | -24747.3672 | 16.67 | 100.0000 | 6.3395 |
| [A3](evidence/17_WORLD_A3/RESULT.json) | -21480.1992 | -30950.1172 | 1.67 | 59.5052 | 0.0000 |
| [A4](evidence/18_WORLD_A4/RESULT.json) | -16293.4980 | -24782.4863 | 15.00 | 99.6094 | 16.2028 |
| [A5](evidence/19_WORLD_A5/RESULT.json) | -16293.4980 | -29386.9590 | 20.00 | 74.1292 | 0.0000 |
| [A6](evidence/20_WORLD_A6/RESULT.json) | -9829.7246 | -24851.4355 | 15.00 | 91.5446 | 0.0000 |
| [A7](evidence/21_WORLD_A7/RESULT.json) | -16293.4980 | -24225.1133 | 31.67 | 86.8734 | 1.6846 |
| [A8](evidence/22_WORLD_A8/RESULT.json) | -16293.4980 | -15552.0410 | 26.67 | 0.0000 | 0.0000 |

Cấu hình đúng yêu cầu ReLU actor/critic, A2, vẫn đạt100% sat99 ở World; việc đổi hidden activation không tự xử lý output saturation. A3 có sat99 World cao hơn A0 dù sat99 replay thấp hơn; A5 giảm sat99 so với A2 nhưng return thấp hơn. Không thể thay đánh giá task bằng bảng replay.

A7→A8 làm return tăng8673.0723 đơn vị, nhưng coverage giảm5 điểm phần trăm. A8 final return cũng chỉ nhỉnh hơn initial return−16293.4980 của chính cấu hình đó. A6 là ví dụ khác: initial return−9829.7246 nhưng sau học−24851.4355. Những số này không mô tả một policy đã hội tụ ổn định.

A8 World có sat99 và derivative-zero0 trên final evaluation; max|z|1.65082, mean derivative0.80600. Fixed warmup probe cũng có sat99=0 tại mọi mốc training đã log. Hai kết quả dùng hai tập observations khác nhau; không suy mọi trạng thái có thể gặp đều có sat99=0.

**Mốc lịch sử cần giữ:** baseline Tanh/Tanh, không obs norm, reward scale0.01 + L2=0.05 ở gói trước có return−8425.4434, coverage43.33%, sat99=0 với cùng seed/budget/World source. Đây là kết quả **không rerun trong lượt này**, không tính vào18 lượt mới. Nó tốt hơn A8 về cả return và coverage đã ghi, nên không có cơ sở gọi ReLU mới là lựa chọn tốt nhất. [Historical RESULT](evidence/historical/TANH_STABLE_WORLD_RESULT.json), [provenance](evidence/historical/PROVENANCE.json).

### Theo từng chiều continuous action

Bảng sau giữ các đối chiếu chính; số là sat99(%). Full per-axis/per-agent metrics nằm trong RESULT của cả18 lượt.

| Dữ liệu / case | Move X (%) | Move Y (%) | HELLO power (%) | DATA power (%) |
|---|---:|---:|---:|---:|
| Replay A0 | 99.93 | 100.00 | 100.00 | 100.00 |
| Replay A2 | 100.00 | 50.78 | 100.00 | 100.00 |
| Replay A3 | 77.15 | 82.65 | 77.12 | 74.48 |
| Replay A5 | 81.28 | 82.42 | 86.49 | 73.34 |
| Replay A8 | 0.00 | 0.00 | 0.00 | 0.00 |
| World eval A0 | 0.00 | 0.00 | 0.00 | 100.00 |
| World eval A2 | 100.00 | 100.00 | 100.00 | 100.00 |
| World eval A5 | 96.35 | 0.16 | 100.00 | 100.00 |
| World eval A7 | 97.14 | 50.36 | 100.00 | 100.00 |
| World eval A8 | 0.00 | 0.00 | 0.00 | 0.00 |

A0 World chỉ có25% tổng sat99 nhưng DATA power là100%. A5 gần như hết sat99 ở MoveY vẫn có cả hai power channels100%. Bởi vậy tỷ lệ tổng thấp không đủ để quyết định “bỏ qua”. Đây là saturation của box command trước ánh xạ vật lý; phép giới hạn chuyển động hoặc RF trong World là một Jacobian/hành vi khác, không được trộn vào đạo hàm tanh.

## 6. Nguyên nhân nào đã xác nhận, phần nào còn chưa biết?

Cơ chế gần nhất đã đo là **logits được học đi vào vùng tanh có độ nhạy rất thấp hoặc endpoint FP32**. MLP dùng head không có hard bound; đổi hidden Tanh thành ReLU không tự đặt bound cho head. Input normalization, hidden activation, critic và scale objective đều ảnh hưởng quỹ đạo học, nhưng các ablation không tách được một “nguyên nhân gốc duy nhất” cho mọi trường hợp.

Q-only probe A0 cuối có mean|dL/da|0.0108933 nhưng mean|dL/dz|1.5969e−6, cho thấy suy giảm đáng kể qua output ở probe đó. Tuy nhiên probe chỉ dùng64 hàng đầu, deterministic routing, không gồm logit regularizer, ST-Gumbel routing gradient, clipping hay Adam. Không nhân các mean với nhau để suy full Jacobian; không xem probe như toàn bộ gradient update. [Review instrumentation](research/DIAGNOSTIC_REVIEW.md).

Đổi riêng actor activation ở A1 cũng đổi target actions và dữ liệu target cho critic ở các bước sau. Vì thế đây là can thiệp cấu hình có kiểm soát, không phải phép đo cô lập chỉ một hệ số đạo hàm. Tương tự, normalized feature hằng về gần0 là thay đổi biểu diễn, không chứng minh sentinel trước đó là bug. Muốn gán lỗi riêng cho optimizer, một thành phần reward hay dữ liệu còn cần thí nghiệm phù hợp; lượt này chưa xác nhận các khẳng định đó.

Paper hỗ trợ cách đặt câu hỏi, không đảm bảo kết quả:

- [DDPG, ICLR2016](https://arxiv.org/pdf/1509.02971), supplementary§7, dùng hidden ReLU và actor tanh, kèm BatchNorm/initialization. Không có kết luận ReLU riêng luôn chống bão hòa.
- [TD3, ICML2018](https://proceedings.mlr.press/v80/fujimoto18a.html) dùng hidden ReLU; [source tác giả đã pin](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py) dùng256×256. Paper dùng400/300; không nhầm hai revision.
- [Glorot–Bengio, AISTATS2010](https://proceedings.mlr.press/v9/glorot10a.html) phân tích activation/initialization; [rectifier, AISTATS2011](https://proceedings.mlr.press/v15/glorot11a.html) vẫn nêu vùng gradient0 và activation không bị chặn.
- [SimBa, ICLR2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/741aab8b41a2987867acc9939ad50383-Abstract-Conference.html) kết hợp adaptive RSNorm, residual ReLU và LayerNorm. Frozen statistics ở đây không phải toàn bộ SimBa. [SimbaV2, ICML2025](https://proceedings.mlr.press/v267/lee25u.html) cũng không được triển khai trong gói này.

Venue đã xác minh; không tự gắn Q1/A* khi chưa xác minh hệ thống/năm xếp hạng. Nội dung chi tiết, vị trí trong paper và commit/blob pins nằm ở [PAPER_REVIEW_VI](research/PAPER_REVIEW_VI.md) và [sources.json](research/sources.json).

## 7. Code đã sửa và kiểm chứng thực thi

`config.py`/`networks.py` thêm `actor_activation` và `critic_activation`; `null` kế thừa `activation` cũ. `activation_diagnostics.py` và `experiment.measure()` thêm probe không cập nhật normalizer/optimizer; `run_replay.py` ghi initial critic hash và protocol normalization. Các JSON A0–A8 khai báo từng thay đổi, không ghi đè baseline cũ.

RED `02_ACTIVATION_SPLIT_RED` có3 failed/1 passed vì option mới chưa tồn tại; GREEN03 có24 passed. Sau thêm noninterference contract, GREEN04 có25 passed. Cuối cùng phát hiện checkpoint legacy của **focused package** thiếu hai key mới, bị semantic-config check từ chối. `common.restore()` bổ sung mặc định `None` cho hai key bị thiếu; vẫn từ chối override khác architecture. RED23 có1 failed; GREEN24 có**26 passed**. [RED activation](evidence/02_ACTIVATION_SPLIT_RED.log), [RED checkpoint](evidence/23_LEGACY_CHECKPOINT_RED.log), [GREEN cuối](evidence/24_FINAL_REGRESSION_GREEN.log).

Sửa restore diễn ra sau các thí nghiệm; không đổi training methods. Snapshot và patch giữ trong [SOURCE_SNAPSHOT_INDEX](SOURCE_SNAPSHOT_INDEX.json); receipt lưu hash source đúng thời điểm từng lượt. Không gọi checkpoint này tương thích production hoặc full World resume. [CONTROL_EQUIVALENCE](evidence/CONTROL_EQUIVALENCE.json) xác nhận A0 rerun có final actor hash khớp baseline cũ ở offline/online, online return/warmup cũng khớp; không suy tất định cho mọi cấu hình hoặc CUDA.

Môi trường được chụp là Python3.12.3, Torch2.7.1+cpu, NumPy2.2.6, Warp1.18.0; CUDA unavailable. `pip check` của **venv CPU này** exit0. Nó không xác nhận đã sửa conflict của môi trường CPU cũ trong handoff. Các26 tests chỉ bao phủ focused package, không đóng toàn bộ lỗi lịch sử V397/V398/V399. [Environment](evidence/ENVIRONMENT.json), [pip check](evidence/CPU_VENV_PIP_CHECK.log).

## 8. Tái lập và các phần còn mở

Thư mục chạy Sandbox: `/home/aduy/Downloads/MATD3_ACTIVATION_OBSNORM_SEED44_20261212`. Mở terminal tại root gói mới, dùng venv đã có:

```bash
STUDY_PY=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python
UAV_WORLD_ROOT=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/source
bash tools/reproduce_cpu.sh "$STUDY_PY" "$UAV_WORLD_ROOT" activation_repeat_01
```

Wrapper chạy từng lượt đến khi kết thúc; chọn label mới để giữ evidence cũ. Lệnh thử riêng A2/A8 dùng runner và budgets trong [README_CPU_VI](README_CPU_VI.md). Replay SHA256 `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`; schedule SHA256 `5f1ae4bf5eb7fb69a2aa51f49aaa248335b0b6451fb5b2fc14b574f89ce30443`. Mỗi receipt còn giữ command, source hash, log hash và exit code. [Biểu đồ kết quả](figures/ACTIVATION_OBSNORM_RESULTS.pdf).

Full learner checkpoints của18 lượt giữ trên Sandbox, có path/hash trong [CHECKPOINT_MANIFEST](evidence/CHECKPOINT_MANIFEST.json). Gói code/log/replay dùng World V399R1 ngoài; không bao gồm toàn bộ source World. Đã lưu cả case thất bại và kết quả chưa đạt, không chỉ A8.

Còn mở: độ bền khi học dài hơn, sensitivity của normalizer warmup, trade-off return/coverage, hyperparameters của soft penalty và đa seed sau giai đoạn prototype. Chưa chạy GPU/Clore, chưa xác nhận CUDA World, chưa triển khai full SimBa, chưa chứng minh hội tụ. Đối với yêu cầu hiện tại, A2 cung cấp baseline ReLU đúng cấu trúc cần thử; A8 cung cấp một biến thể đã giảm saturation trong thí nghiệm, với objective và giới hạn được ghi rõ.
