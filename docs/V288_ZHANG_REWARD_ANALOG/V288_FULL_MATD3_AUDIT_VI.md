# V288: Kiểm toán reward Zhang + chạy MATD3 GPU, ngày 06/12/2026

## 1. Kết quả đã thực hiện, phạm vi và bằng chứng

Nguồn paper: Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, DOI 10.1109/TIV.2024.3352581, Eq.(26) và (27)–(33), IEEE p.3833. Phạm vi kết luận: **mô phỏng GPU, không phải kiểm chứng trên UAV vật lý**.

- V288 dùng V287 sensor footprint giao FOV và Actor 95D; 6 UAV; 40 targets; 20 rectangular buildings; 7 network blackouts; 20×20 grid; 1km×1km; 50m altitude; MAC/PHY và GCS ở (0,0,0); FP32; shield OFF.
- `v288_e1024_s1000_fp32_u4_h1000.json` và `.progress.jsonl` là **output gốc đã chạy trước khi sửa nhãn `safety_gate_pass`**. 1.024 env × horizon 1.000 vector steps, 3.988 learner updates, batch 2.048, replay 500.000 FP32, U=4; 1.024 episode kết thúc (toàn bộ timeout theo horizon), held-out 32 episode. Time 277,868s (RTX3060 12GiB). Runtime `V84_ROLLOUT_COMPLETED`, `integration_pass=true`, 1.000/1.000 bước kiểm tra MAC overflow, model parameters finite. **Không phải 20.000 completed episodes.**
- CPU hồi quy V280–V288: **45 passed, 13 skipped CUDA**. Vast CUDA: **31 passed** (bao gồm kernel reward/footprint, test oracle DS analytical, reset chọn lọc, reward-component sum và held-out). Self-review `100x` critical/Warp: 4 selected gates PASS; cùng một AI, không phải audit độc lập.
- Bằng chứng riêng sau fix `safety_gate_pass`: `v288_e1024_s15_safetygate_fixed.json`, 1.024 env×15 bước, 48 updates, 50.020 pair violations, 17.528 out-of-AoI, `integration_pass=true` và **`safety_gate_pass=false`**. Output full-horizon gốc không chỉnh sửa lại retroactively.

## 2. Kết quả cuối horizon: policy thất bại dù chương trình chạy được

| Metric | Actual |
|---|---:|
| Completed training episodes | 1.024/1.024, toàn bộ horizon truncation |
| Training total transitions | 1.024.000 |
| Learner updates | 3.988 |
| Heldout episodes | 32 |
| Mean heldout return | −113.950,8757 |
| Heldout GCS target delivery | **0,0%** |
| Heldout 40-target success | **0,0%** |
| Training mean GCS delivery | 0,3052% |
| Training mean team coverage | 27,18% |
| Final train minibatch motion tanh saturation | **99,14%** |
| Final pre-tanh absolute mean | 13,376 |
| Decision head action SILENT fraction | 98,921% (6.077.710/6.144.000) |
| Cognitive reward Eq27 cumulative | +3.297.995,95 |
| Target reward Eq28 cumulative | +139.820 = 13.982 threshold upcrossing events |
| Building-entry penalty events | 50.088 |
| Pair-agent violation events | 112.862 |
| Out-of-AoI events | **5.792.152** (94,27% của 6.144.000 UAV×step opportunities) |

Safety event counts là tổng đếm qua UAV/step, không phải số va chạm duy nhất; `outside_AoI` đếm những UAV còn năng lượng đang ở ngoài AoI tại từng bước, nên một UAV có thể được đếm lặp qua nhiều bước. Ngay sau step 300, training mean reward/bước/env nằm gần −120, đúng penalty 6 UAV ra ngoài biên × (−20) theo V284. Actor gradient đầu communication gần zero ở cuối run (8,42e−7), và tanh saturation ≥94% tại các mốc 300–1000. Đây là vấn đề **policy collapse chưa sửa**.

## 3. Kiểm toán bug (xác nhận bằng test/code/log)

| Mức | Kết quả | Trạng thái |
|---|---|---|
| CAO — khoa học | Unshielded force action cho phép UAV ra khỏi AoI mà không bị chặn hoặc kết thúc; sau đó reward penalty gần như hằng số âm và sensor target/obstacle hầu như mất tín hiệu. Là cấu trúc MDP, không phải crash. | **Chưa sửa, cần ablation có kiểm soát** |
| CAO — học RL | MATD3 learned-comm Actor 95D bão hòa tanh 99,14%, gần chỉ SILENT 98,92%, 0% heldout target success. Không thể kết luận đã học. | **Chưa sửa** |
| CAO — observation OOD | Vị trí/GCS delta trong 95D có thể vượt ±1 khi UAV ra ngoài AoI. Probe GPU UAV ở (−2000,4500) có Actor maxabs ~4,95. Có thể khuếch đại bão hòa nhưng chưa chứng minh nhân quả duy nhất. | **Chưa sửa** |
| CAO — báo cáo an toàn | Code cũ `safety_gate_pass` kiểm tra chỉ `safety_failed==0`. Khi shield OFF có thể báo TRUE dù vi phạm hàng triệu tick. | **Đã sửa V288**: yêu cầu zero termination + zero events; 1.024×15 GPU xác nhận FALSE |
| TRUNG BÌNH — eval | Nhánh held-out ban đầu import V288 class sau khi khởi tạo; gây `UnboundLocalError`, mặc dù train đã xong. | **Đã sửa**; CPU/GPU held-out pass |
| TRUNG BÌNH — provenance | Đầu V288 output ghi nhầm `algorithm_variant` là V287. | **Đã sửa**, unique variant/checkpoint format |
| TRUNG BÌNH — reward liên episode | `prev_mU`, above-threshold cần reset chỉ world hoàn tất để không ăn thưởng lại hoặc rò rỉ episode. | **Đã triển khai/test** selective reset CPU và GPU |
| TRUNG BÌNH — `first_visit` | V287 dùng reward theo first visit/min-ever uncertainty, không khớp Eq27 signed delta. | **Đã sửa** V288 opt-in, không đổi V287 |
| TRUNG BÌNH — target discovery | V287 chỉ thưởng delivery/confirmation GCS; không có +10 khi global belief vượt ngưỡng. | **Đã thêm** Eq28 upcrossing, vẫn giữ phần GCS/AoI riêng |
| MODEL — building | Actor chỉ biết tâm hình chữ nhật khi thấy mép, không biết halfwidth/halflength; giả định vừa thấy mép suy ra tâm hoàn chỉnh, chưa có line-of-sight sensor obstacle. | **Chưa sửa** vì V287 Eq26 schema mục tiêu |
| MODEL — DS | Eq16 Zhang là max detection counts, V288 dùng sum (network and reward self-ledger). GCS blackouts không chặn team-global training reward. | **Chưa sửa**; khác Zhang và có thể tạo reward/communication incentive conflict |
| MODEL — reward | `r2` thưởng mỗi lần upcross threshold, gồm false belief; oscillation có thể bị khai thác. Eq28 gốc cũng là crossing. | **Đúng concept; không thêm once-ever clamp** |

## 4. A/B kiểm tra ngẫu nhiên so với MATD3 (đều 1.024 env × 100 vector steps)

- `v288_e1024_s100_random_actions_no_learning.json`: toàn bộ 100 step dùng random control trước học, `outside_AoI=362.405`, `building_entry=31.668`, `pair_agent_violations=76.020`. Có **4 learner updates ở cuối tick 100** sau khi đã lấy action cuối cùng, nên không được gọi là run “0 updates”; updates không ảnh hưởng quỹ đạo 100 bước đã ghi.
- `v288_e1024_s100_learned_actions.json`: learned MATD3 (388 updates) `outside_AoI=360.039`, `building_entry=29.903`, `pair_agent_violations=104.836`, tanh saturation cuối bước 100 ~99,992%.
- **Suy luận giới hạn:** raw random đã thường xuyên ra biên; trained actions 100 steps chưa cải thiện đáng kể. Không chứng minh mọi phiên bản MATD3 sẽ thất bại với mọi seed.

## 5. Hướng giải quyết ưu tiên — không sửa âm thầm trong V288

1. **Ablation ranh giới/kinematics (ưu tiên cao):** Tách một nhánh mới để so hard constraints, terminal OOB, boundary-distance penalty, và Zhang penalty-only; không thay số UAV/target/GCS/network khi so sánh. Đo out-of-AoI UAV-ticks, reward, entropy policy và training recoverability.
2. **Tanh causal audit (cao):** Theo dõi histogram pre-tanh theo actor layer/step và `∂Q/∂a`, gradient norm của 2 XY outputs, và critic value scale. Thử normalize/clamp OOD observation qua ablation có parity; tách nghiên cứu normalization/ReLU/Adam sau khi xử lý OOB. Không ngụy biện fix tanh chỉ bằng đổi reward.
3. **Communication/SILENT (cao):** Đánh giá tỷ lệ GCS legal vs selected, tỷ lệ cung cấp DATA, belief team reward vs GCS reward, khuyến khích truyền tin với thật sự cần khi mạng blackout; giả định team-global reward cần thảo luận.
4. **Zhang reproduction vs extension (vừa):** Nếu paper cần tái lập nguyên gốc, tạo một nhánh riêng với NFZ tròn có bán kính cố định, DS fusion max Eq16, projection-cell-only sensing, DCDDPG local+central critic; không gọi V288 là exact Zhang.
5. **Thực nghiệm đủ episode (sau khi chữa lỗi):** Full 20.000 completed episodes với nhiều seeds, validation/heldout không leak, logging saturation, coverage/delivery/collision; không trộn MDP V287 và V288 khi so sánh.

## 6. Bảo toàn gốc / artifact

V287 không ghi đè; V288 nằm nhánh `experiment/v288-zhang-cognitive-target-penalty-matd3-20261206`. Scenario YAML chính vẫn không đổi. Các JSON đã copy từ Vast nguyên bản, chỉ báo cáo audit bổ sung. File gốc 1.000-step có `safety_gate_pass=true` là **nhãn lịch sử sai** đã được xử lý bằng code mới, không phải bằng chứng policy an toàn. Bảng thẩm định này phân biệt `integration_pass` và `safety_gate_pass`, chưa phát biểu rằng không còn bất kỳ lỗi chưa phát hiện nào.
