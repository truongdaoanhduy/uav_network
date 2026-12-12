# V360 — G11: kiểm toán Hybrid MATD3, TD3 double Q, target smoothing, replay và bão hòa tanh DATA

**Nhánh:** `experiment/v360-incremental-audit-g11-hybrid-matd3-20261208` xuất phát từ V359 commit `ae9361d65c597b4f5ac0273ce9e27bf29772ee6d`. Thực hiện trên Sandbox người dùng `/home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208`, Python `/home/aduy/miniconda3/bin/python`, Warp **CPU**. Tự rà soát `100x-solo-audit` do cùng trợ lý thực hiện, **không** phải đánh giá độc lập.

## 1. Thuật toán thực sự trong repo, phân biệt với MATD3 nguyên bản

Cài đặt `uav_network/algorithms/baselines/hybrid_matd3_v344.py` dùng 6 Actor riêng, đầu ra mỗi Actor 12D (= 4D continuous XY/P_HELLO/P_DATA + 8 logits cho một DATA recipient SILENT/UAV0..5/GCS). Mỗi UAV có 2 Critic **centralized** `Q1_i/Q2_i` với đầu vào joint 6×(95 local obs + 4 continuous + 8 one-hot) = **642D**, gồm 6 cặp Critic, không phải một cặp Q chung cho tất cả UAV. Critic chỉ xem hợp của local observations, không được cấp direct simulator truth. MLP `[256,256]` ReLU, Adam lr `3e-4`.

Core TD3/MATD3 kiểm toán:

- Target `y_i = r + 0.99*(1-terminated)*min(Q1_target_i(o_next,a_next),Q2_target_i(o_next,a_next))`, dùng **một reward scalar team** cho 6 UAV trong pilot V345.
- Target policy smoothing noise Gaussian sigma `0.2`, clip noise `[-0.5,+0.5]`, áp lên **4 chiều continuous**, sau đó bounded `[-1,+1]` và project lực XY lên **đĩa đơn vị**. 8-way destination vẫn discrete one-hot từ masked target logits, không cộng Gaussian trực tiếp vào ID/one-hot.
- Chỉ mỗi **2 critic update** mới update 6 actors và Polyak target `tau=0.005`. Actor Q loss dùng `Q1_i` với 5 tác nhân khác cố định tại replay action; Gumbel-Softmax hard/straight-through gradient cho recipient8 là **phần mở rộng không có trong vanilla TD3/BenchMARL continuous MADDPG**.
- Replay `observation,next_observation,continuous,one_hot,reward,terminated` kiểm tra finite/shape, force disk, one-hot legal, mask cấm tự gửi/chọn peer chưa thấy. Actor pin cạn chọn SILENT và zero continuous; Adam actor step bị skip khi mọi sample của UAV đều inactive để không drift do moment từ bước trước.

**Nguồn so sánh:** bài giới thiệu TD3 OpenAI Spinning Up về twin minimum Q, delayed actor, target noise; bài nghiên cứu MATD3 về dual centralized critics về dual centralized critics; BenchMARL public chính thức ghi MADDPG chỉ continuous. So sánh cấp thuật toán và tensor; **không tuyên bố tương đương từng dòng với implementation BenchMARL**.

## 2. Bug RED chẩn đoán: thiếu bão hòa DATA RF head

Trước V360, `HybridMATD3V344.update()` trả `motion_tanh_saturation_fraction` và `hello_power_tanh_saturation_fraction`, **không hề trả bão hòa `P_DATA`**, dù Actor liên tục chọn P_DATA trong `[0.025, 0.50] W` và trước đó người dùng yêu cầu giám sát tanh saturation ở mọi head. Test RED `tests/test_v360_g11_matd3_oracles.py::test_actor_update_reports_data_power_tanh_saturation_alongside_hello_and_motion`: **1 FAIL, 4 PASS** trước sửa (thiếu key).

**Bản sửa duy nhất trong production source:** thêm hai số chỉ báo ở cuối bước update Actor **chậm**, sau `pred=torch.stack([... actor(...)[:,:CONT] ...])`:

```python
result['data_power_tanh_saturation_fraction'] = float(
    (torch.tanh(pred[...,3]).abs() > .99).float().mean())
result['data_power_pre_tanh_abs_mean'] = float(pred[...,3].abs().mean())
```

Không thay action, policy gradient, Critic target, Actor loss, optimizer, target network hay replay. Mỗi key chỉ được tạo trong **delayed actor update**; đối với các update chỉ cập nhật Critic, `actor_loss` vẫn `None` và không ép có saturation value. Vì thế `run_joint_radio_cpu_v345(...).last_loss` chứa chỉ số này khi update cuối cùng là delayed Actor (test pilot G11 có 4 update nên chứa); nếu cập nhật cuối là Critic-only, phải lấy record gần nhất có Actor update. **Không tuyên bố** mọi pilot output luôn chứa chỉ số ở mọi bước.

**GREEN:** 7/7 test file mới PASS. Test ép mọi Actor head DATA có raw pre-tanh `+5` trả `data_power_tanh_saturation_fraction=1.0` và pre-tanh mean >4. Pilot 4env×6step (seed44, 4 updates) nhận real Warp network, đảm bảo `last_loss` có cả hai số đúng và hữu hạn.

## 3. Bằng chứng độc lập về đúng thuật toán

`tests/test_v360_g11_matd3_oracles.py` **7 PASS**, trong đó:

| Tính chất | Cách đo và kiểm tra |
|---|---|
| Clipped double Q + terminal | Nạp **Q1_target=+10**, **Q2_target=−5**, online Q1/Q2=0 bằng cách zero weights/bias, gọi **thực** `model.update()`. Tính độc lập `r+0.99(1−terminated)(−5)`. MSE hai Critic khớp đại số cho từng UAV; không dùng Q max hoặc luôn bootstrap terminal |
| Delayed actor/target | Sau update #1 actor/target **byte-equal trước** nhưng Critic đổi. Update #2 Actor đổi, target đổi, target Actor khớp `0.995×old +0.005×actor_now` trong tolerance |
| Target smoothing | noise0 so với noise0.2 đổi 4 chiều continuous, **8 chiều categorical giữ nguyên**, legal mask/no-self, lực XY vẫn nằm trong disk |
| Exhausted actor | Sau học có state Adam, feed replay all-inactive; hai update tiếp theo không làm Actor weight trôi, actions/silent đều đúng |
| Missing DATA tanh | TDD RED→GREEN, forced saturation, real pilot ra số hữu hạn |

Bộ `tests/test_v360_g11_source_gate.py` lựa chọn **13 PASS** gồm các invariant mới và test cũ V344/V347: Gumbel hard recipient có gradient cho row P_DATA và categorical, invalid one-hot bị từ chối, XY replay == executed force projection, mask cấm self/unseen. Khi G11 đóng, **3/3 fresh end-to-end full-flow từ reset PASS** theo `tests/test_v353_full_flow_gate.py`: Actor obs95D, HELLO/DATA power, MAC/DSDV, DS reward Eq27/28, RX/IDLE, battery, replay MATD3, selective reset và pilot seed43/44.

Sau khóa: `tests/test_v360_g11_gate_lock.py` **2 PASS**; test closure protocol **10 PASS, 1 SKIP** (một tình huống cần ít nhất hai gate còn `PENDING`, hiện chỉ còn G12 nên bị skip đúng điều kiện); `ruff F821/F822/F823` và `git diff --check` PASS. `100x-solo-audit` profile critical, Python chính xác của dự án: selected diff/test/property/fullflow **4/4 PASS**, kết quả được lưu `/tmp/v360_100x_solo_audit.json` trên Sandbox, không phải independent review.

## 4. Reopen G01–G10 và mỗi gate chạy lại full-flow từ đầu

Production file `hybrid_matd3_v344.py` trước V360 chỉ được đưa vào SHA của G10, nhưng **mọi bài full-flow G01–G10 đều khởi tạo chính Actor này**. Để không có cổng kiểm toán ẩn, đã đánh dấu **REOPENED toàn bộ G01–G10 trước khi sửa**. G01–G09 được bổ sung SHA actor thật vào dependency; G10 đổi fingerprint đúng một file sau khi sửa. Các SHA source khác giữ nguyên byte và được đối chiếu trước khi cập nhật manifest.

Sau đó **mỗi gate tuần tự** qua `CANDIDATE_CPU → local pytest in fresh process → from-reset fullflow in fresh process → LOCKED_CPU`, tạo evidence timestamp+SHA mới cho từng gate:

| Gate | Local tests | Fresh full-flow | Kết quả |
|---|---:|---:|---|
| G01 — Action ingress | 13 PASS | 3 PASS | LOCKED_CPU |
| G02 — HELLO | 8 PASS | 3 PASS | LOCKED_CPU |
| G03 — DATA recipient | 9 PASS | 3 PASS | LOCKED_CPU |
| G04 — PHY/CCA/SINR | 10 PASS | 3 PASS | LOCKED_CPU |
| G05 — MAC DCF/ACK | 4 PASS | 3 PASS | LOCKED_CPU |
| G06 — DSDV | 17 PASS | 3 PASS | LOCKED_CPU |
| G07 — DS/E2E ACK/AoI | 13 PASS | 3 PASS | LOCKED_CPU |
| G08 — Zhang/reward | 16 PASS | 3 PASS | LOCKED_CPU |
| G09 — Zeng/energy | 16 PASS | 3 PASS | LOCKED_CPU |
| G10 — Actor95D/privacy | 18 PASS | 3 PASS | LOCKED_CPU |
| **G11 — Hybrid MATD3/replay** | **13 PASS** | **3 PASS** | **LOCKED_CPU** |

Kết quả `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py`: **G01–G11 đều VALID**, G12 **PENDING**. G11 khóa 12 file source/test kiểm toán; G01–G10 nay khóa cùng SHA Actor mới. Không được thay đổi Actor hay file đóng SHA khi G12 mà không mở lại những gate ảnh hưởng và chạy lại full-flow riêng.

## 5. Hạn chế nghiên cứu và điều kiện chưa đạt

- **Không chạy CUDA**, không chứng minh CPU/GPU parity hoặc hiệu năng 1024 environments, batch2048, updates_per_step4, replay500k/1M, 20k episodes. G12 chưa chạy/khóa.
- Các test xác minh các bất biến TD3/MATD3 cho lựa chọn tensor và trường hợp biên **đã thử**, không chứng minh hội tụ toàn cục hoặc không bão hòa sau 20k episode.
- Hybrid 8-way categorical + learned P_HELLO/P_DATA là mở rộng dự án; không nên ghi "exact vanilla MATD3" hay "BenchMARL MADDPG source parity". Gumbel ST là surrogate policy gradient, không biến action category thành vật lý liên tục.
- Replay pilot V345 là Python list giới hạn 4096 transitions trong smoke path, không phải replay capacity huấn luyện 500k. Không dựa vào pilot để tuyên bố throughput GPU hoặc memory feasibility.
- Bão hòa DATA hiện **được đo**, không mặc nhiên được chữa. Chỉ số sau full training phải phân tích theo thời gian cùng pre-tanh, critic gradients và actual RF transmissions.
- V357 đã thêm Eq27/28 làm đổi reward MDP; dữ liệu/checkpoint pilot cũ không tương đương nếu không huấn luyện lại cùng cấu hình.

## 6. Lệnh tái hiện và công việc tiếp

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v360_g11_matd3_oracles.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v360_g11_source_gate.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v360_g11_gate_lock.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**G12 CHƯA LÀM:** GPU/CPU parity cho CUDA Warp, max occupancy/1024env throughput, high-rate 802.11b event count, batch/replay capacity, long-run NaN/tanh saturation, end-to-end benchmark. Nếu Sandbox thiếu driver GPU, phải báo `BLOCKED_CUDA` cho phần CUDA, không đánh dấu PASS_GPU; có thể test CPU pilot/load ngắn tách riêng. Không huấn luyện full20k trên GPU khi chưa có thiết bị khả dụng và không tự bật dịch vụ thuê GPU.
