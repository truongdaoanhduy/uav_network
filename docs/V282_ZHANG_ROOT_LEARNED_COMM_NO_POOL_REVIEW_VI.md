# V282: Lấy Zhang (2024) làm nền tảng; thêm học truyền thông, bỏ pooling thừa, truy nguyên safety/false confirmation

Ngày thực nghiệm: **06-12-2026**. Repository: `truongdaoanhduy/uav_network`. Nhánh độc lập `experiment/v282-zhang-root-learned-comm-no-pool-20261206`. Nhánh V281 đã cố định ở `d61b90d`; không đưa code thay đổi vào `main`.

## 1. Nội dung thật sự của Zhang 2024 — không tráo nguồn

**Zhang et al.**, *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles (2024), DOI <https://doi.org/10.1109/TIV.2024.3352581>.

Đối chiếu **Eq. (26), IEEE trang 3833, mục IV.B** từ PDF gốc:
- UAV Actor quan sát **DS `m(U)` và `m(F)` tại ô *chính UAV đang đứng***. KHÔNG lấy toàn bộ bản đồ DS làm vector input Actor.
- Vị trí và vận tốc bản thân, vị trí tương đối các UAV khác.
- Vùng cấm bay **đã phát hiện trong FoV** (thông tin vị trí/khoảng cách; giá trị điền thay thế cho mục chưa phát hiện).
- Bản đồ DS hoàn chỉnh được lưu và cập nhật ở môi trường; reward của Zhang phụ thuộc thay đổi belief/uncertainty trên vùng quét, nên không phải bỏ belief map.
- Bài Zhang giả định **liên kết trao đổi belief map giữa các UAV dễ dàng/đầy đủ**, không tối ưu công suất hoặc route như action RL. Kết luận ghi nhận communication point-to-point đơn giản hạn chế khi distance tăng, một hướng tương lai.
- Zhang là **DCDDPG** và có cấu trúc critic/Noise Net riêng: **không phải MATD3**. Các công thức learned hybrid MATD3 dưới đây là **đóng góp mở rộng/biến thể có nguồn gốc Zhang**, tuyệt đối không tuyên bố tái hiện thuật toán gốc.
- **Một khác biệt rất quan trọng về reward**: Zhang công thức **(27)–(28)** thưởng theo cải thiện độ bất định/belief DS và phát hiện target, trong khi YAML V275 đang có `exploration_reward_mode: first_visit`; kernel thưởng mỗi ô lần đầu nhận evidence, không phải reward DS-uncertainty-reduction tương đương Eq27. Cơ chế này đã có từ kịch bản trước, **V282 không sửa reward**, nên hiện tại mới lấy Zhang làm cơ sở cho perception DS và search idea, **chưa tái lập chính xác objective của Zhang**. Muốn làm Zhang-reward baseline trung thực cần một nhánh ablation riêng với test song song, không âm thầm đổi sau khi thu thập kết quả.
- **Action dynamics không hệt Zhang**: hình Actor/động lực của Zhang sử dụng hai đầu ra lực `F_x,F_y`, còn V282 dùng hai output chuẩn hóa như **desired planar velocity**, sau đó bộ giới hạn gia tốc và kinematic Safety Shield biến thành vận tốc thực hiện. Có thể gọi đây là *Zhang-inspired 2D motion policy*, nhưng **không được báo là đã copy chính xác actuator/dynamics**. Nếu reviewer đòi Zhang-parity, cần một thử nghiệm dynamics parity có định nghĩa lực, không tự tráo semantics.

**Zhang-root trong V282:**
- DS giữ **20×20=400 ô native** và Fusion `raw_u16_count`, `ds_aoi_eta=0`. Actor có đúng 2 scalar `m(F),m(U)` ở ô hiện tại của UAV. Không nhìn truth/GCS map; 35 HELLO metrics là telemetry nhận bằng gói thật, không là oracle.
- 55D của V282 = 14 telemetry + 2 native DS + 35 HELLO + 1 GCS distance + 3 action-mask bits. **Đây không phải đúng input Eq.26 của Zhang từng chiều**: Zhang còn có các no-fly-zone/FoV obstacle observations; 55D hiện không gồm obstacle observation. Shield dùng hình học thật cho an toàn nhưng không thay cho Actor perception. Muốn khẳng định paper-original parity phải xử lý thiếu vắng này bằng sensor-truth-free observation và thêm ablation. Không tự thêm thông tin vật cản chưa phát hiện vì sẽ gây oracle leakage.
- Scenario thêm: 6 UAV, 40 target, 20 buildings cao110m, 7 blackout circles, 50m altitude, sensor half-angle45°/ground radius50m, Pd0.9/Pf0.1, horizon1000, kinematic safety shield. Đây là **MDP khác** so với Zhang, phải có bảng scenario differences.

## 2. Không tính pooling map thừa cho Actor55

Các code changes:
- `GPUWorldV79Params.emit_pooled_observation` có default `True` để full553/ds_lean353 vẫn đúng hành vi cũ.
- Chỉ khi Actor mode `zhang_local55`, trong cả **train** và **heldout eval** cờ `False`: bỏ chính xác lời gọi Warp `_observe_map_v79(E,6,100)`, vốn tạo 5 feature maps 10×10 (500 số/UAV) nhưng Actor55 không dùng.
- **Không xóa bản đồ belief native 20×20**, không xóa sense, GCS/PHY/MAC/ACK, reward, input telemetry, HELLO, route mask. `_observe_core_v79` + `observe_hello_peers_v89` vẫn chạy.
- `world.buffers["obs"]` hiện **vẫn có shape raw549** vì giữ ABI (500 slot bỏ trống có giá trị 0), nhưng **không có pooling kernel** và không tính 500 đầu vào thừa. Không được tuyên bố đã loại cả allocation 549D; giảm số launch và compute, còn memory buffer có thể tối ưu ở nhánh riêng nếu cần.
- CPU test `test_v282_no_pool_zhang55.py` kiểm tra 18 steps **bit-identical encoded Actor55 / truth / battery / reward / GCS TP/FP / safety** giữa đường legacy pooling on/off, và so sánh 500 slot sau opt-out zero; GPU CUDA parity test cùng nội dung. V280 553D vẫn phải giữ pooling.
- `test_v281_native_fu_cuda_provenance.py`: xác thực DS native cell F/U, không đọc nhầm ô 2×2 hoặc GCS oracle, chạy CUDA stream.

## 3. Learned communication action — mở rộng của kịch bản, không thuộc Zhang gốc

Launcher khóa scenario: `scripts/gpu/run_v282_zhang_root_learned_comm.py`. Không sửa YAML canonical; dùng explicit overrides:
- `enable_peer_dissemination=true`
- `enable_data_mule_forwarding=true`
Mạng peer-enabled có MDP/observability/reward khác baseline V280 peer-off, nên không kết luận causal effect của action head bằng cách so chéo hai cấu hình.

Actor per UAV `MLP 55→256→256→5` (ReLU) trả **2 logits XY** đi qua tanh và **3 logits communication**: `SILENT(0),GCS(1),PEER(2)`. Action chọn bằng masked categorical / Gumbel-Max trong exploration, masked argmax trong eval. `MASK[0]` luôn SILENT, các mask còn lại lấy từ **local observation**, không lấy địa chỉ ẩn / truth từ simulator. PEER **không phải học ID của peer**; MAC/DV resolver chọn peer hợp lệ. HELLO, ACK control frames vẫn truyền ngay cả khi application SILENT; SILENT không tắt toàn bộ radio.

Critic CTDE inputs: `state_joint=6×55=330`, XY `6×2=12`, communication one-hot `6×3=18`, tổng **360** input. Twin Q networks, delayed actor updates, target action noise XY, Polyak, same reward/scenario except peer enable. Replay FP32 lưu cả XY và selected destination. Actor gradient cho communication dùng masked straight-through Gumbel-Softmax; output có metric `comm_head_gradient_norm`, `motion_saturation_fraction`, `motion_pre_tanh_abs_mean`. **Đây là experimental hybrid MATD3; không gọi strict vanilla MATD3.**

TX power **cố định 0.1 W**; chưa học công suất/PEER receiver ID/coding rate. Muốn RL điều khiển peer identity cần **8-way local mask + matching PHY route action**; không được mô tả V282 đã học peer nào.

## 4. GPU evidence RTX3060, same 2026-12-06 Vast Python environment

### Smoke
CUDA E8×12 steps, 22 updates, 55D, learned comm, PEER ON, integration/safety PASS, JSON `v282_gpu_e8_comm3_smoke.json`.
Chosen action counts (96 proposed decision frames ×6 UAV): SILENT237, GCS165, PEER174; tất cả dưới local legality mask.

### Kiểm tra cuối sau khi sửa provenance metadata
CUDA E32×18 steps, seed45, **44 updates**, peer ON, no-pool `emit_pooled_observation=false`, integration PASS, safety PASS; metadata mới trả `baseline_mode=zhang55_hybrid_learned_comm`, `underlying_config_mode=canonical_continuous`, `actor_architecture=independent_relu256x256_xy2_comm3`. Counts: SILENT1402 / GCS972 / PEER1082 (3,456 proposals). Bằng chứng: `v282_gpu_final_integrity_peer_label_no_pool.json`.

### Pilot train/heldout
E32×140 vector steps, `seed=44`, `updates_per_step=4`, `batch_size=128`, learning starts256, `replay_capacity=4096`, `cuda_compact_fp32`, model 55D with learned masked comm. **532 updates**, 266 actor updates; `integration_pass=true`, `safety_gate_pass=true`.
- 26,880 proposed communication choices: SILENT19,855 (73.9%), GCS5,381 (20.0%), PEER1,644 (6.1%).
- Heldout seed55, 8 full episodes×1000: GCS target-delivery mean **18.125%**, UAV area coverage **23.96875%**, mean return **−132.41464**, final battery **17.87471%**, 0/8 full40 success, 0 fatal safety failure, 0 active false-confirmed cells at episode end.
- **MOTION TANH SATURATION VẪN BỊ:** optimizer records `motion_saturation_fraction` = **0.99349 (~99.35%)** tại update532; mean abs pre-tanh logit **7.4254**. `comm_head_gradient_norm=0.0006897` tại update532, nhánh communication thực sự có gradient nhưng cũng đang yếu. Đầu ra category SILENT/GCS/PEER đổi trong training, nhưng chưa chứng minh policy ổn định/khả năng cải thiện final task.
- Tuy cùng heldout seed55, **không thể công bố “18.125% tốt gấp 2 lần 9.0625%”** của V281: V282 bật peer dissemination/mule và learned comm, V281 peer-off với heuristic. Chưa có paired ablation cùng network on + train budget/seed seeds. Đây chỉ là exploratory pilot, KHÔNG phải full20k episodes.

Sau khi smoke đã chạy xong, V282 sửa metadata để JSON mới phân biệt `baseline_mode=zhang55_hybrid_learned_comm` thay vì gắn `canonical_continuous`, vẫn ghi `underlying_config_mode=canonical_continuous` để giải thích reused hyperparameters; source SHA/git commit mới cần ghi đúng khi đánh giá.

## 5. Root cause braking warning: trực tiếp từ code + trace

`mission_v80_shield.py::_move_one_v80`:
- Các bit **physical collision**: boundary `1`, building `2`, UAV pair `4`.
- Bit **8**: kết quả sau Shield vẫn vi phạm **future stopping safety margin**, dù no physical collision trong 1 tick.
- `_safe_xy_v79` tính `x,y+v`, ranh bản đồ 10..990 và chiếu quãng phanh `v_toward²/(2a_max)` trước obstacles/building geometry; `_pair_safe_v79` dùng closest swept-path + relative closing speed và `v_close²/(2a_max)`.
- `strict_braking_terminate=false` => bit8 warning **không phải** fatal termination. Không được giấu hoặc tắt bit8 chỉ để cho zero warnings.
- Full-horizon read-only diagnostic `scripts/audits/v282_warning_false_confirmation.py`, seed44, E8×1000 random XY heuristic MAC, đo pre-step positions + executed safe velocities: `warning_env_steps=27`, nguyên nhân `pair_braking=23`, `building_braking=5`, `boundary_braking=0`, tổng nguyên nhân28 vì một step có hai nguyên nhân. Không có MAC overflow. Đây là **run độc lập** so với V281 random GPU warning33; không so số đếm ngang như same trajectory.
- Lý do cơ bản: target XY proposal + actuator acceleration/velocity limits + 6 UAV + 20 buildings dẫn đến các điểm mà Safe Shield tránh va chạm hiện tại nhưng brake/lookahead margin không bảo đảm. Severity: **threat to reserve-safety guarantee**; không phải bằng chứng đã va chạm.
- Hướng xử lý khoa học: kiểm thử strict braking mode & pair rollback, braking lookahead 2-step & soft penalty, theo dõi intervention fraction, collision flags 1/2/4/32; không tự ý thay safety parameters khi so baseline.

## 6. Root cause false GCS confirmation: evidence sai nhưng DS fusion toán đúng

`mission_v79_kernels.py::_reward_v79` fuse ledger GCS theo từng native cell; nếu `F≥.90 && U≤.20` và `truth==0`, bật `gcs_fp[e,cid]` và latch `gcs_fp_ever[e,cid]`. `enable_fp_unlatch=true` cho active `gcs_fp` có thể gỡ khi không còn confirm. Hệ đo `Pd=.90, Pf=.10, ds_mf=.80, ds_me=.80`, `ds_aoi_eta=0`, evidence raw count.
- Hai positive detections (không có negative) cho ô trống tạo `F=1-(1-.8)^2=.96`, `U=(1-.8)^2=.04` => qua threshold. Có thể hai UAV khác nhau hoặc hai quan sát cùng UAV. Không có consensus kiểu independent-evidence threshold ngoài DS mass hiện tại.
- E8×1000 CPU seed44, **5 riêng biệt ever-false events** đều từ `positive evidence count2, negative0, F=.96,U=.04`, examples:
  - world5 tick2 cell22: 1 false positive từ UAV1, 1 từ UAV3.
  - world6 tick14 cell42: 2 positive từ UAV4.
  - world1 tick505 cell5: 2 từ UAV3.
  - world1 tick644 cell208: 2 từ UAV5.
  - world7 tick741 cell87: 2 từ UAV0.
- Đếm `gcs_fp_ever` **khác** `gcs_fp` (active at end). V281 cũ báo 1 FP active cuối 8 episodes khác run; không được nói kịch bản “chỉ có 1 FP trong 8 episodes” nếu muốn ever metric. Trong paper tách 2.
- Đây là kết quả **stochastic sensor + evidence accumulation**, không tự kết luận DS numerical bug. Fix hợp lý nên thành ablation: tách false-positive theo independent sensing opportunities, tối thiểu 3/4 independent detections (khác thời điểm, optional distinct UAV) hoặc dwell/confirmation hold, và đánh giá false alarm vs recall; không sửa Pd/Pf/threshold ngầm vì làm đổi MDP/method.

## 7. Review findings / TODO không che giấu

| Severity | Vấn đề | Bằng chứng | Trạng thái |
|---|---|---|---|
| **P0** | MATD3 navigation tanh collapse 99.35% kể cả có learned MAC | Full GPU optimizer log u532 | **Chưa sửa** |
| **P1** | V282 policy còn bị SILENT 73.9%, GCS Delivery18.125%, 0/8 full40 | GPU train+heldout | **Chưa kết luận hội tụ** |
| **P1** | Zhang Eq26 có obstacle observations; 55D chưa có, environment Shield biết ground truth | Paper Eq26 + Actor55 decomposition | **Khoảng cách paper-root chưa khép** |
| **P1** | Zhang thưởng giảm DS uncertainty theo Eq27; YAML đang dùng first_visit | Zhang Eq27–28 vs `exploration_reward_mode: first_visit` | **Reward parity chưa đạt**; không đổi ngầm |
| **P1** | Zhang action lực `F_x,F_y`, V282 action XY target-velocity đi qua Shield | Zhang Fig3 + V282 `_candidate_v80` | **Dynamics parity chưa đạt**, mô tả đúng biến thể |
| **P1** | V282 learns MAC category, nhưng không học exact peer nor TX power | Actor5 logits / compact3 resolver | Giới hạn action học, phải báo rõ |
| **P1** | V282 peer ON so với V280 peer OFF nên đổi MDP, không dùng làm 1-variable comparison | scenario overrides | Nên paired ablation |
| **P1** | Two false positives already trigger GCS DS F.96 | 5 forensic events | Cơ chế xác nhận cần kiểm chứng |
| **P2** | Braking margin pair/building warnings dù physical collision0 | 27 warning steps + 23/5 causes | Không được tắt warning; test stricter shield |
| **P2** | No-pool skip GPU computation nhưng `obs` raw vẫn được allocate 549D | code + parity tests | Có thể tối ưu allocation sau |
| **P2** | Chưa full20k/3 seeds; heldout8 không phải hội tụ | pilot532 updates | Cần chạy lớn và validation |

## 8. Kết quả regression và kiểm chứng checksum

Các tests mới theo TDD: `tests/test_v282_no_pool_zhang55.py` (CPU+CUDA pooling parity), `tests/test_v282_learned_communication_matd3.py` (masked learned action, gradient, checkpoint), `tests/test_v282_learned_comm_runner.py` (GPU/CPU runtime and metadata), `tests/test_v282_safety_false_confirmation_attribution.py` (phân loại bit8 và DS F.96), cộng các V277–V281. Test CUDA riêng trên Vast đạt **8 passed** sau commit `8c2c540`.

Dữ liệu GPU đã copy từ Vast về Sandbox và đối chiếu SHA256 nguyên byte; lưu `MANIFEST.sha256` để bất kỳ reviewer nào cũng tự chạy `sha256sum -c MANIFEST.sha256`. Không sửa trực tiếp JSON raw để chỉnh đẹp kết quả.

## 8. Tái hiện

Cài requirements.txt **đã được hoàn thành trên Vast** tại `/workspace/.venv-v280-audit`. Chạy bằng source trên nhánh V282:

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
/workspace/.venv-v280-audit/bin/python scripts/gpu/run_v282_zhang_root_learned_comm.py \
 --algorithm matd3 --allow-experimental-physics \
 --world-device cuda:0 --learner-device cuda:0 \
 --envs 32 --steps 140 --batch-size 128 --learning-starts 256 \
 --replay-backend cuda_compact_fp32 --replay-capacity 4096 \
 --updates-per-step 4 --seed 44 --eval-episodes 8 --eval-seed 55 \
 --forensic-optimizer-log --output /workspace/v282_test.json
```

Auditing causes (not policy training):

```bash
PYTHONPATH=.:src:research/zhang_xue/src \
 python scripts/audits/v282_warning_false_confirmation.py \
 --device cpu --envs 8 --steps 1000 --seed 44 \
 --output docs/V282_EVIDENCE/v282_s44_braking_false_confirmation_cpu.json
```

Đã lưu JSON raw GPU pilot, full optimizer trace, smoke và CPU forensic tại `docs/V282_EVIDENCE/`; SHA256 ở `MANIFEST.sha256`. Kết quả số liệu trong report là thực đo, không phải benchmark đoán.

**Không chỉnh sửa YAML scenario, cảm biến, reward, DS, PHY, Safety Shield** để che các lỗi. Phiên bản learned communication là experimental branch mới tách với baseline vanilla/V280.
