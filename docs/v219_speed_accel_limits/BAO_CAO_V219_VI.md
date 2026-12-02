# V219 — Giảm vận tốc hoặc gia tốc có chữa được Tanh Saturation của MATD3 không?

**Kết luận kiểm chứng trên Vast RTX 3060 ngày 02-12-2026: KHÔNG, trên các cấu hình và horizon đã thử.** Chưa tìm được phương án nào loại bỏ Tanh Saturation chỉ bằng thay đổi `v_max` / `a_max`. Không thay baseline V157.

## 1. Cố định thí nghiệm và bảo vệ bản gốc

- Repo `truongdaoanhduy/uav_network`, nền source V218 `bcb958334515c9cace05ae3b6b94d12aeed497f7`; nhánh thử V219 độc lập. Original `main`/V157/V218 không sửa.
- SHA256 Actor/Critic vanilla `uav_network/algorithms/baselines/canonical_continuous.py`: `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`.
- SHA256 YAML V157 `scenario_v157_ds_only_1km_step1000.yaml`: `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`.
- **Các YAML V219 được sao chép riêng**, chỉ đổi hai trường `v_max_mps` và/hoặc `a_max_mps2`. Cấu hình nhiệm vụ, Reward, mạng DCF/PHY, DS, 6 UAV, 15 targets, 1.000×1.000m, dt=1s, Safety Shield 66-candidate, chân trời 1000 steps được giữ nguyên.
- V157/MATD3 **Strict Vanilla**: Independent MATD3 actors/centralized critics; network/optimizer/loss gốc; `lr_actor=lr_critic=3e-4`, `policy_delay=2`, E=1024, B=2048, U=4, replay `cuda_compact_fp32`, model/replay/compute FP32. Chưa thêm normalization, regularizer, LayerNorm, Huber, SimBa.
- Train seed44; checkpoint T200 lấy từ chạy 240 vector steps với 452 optimizer updates; checkpoint T1000 từ 1000 vector steps với 3492 optimizer updates và 1024 tập hoàn thành. Chưa phải **20.000 episode**, chưa 5–10 training seeds.
- Tất cả Val100: 100 thế giới hoàn thành episode, eval seed144044, cùng evaluator độc lập, cùng physics YAML chính xác với từng run. Tanh saturation được probe trên tập mẫu **64 initial worlds**, không suy rộng là tần suất action trong toàn bộ replay.

## 2. V157 original: cơ chế làm nhiều action cho cùng candidate velocity

Giữ vận tốc trước `v_prev=(0,0)`, ở V157 đường xử lý:
```text
a_raw in [-1,1]^2
  -> _decode_disk_v215(mode=0): a_disk=a / max(1,||a||)
  -> v_desired=v_max*a_disk
  -> _clamp_vel_v80: ||v_candidate-v_prev|| <= a_max*dt
  -> _move_v80: Safety Shield 66 candidate, fail-closed
  -> movement/reward
```

Vì `a_max*dt` nhỏ hơn `v_max`, mọi action cùng phương có `||a||≥a_max/v_max` (cho tốc độ trước bằng 0 và `a_max≤v_max`) đều bị cắt về cùng bán kính tốc độ ứng viên. Diện tích miền action trong vuông `[-1,1]^2` nằm ngoài vòng bán kính ngưỡng:

[
A_{\mathrm{radial\ plateau}}=1-\frac{\pi}{4}\left(\frac{a_{\max}\Delta t}{v_{\max}}\right)^2.
]

| `v_max` m/s | `a_max` m/s² | Bắt đầu plateau khi `||a||≥` | Diện tích plateau hình học tại `v_prev=0` |
|---:|---:|---:|---:|
| 15 | 2.5 | 1/6=0.1667 | **97.82%** |
| 15 | 5 (V157) | 1/3=0.3333 | 91.27% |
| 15 | 10 | 2/3=0.6667 | 65.09% |
| 10 | 5 | 1/2=0.5000 | 80.37% |

**Chú ý:** đây không phải % Tanh Saturation hay % sampled actor action bị alias; đây là **phần diện tích** trong miền action khi v_prev=0. Khi UAV đang bay, geometry thay đổi; Safety Shield còn tạo alias khác. Trên bản đồ hai chiều, plateau chỉ theo **hướng tia** (đổi góc action vẫn có thể đổi chuyển động), không phải mọi action trong 97.82% diện tích cho một chuyển động duy nhất.

**Lập luận trước GPU:** giảm `a_max` trong velocity-command V157 có xu hướng *làm tăng vùng nhiều-tới-một*, nên không có lý do cơ học để tin rằng giảm từ 5 xuống 2.5 là thuốc chữa. Giảm `v_max` từ 15 xuống 10 làm miền khả thi lớn hơn tương đối ở reset nhưng chưa giải quyết disk projection, Critic gradient hay Safety Shield.

## 3. KẾT QUẢ GPU THẬT — MATD3 T200

Đo từ `REAL_GPU_VAL100_COMPARISON.json`, `world_params` verified, raw logs và checkpoint.

| Action semantics | v_max | a_max | Saturation T200 (|a|>0.99) | Val100 Return | Val100 Delivery | Val100 Coverage | Val100 Safety Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V157 original control** | 15 | 5 | **100%** | −159.74 | **32.73%** | **38.25%** | 0 |
| V157 velocity command, giảm gia tốc | **15** | **2.5** | **100%** | +8.69 | 28.60% | 35.18% | 0 |
| V157 velocity command, tăng gia tốc | **15** | **10** | **100%** | −568.81 | 28.20% | 32.50% | 0 |
| V157 velocity command, giảm vận tốc | **10** | **5** | **100%** | −350.13 | 32.07% | 36.00% | 0 |
| V218 Elliptical acceleration-space | 15 | 5 | 91.67% | −101.71 | **40.20%** | **45.55%** | 0 |
| V218 Elliptical acceleration-space, giảm gia tốc | 15 | 2.5 | **100%** | +35.61 | 34.00% | 36.50% | 0 |

Kết luận T200: **không có phương án giảm v/a nào chữa Tanh Saturation**. Đáng chú ý **tăng gia tốc 10 cũng không chữa được**, mặc dù về mặt hình học giảm được radial plateau. Đây là bằng chứng trực tiếp rằng không thể đồng nhất plateau geometry với nguyên nhân duy nhất của tanh saturation.

## 4. KẾT QUẢ GPU THẬT — MATD3 T1000

| Action semantics | v_max | a_max | Saturation T1000 | Val100 Return | Discovery | Delivery | Coverage | Safety Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V157 original | 15 | 5 | **100%** | −159.82 | (xem raw) | **32.73%** | **38.25%** | 0 |
| V157, **giảm gia tốc** | 15 | 2.5 | **100%** | **+9.01** | 28.47% | 28.60% | 35.25% | 0 |
| V157, **giảm vận tốc** | 10 | 5 | **100%** | −319.71 | 36.00% | **36.00%** | **39.75%** | 0 |
| V218 Elliptical acceleration-space | 15 | 5 | 83.33% | −229.79 | 22.13% | 22.20% | 26.00% | 0 |

Đối chiếu v=15,a=5 frozen:
- **Giữ v15 giảm a xuống2.5**: Delivery giảm `4.13` điểm %, Coverage giảm `3.00` điểm %. Return tăng mạnh, nhưng điều đó **không đồng nghĩa cải thiện tìm mục tiêu và gửi dữ liệu**.
- **Giảm v xuống10 giữ a5**: Delivery tăng `3.27` điểm %, Coverage tăng `1.50` điểm % nhưng Return **giảm** từ −159.82 xuống −319.71. Do đó nếu mục tiêu chỉ Delivery/Coverage, có lợi ích nhỏ đáng thử; **không phải giải pháp saturation**.
- **Tanh 100% T1000 dù đã giảm shield intervention:** tại T1000 tỉ lệ can thiệp Shield đo trong *mẫu train tại vector step đó* là V157 default≈100%, v15/a2.5≈80.35%, v10/a5≈93.10%. Tanh vẫn 100% ở cả ba; vì vậy **không thể coi shield intervention rate là yếu tố duy nhất**.
- Actor checkpoints T200 của các lần chạy T240 và T1000 cùng cấu hình có **mọi tensor actor bitwise bằng nhau** (dù checkpoint files SHA khác do metadata/serialization), hỗ trợ tính tái lập cùng seed trên hai thời lượng.

## 5. Phân tích lời giải: tại sao vẫn Saturation?

- **Actor–Critic:** MATD3 Actor tối thiểu `-Q₁(s,tanh(z))`; gradient của fitted critic có thể liên tục đẩy logits tới biên. V217 đã đo Q1 không bất biến trên các action cùng chuyển động, autograd tính đúng Q network nhưng network chưa phù hợp tính tương đương của action vật lý.
- **Hình học động lực học:** thay v/a chỉ thay ngưỡng cắt, không đổi bản chất many-to-one của V157 `a_raw -> v_candidate` và `candidate -> v_safe`. Even with a_max=10, saturation 100% T200.
- **Safety shield + reward/replay:** thay giới hạn làm đổi quỹ đạo, năng lượng, can thiệp shield và reward training; Val100 Return có thể tăng trong khi Delivery/Coverage giảm. Không thể quy trách nhiệm riêng cho shield hay critic mà thiếu can thiệp độc lập.
- **V218 acceleration-space:** `Δv=a_max*dt*d(a)`, nên giảm a không sửa objective deterministic; thực nghiệm giảm a từ5→2.5 làm MATD3 saturation T200 tăng 91.67→100%.

Kết luận khoa học **không** phải `a_max=2.5` hay `v_max=10` sai tuyệt đối cho mọi UAV, mà là **trong dự án, seed và phép thử này, không chữa saturation**. Không đặt `a_max=10` làm gợi ý vật lý thật khi nền tảng UAV chỉ có giới hạn gia tốc được chứng minh 5 m/s². Những thay đổi này tạo **MDP thử nghiệm** và không được ghi là V157 frozen baseline.

## 6. Liên hệ paper và nguồn code

1. **Che Wang et al., ICML 2020**, [Striving for Simplicity and Performance in Off-Policy DRL: Output Normalization and Non-Uniform Sampling](https://proceedings.mlr.press/v119/wang20x.html). Nghiên cứu trực tiếp **squashing exploration problem** khi `tanh` làm hành động bị bão hòa và ảnh hưởng exploration; không chứng minh giảm vận tốc/gia tốc sẽ chữa được.
2. **Fujimoto et al., TD3 (ICML 2018)**, mã gốc [sfujim/TD3](https://github.com/sfujim/TD3), Actor tối ưu `−Q₁` và delayed update; giữ nguyên delayed update 2 trong các test.
3. **OpenAI Spinning Up**, [TD3](https://spinningup.openai.com/en/latest/algorithms/td3.html), nêu cách Actor/Q update và delayed policy, không khuyến cáo một ngưỡng v/a cố định giải tanh.
4. **V218 experiment code** ở chính repository: `scripts/gpu/v218_run_controlled_gpu.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py`, mã source vẫn bảo vệ default mode0.

## 7. Tái lập và nơi lưu bằng chứng

Source `scripts/gpu/v219_run_limits_gpu.py` chạy `--vmax`, `--amax`, `--semantics` và `--steps`, sinh các checkpoint gốc và SHA của freeze.
Dùng `scenario_v219_v*.yaml` thay vì CLI `--scenario-set` (runner V156 **đúng chủ đích từ chối runtime override** để đóng băng kịch bản); các YAML này do bước versioning tạo riêng, không sửa V157.
`scripts/gpu/v219_eval_limits_val100.py` bắt buộc đúng v/a/semantics cả training và heldout eval, tránh đo checkpoint thay physics.
`scripts/gpu/v219_summarize_gpu_limits.py` đọc raw JSONL, v215/V218 control Val100 rồi sinh `REAL_GPU_VAL100_COMPARISON.json/csv`.
`tests/test_v219_speed_accel_ablation.py` bảo vệ SHA gốc, chỉ thay giới hạn 2 tham số, công thức geometry. Kết hợp suite V214-V218 đã đạt **57 passed**, `pip check` PASS.
`/workspace/v219_evidence/` chứa GPU original raw logs (optimizer/reward/shield/Q-gradient/episodes), per-world Val100, checkpoint. **T1000 chỉ chạy cho hai case giảm giới hạn, không chạy T1000 cho a_max=10 hoặc V218 a_max=2.5.**

**ĐỀ XUẤT:** Không chỉnh V157. Nếu nghiên cứu sensitivity của UAV network, giữ v10/a5 như một **phương án nghiên cứu riêng** khi mục tiêu ưu tiên Delivery/Coverage, nhưng tiếp tục 5–10 seeds và so reward/safety/throughput/AoI. Nếu mục tiêu **giải quyết Tanh Saturation**, thay v_max hoặc a_max đơn thuần **chưa thành công**, nên ưu tiên kiểm toán action/replay/critic và Actor deterministic objective theo hướng có phản chứng.
