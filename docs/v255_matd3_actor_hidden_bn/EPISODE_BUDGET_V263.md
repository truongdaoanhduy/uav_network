# V263 — V255 MATD3 Actor-BN: 20.000 episodes, tối đa 1.200 bước mỗi episode

Đây là thiết kế lịch sử V263 về điều kiện dừng; xem [V265 Kaggle T4 500K](KAGGLE_T4_500K_V265.md). V263 thay thế điều kiện dừng theo
20.000 **vector steps** của V262. Giữ nguyên MATD3 Actor hidden-BN
và YAML V254: 6 UAV, 40 targets, 20 obstacles, 7 blackout,
1.000 x 1.000 m, độ cao UAV 100 m, công trình 110 m, Pd 0,9 / Pf 0,1.

| Thành phần | Giá trị |
|---|---|
| Mục tiêu | **20.000 completed episodes**, đếm từ 1.024 env |
| Mỗi episode | Tối đa **1.200 steps**, có thể kết thúc sớm |
| Environments / Batch | **1.024 / 2.048** |
| Giới hạn bảo vệ vector steps | **24.000** (không phải mục tiêu huấn luyện) |
| Replay capacity | 16.384 transitions, FP32 (V263 lịch sử; V265=524288 compact FP32) |
| Learning starts / updates per step | 1.024 / 1 (V263 lịch sử; V265=131072 / 4) |
| Validation | Mỗi 2.000 vector steps, và tại lần kết thúc |
| Seed train | 44, tùy chọn seed 45 chạy tuần tự |
| Checkpoint | Model-only snapshots và best/final; chưa full-state resume |

Chạy trên Vast/CUDA từ root repository:

    PYTHON=/workspace/.venv-v250/bin/python V255_SEEDS=44 \
      bash scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh \
      /workspace/v263_v255_20k_episodes

Chỉ xem lệnh (không chạy):

    V255_DRY_RUN=1 bash scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh

## Định nghĩa điều kiện dừng

--target-episodes 20000 đếm số episode kết thúc thật của Warp (trước
auto-reset). Dừng sau vector step đầu tiên khiến số hoàn thành >=20.000.
--horizon 1200 giới hạn **mỗi episode** tối đa 1.200 steps.
--steps 24000 chỉ là **cận trên bảo vệ**. Vì có 1.024 môi trường, tối đa
20 chu kỳ episode x 1.200 steps đạt/vượt mục tiêu nếu mọi episode đều
truncate không muộn hơn horizon.

Khi nhiều môi trường kết thúc cùng lúc, không thể luôn đạt chính xác
20.000 episode mà không ngừng một phần env giữa vector step. Số thật
có thể là 20.000–21.023. Nếu các env cùng truncate tại bước 1.200,
số hoàn tất là **20.480 episodes** ở vector step thứ **24.000**,
tạo ra **24.576.000 transitions**.

Báo cáo có target_episodes, episodes_ended_total, episode_target_met,
world_steps, max_episode_steps và stop_reason.
Nếu hết trần vector steps khi chưa đủ episodes, runner trả FAIL.

## Giới hạn quan trọng

- Lượt V262 trước đây là 20.000 **vector steps**, không phải 20.000
  episodes; log và model cũ không bị sửa hay ghi đè.
- reproduce.sh vẫn là smoke test 160 vector steps, giữ nguyên.
- Actor-BN chưa hỗ trợ full-state resume; snapshot chỉ lưu trọng số/
  optimizer, không lưu replay, Warp, RNG và episode tracker cùng nhau.
- V263 replay 16384, U1; V265 Kaggle T4 đã chuyển sang replay 524288 compact FP32 và U4.
- Mã runner thay đổi SHA; full-state resume lịch sử cần kiểm chứng riêng.
- Tanh saturation / policy collapse chưa sửa bằng việc đổi stop condition.
- Training 20.000 episodes cần GPU thêm; đừng destroy Vast trước khi
  sao lưu dữ liệu cần thiết.

Chỉ đánh dấu hoàn thành khi JSON có status=V84_ROLLOUT_COMPLETED,
episode_target_met=true, episodes_ended_total>=20000, horizon=1200,
và các gate an toàn/huấn luyện thực tế đạt.
