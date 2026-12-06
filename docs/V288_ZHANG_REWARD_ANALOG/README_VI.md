# V288 — Zhang Eq.(27)–(33) conceptual reward + V287 FOV-footprint sensor

**Paper**: Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV vol. 9(2), pp. 3827–3840, DOI https://doi.org/10.1109/TIV.2024.3352581. Công thức định nghĩa thưởng nằm trang IEEE 3833 (PDF trang 7). Không gọi V288 là tái lập DCDDPG vì Actor/Critic vẫn là MATD3 learned communication.

## Thay đổi có chủ ý so với V287

- Eq. (27) — **cognitive**: `r1=30*sum_cells(mU(t-1)-mU(t))`. Mỗi bước tính lại team belief từ chính DS self-ledger của 6 UAV trong simulator. Có thể trả reward âm khi U tăng; V287 sử dụng `first_visit` nên không tương đương. `w_loc_team=0.0` loại bỏ phần thưởng cũ, không cộng chồng. Memory `v288_prev_ignorance[e,cell]` được reset chọn lọc cùng episode.
- Eq. (28) — **target discovery**: `r2=10*count_cells(mF(t)>=tau and mF(t-1)<tau)` với `tau=0.90` của kịch bản. Dùng per-cell boolean crossing state, không kiểm tra truth khi phát thưởng, không chờ gửi gói về GCS. Qua xuống ngưỡng rồi lại vượt lên sẽ có thêm một reward đúng toán học Eq.28, nhưng có thể tạo incentive oscillation — chưa xử lý kiểu one-time-only vì cần làm đúng nguyên tắc ngưỡng.
- Eq. (29)–(32) — **collision/NFZ/outside**: giữ V284 `-30*(building_entry+pair_agent_violations) -20*outside_AoI` trên tình trạng sau chuyển động, Safety Shield OFF. Hình học building chữ nhật khác NFZ tròn trong Zhang. `pair_agent_violations` tăng 2 theo mỗi cặp UAV không an toàn (tương đương đếm mỗi UAV trong shared reward), còn `building_entry` và `outside_AoI` đếm mỗi UAV. Đây là penalty, không cản vật lý.
- **Mở rộng được giữ nguyên**: r_tp=25 cho target truth-verified GCS delivery, r_fp=12.5 cho false positive, AoI bonus, MAC/PHY routing, 7 blackout, pin 220kJ, Pd=0.9 Pf=0.1, confirmation mF>=0.9 và mU<=0.2 tại GCS, 20 building, 40 target, 6 UAV, altitude50m, 20x20 map, horizon1000. Vì reward vẫn chứa mục tiêu GCS và AoI nên đây là **Zhang-inspired augmented objective**, không phải đúng toàn bộ Eq.(33) của Zhang.
- **DS fusion vẫn khác Zhang**: underlying network world vẫn dùng `ds_fusion_mode=sum`, không đổi sang `zhang_max` của Eq.(16). Team cognitive/target reward lấy tất cả self-origin DS evidence tức dùng *simulator centralized shared reward*, trong khi Actor chỉ có local 95D và radio có thể bị blackout. Đây là sự khác biệt thông tin đối với Zhang (giả định real-time communication), cần ghi khi công bố.
- **No-reward oracle check**: bonus Eq27/28 không dùng `truth` hoặc GCS receipt; reward extension GCS truth-aware vẫn tồn tại. Không khẳng định không có oracle bất kỳ trong toàn bộ simulator.

## Cài đặt

- `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`: 2 Warp GPU/CPU reward kernels (per-cell belief, per-env reduction), selective reset, buffers diagnostic. Hợp đồng `reward_components` 8D cũ giữ nguyên: component0=cognitive, component1=GCS delivery+crossing (đã tách diagnostic riêng), component4=violation penalty.
- `scripts/gpu/run_v288_zhang_reward_aligned.py`: launcher riêng, inject `--zhang-reward-align-v288`, force scenario overrides `exploration_reward_mode=ds_ignorance`, `w_loc_team=0.0` **khi load** mà không sửa YAML.
- `scripts/gpu/run_v81_real_rollout.py`: định danh MDP/reward V288, lớp `WarpParallelMissionV288`, tổng diagnostic cumulative `cognitive_reward_total`,`target_crossing_reward_total`,`target_upcrossing_events`.
- `scripts/gpu/episode_metrics_v87.py`: held-out/validation dùng **cùng** V288 world và reward, không dùng nhầm V287.
- `uav_network/algorithms/baselines/zhang55_learned_comm_matd3.py`: checkpoint format mới để không dùng nhầm policy đã train từ V287 (cùng kích thước 95D nhưng khác reward).

## Các rủi ro, lỗi/khác biệt cần lưu ý

1. **Đã được xác minh ở mức unit**: rollover ngưỡng mF, reset riêng 2 môi trường, cognitive signed delta, đối chiếu DS analytical, reward-component sum, CPU train/eval. Không khẳng định exhaustive proof.
2. **Quan trọng**: `r2` tính crossing trên *simulator team sum* nên Agent vẫn có tín hiệu reward từ UAV khác dù thông tin chưa chuyển đến GCS. Reward toàn đội phù hợp CTDE nhưng khi nói “mạng bị gián đoạn ảnh hưởng tới belief” phải phân biệt GCS belief và reward belief. Không gọi đây là local-only reward.
3. **Đáng lưu ý**: Eq.27 sum uncertainty trên toàn 400 cell tạo reward scale tới ~30×400; reward theo step có thể lớn, TD3 gradient lớn/tanh saturation có thể xảy ra. Chưa có bằng chứng khắc phục.
4. **Quan trọng**: gán exact building center cho Actor ngay khi FOV vừa chạm footprint là giả định nhận dạng trừu tượng, không phải camera LiDAR thực, chưa xét occlusion của sensor obstacle. Actor chỉ biết tâm, không biết kích thước building ngẫu nhiên.
5. **Quan trọng**: collision/violation reward chỉ phạt sau khi vi phạm; pair-collision, boundary và building entry là sự kiện có thể lặp; không có Safety Shield hay đảm bảo phi va chạm.
6. **Khác paper**: target sensing có thể nhiều cell/FOV có occlusion thay vì đúng 1 cell dưới UAV; MASAC không dùng trong arm này; thuật toán MATD3 khác Zhang DCDDPG local+central critics; 20 building khác 2 NFZ tròn; học communication khác Zhang.
7. **Còn phải đo**: full training ít nhất 20.000 episode, heldout nhiều seeds, collision/coverage/return, train stability/tanh saturation, comparison equal-budget V287. Chạy 5–1000 bước không được gọi “full 20k episodes”.

## Chạy

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v288_zhang_reward_aligned \
  --algorithm matd3 --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 \
  --envs 1024 --steps 1000 --horizon 1000 --batch-size 2048 \
  --learning-starts 4096 --replay-capacity 500000 --updates-per-step 4 \
  --seed 44 --eval-episodes 32 --eval-seed 55 --output /workspace/v288_train.json
```

**Trên:** là ví dụ lệnh, không có nghĩa lệnh 1000 step này đã chạy khi chưa có evidence GPU. Để đủ 20k completed episodes cần thiết lập `--target-episodes 20000` và step budget phù hợp; reset/episode counters phải được kiểm tra trước.

## 8. Thực thi GPU đầy đủ một horizon & báo cáo kiểm toán

[Xem V288_FULL_MATD3_AUDIT_VI.md](V288_FULL_MATD3_AUDIT_VI.md) cùng các file JSON gốc `v288_e1024_s1000_fp32_u4_h1000.json`, `v288_e1024_s1000_fp32_u4_h1000.progress.jsonl`, `v288_e1024_s100_learned_actions.json`, `v288_e1024_s100_random_actions_no_learning.json`, `v288_e1024_s15_safetygate_fixed.json` và `v288_audit_summary.json`.

**Kết luận đo thực tế:** 1.024 episode horizon 1.000 đã hoàn tất và 3.988 learner updates; 32 heldout có 0% GCS delivery/target success; Actor tanh saturation 99,14%; 94,27% UAV-ticks ngoài AoI theo penalty logger. `integration_pass` có nghĩa code chạy được, không có nghĩa policy đã tốt hoặc an toàn. Nhãn safety gate cũ trong file gốc đã sai, được sửa và thực nghiệm lại ở bản 1.024×15 (TRUE integration / FALSE safety) — không ghi đè file gốc. **Chưa train 20.000 episode.**
