# V291 — Xác nhận target đúng quy tắc Zhang m(F) ≥ 0,95

Paper gốc do người dùng cung cấp: Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV 9(2), 2024, DOI: https://doi.org/10.1109/TIV.2024.3352581. Ở **trang IEEE 3832, Eq. (18)**, tác giả viết: target được xem là tồn tại trong cell nếu **m(F) ≥ τ**. Ở **trang 3837, Table III/II**, đặt **τ=0.95**. Paper **không thêm điều kiện m(U)≤0.20** để công nhận target.

## Chính xác sửa những gì

1. Copy kịch bản V290 thành `research/zhang_xue/configs/scenario_v291_zhang_confirm95_h1000_h50_b20_t40.yaml`. Chỉ đổi 2 dòng so với V290: `confirm_th: 0.90 → 0.95`; `ds_uncertainty_ceiling: 0.20 → 1.00` (disable filter). Bán kính FoV, vật lý, DS fusion `sum`, GCS, 50m/s, 6 UAV, 40 target, 20 building, 7 blackout, 1000-step horizon **không thay đổi**.
2. Kernel mission `_reward_v79` xác nhận tại GCS bằng `m(F)>=confirm`. Khi `uncert_ceiling>=1.0`, không thực hiện check m(U); ở các phiên bản cũ giữ logic kiểm tra m(U) để hồi quy không đổi.
3. Reward khám phá Zhang Eq28 trong `mission_v288` vốn luôn sử dụng `world.params.confirm_th`, giờ tự động nhận **0,95**, không đọc điều kiện uncertainty và không dùng truth.
4. `scripts/gpu/run_v291_zhang_confirm95.py` khóa lineage V290 + scenario V291; unique checkpoint class `ZhangV291ZhangConfirm95MATD3` để không load nhầm MDP.
5. Metadata JSON: `zhang_confirm95_v291=true`, `v291_target_criterion="mF_ge_0.95_only"`; train/eval cùng `scenario_v291...yaml`.

## Chi tiết toán học quan trọng

Các DS mass hợp lệ thỏa `m(F)+m(E)+m(U)=1`. Vì thế, chỉ cần `m(F)>=0.95`, ta đã có **m(U)<=0.05**. Ngay với mức cũ `m(F)>=0.90`, ta cũng có `m(U)<=0.10`, vậy **điều kiện phụ `m(U)<=0.20` vốn không lọc thêm target nào** khi thuật toán DS đúng. Bỏ điều kiện này làm code rõ ràng hơn và giống văn bản Zhang, *không hứa làm tăng số target*. Trường hợp `mf=me=.8`, evidence integer (V290 raw_u16_count) thử dải p/n từ 0 đến 13 cho thấy thậm chí **không có m(F) thuộc khoảng [0.90,0.95)**; với cách cập nhật DS rời rạc này, đổi tau có thể không thay đổi kết quả thực tế trong nhiều lượt. Dùng test trên dữ liệu/mass thật thay vì phỏng đoán.

Ở bước đầu: 1 dương, 0 âm → m(F)=0.8 chưa công nhận; 2 dương, 0 âm → m(F)=0.96 qua ngưỡng. Bài test synthetic GCS xác nhận cả true positive và false positive đều bị gate bởi cùng threshold, còn reward Zhang Eq28 chỉ thưởng 1 lần cho upward crossing tại tau=.95.

**Đừng nhầm với tái lập Zhang đầy đủ:** GCS/packet delivery và `truth` trong reporting là phần mở rộng riêng, vẫn không phải reward/đánh giá DCDDPG của Zhang. DS fusion vẫn `sum` thay vì `max`, sensor còn FOV nhiều cell, network blackout và 20 building. V291 mới chỉ chỉnh **một quy tắc xác nhận target**.

## Cách chạy

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v291_zhang_confirm95 \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 1024 --steps 1000 --horizon 1000 \
  --batch-size 2048 --learning-starts 4096 --replay-capacity 500000 \
  --updates-per-step 4 --seed 44 --eval-episodes 32 --eval-seed 55 \
  --output /workspace/v291_matd3_e1024s1000.json
```

*Đây là lệnh mẫu, không phải tuyên bố rằng đã chạy full horizon.*

## Bằng chứng GPU ngày 2026-12-06

- V291 + V290 targeted CUDA pytest trên Vast RTX 3060: **14/14 passed**, bao gồm kiểm tra threshold crossing và GCS true/false positive trên kernel GPU, kiểm tra tốc độ 50m/s, và train/eval CPU integration.
- MATD3 CUDA V291: 1.024 env × **100 vector steps**, batch 2.048, replay 500.000 FP32, U=4, seed 44, **388 learner updates**, **8 episode held-out**. `integration_pass=true`, `safety_gate_pass=false`; đây là smoke/stress, **0 episode training completed** trong giới hạn horizon 1.000, **không phải full 20.000 episodes**.
- A/B với V290 cùng run: **3.788 ngưỡng vượt target belief** trong cả hai bản, Eq28 reward +37.880 trong cả hai; **465.432 UAV-ticks out-of-AoI** trong cả hai, held-out delivery **0%**, held-out mean return khoảng **-19.181,32**. Toàn bộ `v288_reward_diagnostics`, counters reward/violation, communication action counts và các held-out metrics đã so đều bằng nhau. Bằng chứng JSON raw `v291_confirm95_gpu_e1024s100.json`; so sánh kiểm chứng và SHA-256: `v291_vs_v290_gpu_comparison.json`.
- Kết quả bằng nhau là *đúng với DS hiện tại*: `mf=me=.8`, raw integer evidence ⇒ các giá trị m(F) quan sát không nằm trong `[.90,.95)` ở tập count thử nghiệm. **Không diễn giải thành Zhang hoàn toàn đã được tái lập hoặc full training thành công**.
