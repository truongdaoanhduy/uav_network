# V413 P3 — Chưa sửa hoặc chỉ sửa một phần

## D2-05 OPEN
Raw battery[e,u] còn được kiểm tra độc lập trong zhang_wall_motion_v400.py, radio_energy_v383.py, zhang_obstacle3_v332.py; compensation lớn hơn battery gây zombie nếu bỏ energy_full_step_preflight. Fix B đòi kernel ABI mới và CUDA stress, không thử nghiệm sản xuất an toàn trong lượt này.

## D4-11 OPEN
Mode2 có rx_lock writes dư; legacy first arrival locking không có late SINR capture. Xóa hàng loạt sẽ làm lệch packet trace; cần so với UavNetSim và kiểm chứng GPU.

## D5-05 OPEN
5 file production trên 500 LOC: unified_e2e_train_eval_2xt4.py (2182), run_v81_real_rollout.py (1133), matd3_benchmarl_fp32.py (831), fast_train_eval_2xt4.py (794), masac_benchmarl_fp32.py (754). Refactor cần giữ replay/checkpoint/actor ABI.

## D4-08 AS_DESIGNED
RF blackout vẫn trả idle listening 0.2 W theo chính sách; không tự ý cho miễn năng lượng vì đổi reward.

## D1-08 / D5-08 PARTIAL
Đã loại 3 copy=True trong masked producer, nhưng full-batch Torch encode/torch.where vẫn có. Không tuyên bố tối ưu toàn phần.

## D2-08 PARTIAL
Đã sửa 2 bare test imports; các helper V383/V252/V400 legacy không có production callers vẫn được giữ để không phá API/đối chiếu lịch sử.
