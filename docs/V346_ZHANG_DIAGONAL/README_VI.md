# V346 — Kiểm chứng bay chéo theo Zhang Eq.(1) trong V345 (CPU)

**Nguồn:** Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, trang 4, phương trình (1), trang 8, Hình 3. Zhang cho Actor điều khiển hai thành phần **lực** liên tục `Fx,Fy`, sau đó:

```text
v_next = clip_speed_norm(v_old + F*dt/m, v_min, v_max)
p_next = p_old + v_next*dt
```

Paper lấy `m=1`, không quy định 8 hướng bay rời rạc. Cần tách hành động di chuyển liên tục khỏi chọn DATA recipient8 của V341–V345 (đó là đích truyền gói, KHÔNG phải hướng bay).

## Code V345 hiện tại (không thay đổi kernel vì đã đúng Eq.(1))

- `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py::__candidate_v80_lane` với `accel_mode=3`: `a=(ax,ay)` từ Actor trong `[-1,1]^2`, `a_unit=a/max(1,||a||)`, `F=a_unit*m*a_max`, `v_temp=v_old + a_unit*a_max*dt`, nếu `||v_temp||>v_max` thì chuẩn hóa theo NORM (không clip hai trục độc lập). **Chuẩn hóa lực theo độ lớn và Fmax=m*a_max là quyết định vật lý của dự án, paper không công bố Fmax chi tiết**, nên đây là triển khai **theo cấu trúc phương trình**, không khẳng định chính xác mọi tham số thực nghiệm Zhang.
- `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py::_move_nominal_force_v284`: commit `pos += v_new*dt` và `vel=v_new` không dùng safety shield can thiệp vector. Chỉ phạt vi phạm vùng cấm, tòa nhà, khoảng cách và out-of-bounds qua reward; không hứa tránh va chạm an toàn tuyệt đối.
- V345 scenario kế thừa V336: `zhang_force_action=True`, `zhang_reward_no_shield=True`, `v_max=40 m/s`, `a_max=8 m/s²`, `dt=1 s`. Đó là lựa chọn hiện tại của dự án, **không phải con số khẳng định được paper quy định**.

## Một ví dụ đầy đủ (UAV đang đứng yên)

Tại `p0=(120,120)` m, `v0=(0,0)` m/s, `a=(1,1)` (hai lệnh lực bằng nhau) được chuẩn hóa thành `(1/sqrt(2),1/sqrt(2))`. Như vậy lực gia tốc `(5.65685,5.65685)` m/s², vận tốc sau 1 giây `(5.65685,5.65685)` m/s, **tổng tốc độ là 8 m/s**, vị trí `(125.65685,125.65685)` m, hướng **45°**. Nếu bước tiếp theo `a=(0,0)`, vận tốc không tự về 0 (quán tính), vị trí tiếp tục đến `(131.3137,131.3137)` m. Chỉ khi điều khiển `a=(-1,-1)` đủ cường độ mới hãm về 0 ở bước kế tiếp.

`a=(1,0.5)` cho góc `atan2(0.5,1)=26.565°`, không bị làm tròn về một trong 8 hướng. Với vận tốc trước `(39,0)` và gia tốc chéo, độ lớn vận tốc mới bị chiếu xuống `40 m/s`, vẫn giữ tỉ lệ hai thành phần; không cho `vx=40,vy=40` khiến tốc độ thực tế tăng lên `56.57m/s`.

## Kiểm thử đã chạy

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q \
 tests/test_v346_zhang_diagonal_motion.py \
 tests/test_v283_zhang_force_action.py \
 tests/test_v284_zhang_penalty_no_shield.py \
 tests/test_v344_joint_hello_data_power.py \
 tests/test_v345_radio_listening_energy.py \
 tests/test_v345_joint_radio_energy.py \
 tests/test_v336_alt100_dynamic_fov_cpu.py
```

**34 PASS, 4 CUDA SKIP** trên CPU; riêng 4 test V346 chạy toàn bộ world V345 với network/MAC, không phải kiểm tra lý thuyết đơn lẻ: diagonal45°, zero-force inertia, reverse braking, oblique continuous heading, speed norm clipping, no-shield/no intervention. V346 chỉ thêm tài liệu và regression tests, không thay vật lý hay trainer V345. GPU chưa được kiểm tra vì không có CUDA driver hoạt động; không khẳng định full training hoặc hội tụ.
