# V285 — Quan sát building trong FOV, theo ý tưởng Zhang Eq. (26)

Nguồn: Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, Eq. (26), DOI `10.1109/TIV.2024.3352581`.

## Tại sao cần?

V284 có 20 building đóng vai trò vật cản, nhưng Actor 55D không được biết vị trí các vật cản đang nằm gần. Zhang cho UAV nhận thông tin vị trí tương đối của các no-fly zone **trong FOV**, và dùng giá trị tối đa cố định cho các NFZ chưa phát hiện. V285 bổ sung tính năng này cho **building của V284**; không tạo ra no-fly zone riêng, không coi network blackout là vùng cấm bay.

## Observation và giới hạn nhận biết

- Kích thước mới: **155D = 55D cũ + 20 building × 5 feature**. DS chính xác của ô đang đứng (F,U), 35D HELLO peers, 1D GCS distance và 3-bit communication mask đều giữ nguyên.
- Các slot building nằm ở `actor_obs[52:152]`; `actor_obs[-3:]` vẫn là `[SILENT,GCS,PEER]` để bảo toàn semantic cho communication head.
- Mỗi slot building có `(dx_center/1000, dy_center/1000, half_width/1000, half_length/1000, visible)`. Độ lệch là **tương đối với UAV**. 20 slot được ánh xạ theo thứ tự các building của world, không xáo trộn trên từng bước.
- Building được nhìn thấy nếu **khoảng cách nhỏ nhất từ UAV đến footprint hình chữ nhật** <= bán kính FOV 50 m. Kiểm tra footprint thay vì chỉ tâm building: một công trình rộng có thể chắn đường khi tâm ở ngoài FOV.
- Building ngoài FOV: `(1,1,0,0,0)`; không trả về trung tâm/kích thước hay mask ngoài FOV. Toàn bộ tính toán visibility chạy trong Warp kernel trên thế giới mô phỏng; Actor không nhận danh sách building toàn cục từ GCS.
- Phép nhận diện giả định cảm biến cục bộ xác định được tâm/kích thước footprint khi nhìn thấy một phần công trình. **Đây là giả định đơn giản hóa của V285, không phải mô tả nguyên văn của Zhang**, và hiện chưa mô phỏng việc một building khác che khuất tầm nhìn tới building đang ở trong FOV.
- Không có trí nhớ/map occupancy cho building: chỉ đọc current step; nếu UAV rời vùng nhìn thấy, giá trị trở lại sentinel.

## Những gì được giữ nguyên

V284 vẫn hoạt động với `zhang_local55`; V285 có launcher tách biệt và checkpoint ABI `v285_zhang_building_fov_155_hybrid_matd3_comm3_fp32`. Không đổi 2D force, no safety shield, reward Eq. (29)–(32), DS evidence/map, sensing target, data mule, MAC/PHY, GCS, năng lượng, scenario YAML hay các dữ liệu thử nghiệm V283/V284.

## Chạy

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v285_zhang_building_fov \
    --algorithm matd3 --allow-experimental-physics \
    --world-device cuda:0 --learner-device cuda:0 \
    --envs 32 --steps 1000 --batch-size 2048 --learning-starts 4096 \
    --replay-capacity 65536 --updates-per-step 4 \
    --output /tmp/v285_matd3_gpu.json
```

Đây là lệnh smoke/pilot tham khảo; không nên xem 1.000 vector steps là quá trình học hội tụ. Nếu muốn chạy so sánh V284↔V285 công bằng, giữ cùng seeds, learner config, steps, batch, replay và eval.

Test: `PYTHONPATH=research/zhang_xue/src:. python -m pytest -q tests/test_v285_zhang_building_fov.py`.

## Kiểm chứng đã thực thi ngày 2026-12-06

- Sandbox CPU: test hồi quy V280/V284/V285 **19 passed, 3 skipped** (3 phép thử CUDA do Sandbox không có GPU). Test V285 sau bổ sung trường hợp FOV boundary và tách biệt world: **5 passed, 1 skipped**.
- `100x-solo-audit --profile train`: **PASS**, 3 gates (`git_diff_check`, unit tests, smoke tests). Đây là **SELF-REVIEW**, không phải đánh giá độc lập và không chứng minh tối ưu hay hội tụ.
- Vast RTX 3060 CUDA: `tests/test_v285_zhang_building_fov.py`: **6 passed** (gồm CPU-Warp, CUDA-Warp, train + heldout CPU). Mọi test đều dùng branch V285; Vast V284 worktree giữ nguyên.
- Vast CUDA end-to-end pilot: **8 env × 8 vector steps**, learner **7 updates**, `actor_observation_dim=155`, `local_building_fov=True`, `shield_mode=DISABLED_ZHANG_REWARD_PENALTY`, `heldout.completed_episodes=3`, `integration_pass=True`. JSON gốc được giữ tại `v285_gpu_e8s8_smoke.json` trong cùng thư mục.
- Chưa chạy 20.000 episodes; test trên không chứng minh MATD3 hội tụ hoặc xử lý hết tanh saturation. Cảm biến building chưa mô phỏng che khuất giữa nhiều building.
