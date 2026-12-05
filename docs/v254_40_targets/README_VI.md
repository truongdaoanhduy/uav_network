# V254 — 40 targets, 20 buildings, 7 blackout zones

Tạo từ commit V253 `58e97995c483bb69dbc9e93f4bb5247308e3ab8b`; giữ nguyên source V253 và toàn bộ YAML V252/V253 cũ. Hai cấu hình **chỉ** thay `num_targets: 30` → `40` trong dữ liệu parsed so với V253 tương ứng:

- `research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_legacy12.yaml`
- `research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml`

`scene_v240`-family validator chấp nhận chính xác 3 bộ `(buildings, targets)` là `(15,30)`, `(20,30)`, `(20,40)`, với 7 blackout; không nới validator cho `(15,40)` hay `(20,35)`.

Thông số khác không thay đổi: 6 UAV, 1km², 20×20 belief grid, 100m altitude, building roof 110m, 7 vùng outage hình tròn bán kính 100–140m, Pd=0.9/Pf=0.1, 1200 steps, 220kJ battery, RF legacy12/rooftop, obs 549D. Building và blackout độc lập, được phép giao nhau; các building không giao footprint nhau, blackout không giao nhau, target không nằm trong building, có thể nằm trong blackout.

## Sinh mục tiêu và metric

Mỗi world chọn **40 ô target riêng biệt** trong lưới 400 ô, cách GCS ít nhất 201m, tránh công trình và không yêu cầu tránh blackout. Dữ liệu GCS xác nhận và tỷ lệ phát hiện phải chia theo 40 thay vì 30. Định nghĩa thành công vẫn là các target hiện **đang active/confirmed** theo DS tại GCS, không chỉ từng được phát hiện trước đó; safety shield/battery guard giữ nguyên. AoI và FP tính dựa trên mạng/ô quan sát; không đổi toán học.

Phân bố 40 target làm bài toán **khác MDP** (ví dụ mạng phải chuyển thêm bằng chứng, mật độ target lớn hơn). Không so sánh return hoặc số mục tiêu tuyệt đối như đánh giá cùng MDP; sử dụng thêm success rate, recall/40, coverage, PDR và AoI, cố định seeds và policy. Bộ sinh CPU và Warp GPU không được mặc định có cùng RNG; kiểm tra parity hình học trong cùng backend, PHY đối chiếu công thức nếu cần.

## Thực thi

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
python -m pytest -q tests/test_v254_40_targets.py
python -m scripts.experiments.v254_compare_rf --device cuda:0 --envs 512 --seeds 11224 --output-dir /workspace/v254_t40_check --forward-only-o1
```

Runner V254 kiểm tra đúng 20 công trình, 40 target và battery full-step preflight, không ghi đè kết quả đã có. Code thuật toán MATD3/MASAC/PHY/MAC không đổi. Đây là bài kiểm tra end-to-end bằng policy thử `random20`, **không phải** kết quả mô hình học được.
