# V253 20 công trình — báo cáo kiểm thử thực tế (05/12/2026)

## Nguồn

Base V252: `f3b48fa2e038513e22af0ab17dab000aaed4bcc5`. V253 là nhánh `experiment/v253-20-buildings-20261205`, không ghi đè V252 hoặc cấu hình cũ. Hai YAML mới chỉ đổi trường `num_buildings` từ 15 lên 20. Cấu hình và Warp Params chấp nhận riêng hai chế độ 15/20, trong khi runner `v253_compare_rf.py` tự yêu cầu đúng 20 và preflight pin năng lượng.

## Bằng chứng được thực thi

1. Vast RTX 3060 12GB, Warp 1.18.0: 5 seed `[44,45,11224,11225,22245]`, mỗi seed 512 world và 3 đợt khởi tạo/reset ⇒ **7.680 reset**, 0 geometry_error/failed, mỗi world có 20 công trình, 30 target.
2. NumPy CPU: 80 seed trong `[100,179]`, 0 seed lỗi khởi tạo, 20 công trình có clearance theo geometry, và cả 80 có ít nhất một cặp công trình–blackout giao nhau (được phép).
3. `tests/test_v253_20_buildings.py`: **7 passed, 1 skipped** trên Sandbox CPU (CUDA unavailable); **8 passed, 0 skipped** trên Vast CUDA.
4. Active regression trên Sandbox bao gồm V240–V253: **159 passed, 57 skipped**. Active regression trên Vast CUDA V240–V253: **216 passed, 0 failed, 0 skipped**. Log trên Vast: `/workspace/v253_b20_active_cuda_20261205.log`.
5. Phép đối chiếu NumPy PHY vs Warp CUDA: **128 world với 20 công trình, cho mỗi RF** (`legacy12`, `rooftop`). Không có world vượt ngưỡng `abs_error > 1e-15 + 0.002 * abs(ref)`. Sai số tuyệt đối lớn nhất `1.065814e-14`.
6. Cặp benchmark: `--device cuda:0 --envs 512 --seeds 11224 --forward-only-o1` × hai RF, **1.200 tick/mỗi world**, chính sách thử `random20` không được huấn luyện. Kết quả lưu trên Vast: `/workspace/v253_b20_cuda512_rf_paired_20261205/paired-cuda0-e512-s11224-random20-native.json`; SHA256 `ff743d6f707c33ca454e4491eb360a72a34770901c2676f5bf5360c331297179`. Fingerprint bản đồ, spawn và truth giữa hai RF **giống nhau**. Kết quả:

| Chỉ số | legacy12 | rooftop |
| --- | ---: | ---: |
| Hoàn thành an toàn | 81 / 512 | 64 / 512 |
| GCS confirmed mean /30 | 27.158 | 26.723 |
| Legal coverage % | 91.50 | 91.62 |
| PDR tổng gộp theo cohort | 0.97655 | 0.97902 |
| Tỷ lệ UAV còn sống không có route GCS quảng bá | 0.394 | 0.516 |
| MAC overflow steps | 0 | 0 |
| PDR cohort invalid | 0 | 0 |
| UAV depleted at snapshot | 0 | 0 |

7. Source policy: `PROJECT_POLICY PASS` cho 8 file đã đổi/tạo; 100x risk-based audit safety selected gates PASS (3/3); `git diff --check` và `git archive` ZIP integrity PASS.

## Lưu ý khoa học

- V253 và V252 không có bản đồ giống nhau theo seed vì số lượng công trình thay đổi cả chuỗi lấy mẫu, vùng hợp lệ và vị trí target. Không suy diễn khác biệt tỷ lệ hoàn thành 15→20 là tác động nhân quả thuần túy từ một seed thử.
- Chính sách random20 chỉ kiểm tra vận hành end-to-end và phân bố môi trường; không phải điểm MATD3 hoặc MASAC đã huấn luyện. Một seed 512 world không đảm bảo mọi tình huống và mọi seed.
- Mô hình blackout áp dụng theo vị trí radio đầu/cuối, không xét toàn bộ đường tia đi qua blackout. Khi endpoint ở trong blackout, radio gain = 0; cảm biến vẫn chạy nếu không bị vật cản che. Không có yêu cầu cấm building–blackout giao nhau.
- Benchmark bắt đầu khi phiên bản runner chỉ có battery guard; kiểm tra bổ sung `num_buildings == 20` được thêm vào runner về sau, không đổi `run()` hay toán học GPU. Có thể tái chạy từ commit cuối nếu cần kiểm tra lại byte-level runner.

## Mã và kiểm thử

- `research/zhang_xue/src/zhang_xue/environment/configuration.py`
- `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py`
- `research/zhang_xue/configs/scenario_v253_energy220k_h1200_h100_b20_{legacy12,rooftop}.yaml`
- `scripts/experiments/v253_compare_rf.py`
- `tests/test_v253_20_buildings.py`

Không push GitHub; V252 và source cũ không bị ghi đè; Vast không bị destroy.
