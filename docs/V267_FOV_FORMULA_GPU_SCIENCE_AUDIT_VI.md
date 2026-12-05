# V267 — FoV theo công thức, chiều cao UAV cố định trong mỗi episode; kiểm toán mô hình đô thị

## Hành vi đã triển khai

- Scenario chính `research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml` khai báo `sensor_fov_half_angle_deg: 45.0`, `uav_alt_m: 50.0`; **không** khai báo đồng thời `fov_radius_m`. `EnvConfigV54` tính duy nhất một lần khi nạp: `R = h*tan(radians(45)) = 50m`. Không thêm action thay đổi độ cao/gimbal, không sửa thuật toán MATD3/MASAC.
- Nếu thay `uav_alt_m` lúc nạp scenario, R tự đổi: h75→R75, h100→R100. GPU V267 có kernel sensing mới duyệt đủ ô trên 20×20. Chỉ hỗ trợ kịch bản V240 có FoV radius ≤250m, các ràng buộc roof cao 110m vẫn áp dụng; không tuyên bố mọi độ cao đều hợp lệ.
- V254/V255/V265/V266 và các launcher cũ không bị sửa. Kịch bản mới có launcher `scripts/experiments/v267_formula_fov/train_20k.sh` và `reproduce.sh`, output tách biệt. `setup.sh --check-only` kiểm tra đúng V267 (không còn kiểm tra nhầm V254).
- `Pd=.9`, `Pf=.1`, DS `sum`, `ds_aoi_eta=0`, 40 targets, 20 buildings cao110m, 7 blackouts, 6 UAV, 2D XY action, replay FP32 và mạng không đổi. Đây là giả định mô phỏng, không phải camera đã hiệu chuẩn tại 50m.

## Các paper dùng để xác lập giới hạn khoa học

1. Yang et al., *Sensors* 2024, https://doi.org/10.3390/s24237639 : FoV nón hướng xuống, bán kính R tỷ lệ độ cao `R=h*tan(half-angle)`; giữ nguyên góc khi độ cao cố định là giả định hợp lý.
2. Zhang et al., *IEEE Transactions on Intelligent Vehicles* 2024, https://doi.org/10.1109/TIV.2024.3352581 : DS belief map cho static target, không yêu cầu Age-of-Information decay.
3. Zhang et al., *Drones* 2024, https://doi.org/10.3390/drones8080393 : nguồn gốc bằng chứng tách theo UAV và hợp nhất `sum_q max(N_iq,N_jq)` theo provenance; không đánh đồng với `max(total count)` của mode `zhang_max`. V267 chưa chỉnh logic DS vì cần parity packet provenance riêng trước khi thay.
4. Xue et al., *Electronics* 2026, https://doi.org/10.3390/electronics15091875 : AoI information-age discount là extension cho ngữ cảnh truyền trễ; không bắt buộc đối với Zhang/static targets.
5. ITU-R P.526-16 (Nov 2025), https://www.itu.int/rec/R-REC-P.526-16-202511-I/en : single-edge là xấp xỉ. Mái phẳng và multiple edges cần hình học/phasor/double-edge nâng cao; V267 giữ xấp xỉ `max`-dominant-roof, không tuyên bố bit-parity ITU.
6. Lanča, Jakac, Ivić, *IEEE Transactions on Robotics*, 2025, https://consensus.app/papers/lan%C4%8Da-jakac-probabilistic-modeling-and-control-for-multiuav/w:5ba5203c-6612-4acd-8083-eb2f17421ed8/ : camera, độ cao và detection probability phải được cân nhắc cùng nhau khi hiệu chuẩn cho dữ liệu thật; mô hình 0.9/0.1 hiện không phải kết quả thực nghiệm của camera tại 50m.

## Thí nghiệm GPU kiểm chứng tách biệt

**Vast RTX3060 12GB; Warp1.18.0; seed44; 128 bản đồ cặp 100m/50m, vị trí building/targets và vị trí UAV ngẫu nhiên khớp.** Lấy gain của liên kết còn hoạt động, không phải SNR hay PDR:

| Hạng mục | 100m | 50m |
|---|---:|---:|
| Median A2A channel gain | -121.10 dB | -136.70 dB |
| Median UAV-GCS channel gain | -135.07 dB | -139.89 dB |
| Blackout link-zero A2A trong mẫu | 58.28% | 58.28% |
| GPU/NumPy PHY gain | close với `rtol=0.002` | close với `rtol=0.002` |

- 5,120/5,120 target cells có legality mask hợp lệ; mẫu vantage 35m ngoài footprint không ghi nhận LOS bị chắn. **Không** chứng minh đường đi của UAV có thể tới đủ 40 targets trong 1200 bước. NLOS suy hao lớn là ảnh hưởng mô hình khi xuống 50m, **không phải bug**.
- V266 trước sửa đã stress CUDA RTX3060 E1024×1200 (1,228,800 environment transitions): failed=0, geometry_error=0, overflow=0, finite obs/reward; total GCS confirmed targets=29,159/40,960 với action kiểm thử, không phải learned MATD3.
- **V267 direct CUDA:** ở h50/h75/h100, R50/R75/R100, ô ở khoảng cách 70.71m không được đo ở R50 và được đo ở R75/R100; 16 CUDA env test mỗi độ cao, 1 live step mỗi cấu hình, failed=0/NaN=0.
- **V267 varied-height GPU stress:** h75/R75 và h100/R100, mỗi cấu hình CUDA E256×150 bước (38.400 transitions), seed44, radio action GCS=1, XY actions ngẫu nhiên thay đổi mỗi20 bước; cả hai không có `failed`, `geometry_error`, `network overflow` và mọi `obs/reward` hữu hạn. Số GCS target confirmed lần lượt 756 và 929 trong hai mẫu khác nhau; không so sánh thành hiệu suất altitude vì không dùng cùng trajectories và test chưa đủ dài.
- **V266↔V267 same-h bitwise:** 64 CUDA env × 35 steps với cùng seed44 và cùng hành động, buffer world (position, velocity, battery, obs, reward, mask, gcs_tp, flags) và network (ledgers, gain, stats_gcs, overflow) khớp bitwise; CPU parity độc lập cũng được test.
- **V267 actual modified source full-horizon:** Vast RTX3060 Warp1.18 seed45, E1024×1200, radio action GCS=1 và hành động vận tốc ngẫu nhiên thay mỗi35 bước: `failed=0`, `geometry_error=0`, `overflow=0`, reward/obs hữu hạn, `done=1024`, pin tối thiểu10521.96J, GCS-confirmed target instances=26,779/40,960 (trung bình 26.15/40; không phải trained MATD3). Đây là stress test world+network, không kiểm chứng learner.
- **CPU regression cuối trên Sandbox:** V24/V25/V26 + V267 target tests: `243 passed, 61 skipped, 0 failed` trong 35.77s; targeted V267: 15 passed. 61 skipped chủ yếu do thiếu CUDA driver trên Sandbox, không được gọi là PASS. Historical V89/V249 sensing: 3 passed, 3 skipped.
- **Self-review:** 100x-solo critical/Warp selected gates: git diff, targeted tests và code-level differential tests PASS; cùng một AI tự kiểm, không có reviewer độc lập. GPU explicit parity là phép kiểm ngoài các gate pytest trên Sandbox.
- Không dùng kết quả V266 hay V267 smoke để kết luận learned MATD3 thành công hay Q1 thực nghiệm. Không chạy learner 20K trên Kaggle.


## Phân loại phần chưa được xác thực

1. Physically calibrated roof propagation/PDR: **NOT VALIDATED**; cần đo SINR/PDR theo LOS, khoảng cách và NLOS công trình. Không sửa `rooftop_knife_edge` chỉ để phù hợp một kết quả mong muốn.
2. Camera at 50m Pd/Pf=0.9/0.1: **ASSUMED**, không có dataset camera đã xác minh bộ ba thông số này. Cần sensitivity sweep.
3. Radio blackout endpoint semantics: **INTENTIONAL**; link mất khi bất kỳ node nằm trong blackout, chưa mô phỏng path-jamming line intersection. Blackout khác building.
4. DS evidence provenance and AoI: **BASELINE DESIGN**, không decay với static targets, `sum` origin-tagged; cần packet tests để chứng minh chống double counting khi relay/retransmission nhiều bước.
5. Building–blackout overlap: **INTENTIONAL**; target nằm blackout cho phép, target trong building bị cấm. Nới/cấm chồng lấn sẽ thay đổi scene distribution.
6. Observation 553, MATD3 saturation, heldout success, Kaggle T4 dual replay, 20K episodes, model-only resume: **DEFERRED** theo yêu cầu, không tuyên bố đã giải quyết.
7. Safety shield là projection kinematic + fail-closed physical checks, không có chứng minh control-invariant toàn cục.

## Phạm vi review

SELF-REVIEW (cùng một assistant, không phải subagent độc lập). Chỉ ghi PASS cho phép kiểm tra thật đã chạy, SKIPPED/CUDA chưa chạy phải ghi rõ. Không push GitHub nếu chưa được yêu cầu đồng bộ.

## Danh sách challenge sau khi sửa (SELF-REVIEW)

1. **Sửa công thức có làm sai bản V266 tại h50?** Đã đối chiếu exact CUDA 64×35 và Warp CPU 4×4; bitwise PASS trên các buffer kiểm tra.
2. **Thay cao độ mà không đổi radius bằng tay?** YAML h50/75/100 và phép đo cell xa 70.71m GPU PASS; giới hạn GPU R≤250m.
3. **Vùng sensing ngoài 3×3 bị cắt?** Kernel V267 dùng `ceil(R/50)` và lọc khoảng cách chính xác; CUDA cell xa PASS.
4. **YAML cho đồng thời radius và angle?** Loader từ chối fail-closed; legacy radius-only không thay đổi.
5. **Đổi altitude nhưng setup.sh vẫn kiểm tra h50?** Đã đổi sang kiểm tra `R≈h tan(alpha)` thay cho so sánh con số cố định; setup check PASS.
6. **Memory/packet/queue regressions khi R tăng?** Ngoài một bước CUDA E16 ở h75/h100, đã stress thực tế E256×150 bước ở từng h75 và h100; cả hai `failed=0`, `geometry_error=0`, `overflow=0`, finite obs/reward. **Chưa** stress 1024×1200 ở h100 và chưa kiểm chứng learner; phải kiểm định riêng trước khi dùng làm benchmark chính.
7. **RF NLOS lớn có cần giảm roof để học dễ?** Không tự sửa; chưa có dữ liệu hiệu chuẩn hoặc ablation áp dụng cho policy.
