# V254 40 targets — báo cáo kiểm thử GPU, 05/12/2026

## Chốt nguồn và phạm vi

Base chính xác: V253 `58e97995c483bb69dbc9e93f4bb5247308e3ab8b`. V254 tạo ở worktree riêng; V252/V253 không sửa, hai YAML mới chỉ khác `num_targets: 30` → `40` so với các YAML V253 tương ứng. Đổi validator của `scene_v240` để chấp nhận đúng ba bộ `(15,30)`, `(20,30)`, `(20,40)` cho `(buildings, targets)`.

## Bằng chứng kiểm toán đã chạy

- GPU: NVIDIA RTX 3060 12GiB, NVIDIA Warp 1.18.0, FP32.
- 5 seed `44, 45, 11224, 11225, 22245`, 512 world/seed × 3 reset ⇒ 7.680 world-reset: `geometry_error == 0`, `failed == 0`, mỗi world 40 mục tiêu, 20 công trình, 7 blackout. Ít nhất **275 legal target cells** tại những lần reset đã lấy mẫu.
- Test chuyên biệt V254: 10 passed trên Vast CUDA; so sánh các YAML dạng parsed đảm bảo chỉ `num_targets` khác, kiểm tra target khác nhau/không nằm trong công trình hoặc 201m GCS, không overlap giữa các building, blackout không giao nhau, UAV không khởi tạo trong blackout và có khoảng cách an toàn, selective reset không làm đổi world khác, schema obs `(env,6,549)` không có NaN.
- Active regression V240–V254 trên Vast CUDA: **226 passed, 0 failed, 0 skipped**. Log `/workspace/v254_t40_active_cuda_20261205.log`. Sandbox CPU sau khi bổ sung đủ test: **168 passed, 58 skipped**, không có thất bại. Log `/tmp/v254_t40_final_cpu_20261205.log`. Các test CUDA được skip trên Sandbox CPU nhưng đã chạy trên Vast.
- PHY CUDA so với NumPy reference: 128 world riêng cho mỗi `legacy12` và `rooftop` với 40 targets, không mismatch vượt `abs_error > 1e-15 + 0.002 * |ref|`; sai số cực đại `1.0658141e-14`.
- Benchmark **512 env × 1.200 tick**, seed 11224, policy `random20`, `native` network, cặp RF cùng map fingerprint trong từng V254. GPU log `/workspace/v254_t40_cuda512_rf_paired_20261205.stdout.log`, kết quả JSON `/workspace/v254_t40_cuda512_rf_paired_20261205/paired-cuda0-e512-s11224-random20-native.json`. SHA256 `b435b78670835a4d5aa540e17360e98197ceee384ff1c2019266b2bedcc5dea6`.

## Metrics cuối 1.200 tick, chính sách thử random20

| Chỉ số | V253 T30 legacy12 | V254 T40 legacy12 | V253 T30 rooftop | V254 T40 rooftop |
| --- | ---: | ---: | ---: | ---: |
| Hoàn thành an toàn /512 | 81 | 46 | 64 | 38 |
| Hoàn thành an toàn (%) | 15.820 | 8.984 | 12.500 | 7.422 |
| GCS confirmed mean | 27.158/30 | 36.166/40 | 26.723/30 | 35.592/40 |
| Recall (%) | 90.527 | 90.415 | 89.076 | 88.979 |
| Legal coverage (%) | 91.499 | 91.684 | 91.617 | 91.716 |
| PDR theo cohort offered (weighted) | .97655 | .97641 | .97902 | .97893 |
| No advertised GCS route fraction (live UAV) | .39383 | .39501 | .51601 | .51718 |
| MAC overflow steps | 0 | 0 | 0 | 0 |
| PDR invalid | 0 | 0 | 0 | 0 |
| Battery-dead count | 0 | 0 | 0 | 0 |

**Cần hiểu đúng:** PDR chỉ tính gói trong cohort đã được offered, nên cao không có nghĩa mọi UAV có tuyến đến GCS; `no_advertised_gcs_route_*` vẫn ≈39.5%/51.7% tùy RF. `safe_mission_success` yêu cầu tất cả targets đang được GCS xác nhận, không chỉ đã thấy một lần. Không thể kết luận chính sách huấn luyện tốt/xấu từ random20.

## Hình học đối chứng, nguồn và giới hạn

- V253 vs V254 trên cùng seed: `position`, `buildings`, `blackouts` fingerprint **giống nhau** trên 512 world, `truth` fingerprint khác. So khớp 512 bản đồ CPU: trung bình 29.15 trong 30 target cũ còn xuất hiện ở T40; chỉ 219/512 world có đủ 30 target cũ là tập con của 40 target mới. Đây là khác biệt do phương pháp lấy mẫu khi count thay đổi, **không phải** thêm đúng 10 target vào một bản đồ truth không đổi. Không được coi đây là thử nghiệm đối chứng nhân quả hoàn hảo về mật độ target.
- 512 bản đồ CPU cùng seed 11224: trung bình 12.975/40 target nằm trong blackout (min 4, max 23); tất cả bản đồ có building–blackout giao nhau, 17.043 cặp giao trung bình. Đây là semantics **được cho phép**. Target không ở trong footprint công trình.
- 40 target có thể dẫn đến network evidence load lớn hơn, nhưng các điều kiện bản đồ, network, năng lượng và motion khác không sửa.
- Reward flag hiện `reward_scale_mode: raw`, nên nhánh CPU `per_target_norm` có thừa số 15/num_targets **không hoạt động** trong V254. Metric recall/mission_success sử dụng target count tham số 40; source V240 visualization cũ có title hardcode 30/15, V254 không dùng các script visualize lịch sử đó.
- Blackout model là zero-gain theo **endpoint**, không phải chắn mọi đường tia xuyên qua vùng; 12 dB/toà là giả định mô phỏng không hiệu chuẩn. Cảm biến vẫn hoạt động trong blackout khi không bị che; GCS chỉ nhận sau khi có tuyến phù hợp.
- Đây là kiểm thử **theo mẫu**: 5 seed reset và 1 seed stress. Không chứng minh hết bug trên mọi seed, policy hoặc xác thực vật lý ngoài thực địa. Không huấn luyện MATD3/MASAC mới, không benchmark policy đã học trong phiên bản T40.

## Tài liệu đối chiếu và mã

- `tests/test_v254_40_targets.py`, `scripts/experiments/v254_compare_rf.py`.
- `docs/v254_40_targets/SOURCE_PROVENANCE.md`: phân biệt nguồn trực tiếp của cơ chế DS/MAC/PHY/AoI và các hằng số là giả định tự chọn. Không tự claim Q1/A*.
- Dữ liệu gốc V253 benchmark vẫn ở `/workspace/v253_b20_cuda512_rf_paired_20261205/` để đối chiếu.
- Không thay đổi source V253, không push GitHub, không destroy Vast trong tác vụ này.
