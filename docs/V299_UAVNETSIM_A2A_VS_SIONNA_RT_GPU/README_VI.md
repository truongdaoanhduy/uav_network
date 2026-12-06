# V299 — Benchmark THẬT UavNetSim A2A vs Sionna RT vs Hybrid, trên NVIDIA RTX 3060

**Ngày ghi nhận:** 07/12/2026 (giờ Việt Nam).
**Repo/nhánh:** `truongdaoanhduy/uav_network`, `experiment/v299-uavnetsim-a2a-vs-sionna-rt-20261207`.
**Upstream nguồn chuẩn:** UavNetSim `c2703f24eb58cdb557a5f67ded5c7b0368a964ed` tại `third_party/UavNetSim`.
**Trạng thái:** Kết quả đo GPU + original source thực tế, **không phải ước lượng hay chứng minh full packet parity**. Không sửa V298/V296 production kernels, policy, reward hoặc scene YAML.

## I. Câu trả lời ngắn

**Đúng trong các trường hợp đã đo:** Sionna RT **chậm hơn A2A** khi phải cập nhật gain cho 42 link trong cùng một scene của V298. Mức chênh lệch phụ thuộc cách đo, topology và số đường truyền NLoS.

Mô hình channel **UavNetSim A2A**: `phy/a2a.py:path_gain` tính closed-form gain dựa trên khoảng cách và `Airspace.has_line_of_sight` (LoS: exponent2, NLoS urban: exponent3 +12dB).
**Sionna RT**: `phy/sionna_worker.py:_configure_scene` và `_solve_snapshot` dùng `sionna.rt.PathSolver` + `paths.cfr` để tính trung bình gain theo frequency samples.
**Hybrid**: `phy/sionna_rt.py:HybridSionnaRtChannelModel` dùng A2A ở LoS, RT ở NLoS; không nhất thiết nhanh hơn RT toàn bộ.

## II. Máy và điều kiện

- GPU: NVIDIA GeForce RTX 3060 **12 GiB**, driver 615.71.09.
- Python 3.12.16, NVIDIA Warp 1.18.0 (môi trường riêng của project V298).
- Isolated RT venv cài **Sionna RT 2.0.1**, Mitsuba 3.8.0, Dr.Jit 1.3.1 bằng `pip install -e third_party/UavNetSim`.
- Xác minh Mitsuba variant sau `load_scene` là **`cuda_ad_mono_polarized`** và `dr.has_backend(dr.JitBackend.CUDA)=True`, tức RT chạy GPU thật.
- Scene 1000×1000m, 10 building cao 110m dạng hình hộp chữ nhật lấy từ **V298 reset thật, seed44**, dựng bằng **chính `UavNetSim/scene/compiler.py:compile_scene`**, radio 6 UAV h50m + GCS tại (0,0,0).
- Mỗi topology yêu cầu 7×6=42 **directed links**. Sionna solver xử lý gain matrix 7×7 rồi UavNetSim bỏ đường TX=RX; đây là cách upstream thật vận hành.
- Hai layouts: **`v298_spawn`** = vị trí UAV lấy từ V298 reset ở seed44; **`spread`** = UAV rải ra toàn 1km để kiểm nhiều tuyến NLoS, được chọn riêng chỉ cho benchmark, **không phải actual trained rollout**.
- 3 blackout trong V298 được giữ trong file geometry đầu vào nhưng **không áp dụng hard-blackout vào benchmark gain PHY**: mục đích cô lập hai công thức kênh. Việc blackout làm mất radio thuộc tầng mission, phải gắn thêm nếu muốn thử end-to-end.
- RT default UavNetSim: carrier 2.4GHz, 22MHz bandwidth, `max_depth=4`, `samples_per_src=100000`, `frequency_samples=32`, LoS/specular ON, diffuse/refraction/diffraction/edge diffraction OFF, seed2025.
- Thời gian từ `time.perf_counter()`, **khởi tạo scene và JIT first-pass được tách khỏi warm median**. GPU Warp đo wall clock của launch + `wp.synchronize_device` trên GPU, preallocated buffers.

## III. So sánh phép tính channel trực tiếp (original UavNetSim source)

Phương pháp: gọi `A2AChannelModel.gains()` (model mới cho mỗi lần để cưỡng bức cập nhật) và `_solve_snapshot()` của **Sionna worker gốc** với cùng scene/7 nodes. 60 lần A2A và 5 warm samples Sionna RT sau 1 warm/JIT sample.

| Layout | A2A CPU original | Sionna RT CUDA original, 100k samples | RT/A2A |
|---|---:|---:|---:|
| V298 spawn | **2.4922 ms** | **24.329 ms** | **9.76×** |
| Spread | **10.8933 ms** | **27.932 ms** | **2.56×** |

Đây là thời gian **tái tính cả 42 link**, không phải thời gian của trọn step RL.

Thử `samples_per_src=1000/10000/100000`: RT warm median v298 spawn lần lượt **21.20 / 21.18 / 24.33 ms**; spread **21.41 / 21.47 / 27.93 ms**. Vì thời gian khởi tạo và overhead, giảm rays 100× không tương ứng giảm wall-time100×.

Thời gian **load 3D scene** trong lần benchmark cùng máy, khi cache đã ấm: **959.62 ms**; lần chạy lạnh đầu tiên khác có thể lớn hơn. Lần chạy đầu với 10000 và 100000 rays mất gần **0.9–1.0 s** do compile/caching. Không được đưa các con số này vào throughput steady-state.

## IV. So sánh gọi API channel đầy đủ (có UavNetSim worker IPC)

Cùng Python process, 8 snapshot/lịch mỗi layout; **7 lượt sau lượt đầu được dùng để lấy median**, luôn làm stale bằng cách tăng `sim_time_us` quá `CHANNEL_SNAPSHOT_INTERVAL=100000 µs` của upstream. Dùng các lớp `A2AChannelModel`, `OnlineSionnaRtChannelModel`, `HybridSionnaRtChannelModel` nguyên bản; RT dùng worker subprocess như UavNetSim thật.

| Layout | A2A channel API | Sionna RT channel API | Hybrid A2A/RT |
|---|---:|---:|---:|
| V298 spawn, **42 LoS / 0 NLoS** | **6.043 ms** | **25.335 ms** | **5.464 ms** |
| Spread, **6 LoS / 36 NLoS** | **23.267 ms** | **35.486 ms** | **40.905 ms** |

Trong phép đo API này, RT chậm hơn A2A **4.19×** khi spawn và **1.53×** khi spread.

**Đáng chú ý:** với spawn 42 LoS, Hybrid không khởi chạy worker RT, nên gần A2A; khi spread 36 NLoS, Hybrid còn tốn thêm kiểm tra LoS và phải chạy RT, nên có thể **chậm hơn full RT**. Việc dùng Hybrid nên căn cứ tỷ lệ NLoS thực tế, không mặc định ưu việt.

- Khởi tạo original RT worker + IPC lần này: xem `benchmark_original_channel_api_hybrid.json:rt_worker_init_ms`.
- Hai API có **cache**. Truy vấn đúng cùng snapshot (không stale) dùng cache, nhanh hơn tái tính; benchmark trên cố ý làm mới mỗi lần để so chi phí thực tế khi UAV di chuyển.
- Số đo API thứ nhất (trước khi thêm Hybrid, 8 repeats) cũng cùng hướng: spawn A2A 6.357 ms / RT 25.562 ms, spread A2A 21.329 ms / RT 29.795 ms. Biến thiên do môi trường timing là bình thường; không lấy tỷ số một lần làm định lý tổng quát.

## V. So với **A2A Warp GPU của V298** (không phải original CPU)

Dùng `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:compute_channel_gain_v67`, model-id4 `uavnetsim_a2a`, CUDA, 10 building, cùng topology, 70 lần sau 5 lần warm. Đo **riêng kernel PHY** + synchronize, chưa tính MAC/HELLO/routing/reward/learner.

| Mode | Links/update | Wall-time warm median |
|---|---:|---:|
| V298 Warp A2A, **1 world** (actual procedural geometry) | 42 | **0.07920 ms** |
| V298 Warp A2A, **1024 independent random worlds** | 43,008 | **0.08898 ms** |

Thí nghiệm thứ hai còn đo kernel với **1024 phiên bản lặp lại cùng scene**: 0.0762ms (spawn) và 0.0812ms (spread); đây chỉ là phép đo scaling kernel, **không phải 1024 bản đồ độc lập**. Thí nghiệm 0.08898ms ở trên dùng **1024 bản đồ random khác nhau thật**.

So 1 world (42 links, same geometry), RT original (24.329ms) và Warp GPU A2A (~0.0792ms) cho chênh lệch khoảng **307× về thời gian tính PHY**. **Không được dùng tỷ số này làm speedup toàn bộ simulator RL** vì API stack, vật lý và work scheduling khác nhau.

Chúng tôi **không chạy RT 1024 scene 3D riêng biệt**, nên không báo thời gian RT 1024 worlds như một kết quả đo.

## VI. Điều rút ra cho kịch bản nghiên cứu

1. **Huấn luyện MATD3 chính:** giữ V298 `uavnetsim_a2a`/Warp GPU; 1024 env có chi phí cập nhật link rất nhỏ.
2. **Kiểm chứng fidelity:** chạy Sionna RT trên một tập scene/subset UAV trajectories cố định, so distribution RSSI/SINR/PDR/AoI trên **cùng policy, traffic, geometry**, thay vì thay toàn bộ training stack ngay.
3. Nếu chọn Hybrid, kiểm tra tỷ lệ LoS/NLoS trước: nó rẻ khi phần lớn LoS, nhưng với đa số NLoS có thể tốn hơn RT thuần.
4. **Không kết luận RT cho gain chính xác hơn tuyệt đối** nếu chưa có dữ liệu vật liệu, antenna, địa hình và measurement. Tại layout spread và bộ tùy chọn reflection-only mặc định, nhiều cặp không tìm thấy ray hợp lệ (RT gain=0), đây không tự động đồng nghĩa không có liên lạc thực tế.
5. **Không thể trích dẫn UavNetSim để thay cho bằng chứng GPU speedup/parity.** Có thể mô tả: *"The communication environment uses the UavNetSim A2A path-loss model accelerated with NVIDIA Warp; we benchmark the original UavNetSim Sionna RT channel solver separately for propagation-fidelity sensitivity."*

## VII. Tái lập

Clone branch đầy đủ bằng `git clone --recurse-submodules -b experiment/v299-uavnetsim-a2a-vs-sionna-rt-20261207 https://github.com/truongdaoanhduy/uav_network.git`. Hai Python venv riêng:
- `PYGPU`: Python hiện có NVIDIA Warp/PyTorch của dự án V298.
- `PYRT`: một virtualenv mới, chạy `$PYRT -m pip install -e third_party/UavNetSim` (UavNetSim pin Sionna RT 2.0.1).

Ở root dự án:

```bash
# Tạo đúng một cảnh V298 ngẫu nhiên seed44 trên GPU
$PYGPU scripts/benchmarks/v299_export_v298_scene.py \
  --output-dir /workspace/v299_benchmark_scene --device cuda:0 --seed 44

# Dùng compiler của UavNetSim nguyên bản, không tạo XML tự chế
$PYRT third_party/UavNetSim/main.py compile-scene \
  /workspace/v299_benchmark_scene/scene_v298_seed44.json \
  --output /workspace/v299_benchmark_scene/compiled_scene --no-osm2world

# Timing original A2A, SionnaRT worker solver
$PYRT scripts/benchmarks/v299_benchmark_original_uavnetsim.py \
  --data-dir /workspace/v299_benchmark_scene

# Timing original channel APIs A2A, RT và Hybrid, bao gồm subprocess IPC
$PYRT scripts/benchmarks/v299_benchmark_uavnetsim_channel_api.py \
  --data-dir /workspace/v299_benchmark_scene

# Timing kernel Warp trên cùng geometry, 1 / 128 / 1024 env
$PYGPU scripts/benchmarks/v299_benchmark_warp_a2a.py \
  --data-dir /workspace/v299_benchmark_scene

# Timing kernel Warp trên 1024 RANDOM WORLDS thật
$PYGPU scripts/benchmarks/v299_benchmark_native_v298_world.py \
  --output /workspace/v299_benchmark_scene/native_v298.json
```

Lệnh trên yêu cầu `PYGPU` và `PYRT` là biến môi trường chứa **đường dẫn tới executable Python**, ví dụ `export PYRT=/workspace/.venv-uavnetsim-sionna-rt-201/bin/python`. Dùng project root làm working directory để imports và config hoạt động.

## VIII. Evidence files

- `benchmark_original_a2a_vs_sionna.json`: phép đo source gốc, hai layouts, 1k/10k/100k rays.
- `benchmark_original_channel_api.json`: channel API A2A vs RT, không Hybrid (đối chiếu repeat).
- `benchmark_original_channel_api_hybrid.json`: full channel API 3 mode, có cache và worker IPC.
- `benchmark_warp_gpu.json`: kernel Warp cùng scene được lặp 1/128/1024 worlds.
- `benchmark_native_v298_world.json`: V298 GPU 1 vs1024 **independent random worlds**.
- `benchmark_reproduced_original.json`, `benchmark_reproduced_warp.json`: scripts trong chính nhánh V299 đã chạy lại thành công.
- `geometry_v298_seed44.json`, `scene_v298_seed44.json`: môi trường đầu vào, để rebuild nguyên compiled scene (PLY/XML) từ UavNetSim.
- `benchmark_log.txt` và `benchmark_reproduction.log`: raw stdout.

Các giới hạn của benchmark: 1 GPU RTX 3060, 1 seed scene, 2 node layouts, ray tracing và analytical A2A khác mô hình vật lý, không phải test đúng/sai của 802.11 MAC; không thực hiện V299 policy training hoặc 1024 independent Sionna RT scenes. **SELF-REVIEW** của cùng assistant, không có reviewer độc lập.

## IX. Kiểm chứng sau khi đóng gói script

- Chạy lại đúng script V299 từ Git trên Vast: original A2A/RT và Warp GPU đều thành công; raw `benchmark_reproduced_*.json` và `benchmark_reproduction.log` trong thư mục này.
- Xuất lại geometry bằng `v299_export_v298_scene.py` trên CUDA: **7 vị trí radio, 10 building và 3 blackout trùng tuyệt đối** với input ban đầu, sau đó compiler UavNetSim gốc đã xây dựng lại `scene.xml` thành công.
- Regression trên Vast: **31/31 pytest PASS**, gồm kiểm tra artifact V299 và parity PHY CUDA V298, với `UAVNETSIM_UPSTREAM_SOURCE` trỏ đúng UavNetSim commit đã ghim; log: `TARGETED_TESTS_FINAL.log`.
- Lượt chạy pytest đầu trong worktree Git bị 12 lỗi test fixture vì chưa checkout Git submodule tại chính worktree Vast. Đây là lỗi **thiếu mã upstream cho test**, không phải kết quả sai PHY: khi đặt `UAVNETSIM_UPSTREAM_SOURCE=/workspace/UavNetSim_V297_PIN_C2703F24` và xác nhận SHA, toàn bộ 31 test đạt. Nếu clone thông thường, hãy dùng `git submodule update --init third_party/UavNetSim`.
