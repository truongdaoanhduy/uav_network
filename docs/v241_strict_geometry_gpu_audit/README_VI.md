# V241 — KIỂM TOÁN XUNG ĐỘT HÌNH HỌC, PHYSICAL NETWORK VÀ FULL PIPELINE (CPU + CUDA)

**Trạng thái được kiểm tra:** nhánh `experiment/v241-strict-geometry-phy-gpu-audit-20261204` của `uav_network`, kế thừa V240. Không sửa V235/V240 đã lưu. Đây là **kiểm toán và smoke training**, **không phải chứng minh học hội tụ hoặc success 30/30**.

## 1. Quy tắc geometry được thực thi trên source thật

| Thành phần | Số lượng và kích thước | Quy tắc xung đột | Kết quả |
|---|---|---|---|
| GCS | 1 tại (0,0,0) | Không di chuyển và không sinh target gần GCS | PASS |
| UAV | 6 UAV ở cao 50m; khởi tạo X/Y trong bán kính **150 m** | X/Y nằm trong phần tư hình tròn GCS; mỗi cặp UAV cách nhau **hơn 50m**; chừa biên 10m | PASS |
| Target | **30 target** tĩnh tại tâm các ô 50m của lưới 20×20 | Không trùng ô với nhau, không nằm trong footprint công trình, mỗi target cách GCS **≥201m**; lấy mẫu *không hoàn lại* trong tập legal cell | PASS |
| Obstacle | **15 hình hộp chữ nhật**, rộng 70–120m, dài 80–140m, cao 75m | Hai footprint không chồng lấn và có khoảng hở tối thiểu 20m trên một trục tách; công trình không lấn vùng launch (bán kính 160m từ GCS) | PASS |
| No-network | **7 hình tròn** bán kính 100–140m | Hai hình tròn không có phần diện tích chung; tâm phải cách nhau ≥ tổng bán kính; toàn bộ blackout không phủ vùng launch R150m, thêm 5m đệm | PASS |

**Phân biệt giữa các nhóm:** vùng *no-network* được phép giao với khu footprint *obstacle* và cũng có thể chứa một *target*. Đây là chủ ý môi trường: obstacle cản **chuyển động/LOS**, no-network cắt **liên lạc radio tại vị trí UAV**, nhưng UAV vẫn có thể đi qua để quan sát target rồi ra vùng có mạng trước khi gửi. Yêu cầu cấm chồng lấn giữa **các đối tượng cùng nhóm** được đảm bảo; nếu đòi cấm giao nhau giữa *mọi nhóm* thì đó là một bài toán kịch bản khác cần thay đổi phân bố không gian.

Vùng blackout có thể *tiếp xúc tiếp tuyến* (gap=0) nhưng **không giao diện tích**; công trình vẫn có khoảng hở 20m.

## 2. Thuật toán chọn vị trí và lý do sửa

**Trước V241**: GPU lấy ngẫu nhiên một ID trong 400 ô; nếu ô lặp, thuộc obstacle, hoặc gần GCS thì bỏ và thử lại. Giới hạn 300 proposal có xác suất hết lượt thử (fail-closed), dù thực tế vẫn còn hơn 30 ô hợp lệ. CPU thì đã lấy `rng.choice(legal_cells, replace=False)`.

**V241**: Warp sử dụng **reservoir sampling (Algorithm R)** trên những ô `target_legal_mask[e,cid]=1`, chỉ đi qua 400 ô một lần, chọn **N=30** ô **không hoàn lại**. Mỗi ô legal có xác suất được chọn `N/L`, L là số ô legal. Đây là mẫu đều trên tập ô hợp lệ, không có target trùng nhau. Nếu L<30, reset báo lỗi rõ ràng thay vì sinh thiếu target. Các cấu hình legacy khác giữ nguyên nhánh cũ.

Với các hình học khác, V240/V241 đã có *rejection sampling* + retry cho từng obstacle, retry cả đội UAV và retry cả layout blackout khi có va chạm. Tất cả retry đều có giới hạn; quá giới hạn thì fail-closed chứ không tự hạ số đối tượng. V241 giữ những quy tắc này.

### Điều kiện toán học

- GCS `(0,0)` và target `t_i=(x_i,y_i)`: `sqrt(x_i²+y_i²) ≥ 201 m`, `cell_id_i != cell_id_j`.
- Hộp chữ nhật i/j trục song song, nửa rộng `hxi`, nửa dài `hyi`: để không chồng lấn và có khoảng hở 20m, cần `abs(xi−xj) ≥ hxi+hxj+20` **HOẶC** `abs(yi−yj) ≥ hyi+hyj+20` (đến sai số FP32).
- Blackout tròn: `sqrt((cxi−cxj)²+(cyi−cyj)²) ≥ ri+rj`.
- UAV xuất phát: `||u||₂ ≤150m`; `||ui−uj||₂ >50m`; các 15 hình chữ nhật và 7 vùng blackout nằm ngoài vùng launch được quy định.

## 3. Hình học tác động đến PHY / MAC / Safety / sensing như thế nào?

**PHY** không đổi công thức cơ bản. Trong chế độ `multi_obstacle`, với đường truyền từ radio i sang j qua **K** khối hộp chữ nhật, hệ số kênh:

`g_ij = (c/(4π f_c))² × 1/max(d_ij,1m)² × 10^(−12K/10)`.

Ở đây `d_ij` là khoảng cách **3D** giữa radio, `f_c=2.4GHz`, `K` đếm các hình hộp **thực sự giao đoạn đường truyền trong không gian [x,y,z]**, chiều cao obstacle cố định **0–75m**. Mỗi công trình chắn = thêm 12dB suy hao (theo giả định thiết kế V240); **không biến các hình chữ nhật thành hình tròn trong PHY**. Nếu i hoặc j đang ở trong no-network thì `g_ij=0`, kể cả khi các vật cản khác cũng nằm trên đường truyền; không cộng thêm penalty vào công suất khi gain đã bằng 0.

**Test số học thực trên Warp CPU/CUDA**:
- Link dài 300m, cao 50m, chắn bởi **2 hộp** => suy hao **24 dB** so với LOS (gần bằng hệ số `0.003981`).
- Giữ khoảng cách 300m, đưa hai đầu đường truyền lên cao 100m (>75m) => LOS, không tính chắn vật thể.
- Một đầu link nằm trong no-network => mọi gain liên quan đầu đó bằng 0, đúng cả chiều tới/về.
- Kiểm thử NumPy độc lập so với Warp CPU/CUDA của hình học này PASS, không phát hiện sai công thức hay áp dụng nhầm độ cao âm do encoding `[cx, cy, halfwidth, -halflength]`.

**MAC/routing:** CSMA/CA, HELLO, ACK, queue, hop/routing và thời gian PHY nhận cùng gain mới; không chỉnh công thức hay định dạng packet. Hình học thay đổi **chất lượng/đứt link** và từ đó ảnh hưởng lượng packet nhận, delivery và AoI, không làm đổi kiến trúc protocol.

**Safety Shield:** sử dụng đoạn quỹ đạo quét so với AABB 2D có khoảng nở vật lý khoảng 2m, cùng ràng buộc tường 10m, phân tách UAV 50m, giới hạn tốc độ 15m/s, gia tốc 5m/s². Vì UAV bay ở 50m < chiều cao hộp 75m nên bắt buộc tránh footprint công trình. Các test collision legacy + episode CUDA không ghi nhận safety failure.

**Sensing và DS:** UAV quan sát ô cách không quá 50m; ray từ UAV 50m đến tâm ô mặt đất 0m được chặn bởi hộp 3D 0–75m. `Pd=0.9`, `Pf=0.1`, bằng chứng tích lũy DS và truyền về GCS vẫn giữ cơ chế cũ. Việc loại target khỏi bán kính 201m chỉ thay **truth/target legal mask**; số target trong terminal được truyền động đúng `30`, không dùng cứng `25` từ V240.

**Reward/metrics:** Delivery xác nhận từ DS ở GCS, Coverage và AoI dựa trên ledger thực. `team_coverage_legal_pct` và `gcs_delivered_coverage_legal_pct` dùng đúng các ô có thể đặt target; `team_coverage_pct` tính trên cả 400 ô. **Lưu ý thiết kế**: `first_visit` exploration reward hiện vẫn trả thưởng cho ô được quét lần đầu kể cả vùng cấm đặt target quanh GCS. Đây là phần thưởng *khám phá diện tích toàn bản đồ*, không phải thưởng riêng cho khu vực có target; nên ghi rõ trong paper hoặc nghiên cứu ablation trước khi sửa reward (sửa vào lúc này sẽ thay thuật toán so sánh).

## 4. Các kiểm thử thật và số liệu

### 4.1. GPU RESET STRESS

Máy Vast **NVIDIA GeForce RTX 3060 Ti** (VRAM 8GB), Warp 1.18.0, PyTorch 2.7.1+cu118. Cài `requirements.txt` trước khi chạy, sau đó cài thêm `warp-lang==1.18.0` và pytest vào venv.

- **2,560 reset CUDA**, 5 seed `[44, 45, 46, 47, 48]`, 128 world/seed × 4 init/reset.
- **0**: lỗi geometry, số target, vị trí UAV, khoảng cách cặp UAV, sai kích thước obstacle, obstacle trùng nhau, obstacle xâm phạm vùng GCS, blackout trùng nhau, blackout phủ GCS/UAV spawn, target sai legal mask hoặc target bị trùng.
- **0** trường hợp trùng cả đội UAV trong tập sample này, trong khi seed/world XOR ở V240 cũ từng gây lặp.
- Khoảng cách UAV gần nhất 50.00135 m; target gần GCS nhất 215.06 m; khoảng cách hai blackout đến khi tiếp tuyến được chấp nhận (gap nhỏ nhất 0.00 m).

**CPU ↔ GPU cùng seed** (8 world, seed44):
- UAV, blackout, truth 30 target, target reservoir: **byte-identical**.
- Tâm/kích thước obstacle: max sai số FP32 `0.000061035` m.
- Channel gain: max sai số tuyệt đối `7.105e-15`. Không diễn giải khác biệt bit FP32 là lỗi vật lý.

**Bài test:** CPU `171 passed, 10 skipped, 75 subtests`; chạy lại riêng `tests/test_v241_invariants_and_physics.py` trên Vast CUDA => **11 passed, 0 skipped** (gồm 3 test CUDA thật). Đây là scope đã chạy, không phải toàn bộ test suite repo.

### 4.2. FULL EPISODE Warp CUDA (đường đi scripted, KHÔNG học)

`gpu_cuda_sweep_1000_s44_e4.json`: 4 world ×1000 bước, full PHY/MAC, shield, sensing, DS, reward, termination. **0 failed / 0 MAC overflow; 4/4 truncate ở bước 1000.** GCS xác nhận [20, 21, 16, 17] target /30 theo world. Đây là một phép thử khả năng chạy toàn pipeline, không phải success rate policy RL.

### 4.3. TRAINING MATD3 và MASAC THỰC SỰ TRÊN CUDA

**Cùng cấu hình:** seed44, 8 world, 1000 vector-steps, `batch=64`, `learning_starts=64`, `replay_capacity=8192`, `updates_per_step=1`, `canonical_continuous`, world/learner CUDA0. Đã có **993 learner update** và **8000 transition** cho từng thuật toán. `integration_pass` và `safety_gate_pass` đều true.

| Metric ở 8 completed episodes, sau smoke training 1000 bước | MATD3 | MASAC |
|---|---:|---:|
| Learner update | 993 | 993 |
| Episodes completed / horizon truncate | 8/8 | 8/8 |
| Safety failure | 0 | 0 |
| Return (mean) | -53.25 | 312.29 |
| GCS delivery % (mean) | 30.83% | 33.75% |
| Team coverage % (mean; all 400 cells) | 32.03% | 30.94% |
| Battery còn lại % (mean) | 1.09% | 11.11% |
| Full 30/30 target successes | 0/8 | 0/8 |

**Không kết luận MASAC tốt hơn MATD3** từ smoke này: chỉ 1 seed, 1000 bước, không có held-out evaluation, chưa hội tụ. Đáng chú ý pin MATD3 rất thấp cuối horizon (khoảng 1.09%), có thể trở thành giới hạn performance khi tăng horizon. False confirmed cells ở MATD3 trung bình 0.125 ô; không tự ý thay `Pd/Pf` hay reward.

## 5. Các giới hạn đã xác định

1. **Mọi seed / mọi hành động chưa được chứng minh an toàn tuyệt đối**: stress theo 2560 reset + 1k bước/episode; với geometry infeasible generator sẽ báo lỗi sau số lần retry hữu hạn (fail-closed).
2. **Không phải baseline Q1 sau huấn luyện**: chưa chạy 20k episodes, 5–10 seed, held-out eval; chưa đo hội tụ, tanh saturation dài hạn hoặc xếp hạng thuật toán.
3. Blackout là **hard-outage theo vị trí endpoint**, không phải radio shadowing map được hiệu chuẩn theo công trình; hiệu quả thông tin giảm có thể lớn khi bảy vùng chiếm khoảng 30–35% diện tích, từ `real_warp_reset_v241_seed44.json`.
4. Tham số 12 dB/công trình là giả định V240 được giữ nguyên; việc thay kích thước/hình học làm thay **K** (số công trình giao line-of-sight), nên mạng bị ảnh hưởng **theo đúng mô hình**, không phải theo một công thức mới.
5. Target được mô hình là **tâm ô** (không có diện tích vật thể); ngưỡng 201m đo từ tâm target đến GCS. Tâm blackout ở **giữa ô grid 50m**, còn tâm obstacle random liên tục trên tọa độ map.
6. Pin 180kJ và horizon 1000s vẫn cần kiểm toán feasibility, vì stationary rollout V240 từng hết pin tại step981; V241 không đổi định luật tiêu hao năng lượng.

## 6. Chạy lại từ source ZIP

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install warp-lang==1.18.0 pytest
python -m pytest -q tests/test_v241_invariants_and_physics.py
python scripts/gpu/audit_v241_reset_stress.py --device cuda:0 --envs 128 --resets 3
python scripts/gpu/audit_v241_real_episode.py --device cuda:0 --mode sweep --cap 1000 --envs 4 --output /tmp/v241_full_episode.json
```

**Các tệp chứng cứ:** `gpu_cuda_5seed_2560_scene_resets.json`, `cpu_gpu_same_seed_reset_parity.json`, `gpu_cuda_sweep_1000_s44_e4.json`, `matd3_gpu_train1000_e8_s44.json`, `masac_gpu_train1000_e8_s44.json`, cùng `*.progress.jsonl`, `gpu_environment.json`, ảnh PNG/JSON và `cpu_full_episode_outward_s44.json`.

**SELF-REVIEW:** cùng một AI xây, tự review diff, chạy test. Không dùng AI thứ hai hay reviewer độc lập. Mọi tuyên bố PASS đều gắn scope/thiết bị cụ thể.
