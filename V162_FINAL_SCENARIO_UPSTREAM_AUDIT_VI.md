# V162 — KIỂM TOÁN CUỐI KỊCH BẢN UAV / UavNetSim-V2 / CUDA STREAM / TRAINING GATES

**29/11/2026; nguồn code kiểm toán được chốt theo Git commit, không phải suy đoán về source.**

## 0. Khóa cứng và phán quyết giới hạn

- Kịch bản V157/V160 **ĐÃ FREEZE**: Git annotated tag `scenario-v157-v160-frozen-20261129` → commit `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`.
- V161 code `9f1628e276703808a94f8bffbc173fa1c8c0f896`. V162 sửa lại **chỉ đường init held-out và test bảo trì** ở nhánh độc lập `experiment/v162-upstream-parity-heldout-init-20261129`, commit `e7bdc2ddcf3282da9a544a80d7455f4b23c16a4a`.
- Frozen V157 YAML SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530` và canonical learner SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`: **không thay đổi**.
- **GO scoped**: chạy Pilot học MATD3/MASAC trên V162 sau khi đọc log GPU cuối. **KHÔNG** tuyên bố 0 bugs tuyệt đối, UavNetSim packet-event matching, chính xác RF ngoài đời, hay hội tụ/trội thuật toán khi chưa chạy 5 seeds.
- ZIP V162 do người dùng tải lên: SHA256 `b079698c29dcad5a987ce3ec3d1706d115f7d6b85d87aaa106aefafffea678d4`, 4 entries (3 tệp kèm manifest), chỉ là báo cáo+micro-patch, không phải toàn bộ source. Trích dẫn nó đúng với giới hạn xuất xứ này.

## 1. Kiểm thử lỗi V162 và nguyên nhân

| ID | Triệu chứng trước sửa | Căn nguyên | Giải pháp xác minh | Thay đổi mô phỏng |
|---|---|---|---|---|
| EVAL-INIT-STREAM | V161 `evaluate_policy_heldout` bọc `world.step` trên PyTorch-owned CUDA stream, nhưng `WarpParallelMissionV80(params)` đặt ngoài `ScopedStream` | Khởi tạo Warp trên default stream có thể lệch với non-default Torch stream. Đây là **nguy cơ ordering** có cơ sở, chưa chứng minh V161 gặp race làm sai reward. | `scripts/gpu/episode_metrics_v87.py`: borrow `torch.cuda.current_stream(torch.device(world_device))` → `wp.stream_from_torch` → `wp.ScopedStream` quanh constructor; CPU giữ branch cũ. `test_v162_heldout_init_stream_and_upstream_airtime.py` **FAIL trước**, PASS sau, GPU non-default held-out 8×1000/algorithm có log. | **0** (YAML, shield, network, reward, learner unchanged) |
| FALSE-POSITIVE-TEST | Sau khi thêm comment `world.step()`, V161 test `code.count("world.step(")==2` báo 3 | Dùng string matching đếm cả comment, không phải AST calls. **Lỗi test, không phải lỗi physics.** | Đổi test V161 sang AST xác nhận đúng 2 `world.step` call, và có một call bên trong `wp.ScopedStream`. Lưu nguyên log 1 fail ở Ubuntu/Vast trước patch test. | **0** |
| UPSTREAM-DATA-AIRTIME | Báo cáo tải lên viết DATA 1024 B = “4.328 µs” trong khi upstream packet chứa 8656 bits ở 2Mbps | Nhầm **milli- với microsecond** | `(8192+160+112+192)/2e6*1e6 = 4328 µs = 4.328ms`; upstream ACK 240bits / 2Mbps = 120µs. Test bảo vệ. | **0** (lỗi báo cáo, không có bằng chứng Warp tính nhầm DATA upstream vì payload khác) |
| UPSTREAM-NOISE-BITWISE | Báo cáo tải lên nói nhiệt nhiễu bằng nhau “từng bit” | YAML làm tròn decimal, upstream tính `10**((dBm-30)/10)` | Upstream `4.3895770929315463e-13`; YAML `4.38957709293155e-13` W, chênh tương đối `8.0511e-16`, float64 hex khác. Đúng về numeric tolerance, **không bit-identical**. | **0** (không đụng YAML để ép float bit) |

Nguồn kỹ thuật của scoped stream: NVIDIA Warp PyTorch Interoperability,
https://nvidia.github.io/warp/latest/user_guide/interoperability/pytorch.html .
Quy tắc reproducibility: lưu cả prepatch FAIL và postpatch PASS; chỉ gắn trạng thái PASS nếu exit code =0.

## 2. Đối chiếu upstream **mã thật** Zihao-Felix-Zhou/UavNetSim

- Clone từ `https://github.com/Zihao-Felix-Zhou/UavNetSim`, commit cố định `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, `pyproject.toml` ghi **2.0.0**. Các hàm upstream `utils.config`, `utils.ieee_802_11`, `mac.csma_ca`, `phy.a2a`, `energy.energy_model`, `entities.drone` được đọc **trực tiếp**; hash per-file & giá trị được lưu `V162_DIRECT_UPSTREAM_SOURCE_COMPARISON.json`.
- Khớp giá trị: carrier 2.4GHz, BW 22MHz, bit rate 2Mbps, SNR threshold 6dB, TX 0.1W, CCA -82dBm, DIFS50µs, SIFS10µs, slot20µs, CWmin31, max retries5, ACK timeout180µs, ACK TX120µs, TTL10s.
- Noise power theo công thức upstream `-174 + 10log10(22MHz) + 7dB NF` tương đương numeric với YAML nhưng **không bit-identical** (vì decimal literal làm tròn).
- Upstream DATA 1024B là **payload**, cộng các header 464bits ở 2Mbps → **4328µs (4.328ms)**; V157/V161 không gửi upstream 1024B packet mà gửi **telemetry DS nén**. Vì vậy không so airtime từ hai payload khác nhau rồi gọi “mismatch bug”.
- **CSMA/CA không event-parity:** upstream `mac/csma_ca.py` sử dụng `randint(0,CW-1)` và SimPy polling/freeze, kèm ACK hold; Warp custom DCF FSM 7-state dùng inclusive `0..CW`, per-radio state, event-driven microseconds, dedicated ACK. Bianchi 2000 có cơ sở DCF/backoff lý thuyết, **không tự chứng minh cùng random stream hay exact packet traces**.
- **PHY khác có chủ đích:** UavNetSim A2A urban NLOS `alpha=3`, 12dB excess; tùy chọn Sionna RT. V157 GPU dùng exponent free-space ~2 cộng `12 dB × số buildings ray-intersect` (parametric/uncalibrated), không được xem là equivalent Sionna RT hay 3GPP.
- **Queue khác:** upstream 200; Warp baseline 64 (GPU bounded memory). **Routing khác:** upstream Greedy/DSDV/Q-learning variants; V157 HELLO/DV bitmask + GCS delivery, peer dissemination/data-mule OFF; không có learned routing/TX gating.
- **Upstream default scenario khác hoàn toàn:** 10 UAV, map600m, pin20kJ, weight100N; V157 6 UAV, map1km, 180kJ, Zeng-inspired lighter aircraft. Không được coi default upstream là benchmark trực tiếp nếu không chuẩn hóa scenario.
- **Nghiên cứu còn thiếu:** forced-collision/ACK-loss packet-level trace against upstream *actual* SimPy runtime NOT PERFORMED. Existing `v98_simpy_vs_warp_mac_parity.py` so Warp với **clean-room 7-state DES**, không phải chạy upstream UavNetSim-v2 packet events. CPU↔Warp E2E pending same destination khác nhau (CPU nhiều pending vs Warp one-src/dst gating) theo V160/V161; thay đổi sẽ đổi throughput/reward nên phải làm ablation, không sửa frozen.
- **Tính mới của paper** phải là multi-UAV search + DS + motion-only RL trong môi trường truyền thông event-driven hạn chế. Không gọi là “đã huấn luyện joint motion+communication” hoặc “copy exact UavNetSim”.

## 3. Thành phần kịch bản đang có và ranh giới

| Lớp | Cấu hình đang khóa | Gate đã có | Điều không thể suy ra |
|---|---|---|---|
| Bản đồ | 1000×1000m, 20×20 DS cells, 15 targets tĩnh; 392 cell-centres hợp lệ, 8 bị loại bởi hình học parametric, 6 UAV và 1 GCS cố định | CPU seeded E2E, CUDA E4096×1000 seeded, V161/V162 pytest | Chưa đo trên bản đồ GIS đô thị thực |
| Động học | Độ cao 50m fixed, `dt=1s`, `v_max=15m/s`, `a_max=5m/s²`, safety shield candidates66, `safe_d=50m` | Zero safety failure trong kiểm thử có seed, shield counters, CPU/GPU static source | Không bảo đảm không va chạm trong mọi seed hoặc động học 6-DoF |
| Sensing / DS | `Pd=.85`, `Pf=.03`, Dempster–Shafer raw_u16_count, AoI eta0, no Bayesian active | 392 legal coverage counters, frozen manifest, per-step tests | Cảm biến chưa calibration; bằng chứng liên tiếp 1s có thể phụ thuộc; giả định mass/Pd/Pf chưa có ablation |
| RF / NET | 2.4GHz/22MHz/2Mbps/noiseNF7dB, TX0.1W, queue64, MAC retries5, LOS/NLOS obstacle parametric, HELLO/DV, GCS DATA+ACK | surrogate DES vs Warp (not upstream); CUDA endurance; CPU E2E packet counters | Không packet-event parity với upstream, không đo Sionna-RT per-step |
| Reward | TP+25, false TP−12.5, AoI, exploration first-visit, shield and safety penalties, fin-horizon1000 | reward ledger tests, nonfinite guards | Reward priorities là design choices, không chứng minh hiệu quả MARL qua 2 updates |
| Năng lượng | E180kJ, Zeng-inspired rotary power + 15W avionics, accelerated energy OFF, all-depleted terminal | CPU stationary terminates ở step981; endurance seeded | Không có profile đo thrust/power từ airframe thực; không gọi Table I đã hiệu chuẩn máy bay |
| Learned actor | MATD3 V147 & MASAC V149, **2 continuous XY actions**, actor obs553, centralized critic3318; fixed comm, not learned | GPU learner 2-updates actor+target+heldout, exact replay E1024/B2048 smoke from V161 | Chưa đo multi-seed convergence, sample efficiency, Q1 claims |
| Logging/training | CPU FP32 replay R500K ~12.409GiB, 1024 env, B2048, 4 updates/vector step; `forensic.optimizer.jsonl` contains opt-in grad L2 after V161 | E1024 microbench with 3,072 rows from V161 + GPU heldout V162 | Ring buffer giữ 488.28/1000 vector steps, aliasing mới là **rủi ro**, chưa có bằng chứng cyclic critic failure |

## 4. Bài báo đã xác thực để trích, đúng vai trò

1. Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles, 2024, https://ieeexplore.ieee.org/document/10388472 . **DS-belief map và target search**; không bảo chứng DCF hay packet trace.
2. Yong Zeng et al., *Energy Minimization for Wireless Communication With Rotary-Wing UAV*, IEEE Transactions on Wireless Communications, 2019, https://ieeexplore.ieee.org/document/8663615 . **Cơ sở công thức công suất**; không xác thực pin/airframe V157 bằng đo thực.
3. Giuseppe Bianchi, *Performance Analysis of the IEEE 802.11 DCF*, IEEE JSAC, 2000, https://ieeexplore.ieee.org/document/840210 . **DCF analytical backoff**; không có SimPy/UavNetSim exact implementation parity.
4. *Joint Trajectory Planning and Channel Selection for AoI Minimization in Multi-UAV-Assisted IoT Networks*, IEEE TWC, 2026, https://ieeexplore.ieee.org/document/11371591 . **Ví dụ learned joint trajectory/channel action**; khác rõ baseline XY2.
5. *AoI- and DS-Enhanced Cooperative Search for Multi-UAV Systems Under Spatially Structured Communication Constraints*, Electronics 2026 15(9)1875, https://www.mdpi.com/2079-9292/15/9/1875 . **Related search DS/AoI/comm**, không tự gắn Q1 nếu chưa kiểm chứng phân ngành/năm.
6. Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice*, NeurIPS 2021, https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html . **5-seed report IQM/stratified bootstrap**, không dùng điểm 1 seed để tuyên bố vượt trội.
7. NVIDIA Warp PyTorch interoperability, https://nvidia.github.io/warp/latest/user_guide/interoperability/pytorch.html . **Sử dụng shared nondefault CUDA stream**.

Lưu ý: venue uy tín không đồng nghĩa mặc nhiên phân loại CORE A* cho mỗi paper; CORE A* thường áp dụng hội nghị, không phải nhãn IEEE Journal.

## 5. Những kết luận có đủ bằng chứng / việc tiếp theo

**Đã giải quyết ở tầng code**: initialization held-out Warp stream; test static string false positive; thêm regression chống nhầm airtime và nhiễu. Kịch bản V157 không thay đổi byte nào.

**Không nên sửa thêm kịch bản trước Pilot**: RF alpha, queue64, CW inclusive, non-peer dissemination, data-mule, action XY2, reward, DS mass, safety shield, budget energy. Chúng là scope đã khóa/design assumptions; mọi thay đổi tạo **scenario variant** và cần refreeze/ablation riêng.

**Pilot chính thức chưa chạy**; test GPU training 2 gradient steps + E1024 minibatch chỉ chứng minh pipeline chạy. Giữ lại `seed44`, pilot 2.000–3.000 episodes MATD3/MASAC, preflight RAM, gradient log, actor saturation, return & coverage/AoI, collision + shield rate và validation/heldout riêng. 5 seeds 44..48 sau khi Pilot đủ log; matched env transitions *và* optimizer updates, rliable IQM+95% CI. Khuyến nghị tránh nạp W&B/HF raw secrets vào ZIP hoặc Git.
