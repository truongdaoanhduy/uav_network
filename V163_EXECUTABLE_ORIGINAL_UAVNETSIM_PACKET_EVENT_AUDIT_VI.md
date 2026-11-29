# V163 — KIỂM TOÁN PACKET-EVENT BẰNG SIMPY UavNetSim 2.0.0 NGUYÊN GỐC VÀ WARP GPU THẬT

**Ngày:** 29/11/2026 · **Kết luận:** GO cho Pilot motion-only V157/V160 (phạm vi đã khóa); **KHÔNG chứng nhận packet-event parity hoàn toàn với upstream UavNetSim**.

## 0. Phạm vi, xuất xứ và quy tắc chứng cứ

| Tài sản | Định danh bất biến |
|---|---|
| UavNetSim original | https://github.com/Zihao-Felix-Zhou/UavNetSim; git `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, `pyproject.toml version 2.0.0` |
| V162 kế thừa | `e7bdc2ddcf3282da9a544a80d7455f4b23c16a4a` |
| V163 nguồn có thêm probe/test/fixture, không sửa physics | `be6efa1ef89ff823816fa487c5d7e5e99d346ccb`; nhánh `experiment/v163-upstream-simpy-mac-packet-trace-20261129` |
| Git tag freeze gốc | `scenario-v157-v160-frozen-20261129` → `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f` |
| YAML V157 | SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530` |
| canonical learner | SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135` |

**Phân loại ba bài thử (không được nhập nhằng):**
1. **Test A – thực thi gói có kiểm soát:** gọi trực tiếp class/hàm **nguyên bản** `mac.csma_ca.CsmaCa`, `phy.phy.Phy`, `phy.channel.Channel`, `entities.packet.DataPacket/AckPacket`, `routing.greedy.Greedy.packet_reception`, `entities.drone.Drone.receive/packet_coming` trên SimPy 4.1.1. Chỉ tối giản khởi tạo Drone/Simulator bằng fixed-position fixtures; không viết lại FSM, MAC, PHY hoặc chức năng nhận/phát gói; kênh chính là A2A LoS **nguyên bản** (không SionnaRT). Source `scripts/gpu/v163_original_simpy_packet_event_probe.py`, trace JSON gốc `evidence/upstream/*.json` và `*_native_running.log`.
2. **Test B – kernel Warp thật:** `WarpCompressedRadioNetworkV67`, `gpu/kernels/events_v67.py::step_v67`, CPU và Vast RTX3060 CUDA. Thay hàng đợi ban đầu bằng 1 frame/UAV, tắt HELLO, dùng cùng physical A2A gain, ép random số slot đầu (và retry thứ hai ở ca 2 UAV) cho phép đối chứng có điều kiện; **không sửa kernel**. Trace `evidence/warp/*.json`, `evidence/gpu/final_vast/*.json`.
3. **Test C – toàn bộ Simulator SimPy nguyên bản:** `simulator.simulator.Simulator` cùng `Drone`, `Greedy`, `GaussMarkov3D`, `CsmaCa`, `Phy`, `Channel`, official `scenarios/default_scene.json` được compile bằng `main.py compile-scene ... --no-osm2world`. Chỉ `config.CHANNEL_MODE="a2a"` để không bật SionnaRT; 3 nút, 2 s, seeds44,45,46. **Đây là upstream mission của tác giả, KHÔNG phải scene, 6 UAV, 15 targets, DS hoặc GCS of V157**.

Không có test nào tuyên bố hai **môi trường đầy đủ** có cùng seed là cùng packet timeline: traffic/routing/world/PHY/payload/RNG khác nhau. Các khác biệt có cơ sở được ghi FAIL-OF-PARITY, không che dưới nhãn "PASS".

## 1. Đối chiếu sự kiện thực: truyền DATA đơn lẻ

UavNetSim upstream `utils.config.AVERAGE_PAYLOAD_LENGTH=1024*8` **BIT**; `IP_HEADER_LENGTH=160`, `MAC_HEADER_LENGTH=112`, `PHY_HEADER_LENGTH=192` bit. 2Mbps ⇒

```text
Upstream 1024-byte payload:
  DATA duration = (8192+160+112+192) / 2e6 sec = 4328 µs = 4.328 milliseconds.
Upstream 20-byte payload controlled probe (not native upstream default):
  DATA duration = (160+160+112+192)/2e6 sec = 312 µs.
MAC ACK upstream = 240 bits / 2e6 bps = 120 µs.
```

Từ upstream **mã thật**: `mac/csma_ca.py:60-139`, `phy/channel.py:75-100, 180-230`; `routing/greedy/greedy.py:102-194`. Đối với **20B payload**, sender0 RNG slot=0 tại t0, link LoS đủ mạnh:

| Trạng thái | Upstream SimPy real (µs) | Warp real CPU/CUDA (µs) | Phán quyết |
|---|---:|---:|---|
| DIFS hết | 50 | 50 | MATCH |
| DATA TX bắt đầu | 50 | 50 | MATCH |
| DATA TX kết thúc | 362 | 362 | MATCH |
| MAC ACK TX bắt đầu sau SIFS10µs | 372 | 372 | MATCH |
| MAC ACK RX hoàn thành | 492 | 492 | MATCH |
| Đã ACK đúng 1 gói | 1 | 1 | MATCH |

`tests/test_v163_original_upstream_simpy_packet_parity.py` lưu mẫu trace đầu ra thực, riêng script `v163_compare_original_simpy_vs_warp.py` assert chính xác các mốc và không che lỗi. UavNetSim 1024B có MAC delay **4.508 ms** (single TX50us + 4328us +10us+120us), khác môi trường Warp vì 312us.

**Chú ý:** single-case match là **một miền tương đồng hẹp**; không suy ra việc tất cả DCF/retry/routing cùng quá trình ngẫu nhiên. V157 locked có TX 0.1 W, NF 7dB, 2.4 GHz, 22MHz, 2Mbps, CCA -82dBm như các constants gốc. `noise_power_watt()` upstream ~4.3895770929315463e-13W, YAML `4.38957709293155e-13W`: sai số tương đối 8.05e-16, **không giống từng bit**; không sửa YAML chỉ để ép số chấm động.

## 2. P1 MODEL MISMATCH: Physical packet capture khi hai UAV cùng TX

**Vật lý có kiểm soát:** radio0 x=10m; radio1 x=34m; GCS x=42m; y=40m,z=50m. Cả hai phát cùng t=70µs → kết thúc cùng t=382µs. LoS free-space, PHY 2Mbps, target GCS. Đường sender0 32m, sender1 8m: công suất receiver của sender1 mạnh hơn **16×**, chênh **12.041 dB** (bỏ qua nhiễu rất nhỏ). Tăng từ geometry thăm dò cũ [+6.02dB] sang [+12.041dB] để kiểm tra robust, log ca thăm dò lưu `evidence/upstream/initial_capture_margin_002dB/` và `evidence/warp/initial_capture_margin_002dB/`.

| Mốc | Upstream `Channel._evaluate` theo từng `Transmission` | Warp `_start_v67/_finish_tx_v67` |
|---|---|---|
| t70 | DATA radio0 và radio1 cùng TX | DATA radio0 và radio1 cùng TX |
| t382, radio0 | SINR **−12.0412 dB**, fail | Receiver `rx_lock` đã khóa radio0, SINR không đạt |
| t382, radio1 | SINR **+12.0410 dB**, thành công (*capture*) | **Không xét lại/migrate `rx_lock` sang mạnh hơn**, fail |
| t392 | GCS gửi MAC ACK cho radio1 | **Không ACK** |
| t382 GCS successful DATA | 1/2 | 0/2 |

**Root cause kiểm chứng mã:** upstream `phy/channel.py::_evaluate(target, receiver_id)` tính overlap/interference và threshold cho **từng transmission**, hỗ trợ capture của tín hiệu mạnh đủ SINR; Warp `gpu/kernels/mac_v67.py::_start_v67` và `gpu/kernels/events_v67.py::_start_v67` giữ `rx_lock` cho frame được khóa đầu, cập nhật nhiễu chứ **không** chuyển lock cho tín hiệu mạnh hơn; `_finish_tx_v67` chỉ nhận frame đã lock. Khác ngữ nghĩa, không phải lỗi làm tròn. GPU và CPU Warp snapshots trùng ở ca này; không do GPU race. Mô hình này **không phải uplink capture-equivalent PHY**.

**Mức ưu tiên:** **P1 scientific fidelity if claiming UavNetSim packet equivalence**, không phải P0 engineering bug kịch bản frozen motion-only vì đó là surrogate riêng, tần suất capture phụ thuộc topology/collision rates thực, **chưa biết** độ nhạy reward. Nếu muốn capture-aware variant, viết **kịch bản RF/PHY ablation riêng** sau Pilot baseline (áp dụng `strongest-SINR capture` với đồng bộ start and deterministic tie-break, regression forced collisions and GPU parity) và đặt phiên bản YAML/tag mới, không thay đổi frozen V157 kernel ngầm.

## 3. P1 MODEL MISMATCH: ACK loss, TTL vs MAC retransmission

Tiêm lỗi RF chiều ngược có chủ đích: DATA đi lên GCS vẫn nhận ở PHY, MAC ACK quay về UAV bị drop. `DataPacket` giữ nguyên ID, `max_retries=5`:

| Metric | Original upstream SimPy | Warp CPU/CUDA |
|---|---:|---:|
| DATA TX attempts | 5 | 5 |
| DATA frame RX ở PHY | 5 | Hành vi lặp frame có thể nhận được |
| MAC ACK frames actually sent | **2** | **5** |
| MAC ACK correctly received | 0 | 0 |
| Upstream `ttl_exceeded` events | **3** | Không áp dụng quy tắc tương tự |
| Warp MAC retries / dropped | N/A cùng semantic | **5 retries / 1 drop** |

**Vì sao:** `mac/csma_ca.py:116-118` gọi `pkd.increase_ttl()` trên *mỗi lần phát lại cùng hop*; `Drone.receive()` chặn nếu `packet.get_current_ttl() >= n_drones+1`. Với 2 radio, giới hạn =3; 3 lần cuối vẫn qua PHY nhưng bị tầng ứng dụng chặn, không phát MAC ACK nữa. Warp chủ yếu tách MAC retries với hop-count/TTL và vẫn ACK frame nhận được; MAC drop ở retries5. Upstream cách tăng hop TTL trên MAC retransmission là **implementation choice đáng tranh luận**, không nhất thiết là định nghĩa IP TTL hợp lý. Sao chép từng dòng vào Warp sẽ làm thay đổi telemetry/data delivery, không nên.

**Nên báo trong paper:** “Under forced reverse-link MAC ACK loss, the two implementations differ in TTL and retry interactions; they are not event-equivalent.” Không gọi mọi lệch là P0 bug khi frozen scenario có thiết kế TTL riêng.

## 4. Các sai khác đã xác minh ở source nhưng chưa bao phủ bằng exact event tracing

| Mục | Upstream original (v2) | Frozen Warp V157/V162 | Hệ quả / cách công bố |
|---|---|---|---|
| DCF backoff | `randint(0, CW-1)` | `randint(0, CW)` (inclusive), `cw_max=1023` | Giữ 802.11 surrogate của riêng mình; không bit-parity |
| RNG | Python `random.Random(seed+node+5)` | Warp LCG per-(world,node) | Cùng numeric seed **không** cho cùng frame timeline; matching probe can thiệp ép first two samples |
| Busy channel | upstream `wait_idle_channel` polling 20us, `listen()` polling1us and SimPy process order | GPU deadline/event driven µs, fixed radio order | DIFS freeze/tie scheduling khác trong ca bất đối xứng |
| RX capture/collision | upstream per-TX SINR with temporal overlap ratio | Warp `rx_lock` + maximal observed interference | Capture-related P1 mismatch documented |
| ACK | upstream sender channel `simpy.Resource` giữ trong DATA+SIFS+ACK; actual RX PHY ACK separate | Warp TX then SIFS → receiver TX_ACK, channel can be sensed differently | Không cường điệu "FSM identical" |
| DATA payload | upstream 1024B + headers =4328us | telemetry DS compressed 312us typical | PHY airtime khác theo **payload**, không phải đơn vị sai trong kernel |
| Queue | upstream max200 packets | Warp bounded queue64 | Congestion/drops khác |
| Routing | Greedy, DSDV/other protocols | HELLO/DV 7-radio GCS; PEER dissemination OFF | Không có joint learned routing/TX/gating; không đòi event parity |
| RF | upstream A2A LOS alpha2; NLOS urban alpha3+12dB OR SionnaRT optional | free-space alpha2 +12dB/building intercept parametric | Không thực nghiệm SionnaRT/3GPP channel parity |
| UAV/energy scenario | upstream default 3D mobile, default 10 UAV, 600m scene, 20kJ | fixed 50m alt, XY2 actions, 6UAV, 15 targets, map1km, E180kJ | Không so throughput/PDR giữa default upstream và V157 |
| TTL | tăng trong mac_send mỗi attempt, `Drone.receive` TTL guard | hop TTL/drop/retry riêng | Bằng chứng mismatch ca ACK loss |

Cả upstream và V157/Warp đều là mô phỏng có giả định. PDR/throughput do upstream default tạo ra **không** phải so với reward/coverage V157 khi scene và traffic khác nhau.

## 5. Đã chạy FULL original upstream Simulator (không còn chỉ cleanroom/micro fixtures)

Bước đầu `python main.py run` **FAIL** vì thiếu `artifacts/scene/scene.json`: ghi nguyên log `evidence/upstream/full_simulator_initial_attempt.{exit,log}`. Giải pháp chính thức compile scene `python main.py compile-scene scenarios/default_scene.json --output artifacts/scene --no-osm2world`: PASS; `main.py run` bật A2A PHY: PASS. Sau đó thực thi `scripts/gpu/v163_original_full_simpy_a2a_trace.py` gọi **`simulator.simulator.Simulator` thật**, Greedy routing và GaussMarkov3D thật, 3 seeds; capture event bus `packet_tx_started/packet_rx_succeeded/failed/...`.

| Seed | DATA generated | E2E delivered | PDR | PHY collisions | packet events |
|---|---:|---:|---:|---:|---:|
| 44 | 36 | 35 | 97.22% | 2 | 316 |
| 45 | 32 | 32 | 100% | 5 | 325 |
| 46 | 30 | 30 | 100% | 0 | 216 |

Cấu hình đối chứng: 3 UAV, 2 s/seed, original upstream compiled demo scene, `CHANNEL_MODE="a2a"`, không bật SionnaRT, tần số và PHY constants original. Log `full_original_a2a_s44/s45/s46.json`, `.log`, `.exit` và `_native_running.log` đều lưu; upstream `artifacts/scene/scene.json` đã được biên dịch, khác scene V157.

**Interpretation:** chứng minh có thể chạy upstream thật, thu packet event từ MAC/PHY thật, chứ chưa phải 1-to-1 mission parity.

## 6. Kiểm toán Warp CPU/CUDA, binary/source checks

- Test Warp MAC kernel thực `step_v67` trên CPU và **Vast RTX3060 CUDA** 3 ca `single_312/collision_312/ack_loss_312`. Mọi nondevice field trong JSON (timeline, timestamps, queue/ack counters, seeded controls) **byte-equivalent after parsing JSON**, tự động assert. Không sửa kernel.
- Source final V163 commit `be6efa1ef89ff823816fa487c5d7e5e99d346ccb`; new scripts + source tests **7/7 PASS**; full pytest được chạy độc lập trên commit này, đối chứng sẽ nằm trong `evidence/pytest/final_full_1.log,final_full_2.log` và ZIP cold-extract.
- Extra GPU full-world `E4096 × 1000, seed46` PASS 0 safety failure, overflow, nonfinite, reward sum error. So sánh V162 `evidence/gpu/from_vast/v162_e4096_step1000.json` với V163 final same seed/motion: **toàn bộ 20 trường non-timing khớp**, chỉ có thời gian `52.257s` vs `52.406s` và world steps/s khác. Source mô phỏng, YAML, canonical learner không thay.
- Source root + research SHA manifests và policy cần **fail closed** khi build ZIP; không dùng số PASS chỉ dựa trên báo cáo người khác.
- `SOURCE_SHA256_MANIFEST.json` bắt buộc tái sinh khi thêm source. Bộ nhớ/kịch bản không đổi. V163 không thay bất kỳ action mới (vẫn 2 XY continuous actions, fixed altitude 50m, TX0.1W fixed).

## 7. Ảnh hưởng lên kịch bản freeze và phán quyết cuối

**Phán quyết tách hai ý:**

1. **GO cho kết thúc khóa kịch bản V157/V160 và chạy Pilot motion-only MATD3/MASAC** trên V163 *nếu mục tiêu paper là đánh giá chính sách chuyển động dưới surrogate DCF đã công bố đúng thiết kế*. Không có bằng chứng P0 blocker mới từ lần audit có điều kiện này; pass kernel parallel, queue bounds, reward/safety unchanged.
2. **NO-GO nếu đặt claim rằng “Warp reproduces the original upstream UavNetSim-v2 per-packet behavior with exact parity.”** Phép đo thực tế đã **phản chứng** claim này bằng capture collision và ACK-loss/TTL. Nên ghi surrogate custom GPU event-driven inspired/parameterized by original UavNetSim-v2. Cần làm PHY capture ablation và full packet-trace differential test nếu mục tiêu Q1 yêu cầu interoperability parity.

Kết quả PDR upstream 3 nodes/2s **không được gộp** với V157 6 UAV × 1000 bước; không so reward. Trong phase training, theo dõi `forensic.optimizer.jsonl` (grad norm), MASAC alpha, MATD3 saturation, critic loss, held-out discovery/delivery/AoI/coverage, replay retention E1024/R500K (~488 vector steps); **Pilot 2–3k episodes hoặc 5-seed 20k KHÔNG ĐƯỢC CHẠY trong lần audit này**.

## 8. Tài liệu nguồn & cách trích cho paper

- Original upstream UavNetSim v2.0.0 source: https://github.com/Zihao-Felix-Zhou/UavNetSim (pin commit `c2703f24`).
- Source routes `mac/csma_ca.py:60-205`, `phy/channel.py:60-260`, `routing/greedy/greedy.py:102-210`, `entities/drone.py:370-450`.
- Source Warp `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`, `mac_v67.py`, `state_v67.py`, V157 YAML active config.
- G. Bianchi, “Performance Analysis of the IEEE 802.11 DCF,” IEEE JSAC 2000, https://ieeexplore.ieee.org/document/840210 (DCF analysis only, not source parity).
- Zeng et al., “Energy Minimization for Wireless Communication With Rotary-Wing UAV,” IEEE TWC 2019, https://ieeexplore.ieee.org/document/8663615 (rotary energy formula only, not RF validation).
- SimPy official documentation: https://simpy.readthedocs.io/ (processes/interrupts/events).
- NVIDIA Warp PyTorch interoperability: https://nvidia.github.io/warp/latest/user_guide/interoperability/pytorch.html.
- Statistical RL evaluation: Agarwal et al., “Deep Reinforcement Learning at the Edge of the Statistical Precipice,” NeurIPS 2021, https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html (IQM & stratified bootstrap).
- Phân loại **CORE A\*** không mặc nhiên áp vào tạp chí Q1 IEEE; cần chứng minh category/year riêng.

**Paper-ready methodological sentence (accurate):**
> “We evaluate decentralized motion-only MARL in a CUDA/Warp-vectorized, event-driven seven-state IEEE 802.11b DCF surrogate parameterized using published UavNetSim PHY/MAC constants. Controlled original-SimPy packet-event tests verify isolated DATA/ACK timing but reveal documented differences in simultaneous-packet capture and MAC retry/TTL behavior. The surrogate is therefore not presented as packet-event-equivalent to the full UavNetSim-v2 simulator.”

Không đổi dấu thuật ngữ thành “exact UavNetSim integration” vì đó là sai.
