# V298 — UavNetSim A2A + Warp GPU cho kịch bản MATD3 UAV

**Ngày:** 06/12/2026. **Nhánh:** `experiment/v298-uavnetsim-warp-a2a-mac-20261206`.

## Kết luận có căn cứ

V298 **đã tích hợp được mô hình PHY UavNetSim A2A (`free_space/urban`), lựa chọn cận CW đúng theo upstream và opt-in strongest-signal capture vào mô phỏng Warp GPU và launcher MATD3**. Đã chạy được train+held-out 1.024 môi trường; baseline 95D vẫn giữ; đã đối chiếu công thức với mã gốc và kiểm tra CUDA trên GPU thật.

**Chưa phải phiên bản UavNetSim-Warp đầy đủ hoặc đạt toàn bộ packet-event parity.** Routing HELLO/path-vector vẫn tùy biến (không phải DSDV/Greedy nguyên bản); DATA evidence 62×8 byte và E2E ACK vẫn thuộc ứng dụng DS của dự án; queue64 khác upstream 200; scheduler và retry/TTL vẫn khác; Sionna RT chưa được port. Không được ghi trong paper rằng toàn bộ UavNetSim đã được port đúng bit/packet.

Mã nguyên bản UavNetSim được ghim bằng Git submodule `third_party/UavNetSim` tại commit:
`c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
Mã nguồn https://github.com/Zihao-Felix-Zhou/UavNetSim, MIT License (giữ thông báo giấy phép, `third_party/UavNetSim/LICENSE`). Cách clone gồm submodule:
`git clone --recurse-submodules -b experiment/v298-uavnetsim-warp-a2a-mac-20261206 https://github.com/truongdaoanhduy/uav_network.git`.
Nếu đã clone, chạy `git submodule update --init third_party/UavNetSim`.

## Các bước đã triển khai

### 1. PHY theo hàm thật của UavNetSim

Source nguyên bản: `third_party/UavNetSim/phy/a2a.py:path_gain` và `third_party/UavNetSim/phy/sionna_rt.py:A2AChannelModel._estimate`. Nó dùng `Airspace.has_line_of_sight` để xác định LoS. Gain tại reference distance 1m là `G0=(c/(4πf))²` với `f=2.4GHz`:

- LoS, `free_space`: `gain = G0 / max(d,1)^2`.
- NLoS, `urban`: `gain = G0 / max(d,1)^3 × 10^(-12/10)`.

Port GPU V298 giữ đúng dạng này, kế thừa hình học rectangular-slab từ dự án:
- `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`: opt-in model `uavnetsim_a2a` = ID 4.
- `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` và `mission_v79_parameters.py`: validate/mapping.
- `research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml`: YAML riêng dựa trên V293; không sửa YAML đã freeze.
- Hard blackout 3 vùng và geometry procedural vẫn là **phần mở rộng của dự án**, không phải có nguyên như vậy trong upstream UavNetSim.

**Parity PHY thực sự đã chạy:**
- 10 so sánh trực tiếp (`blocked`×5 distance) với UavNetSim gốc `path_gain` từ Python subprocess, nguồn pin xác nhận bằng `git rev-parse HEAD`.
- 32 cặp ngẫu nhiên giữa Warp CUDA và chính hàm upstream `path_gain`, so `rtol=4e-5`.
- 400 cặp link trên cảnh phẳng có **1 building hình chữ nhật**, so `UavNetSim Airspace.has_line_of_sight` thật và `segment_box_hit`: **0 mismatch**.
- Không chứng minh giống nhau cho địa hình thật/OSM, nhà phi chữ nhật hoặc multipath Sionna RT.

### 2. MAC

Code UavNetSim gốc `mac/csma_ca.py` lấy `backoff=random.randint(0,CW-1)*slot_us`. V296 mặc định `cw_inclusive_upper=1` (support `[0,CW]`), V298 chọn `0` (`[0,CW-1]`). Upstream SINR per-packet có capture khi hai senders cùng phát; V298 opt-in `enable_strongest_capture=True` từ kernel đã tồn tại. Đây chỉ là **cải thiện một số hành vi so với upstream**, chưa đầy đủ vì:

- MAC scheduler UavNetSim dựa trên SimPy; Warp custom event machine.
- Packet gốc UavNetSim mặc định 1.024-byte payload; V298 dùng DS evidence frame 1–62 entries và different airtime.
- UavNetSim hop TTL khi retry khác Warp hiện hành, parity counterexample ở V297 vẫn chưa được xử lý.
- Queue Warp64 khác UavNetSim200.
- V298 strongest capture xử lý slot đồng thời; không chứng minh bất kỳ capture timing khác cũng giống upstream.

V298 **khóa chặt** lựa chọn `obstacle_model=uavnetsim_a2a` với `cw_inclusive_upper=0` và `enable_strongest_capture=True`, cả trong train, validation và held-out. Nếu không khớp, ném ValueError; do đó tránh gắn nhãn UavNetSim cho một thí nghiệm dùng PHY/MAC khác.

### 3. HELLO và observation Actor

HELLO là control message cần cho neighbor discovery, route advertisement, route expiry; nó khác DATA và E2E ACK.

Trong V298, sender giữ bản chụp vị trí XY / vận tốc XY khi bắt đầu phát HELLO; receiver chỉ cập nhật cache peer sau khi gói đi qua PHY/MAC thành công. TTL cache 2 giây và HELLO interval 0.5 giây trong Warp; 95D Actor có 5 peer ×7 = 35 chiều tại obs[16:51]:
`[Δx, Δy, Δvx, Δvy, valid, age, distance]`. Sắp theo peer nhận biết gần nhất, không cần biết trực tiếp tọa độ thật của UAV khác.

**Đánh giá tính cần thiết:**
- **HELLO để chạy mạng/routing:** Có, cần một giao thức tương đương để khám phá/duy trì tuyến, nhưng không bắt buộc routing table nằm trong Actor.
- **5×(Δx,Δy,Δvx,Δvy):** hữu ích để Actor có phản ứng với láng giềng và va chạm; giữ trong đối chứng hiện tại.
- **`valid` và `age`:** giữ vì thông tin stale/không có phải phân biệt với peer ở 0m.
- **`distance` mỗi peer:** có thể tính lại từ Δx/Δy, **5 chiều dư về mặt toán học**.
- **Không có bằng chứng từ ablation train 95D/90D/60D rằng 35D HELLO chắc chắn cải thiện performance hay chữa tanh saturation.** Nếu test, giữ network HELLO hoạt động và chỉ mask feature đầu vào Actor để tách tác động observation khỏi thay đổi mạng.

HELLO telemetry V298 thêm 20B/80µs so với HELLO legacy (440 µs vs 360 µs ở 2Mbps); overhead là trade-off cần công bố.

### 4. PHY A2A vs Sionna RT

| | UavNetSim A2A | UavNetSim Sionna RT |
|---|---|---|
| Cơ chế | Suy hao giải tích theo khoảng cách và flag LoS/NLoS | Ray tracing dựa trên scene 3D/material |
| Hiệu ứng | Path loss free-space / urban, không mô hình multipath cụ thể | Theo cấu hình có LoS/reflection/diffraction/refraction/multipath |
| Tốc độ & độ phức tạp | Thường nhẹ hơn, phù hợp 1024 env batched GPU | Đòi hỏi xây dựng scene và cập nhật RT/channel snapshots |
| Code gốc | `phy/a2a.py` + `A2AChannelModel` | `phy/sionna_rt.py` `OnlineSionnaRtChannelModel` |
| V298 | **Đã port A2A sang Warp** | **Chưa port / chưa chạy** |

UavNetSim gốc mặc định `CHANNEL_MODE="online"` nhưng hỗ trợ `"a2a","hybrid","on_demand"`. Dùng mode A2A **vẫn là UavNetSim-supported channel model**, không yêu cầu tự tạo công thức mới. Nhưng không được gọi mode này là Sionna RT.

### 5. Full-flow GPU kết quả thực tế

Tất cả chạy trên NVIDIA RTX 3060 với `FP32`, dùng CUDA Warp. V298 train+held-out:
`python -m scripts.gpu.run_v298_uavnetsim_warp_matd3 --algorithm matd3 --envs 1024 --steps 40 --batch-size 2048 --learning-starts 4096 --replay-capacity 500000 --updates-per-step 4 --log-interval 10 --seed 44 --eval-seed 55 --eval-episodes 8 --world-device cuda:0 --learner-device cuda:0 --allow-experimental-physics --output /workspace/v298_output.json`.

- Smoke 128 env×8 steps và 1.024 env×8 steps: GPU pass, actor obs 95D finite. 1.024 env có 43.008 non-silent communications, 43.008 delivered DATA packets to GCS, 86.363 MAC ACKs, 10.121 retries, 0 overflow. **DATA count không phải số target GCS xác nhận**.
- MATD3 1.024 env×40 steps: 40.960 transitions, 148 learner updates, elapsed16.515 sec, held-out seed55 8 episodes complete, 0 full15. Không có BN.
- V295 control 1.024 env×40 steps, same seed44/eval55 and same config, differs exactly **3 world parameters**:
  1. `obstacle_model: rooftop_knife_edge → uavnetsim_a2a`;
  2. `cw_inclusive_upper: 1 → 0`;
  3. `enable_strongest_capture: false → true`.
  All `learner_hyperparameters` equal; same training source commit `083691b89ecab866960ecd0962dd1621aac404ee`.

| Metric | V295 control | V298 A2A/MAC |
|---|---:|---:|
| Eval mean return (8 ep) | −22,192.39 | −22,244.90 |
| Eval team coverage (%) | 12.28125 | 12.28125 |
| Eval GCS target delivery (%) | 5.0 | 5.0 |
| Eval full-15 success | 0/8 | 0/8 |
| Tanh saturation at train step40 | 100% | 100% |
| Elapsed training+eval (s) | 16.786 | 16.515 |

**Không thể kết luận V298 tốt hơn, nhanh hơn, hội tụ hay có ý nghĩa thống kê** dựa vào 8 episode, 1 seed, 40 steps. Safety gate pass=false, scientific status convergence unproven.

### 6. Bộ kiểm tra và minh chứng

**52 tests PASS**, rerun trên RTX 3060 với UavNetSim gốc pinned:
- `tests/test_v298_uavnetsim_a2a_backend.py` includes original PHY oracle and original Airspace LoS comparison;
- `tests/test_v298_uavnetsim_launcher.py` config/launcher non-regression;
- `tests/test_v250_rooftop_phy.py`, `tests/test_v287_zhang_eq26_footprint.py`, `tests/test_v295_benchmarl_matd3_reference.py`, `tests/test_v89_hello_no_oracle.py` preserve neighboring behavior.

`docs/V298_UAVNETSIM_WARP_A2A_MAC_GPU/TARGETED_REGRESSION.log` is exact pytest stdout.
`V298 comparison` scope: only PHY A2A matching + 2 MAC fixes; full DSDV / packet/SimPy parity remains **NOT PROVEN**. V297 previous documented strict nonparity counterexamples remain relevant.

### 7. Cách chạy lại

Clone project với submodule:
`git clone --recurse-submodules -b experiment/v298-uavnetsim-warp-a2a-mac-20261206 https://github.com/truongdaoanhduy/uav_network.git`

Ở root của repo sau khi cài project requirements (GPU PyTorch + NVIDIA Warp), chạy train V298:
`python -m scripts.gpu.run_v298_uavnetsim_warp_matd3 --algorithm matd3 --envs 1024 --steps 40 --batch-size 2048 --learning-starts 4096 --replay-capacity 500000 --updates-per-step 4 --seed 44 --eval-seed 55 --eval-episodes 8 --world-device cuda:0 --learner-device cuda:0 --allow-experimental-physics --output /tmp/v298_matd3.json`

GPU smoke:
`python scripts/gpu/v298_uavnetsim_warp_a2a_smoke.py --envs 128 --steps 8 --device cuda:0 --output /tmp/v298_smoke.json`

Source parity test:
`export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"`
`python -m pytest -q tests/test_v298_uavnetsim_a2a_backend.py tests/test_v298_uavnetsim_launcher.py`

For V295 frozen control:
`python -m scripts.gpu.run_v295_matd3_reference --algorithm matd3 --envs 1024 --steps 40 --batch-size 2048 --learning-starts 4096 --replay-capacity 500000 --updates-per-step 4 --seed 44 --eval-seed 55 --eval-episodes 8 --world-device cuda:0 --learner-device cuda:0 --allow-experimental-physics --output /tmp/v295_control.json`

### 8. Reviewer-ready attribution, accurate scope

Bản mô tả trung thực: *"We use the UavNetSim-v1 A2A free-space/urban path-gain model in a GPU-accelerated NVIDIA Warp environment and align the CSMA/CA contention-window support and strongest-signal capture with selected upstream behaviors. We validate A2A link-gain calculations against the original UavNetSim implementation. Routing, packetized Dempster–Shafer evidence exchange and end-to-end acknowledgments remain project-specific extensions; full packet-event equivalence with UavNetSim has not been established."*

Do **not** replace MATD3/TD3/DS/Zhang/Xue citations with UavNetSim citations. Cite UavNetSim as **network A2A reference** and report the Warp changes honestly.

## 9. Artifacts

- `MATD3_E1024_S40_SEED44.json`, `MATD3_E1024_S40_SEED44.progress.jsonl`, `MATD3_E1024_S40.log`
- `V295_CONTROL_E1024_S40.json`, `V295_CONTROL_E1024_S40.progress.jsonl`, `V295_CONTROL_E1024_S40.log`
- `GPU_SMOKE_E128_S8.json`, `GPU_SMOKE_E1024_S8.json`
- `third_party/UavNetSim/LICENSE`
- `TARGETED_REGRESSION.log`

No production V296 defaults silently changed. No direct learned transmission power or learned communication action added, per user preference. Baseline network still has own HELLO-DV and custom DS-app protocol pending future port if a *complete* UavNetSim-Warp implementation is necessary.
