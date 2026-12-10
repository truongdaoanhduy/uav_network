# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V386 — DOMAIN X1 (DELTA AUDIT V385 → V386)

- **Vai trò:** Phase 1 Discovery Agent A (Độc lập)
- **Phạm vi kiểm toán:** Toàn bộ delta V385 → V386 gồm **9 file sản xuất sửa đổi**, **1 module sản xuất mới** (`scripts/gpu/one_hop_energy_ledger_v386.py`), **10 file test mới** (`tests/test_v386_*.py`), script probe `013_probe_phy_reciprocity_cpu.py`, và kiểm chứng độc lập toàn bộ **12 mục `CPU_FIX_REPRODUCED`** + **11 mục `PARTIAL_CPU_FIX`** trong `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`.
- **Nguồn đối chiếu (READ-ONLY):**
  - V386: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
  - V385: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`

---

## 1. TỔNG QUAN KẾT QUẢ & KIỂM TRA GIỚI HẠN `<= 500 LOC`

- **Tổng số lỗi / vấn đề phát hiện:** **7** (`0 CRITICAL`, **4 HIGH**, **3 MEDIUM**, `0 LOW`).
  - `BRAND_NEW_BUG`: **3** (`X1-A-02`, `X1-A-05`, `X1-A-07`)
  - `NEW_REGRESSION`: **1** (`X1-A-04`)
  - `INCOMPLETE_V386_FIX`: **3** (`X1-A-01`, `X1-A-03`, `X1-A-06`)
- **Kiểm tra tuân thủ `<= 500 LOC` (10/10 file sản xuất ĐẠT):**

| File sản xuất (V386) | LOC V385 | LOC V386 | Chênh lệch | Trạng thái (`<= 500`) |
|---|---:|---:|---:|---|
| `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` | 293 | 300 | +7 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` | 479 | 483 | +4 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | 208 | 228 | +20 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` | 278 | 291 | +13 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` | 56 | 61 | +5 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 162 | 163 | +1 | **ĐẠT** |
| `scripts/gpu/moving_network_endurance_v372.py` | 197 | 192 | -5 | **ĐẠT** |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 39 | 42 | +3 | **ĐẠT** |
| `scripts/gpu/train_one_hop_power_v365.py` | 500 | 481 | -19 | **ĐẠT** |
| `scripts/gpu/one_hop_energy_ledger_v386.py` (mới) | 0 | 67 | +67 | **ĐẠT** |

---

## 2. CÁC BẢN VÁ V386 ĐÃ ĐÓNG SẠCH 100% (GHI NHẬN CÔNG BẰNG KHOA HỌC)

1. **Phân loại airtime `HELLO` / `DATA` / `E2E_ACK` độc lập với cờ học công suất (`V385-W1-C07` & phần airtime của `V385-W3-C18`):**
   - `event_finish_v383.py:81-93` và `events_v67.py:151-160, 423-432` đã tách rạch ròi việc phân loại `data_tx_airtime_us` (chỉ đếm đúng `PKT_DATA`, không nuốt `PKT_E2E_ACK`) và `hello_tx_airtime_us` khỏi cờ `data_power_control` / `hello_power_control`, chỉ bảo vệ phần năng lượng chênh lệch PA (`*_extra_energy_j`). Cả 3 điểm (kết thúc khung, trừ carry đầu bước, cộng carry cuối bước) đều khớp đối xứng.
2. **Bảo vệ ngoài biên lưới Manhattan Blackout trong NumPy oracle (`V385-W3-C20`):**
   - `phy_v67.py:55-56` bổ sung điều kiện `if blackout_shape == 'manhattan' and (x<0.0 or y<0.0 or x>=grid_w*cell_size_m or y>=grid_w*cell_size_m): return False`, khớp chính xác từng phép so sánh với Warp `_in_blackout_v67` tại `phy_v67.py:138-139`.
3. **Chuẩn hóa tỉ lệ `radio_listen_energy_j` theo phần năng lượng thực cấp trong kernel (`V385-W4-C02` — phần kernel) và trừ `retired_reserve_writeoff` trong `moving_network_endurance_v372.py`:**
   - `radio_energy_v383.py:52-54` nhân `listen_j * (actual[e,u] / joules)` (khi `joules > 0`), đảm bảo bất biến `0 <= radio_listen_energy_j <= step_radio_energy_j`.
   - `moving_network_endurance_v372.py:78-86, 126, 145` trừ đúng `retired_j` khỏi `flight_j`, tách khóa `retired_reserve_writeoff` trong `energy_components_j`, và tránh chia cho `0` khi `total_battery_drain == 0`.
4. **Hệ số chia `/ 256.0` UQ8.8 khi `static_raw_count == 0` trong `mission_v288.py` (phần UQ8.8 của `V385-W4-C03`, `V385-W5-C02`, `V385-W5-C14`):**
   - `mission_v288.py:56, 66-68, 127` truyền `int(world.params.static_raw_count)` và nhân `1.0/256.0` khi `static_raw_count == 0`. Các phần còn lại (chốt `above[e,c]`, ground-truth, AoI decay) được tác giả trung thực giữ nguyên trạng thái `PARTIAL_CPU_FIX`.
5. **Đối xứng kênh chế độ `obstacle_model_id == 3` (rooftop diffraction) trong `phy_v67.py:196-211`:**
   - Chuẩn hóa đầu mút `(ax, ay, az)` khi `i > j` giải quyết triệt để bất đối xứng FP32 cho riêng mode 3.
6. **Chặn thưởng ảo preflight-retire & world `failed` ở trạng thái UAV đủ pin trong `train_one_hop_power_v365.py` (`V385-W4-C10`):**
   - `funded_idle_baseline_v386` loại đúng UAV bị `preflight_retire_v383 != 0`, loại world `failed`, và trừ `tx_us` khỏi `idle_exposure`, nhờ đó triệt tiêu chiết khấu TX ở trạng thái đủ pin (`battery >= joules`). (Tuy nhiên vẫn còn lỗi khi cạn pin cục bộ ở `X1-A-05` và bỏ sót `train_joint_radio_v345.py` ở `X1-A-03`.)
7. **Mẫu số `counts['target_coverage']` khi có ít nhất 1 episode chứa target (`V385-W1-C04`):**
   - `one_hop_episode_metrics_v383.py:29, 40` chia đúng cho số episode có `target_coverage is not None` thay vì tổng `episodes`. (Còn lỗi schema drift khi không có episode nào có target ở `X1-A-06`.)

---

## 3. CHI TIẾT CÁC VẤN ĐỀ PHÁT HIỆN (X1-A-01 → X1-A-07)

### [X1-A-01] Bản vá đối xứng PHY `phy_v67.py` chỉ sửa mode 3 (rooftop), bỏ ngỏ bất đối xứng FP32 ở toàn bộ các chế độ `0, 1, 2, 4` (gồm Neighbor82 `uavnetsim_a2a`)
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V386_Status:** `INCOMPLETE_V386_FIX`
- **Prior_V385_ID:** `V385-W1-C02`, `V385-W3-C07` (cả hai bị tác giả đánh nhãn sai là `CPU_FIX_REPRODUCED`)
- **File:Line (V386):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-239`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:21-75`
- **Trích đoạn code thực tế (`phy_v67.py:196-220`):**
```python
            ax,ay,az=float(xi),float(yi),float(zi)
            bx1,by1,bz1=float(xj),float(yj),float(zj)
            if obstacle_model_id == 3 and i > j:
                ax,ay,az=float(xj),float(yj),float(zj)
                bx1,by1,bz1=float(xi),float(yi),float(zi)
            dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
            ...
                if bh < 0.0:
                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                        n_blocks += 1
                        ...
                fx, fy = xi - bx, yi - by
```
- **Nguyên nhân gốc:**
  Tác giả chỉ áp dụng chuẩn hóa đầu mút (`if obstacle_model_id == 3 and i > j`) cho nhánh mode 3 rooftop, đồng thời vẫn truyền nguyên `(xi, yi, zi, xj, yj, zj)` chưa chuẩn hóa vào `_segment_hits_rect3d_height_v251` (dòng 214) và phép giao đoạn thẳng–hình trụ (dòng 219–239) cho các chế độ `0` (`binary_nlos`), `1` (`multi_obstacle`), `2` (`rf_opaque`), và `4` (`uavnetsim_a2a` — chế độ đang chạy của Neighbor82). Do phép tính `disc = bb*bb - 4*a*cc` (hình trụ) và phép cắt Liang–Barsky `(cx ± hw - x0) / dx` + nhánh `abs(dx) < 1e-9` chỉ kiểm tra `x0` trong `rect_geometry_v234.py:21-23` đều phụ thuộc vào điểm xuất phát `(xi, yi)` dưới `float32`, tia `i -> j` và `j -> i` cho kết quả chặn khác nhau.
- **Phản ví dụ định lượng (đã kiểm chứng số học FP32):**
  1. **Tòa nhà hình chữ nhật (V234/V251, dùng ở mode `0, 1, 2, 4`):**
     - `p_i = [827.2147216796875, 531.1189575195312, 50.0]`
     - `p_j = [656.5836791992188, 683.5371704101562, 50.0]`
     - `building = [672.1546020507812, 598.9105224609375, 36.15496063232422, -38.421871185302734, 75.0]`
     - Kết quả FP32: `i -> j` trả về `hit = True` (`NLoS`, suy hao thêm `EXCESS_NLOS_LIN` và bậc `dist^3` ở mode 0/4, hoặc `0.0` ở mode 2), trong khi `j -> i` trả về `hit = False` (`LoS`) $\Rightarrow$ vi phạm đối xứng điện từ nhiều bậc độ lớn (`16–30+ dB`).
  2. **Biên `|dx| < 1e-9` trong `rect_geometry_v234.py:21-23`:**
     - `p_i = [0.0, 50.0, 50.0]`, `p_j = [5e-10, 250.0, 50.0]`, `building = [-10.0, 150.0, 10.0, -20.0, 75.0]` (`dx = 5.0e-10 < 1e-9`).
     - `i -> j` kiểm tra `x0 = 0.0 <= 0.0` $\Rightarrow$ `hit = True`; `j -> i` kiểm tra `x0 = 5e-10 > 0.0` $\Rightarrow$ `hit = False`.
  3. **Tòa nhà hình trụ (`bh > 0`, mode `0, 1, 2, 4`):**
     - `p_i = [934.7283325195312, 781.2805786132812, 50.0]`
     - `p_j = [560.3102416992188, 492.6341552734375, 50.0]`
     - `building = [762.1049194335938, 605.33154296875, 33.95219421386719, 75.0]`
     - Kết quả FP32: `i -> j` có `disc = 0.0` (`hit = True`), `j -> i` có `disc = -8192.0` (`hit = False`).

---

### [X1-A-02] Module mới `one_hop_energy_ledger_v386.py` bỏ qua sentinel `ack_power_w == 0.0` và bỏ qua `tx_power_current`, gây crash `RuntimeError`
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `BRAND_NEW_BUG`
- **Prior_V385_ID:** `V385-W4-C02`, `V385-W1-C09`
- **File:Line (V386):**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:22-26, 39-41`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:5-6` và `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:37`
- **Trích đoạn code thực tế (`one_hop_energy_ledger_v386.py:22-26, 39-41`):**
```python
    base_pa=float(world.pa_dc_w)
    base_rf=float(world.params.tx_power_w)
    h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
    d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
...
    tx_scale=np.divide(tx_funded,np.maximum(tx_nom,1e-30),out=np.zeros_like(tx_nom),where=tx_nom>0)
    if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
        raise RuntimeError('V386 radio TX ledger does not balance')
```
- **Nguyên nhân gốc:**
  Trong kernel `radio_energy_v383.py:37`, công suất RF của ACK đi qua hàm `ack_tx_w_v383(dims, net.tx_power_current[e])`, trong đó quy ước `ack_tx_power_w <= 0.0` nghĩa là **kế thừa `base_w = net.tx_power_current[e]`** (`ack_rf_v383.py:1, 6`). Ngược lại, `decompose_step_energy_v386` thay trực tiếp `ack_power_w` và `world.params.tx_power_w` vào công thức `base_pa + 5.0 * (ack_power_w - base_rf)` mà không kiểm tra `ack_power_w <= 0.0` và không đọc `n['tx_power_current']`.
- **Phản ví dụ định lượng:**
  - Với cấu hình mặc định `base_pa = 1.0 W`, `base_rf = 0.1 W`, caller truyền `ack_power_w = 0.0` (chế độ kế thừa TX cơ sở), có `hu = 0`, `du = 0`, `ack_us = 1000 us` (`1 ms`), pin còn đủ:
    - `debit_actual_radio_v383` tính `ack_tx_w_v383(0.0, 0.1) = 0.1 W` $\Rightarrow$ `tx_funded = 1.0 * 1e-3 = 0.001 J`.
    - `decompose_step_energy_v386` tính `a = 1e-3 * (1.0 + 5.0 * (0.0 - 0.1)) = 0.0005 J` $\Rightarrow$ `tx_nom = 0.0005 J`.
    - `tx_scale = 0.001 / 0.0005 = 2.0 > 1.001` $\Rightarrow$ **crash ngay lập tức với `RuntimeError('V386 radio TX ledger does not balance')`**.

---

### [X1-A-03] `train_joint_radio_v345.py` hoàn toàn không được vá dù `V385-W1-C01`, `V385-W2-C03`, `V385-W5-C04` đều bị đóng nhãn `CPU_FIX_REPRODUCED`
- **Mức độ:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `INCOMPLETE_V386_FIX`
- **Prior_V385_ID:** `V385-W1-C01`, `V385-W2-C03`, `V385-W5-C04` (cả 3 bị đánh nhãn `CPU_FIX_REPRODUCED`)
- **File:Line (V386):**
  - `scripts/gpu/train_joint_radio_v345.py:58-69, 183-190`
- **Trích đoạn code thực tế (`train_joint_radio_v345.py:58-69, 183-190`):**
```python
def _frame_radio_energy_j_per_world(world):
    n=world.network.data
    us=wp.to_torch(n['tx_airtime'])[:,:6].to(torch.float32)
    correction=(wp.to_torch(n['hello_extra_energy_j'])[:,:6].to(torch.float32)
                +wp.to_torch(n['data_extra_energy_j'])[:,:6].to(torch.float32))
    radio_rx_idle=wp.to_torch(n['radio_listen_energy_j'])[:,:6].to(torch.float32)
    energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
...
        radio_energy=_frame_radio_energy_j_per_world(world)
        mission=wp.to_torch(world.buffers['reward']).float().clone()
        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
              failed=wp.to_torch(world.buffers['failed']))
```
- **Nguyên nhân gốc:**
  Tất cả 3 lỗi `V385-W1-C01`, `V385-W2-C03`, `V385-W5-C04` đều chỉ đích danh `scripts/gpu/train_joint_radio_v345.py` trong mô tả và cột `File_Location` (kể cả tiêu đề `W5-C04`: *"bỏ sót `train_joint_radio_v345.py`"*). Tuy nhiên V386 chỉ cập nhật `train_one_hop_power_v365.py`, hoàn toàn không đụng tới `train_joint_radio_v345.py`.
- **Phản ví dụ định lượng:**
  - Trong `run_joint_radio_cpu_v345` với `radio_idle_power_w = 0.2 W`, 6 UAV hoạt động trong `dt_s = 1.0 s`, `tx = 0`: `radio_energy = 1.2 J`, `radio_idle_baseline_j = None` $\Rightarrow$ hàm phạt vẫn trừ thẳng `-10 * 1.2 = -12.0` mỗi bước (khuyến khích tự sát sớm để thoát phạt IDLE).
  - Khi một UAV gần cạn pin (`battery = 0.05 J`, `tx_airtime = 400_000 us`, `listen_j = 0.17 J`), kernel chỉ trừ `step_radio_energy_j = 0.05 J` (`radio_listen_energy_j = 0.0149 J`), nhưng `_frame_radio_energy_j_per_world` cộng `0.40 + 0.0149 = 0.4149 J` — phóng đại gấp **8.3 lần** năng lượng thực tiêu thụ vào hàm phạt reward!

---

### [X1-A-04] Rào chắn `ST_DIFS / ST_BACKOFF / ST_SIFS` trong `_qpush_v67` quá rộng, vô hiệu hóa ưu tiên `PKT_E2E_ACK` đúng lúc hàng đợi nghẽn
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `NEW_REGRESSION`
- **Prior_V385_ID:** `V385-W3-C01`, `V385-W3-C17` (cả hai được đánh nhãn `CPU_FIX_REPRODUCED`)
- **File:Line (V386):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-97`
- **Trích đoạn code thực tế (`mac_storage_v383.py:78-97`):**
```python
        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
                and dims.neighbor82_v377 != 0
                and int(s.state[e,r]) != ST_DIFS
                and int(s.state[e,r]) != ST_BACKOFF
                and int(s.state[e,r]) != ST_SIFS):
            ...
            for p in range(cnt-1, -1, -1):
                ph = int(s.q_order[e, r, p])
                if (s.q_used[e, r, ph] != wp.uint8(0)
                        and int(s.q_type[e, r, ph]) == PKT_DATA
                        and ph != int(s.active_slot[e, r])):
                    victim_pos = p
                    victim_phys = ph
                    break
```
- **Nguyên nhân gốc:**
  Lỗi gốc `W3-C17` chỉ xảy ra khi gói đang tranh chấp ở **đầu hàng đợi `q_order[e, r, 0]`** bị đẩy ra trong trạng thái `ST_DIFS` / `ST_BACKOFF` (khi `active_slot == -1`). Thay vì chỉ loại trừ vị trí đầu `p == 0` (hoặc đặt cận dưới vòng lặp `stop = 0` khi đang tranh chấp, chỉ đẩy từ `p = cnt - 1` xuống `1`), bản vá V386 **cấm hoàn toàn mọi thao tác nhường chỗ** khi `state in (ST_DIFS, ST_BACKOFF, ST_SIFS)`.
  Trong CSMA/CA 802.11, một UAV đang đầy hàng đợi (`cnt == q_cap == 16`) hầu như **không bao giờ** ở `ST_IDLE` mà liên tục ở `ST_DIFS` hoặc `ST_BACKOFF` giữa các lần phát. Do đó, ngay cả khi có tới **15 gói DATA chưa hề tranh chấp** (`p = 1..15`), mọi `PKT_E2E_ACK` đến đều bị loại bỏ (`return -1`), làm hỏng mục đích chính của bản vá `V3-C18` / `W3-C01`. Ngoài ra, trên **GCS (`r == 6`)**, hàng đợi không chứa `PKT_DATA` nên nhánh đẩy gói vẫn hoàn toàn vô tác dụng khi GCS nghẽn ACK (phần GCS của `W3-C01` chưa được xử lý).
- **Phản ví dụ định lượng:**
  - UAV `r = 0` có `q_cap = 16`, hàng đợi đầy 16 gói `PKT_DATA` (`seq = 1..16`), đang đếm ngược `ST_BACKOFF` cho gói đầu `q_order[0]` (`seq = 1`, `active_slot = -1`).
  - Một `PKT_E2E_ACK` được đẩy vào hàng đợi (xác nhận gói peer vừa nhận): đáng lẽ gói đuôi `q_order[15]` (`seq = 16`) hoàn toàn không liên quan đến phiên backoff hiện tại và phải nhường chỗ (giải phóng `pending_valid` cho `seq = 16`), nhưng V386 trả về `-1` và **đánh rơi `PKT_E2E_ACK`**, khiến peer gửi lại không nhận được ACK trong suốt `10 s` TTL.

---

### [X1-A-05] `funded_idle_baseline_v386` miễn trừ sai năng lượng giải mã RX thành IDLE khi UAV cạn pin cục bộ (`0 < battery < joules`)
- **Mức độ:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `BRAND_NEW_BUG`
- **Prior_V385_ID:** `V385-W1-C01`, `V385-W2-C03`, `V385-W5-C04`
- **File:Line (V386):**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:62-65`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:44, 52-54`
- **Trích đoạn code thực tế (`one_hop_energy_ledger_v386.py:62-65`):**
```python
    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
```
- **Nguyên nhân gốc:**
  Tại `radio_energy_v383.py:44, 53-54`, `radio_listen_energy_j = (idle_w * listen_s + (rx_w - idle_w) * decoded_s) * funded_fraction`, trong đó `funded_fraction = actual / joules <= 1.0`. Khi `funded_fraction < 1.0` (UAV cạn pin cục bộ trong bước hiện tại), `listen` đã được co theo `funded_fraction`, nhưng `idle_exposure = idle_w * listen_s` trong `funded_idle_baseline_v386` **không** được co theo `funded_fraction`. Phép lấy `min(listen, idle_exposure)` vì thế gộp cả phần năng lượng giải mã RX thực cấp (`(rx_w - idle_w) * decoded_s * funded_fraction`) vào diện miễn trừ IDLE.
- **Phản ví dụ định lượng:**
  - Cho `dt_s = 1.0 s`, `tx_us = 0`, `rx_decoded_airtime_us = 500_000` (`decoded_s = 0.5 s`), `idle_w = 0.2 W`, `rx_w = 0.4 W`:
    - Yêu cầu danh định: `idle_nom = 0.20 J`, `rx_extra_nom = 0.10 J`, `joules = 0.30 J`.
    - Pin còn lại `battery = 0.21 J` $\Rightarrow$ `funded_fraction = 0.70`, `actual = listen = 0.21 J` (gồm đúng `0.14 J` IDLE thực cấp + `0.07 J` RX-decode thực cấp).
    - `funded_idle_baseline_v386` tính `idle_exposure = 0.20 J` $\Rightarrow$ `exempt = min(0.21, 0.20) = 0.20 J` thay vì `0.14 J`.
    - Hậu quả: `avoidable_energy = 0.21 - 0.20 = 0.01 J` thay vì `0.07 J` — **85.7% năng lượng RX-decode bị xóa phạt**, tạo thưởng ảo `+10 * 0.06 = +0.60` cho mỗi UAV. Nếu `battery = 0.18 J`, `exempt = 0.18 J` $\Rightarrow$ **100% năng lượng RX-decode bị miễn phí**.

---

### [X1-A-06] `one_hop_episode_metrics_v383.py` vẫn bị trôi lược đồ (schema drift) khi mọi episode có `targets == 0` hoặc `episodes == 0`
- **Mức độ:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `INCOMPLETE_V386_FIX`
- **Prior_V385_ID:** `V385-W2-C01`, `V385-W1-C04` (cả hai được đánh nhãn `CPU_FIX_REPRODUCED`)
- **File:Line (V386):**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:24-29, 37-42`
- **Trích đoạn code thực tế (`one_hop_episode_metrics_v383.py:24-29, 37-42`):**
```python
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
...
def episode_summary(state):
    n=state['episodes']
    return dict(episodes=n,
        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
```
- **Nguyên nhân gốc:**
  Lỗi `V385-W2-C01` nêu rõ hai vấn đề: (1) chia sai mẫu số và (2) *gây trôi lược đồ (schema drift)*. V386 đã sửa (1) bằng `counts`, nhưng `episode_summary` vẫn duyệt `state['totals'].items()` thay vì tập khóa cố định `('length_steps', 'return', 'gcs_true_positives', 'gcs_false_positives', 'target_coverage')`. Do `totals['target_coverage']` chỉ được tạo khi `record['target_coverage'] is not None`, khóa `'mean_target_coverage'` sẽ **biến mất khỏi JSON đầu ra** (không có giá trị `None`) nếu các episode hoàn thành đều có `targets == 0`; tương tự, toàn bộ 5 khóa `'mean_*'` đều biến mất nếu `episodes == 0`.
- **Phản ví dụ định lượng:**
  - Pilot ngắn (ví dụ 20 bước) không có episode nào kết thúc (`episodes == 0`): `episode_summary(state)` thiếu cả 5 khóa `mean_length_steps`, `mean_return`, `mean_gcs_true_positives`, `mean_gcs_false_positives`, `mean_target_coverage`.
  - Hoặc 4 episode đều kết thúc trong world không có mục tiêu (`truth.sum() == 0`): `episode_summary(state)` có 4 khóa `mean_*` nhưng **không có khóa `mean_target_coverage`**, gây `KeyError` ở pipeline tổng hợp/so sánh JSON.

---

### [X1-A-07] Điểm mù kiểm thử trong 6/10 file test mới `tests/test_v386_*.py` + probe PHY và nhánh dead code trong `train_one_hop_power_v365.py:292`
- **Mức độ:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `BRAND_NEW_BUG`
- **Prior_V385_ID:** `NONE`
- **File:Line (V386):**
  - `tests/test_v386_w1_c01_idle_baseline.py:12-26`
  - `tests/test_v386_w4_c02_energy_ledger.py:22`
  - `tests/test_v386_w3_c07_phy_roof_reciprocity.py:7-20` & `docs/v386_cpu_audit/CPU_EVIDENCE/013_probe_phy_reciprocity_cpu.py:11`
  - `tests/test_v386_w3_c01_ack_pending.py:43-48`
  - `tests/test_v386_w5_coverage_mean.py:8-24`
  - `scripts/gpu/train_one_hop_power_v365.py:292`
- **Phân tích cụ thể từng điểm mù:**
  1. `test_v386_w1_c01_idle_baseline.py`: Gán tay `n['radio_listen_energy_j'].fill_(.12)` và `n['tx_airtime'].fill_(0)` thay vì chạy `debit_actual_radio_v383` ở biên cạn pin có `rx_decoded_airtime_us > 0`, nên bỏ sót hoàn toàn `X1-A-05`.
  2. `test_v386_w4_c02_energy_ledger.py:22`: Chỉ kiểm tra `ack_power_w = 0.1` (`== base_rf`) với `ack_us = 0`, không kiểm tra `ack_power_w = 0.0` (sentinel kế thừa) hoặc `ack_power_w != 0.1` có `ack_us > 0`, nên bỏ sót hoàn toàn `X1-A-02`.
  3. `013_probe_phy_reciprocity_cpu.py:11` & `test_v386_w3_c07_phy_roof_reciprocity.py`: Script probe chỉ sinh tòa nhà chữ nhật `b[e] = [bx, by, hx, -hy, bh]` (`-hy < 0`), **không sinh bất kỳ hình trụ nào (`bh > 0`)** và không sinh tia sượt góc chữ nhật hay `|dx| < 1e-9`, dẫn tới kết luận sai lầm rằng modes `0, 1, 2, 4` đã đối xứng (`X1-A-01`).
  4. `test_v386_w3_c01_ack_pending.py:43-48`: Với `q_cap = 2` (`[seq=1, seq=2]`), test lại **khẳng định `assert ack == -1`** khi ở `ST_DIFS` / `ST_BACKOFF`, vô tình đóng băng hồi quy `X1-A-04` (từ chối đẩy gói đuôi `seq=2` dù không tranh chấp), đồng thời không kiểm tra `ST_SIFS` và hàng đợi GCS (`r == 6`).
  5. `test_v386_w5_coverage_mean.py`: Mọi lần gọi đều có `truth[e] > 0` ở ít nhất 1 world, không kiểm tra trường hợp `episodes == 0`, trường hợp mọi world đều `targets == 0` (`X1-A-06`), hay vòng tròn lưu/nạp checkpoint `counts`.
  6. `train_one_hop_power_v365.py:292`: Điều kiện `propulsion_j < -1e-3` là **dead code** (không bao giờ kích hoạt) vì `decompose_step_energy_v386` đã kẹp `flight_j = float(np.maximum(0., prop).sum()) >= 0.0` tại dòng 50 (mọi giá trị `prop < -2e-3` đều đã raise ở dòng 48 của ledger, còn giá trị trong `[-2e-3, -1e-3]` bị kẹp im lặng về `0.0`).

---

## 4. BẢNG ĐỐI CHIẾU 12 `CPU_FIX_REPRODUCED` VÀ 11 `PARTIAL_CPU_FIX`

### 4.1. 12 mục tác giả đánh nhãn `CPU_FIX_REPRODUCED`

| V385 ID | Phán quyết tác giả V386 | Kiểm chứng độc lập Agent A | Tham chiếu |
|---|---|---|---|
| `V385-W1-C01` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — bỏ sót `train_joint_radio_v345.py`; lỗi RX-decode khi cạn pin cục bộ | `X1-A-03`, `X1-A-05` |
| `V385-W1-C02` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — chỉ sửa mode 3; modes `0,1,2,4` còn bất đối xứng FP32 (trụ + chữ nhật) | `X1-A-01` |
| `V385-W1-C04` | `CPU_FIX_REPRODUCED` | **ĐÓNG PHẦN MẪU SỐ**, còn schema drift khi không có episode nào chứa target | `X1-A-06` |
| `V385-W1-C07` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH 100%** — phân loại HELLO/DATA/E2E_ACK độc lập cờ power control | Mục 2 (#1) |
| `V385-W2-C01` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — sửa mẫu số nhưng vẫn còn schema drift đúng như báo cáo gốc | `X1-A-06` |
| `V385-W2-C03` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — bỏ sót `train_joint_radio_v345.py`; lỗi RX-decode khi cạn pin cục bộ | `X1-A-03`, `X1-A-05` |
| `V385-W3-C01` | `CPU_FIX_REPRODUCED` | **HỒI QUY / CHƯA SẠCH** — giải phóng `pending_valid` đúng nhưng chặn đẩy khi DIFS/BACKOFF & vô tác dụng trên GCS | `X1-A-04` |
| `V385-W3-C07` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — modes `0,1,2,4` vẫn vi phạm `G(i,j) != G(j,i)` trong FP32 | `X1-A-01` |
| `V385-W3-C17` | `CPU_FIX_REPRODUCED` | **HỒI QUY** — bảo vệ gói tranh chấp bằng cách cấm đẩy cả gói đuôi không tranh chấp | `X1-A-04` |
| `V385-W3-C20` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH 100%** — NumPy `_in_bo` khớp bit-for-bit với Warp `_in_blackout_v67` | Mục 2 (#2) |
| `V385-W4-C10` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN PREFLIGHT** (trên `train_one_hop_power_v365.py`); lưu ý lỗi biên cạn pin `X1-A-05` | Mục 2 (#6), `X1-A-05` |
| `V385-W5-C04` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — vẫn bỏ sót `train_joint_radio_v345.py` dù tiêu đề `W5-C04` nêu trực tiếp | `X1-A-03`, `X1-A-05` |

### 4.2. 11 mục tác giả đánh nhãn `PARTIAL_CPU_FIX`

| V385 ID | Đánh giá tính trung thực & tồn đọng |
|---|---|
| `V385-W1-C09`, `V385-W4-C02` | **Đánh giá trung thực.** Kernel `radio_energy_v383.py` và `moving_network_endurance_v372.py` vá đúng hướng, nhưng module mới `one_hop_energy_ledger_v386.py` phát sinh lỗi mới `X1-A-02` (`ack_power_w == 0.0` crash) và dead code `train_one_hop_power_v365.py:292`. |
| `V385-W1-C17` | **Đánh giá trung thực.** Giữ `PARTIAL_CPU_FIX`; lưu ý thêm hồi quy `X1-A-04`. |
| `V385-W2-C02` | **Đánh giá trung thực.** `read_neighbor82_gcs_metrics_v381` tại `train_one_hop_power_v365.py:449` vẫn đọc sau `auto_reset_gpu()` (chưa sửa trong V386). |
| `V385-W3-C18` | **Đánh giá trung thực.** Phần airtime đã đóng sạch; phần `mission_v80.py:133` ghi đè `ack_tx_power_w` vẫn còn mở. |
| `V385-W4-C03`, `V385-W5-C02`, `V385-W5-C14` | **Đánh giá trung thực.** Nhánh chia `/256.0` UQ8.8 trong `mission_v288.py:66-68` đã đóng sạch; unlatched `above[e,c]`, thiếu `truth[e,c]`, AoI decay vẫn còn mở. |
| `V385-W4-C16` | **Đánh giá trung thực.** `pa_dc_w` cache vs `tx_power_current[e]` vẫn còn mở (và lặp lại trong `one_hop_energy_ledger_v386.py:22-26`). |
| `V385-W5-C05` | **Đánh giá trung thực.** Sửa mẫu số coverage nhưng `gcs_tp`/`gcs_fp_ever` và schema drift (`X1-A-06`) vẫn còn mở. |
| `V385-W5-C15` | **Đánh giá trung thực.** `train_one_hop_power_v365.py:263-270` vẫn cộng `P_MIN` của UAV đã chết vào `power_hello_sum`/`power_data_sum` (chưa sửa trong V386). |
