# BÁO CÁO THIẾT KẾ SỬA LỖI ĐỘC LẬP V387 — DOMAIN Y4 (FIX ARCHITECT B)
**(Mission Dynamics, Obstacles, NFZ/No-Shield, Energy Conservation & Moving PHY)**

- **Mã nguồn đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Báo cáo Trọng tài nguồn sự thật:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY4_arbiter.md`
- **Phạm vi xử lý:** **21/21** mục được chấp nhận (**10 `CONSENSUS_ACCEPTED`**: `Y4-C01`–`Y4-C10`; **11 `ARBITER_CONFIRMED`**: `Y4-C11`–`Y4-C21`). Bỏ qua toàn bộ mục `ARBITER_REJECTED` (`Y4-R01`, `Y4-R02`, `Y4-R03`).
- **Phân tách `Bug_Class`:** **19 `CODE_BUG`** (`Y4-C01`–`Y4-C04`, `Y4-C06`–`Y4-C20`) và **2 `RESEARCH_DESIGN`** (`Y4-C05`, `Y4-C21`).
- **Nguyên tắc kiến trúc:** Sửa lỗi tận gốc (Root-Cause Fix), không band-aid, không fallback im lặng, bảo toàn đơn vị vật lý & tổng năng lượng ($E_{\text{total}} = E_{\text{fly}} + E_{\text{comm}} + E_{\text{sense}}$), tuân thủ nghiêm ngặt **`<= 500 LOC/file`**, kèm **Non-Mocked Regression Tests** chạy thật trên CPU/Warp.

---

## BẢNG TỔNG HỢP PHÂN LOẠI & KIỂM SOÁT `<= 500 LOC`

| ID | Bug_Class | Reachability | V387_Status | Mức độ | File chính & kiểm soát LOC |
|---|---|---|---|---|---|
| `Y4-C01` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | HIGH | `train_one_hop_power_v365.py` (494 -> ~485), `one_hop_energy_ledger_v386.py` (87 -> ~115) |
| `Y4-C02` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | HIGH | `radio_energy_v383.py` (61 -> ~72), `rotary_energy.py` (105 -> ~118), `one_hop_energy_ledger_v386.py` |
| `Y4-C03` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | HIGH | `zhang_no_shield_v284.py` (210 -> ~224), `mission_v79.py` (453 -> ~465) |
| `Y4-C04` | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | HIGH | `zhang_no_shield_v284.py`, `mission_v80.py` (409 -> ~425) |
| `Y4-C05` | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | HIGH | `rotary_energy.py`, `rotary_energy_wp_v387.py` (mới ~45), `mission_v79.py`, `mission_v80.py` |
| `Y4-C06` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | HIGH | `mission_v80.py`, tách `obstacle3_v387.py` (mới ~95) |
| `Y4-C07` | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | MEDIUM | `mission_v80.py`, `phy_motion_v330.py` (< 500) |
| `Y4-C08` | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | MEDIUM | `roof_diffraction_v250.py` (90 -> ~105) |
| `Y4-C09` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | MEDIUM | `gcs_information_gain_v387.py` (61 -> ~68), `train_one_hop_power_v365.py` |
| `Y4-C10` | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | HIGH | `train_joint_radio_v345.py` (300 -> ~285) |
| `Y4-C11` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | HIGH | `one_hop_energy_ledger_v386.py`, `radio_energy_v383.py`, `train_one_hop_power_v365.py`, `moving_network_endurance_v372.py` (192 -> ~200) |
| `Y4-C12` | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | MEDIUM | `radio_energy_v383.py`, `event_finish_v383.py` (300 -> ~306), `events_v67.py` (483 -> ~490), `ack_power_v373.py` (41 -> ~46) |
| `Y4-C13` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | MEDIUM | `zhang_no_shield_v284.py` |
| `Y4-C14` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | MEDIUM | `source_overlap_v383.py` (154 -> ~162) |
| `Y4-C15` | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | MEDIUM | `mission_v80_shield.py` (**507 -> ~475** qua tách `rotary_energy_wp_v387.py`), `mission_v80.py` |
| `Y4-C16` | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | LOW | `radio_listen_v345.py` (34), `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py` |
| `Y4-C17` | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | LOW | `third_party/UavNetSim/energy/energy_model.py` (96 -> ~110) |
| `Y4-C18` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | HIGH | `mission_v79.py`, `mission_v80.py`, `radio_listen_v345.py` |
| `Y4-C19` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | MEDIUM | `mission_v79.py`, `one_hop_world_v365.py` (250 -> ~256) |
| `Y4-C20` | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | HIGH | `one_hop_world_v365.py`, `mission_v288.py` (171 -> ~176), `mission_v79.py`, `train_joint_radio_v345.py` |
| `Y4-C21` | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | CRITICAL | `mission_v288.py`, `mission_v79.py` (thêm config opt-in `zhang_oracle_team_belief`) |

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED`)

### [Y4-C01] `active_uav_seconds` thiếu `* dt_s` và đếm cả UAV nghỉ preflight; `powered_sample_v387` dùng trạng thái trước preflight; `energy_flight_j` gộp `15 W` avionics & thiếu `E_sense`
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` | **Mức độ:** `HIGH`
- **File & Line:** `scripts/gpu/train_one_hop_power_v365.py:264-274, 306-311`, `scripts/gpu/one_hop_energy_ledger_v386.py:52-62`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:135-140`
- **Root Cause:**
  1. `train_one_hop_power_v365.py:264, 270` lấy `active = obs[..., 9].detach().cpu() > .5` (trạng thái *trước* `step_motion_preflight`) để tính `powered_sample_v387` và `active_uav_seconds`, và dòng `:311` cộng `int((battery_pre > 0).sum())` mà không nhân `dt_s` cũng như không loại trừ UAV có `preflight_retire_v383 != 0`.
  2. `one_hop_energy_ledger_v386.py:55-59` gán thẳng `flight_j = float(prop.sum())` từ phần dư `drain - radio - retired`, vốn chứa cả công suất `15.0 W` avionics (hằng số cứng trong kernel đẩy) và chưa có thành phần `E_sense`.
- **Root-Cause Fix (Code Diff):**
  Tách `step_avionics_energy_j` (`E_sense` / `avionics_w * dt_s` theo tỷ lệ tài trợ thực tế) trong ledger, và tính `active_uav_seconds` + `powered_sample_v387` dựa trên mặt nạ sau preflight nhân `float(world.params.dt_s)`. Để giữ `train_one_hop_power_v365.py <= 500 LOC`, đặt helper tính `post_preflight_active` trong `one_hop_energy_ledger_v386.py`:
```python
# scripts/gpu/one_hop_energy_ledger_v386.py
def post_preflight_active_mask(world, battery_pre: np.ndarray) -> np.ndarray:
    pre = np.asarray(battery_pre, dtype=np.float64) > 0.0
    if "preflight_retire_v383" in world.buffers:
        ret = world.buffers["preflight_retire_v383"].numpy()[:, :6] != 0
        pre = pre & (~ret)
    return pre

# Trong decompose_step_energy_v386(world, battery_pre, ack_power_w):
    active_post = post_preflight_active_mask(world, battery_pre)
    avionics_w = float(getattr(world.params, "avionics_w", 15.0))
    sense_w = float(getattr(world.params, "sensor_power_w", 0.0))
    non_prop_nom = np.where(active_post, (avionics_w + sense_w) * float(world.params.dt_s), 0.0)
    avionics_sense_j = np.minimum(np.maximum(0.0, prop), non_prop_nom)
    pure_flight_j = np.maximum(0.0, prop - avionics_sense_j)
    # Trả thêm 'pure_flight_j': float(pure_flight_j.sum()), 'avionics_sense_j': float(avionics_sense_j.sum())
```
```python
# scripts/gpu/train_one_hop_power_v365.py
        active_post_np = post_preflight_active_mask(world, battery_pre)
        active_post_t = torch.as_tensor(active_post_np, dtype=torch.bool)
        sh, sd, na, mh, md = powered_sample_v387(h, d, active_post_t)
        ...
        sum_fields['energy_flight_j'] += ledger['pure_flight_j']
        sum_fields['energy_avionics_sense_j'] += ledger['avionics_sense_j']
        sum_fields['active_uav_seconds'] += float(active_post_np.sum()) * float(world.params.dt_s)
```
- **Non-Mocked Regression Test:** Khởi tạo `OneHopWorldV365` với `dt_s=0.5`, đặt 1 UAV có pin vừa dưới `full_step_reserve_j` (kích hoạt `preflight_retire_v383=1`) và 5 UAV đầy pin, chạy 1 bước thật: kiểm chứng `active_uav_seconds == 5 * 0.5 = 2.5`, `energy_avionics_sense_j == pytest.approx(5 * 15.0 * 0.5)`, và `energy_flight_j + energy_avionics_sense_j + funded_radio_j + retired_j == pytest.approx(drain_j, abs=1e-3)`.

---

### [Y4-C02] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX trong `radio_energy_v383.py` & `funded_idle_baseline_v386`, và vượt trần `steady_full_step_reserve_j`
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` | **Mức độ:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-45`, `scripts/gpu/one_hop_energy_ledger_v386.py:72-76`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Root Cause:** Ở Mode-2, `net.tx_airtime` cộng dồn đại số thời lượng phát chính + các ACK sidecar chồng lấp (nên `total_us` có thể `> dt_s * 1e6`), nhưng `radio_energy_v383.py:40` và `funded_idle_baseline_v386` lại dùng `dt_s - total_us * 1e-6` để tính thời gian nghe bán song công `listen_s`, làm `listen_s` bị kẹp về `0` khi có chồng lấp. Đồng thời `steady_full_step_reserve_j` chỉ tính `1.0 * dt_s * rf_pa_dc_power_w(tx_power_w)`, bỏ qua tối đa `ack_cap` sidecar ACK chồng lấp và phần `rx_w * dt_s`.
- **Root-Cause Fix (Code Diff):**
  1. Thêm bộ đếm hợp khoảng phát `tx_union_airtime_us` (union-merged TX airtime trên trục thời gian, luôn $\le \text{dt\_us}$) cập nhật song song khi kết thúc khoảng TX, dùng `tx_union_airtime_us` để tính `listen_s = max(0, dt_s - tx_union_s)` trong cả `radio_energy_v383.py` và `funded_idle_baseline_v386`, trong khi vẫn giữ `tx_airtime` (`total_us`) để tính đúng năng lượng PA cho từng chuỗi phát.
  2. Mở rộng `steady_full_step_reserve_j` để tính đủ trường hợp xấu nhất gồm ACK sidecars + RX:
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        tx_union_s=wp.min(dt_s,wp.max(0.0,float(net.tx_union_airtime_us[e,u])*1.e-6))
+        listen_s=wp.max(0.0,dt_s-tx_union_s)
```
```python
# research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
 def steady_full_step_reserve_j(
     v_max_mps: float, dt_s: float, tx_power_w: float,
     cfg: ZengBatteryConfig = ZengBatteryConfig(),
+    ack_power_w: float = 0.0, ack_cap: int = 2, rx_power_w: float = 0.25,
 ) -> float:
     """Upper bound for steady level flight + worst-case TX/ACK sidecar + RX."""
     v = float(v_max_mps)
     p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
     p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
+    eff_ack_w = float(ack_power_w) if float(ack_power_w) > 0.0 else float(tx_power_w)
+    worst_radio_w = rf_pa_dc_power_w(tx_power_w) + float(max(0, ack_cap)) * rf_pa_dc_power_w(eff_ack_w) + float(rx_power_w)
-    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
+    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + worst_radio_w)
```
- **Non-Mocked Regression Test:** Tạo kịch bản Mode-2 trong Warp với `main_tx = 850_000 us` và 1 ACK sidecar chồng lấp `250_000 us` (`tx_airtime = 1_100_000 us > 1_000_000 us`, `tx_union_airtime_us = 850_000 us`) kèm khung RX hợp lệ ở `900_000 us`: xác nhận `listen_s == 0.15 s`, `radio_listen_energy_j > 0`, và tổng tiêu thụ thực tế $\le$ `steady_full_step_reserve_j(...)`.

---

### [Y4-C03] UAV đã cạn pin (`battery <= 0`) biến mất khỏi kiểm tra va chạm No-Shield, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:53-113, 120-210`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:424-453`
- **Root Cause:**
  1. `_zhang_penalty_v284:73, 99` và `_extra_swept_penalty_v306:146, 184` `continue` khi `battery[e, j] <= 0.0`, làm UAV cạn pin biến mất hoàn toàn khỏi kiểm tra va chạm cặp `(i, j)` thay vì trở thành vật cản tĩnh tại vị trí rơi.
  2. `_zhang_penalty_v284:66` và `_extra_swept_penalty_v306:141` chỉ kiểm tra `blocked[e]`, thiếu `failed[e] != 0`.
  3. Khi `energy_full_step_preflight=False`, UAV không đủ pin cho cả bước vẫn di chuyển đủ quãng đường `v * dt_s` rồi mới kẹp `battery` về `0.0` (bước bay cuối miễn phí).
- **Root-Cause Fix (Code Diff):**
  1. Truyền thêm `failed: wp.array(dtype=wp.uint8)` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306`; giữ UAV đang sống (`i`) kiểm tra va chạm với *mọi* `j != i` (kể cả `battery[e, j] <= 0.0` như vật cản tĩnh; chỉ bỏ qua `j` nếu cả hai đều đã chết).
  2. Trong `_move_nominal_force_v284` (và nhánh không preflight ở `mission_v79.py`), nếu `step_j > battery[e, u] > 0.0`, tính tỷ lệ tài trợ `alpha = wp.clamp(battery[e, u] / step_j, 0.0, 1.0)` và chỉ cho phép dịch chuyển `pos += vx * dt_s * alpha`, `battery[e, u] = 0.0`, `battery_comp[e, u] = 0.0`.
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
# Trong _move_nominal_force_v284 (dòng 34-48):
+            alpha = 1.0
+            if step_j > battery[e, u] and step_j > 1.0e-12:
+                alpha = wp.clamp(battery[e, u] / step_j, 0.0, 1.0)
-            pos[e,u,0]=pos[e,u,0]+vx*dt_s
-            pos[e,u,1]=pos[e,u,1]+vy*dt_s
+            pos[e,u,0]=pos[e,u,0]+vx*dt_s*alpha
+            pos[e,u,1]=pos[e,u,1]+vy*dt_s*alpha
# Trong _zhang_penalty_v284 (dòng 66, 99):
-        if blocked[e]!=wp.uint8(0):
+        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
...
             for j in range(6):
-                if j==i or battery[e,j]<=0.0:
+                if j==i:
                     continue
```
- **Non-Mocked Regression Test:** Đặt UAV 0 bay cắt qua vị trí UAV 1 có `battery=0.0` (đã cạn pin) trong vùng `safe_distance`: xác nhận `violation_counts[e, 1] >= 1`. Đặt `failed[e]=1`: xác nhận `_zhang_penalty_v284` không trừ thêm reward. Với `energy_full_step_preflight=False` và `battery = 0.25 * step_j`: xác nhận quãng đường di chuyển đúng bằng `0.25 * v * dt_s`.

---

### [Y4-C04] `_extra_swept_penalty_v306` cộng đôi `extra_pair += 2` (tăng bậc hai $k(k-1)$) và mặc định `swept_penalty_optin=False` cho phép xuyên hầm va chạm
- **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:130-210`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 394-402`
- **Root Cause:**
  1. Trong `_extra_swept_penalty_v306:183-201`, vòng lặp `for j in range(i+1, 6)` chỉ duyệt mỗi cặp `{i, j}` một lần, nhưng lại gán `extra_pair += 2` với ý định phạt cả 2 UAV, dẫn đến nếu một UAV `i` quét qua $k-1$ UAV khác (hoặc nhóm $k$ UAV cắt nhau), số lượng bị đếm là $k(k-1)$ thay vì mỗi UAV chỉ chịu tối đa 1 chỉ báo nhị phân (Eq. 31) như `_zhang_penalty_v284:106`.
  2. Mặc định `swept_penalty_optin=False` trong `GPUWorldV80Params` bỏ qua hoàn toàn va chạm xuyên hầm giữa hai tick.
- **Root-Cause Fix (Code Diff):**
  Đổi `swept_penalty_optin: bool = True` làm mặc định an toàn vật lý trong `mission_v80.py` (giữ khả năng tắt qua flag `swept_penalty_optin=False` chỉ khi tái hiện đúng ablation điểm cuối của Zhang 2024). Trong `_extra_swept_penalty_v306`, dùng bitmask `collided_mask` (6 bit cho 6 UAV) kết hợp kiểm tra xem UAV `i` hoặc `j` đã va chạm ở endpoint chưa để mỗi UAV chỉ bị phạt tối đa 1 lần mỗi bước:
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
        swept_pair_mask = int(0)
        ...
            for j in range(i + 1, 6):
                ...
                if mdx * mdx + mdy * mdy < safe_distance * safe_distance:
                    if end_i_unsafe == 0:
                        swept_pair_mask = swept_pair_mask | (1 << i)
                    if battery[e, j] > 0.0 and end_j_unsafe == 0:
                        swept_pair_mask = swept_pair_mask | (1 << j)
        for u in range(6):
            if (swept_pair_mask & (1 << u)) != 0:
                extra_pair += 1
```
- **Non-Mocked Regression Test:** Cho 3 UAV bay giao nhau tại tâm trong 1 tick (`v = 40 m/s`, điểm đầu & điểm cuối đều ngoài `safe_distance`): xác nhận tổng phạt swept tối đa là `3` UAV (`extra_pair == 3`), không phải `3*2 = 6`, và mặc định `make_world_params().swept_penalty_optin is True`.

---

### [Y4-C05] Mô hình công suất đẩy cánh quay bỏ qua thành phần gia tốc / độ nghiêng lực đẩy (Zeng 2019 Eq. 12) trong tất cả kernel Warp & `steady_full_step_reserve_j`
- **Phân loại:** `RESEARCH_DESIGN` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:28-55`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:125-150`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:280-335`
- **Root Cause:** Đây là lựa chọn đơn giản hóa mô hình (`RESEARCH_DESIGN`): các kernel GPU chỉ dùng công thức bay thẳng đều (steady-level flight) theo tốc độ cuối bước `v_new`, bỏ qua gia tốc ngang $\mathbf{a} = (\mathbf{v}_{\text{new}} - \mathbf{v}_{\text{prev}})/\Delta t$, hệ số nghiêng lực đẩy $\kappa = \sqrt{1 + (\|\mathbf{a}\|/g)^2}$ và biến thiên động năng $\Delta KE / \eta_{\text{prop}}$.
- **Root-Cause Fix (Ablation Opt-In Flag + Unified Warp Helper):**
  Không ép buộc làm gãy baseline cũ; thiết kế cờ opt-in `enable_accel_energy: bool = False` (và nâng cấp `steady_full_step_reserve_j` tự động cộng trần `a_max_mps2` khi bật cờ). Tách hàm `@wp.func` dùng chung vào module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v387.py` (~45 LOC) để cả `mission_v79.py`, `mission_v80.py`, `mission_v80_shield.py`, và `zhang_no_shield_v284.py` gọi thống nhất:
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v387.py (MỚI, ~45 LOC)
@wp.func
def rotary_power_zeng_wp(vx_prev: float, vy_prev: float, vx_new: float, vy_new: float,
                         dt_s: float, enable_accel: int, mass_kg: float, eta_prop: float) -> float:
    v_new = wp.sqrt(vx_new * vx_new + vy_new * vy_new)
    if enable_accel == 0:
        x = v_new * v_new / (2.0 * 4.03 * 4.03)
        return 79.86 * (1.0 + 3.0 * v_new * v_new / 14400.0) + 88.63 * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x)) + 0.01848525 * v_new * v_new * v_new
    v_prev = wp.sqrt(vx_prev * vx_prev + vy_prev * vy_prev)
    v_avg = 0.5 * (v_prev + v_new)
    dvx = vx_new - vx_prev
    dvy = vy_new - vy_prev
    a_norm = wp.sqrt(dvx * dvx + dvy * dvy) / wp.max(1.0e-6, dt_s)
    kappa = wp.sqrt(1.0 + (a_norm / 9.81) * (a_norm / 9.81))
    x = v_avg * v_avg / (2.0 * 4.03 * 4.03)
    p_ind = 88.63 * kappa * wp.sqrt((kappa * kappa) / (wp.sqrt(kappa * kappa + x * x) + x))
    p_blade = 79.86 * (1.0 + 3.0 * v_avg * v_avg / 14400.0)
    p_par = 0.01848525 * v_avg * v_avg * v_avg
    delta_ke = wp.max(0.0, 0.5 * mass_kg * (v_new * v_new - v_prev * v_prev))
    p_acc = delta_ke / (wp.max(1.0e-3, eta_prop) * wp.max(1.0e-6, dt_s))
    return p_blade + p_ind + p_par + p_acc
```
- **Non-Mocked Regression Test:** Với `v_prev=(32, 0)`, `v_new=(40, 0)`, `dt_s=1.0`: khi `enable_accel_energy=True`, kiểm chứng công suất Warp khớp `zeng_propulsion_power_with_accel_w` trong `rotary_energy.py` sai số `< 1e-3 W` (tăng ~665 W so với chế độ bay đều).

---

### [Y4-C06] `_obstacle3_v385` bị khóa sau cờ `neighbor82_v377=True` (bỏ rơi DSDV V365 trên `_obstacle3_v332`), trộn khoảng cách mép với vector tâm, thiếu bán kích thước `(hx, hy)`, và hardcode `map_size=1000.0`
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:349-388` (và hàm `_obstacle3_v385` / `zhang_obstacle3_v332.py`)
- **Root Cause:** Kiểm tra trong `SOURCE`: nhánh gọi `_obstacle3_v385` chỉ mở khi `neighbor82_v377=True`, để DSDV V365 dùng `_obstacle3_v332`; hơn nữa trong hàm tính toán vector đẩy/khoảng cách tới chướng ngại vật chữ nhật, thành phần vector tới tâm `(cx, cy)` bị trộn với khoảng cách từ mép mà không chuẩn hóa theo `(hx, hy)`, và biên bản đồ `1000.0` bị viết cứng.
- **Root-Cause Fix (Code Diff):**
  Tách thành module sạch `research/zhang_xue/src/zhang_xue/gpu/kernels/obstacle3_v387.py` (~95 LOC) dùng chung cho *mọi* cấu hình (cả DSDV V365 lẫn Neighbor82) khi bật `obstacle3`, truyền `map_size_m` tham số hóa. Với hình chữ nhật `(cx, cy, hx, hy)`, tính điểm gần nhất trên biên hộp `qx = wp.clamp(px, cx - hx, cx + hx)`, `qy = wp.clamp(py, cy - hy, cy + hy)`:
  - Nếu ở ngoài hộp (`(px, py) != (qx, qy)`): vector đẩy là `(px - qx, py - qy)` chuẩn hóa, khoảng cách là `hypot(px - qx, py - qy) > 0`.
  - Nếu nằm *trong* hộp: tính khoảng cách tới 4 cạnh `(dx_left, dx_right, dy_bot, dy_top)`, chọn cạnh gần nhất làm hướng thoát có dấu (signed exit vector) và khoảng cách âm `d = -min_penetration` (kẹp an toàn tránh chia 0 khi ở đúng tâm).
- **Non-Mocked Regression Test:** Kiểm tra tòa nhà chữ nhật dẹt `(cx=500, cy=500, hx=100, hy=10)` và `map_size_m=2000.0` trên cả pipeline `routing_profile='dsdv'` lẫn `'neighbor82'`: điểm `(500, 505)` phải có hướng thoát dọc trục $+y$ (cạnh gần nhất cách `5 m`), không phải theo vector tâm $(0, 5)$ hay bị chiếu sai bởi $(hx, hy)$, và không bị kẹp ở `1000 m`.

---

### [Y4-C07] Moving PHY V330 dừng ở `0.99`, ghi đè snapshot PHY/HELLO sau tràn giữa tick, bỏ qua `_update_phy` và áp dụng gain tại thời điểm giải mã
- **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:183-213, 347-348`
- **Root Cause:**
  1. `predict_rf_pose_v330` lấy `float(slice_index / 100.0)` cho `slice_index in range(100)` (`0.00 .. 0.99`), chưa đánh giá tại cuối bước `1.0` hoặc điểm giữa lát cắt `0.5/100 .. 99.5/100`.
  2. Vòng lặp 100 slice chạy `n.step(...)` liên tục mà không kiểm tra `n.data["overflow"]` giữa các slice, nên dù một world đã tràn hàng đợi sự kiện ở slice 20, các slice 21–99 vẫn tiếp tục ghi đè `_v330_last_sample_us` và snapshot HELLO.
  3. Sau khi kết thúc 100 slice, `mission_v80.py:347` bỏ qua `_update_phy` và chưa cập nhật `gain` cuối bước cho observation/tính toán kế tiếp.
- **Root-Cause Fix (Code Diff):**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v80.py (trong _network_moving_phy_v330)
         for slice_index in range(100):
+            self._launch(reject_mac_overflow_v248, self.envs, [
+                n.data["overflow"], w["step_blocked"], w["failed"], w["safety_reason"],
+            ])
             self._launch(predict_rf_pose_v330, (self.envs, 7), [
                 w["positions"], w["candidates"], w["battery"], w["step_blocked"],
                 w["rf_positions"], n.state,
-                float(slice_index / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
+                float((slice_index + 0.5) / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
             ])
```
  Ngoài ra, sau khi động học chấp nhận vị trí mới ở cuối `step()`, gọi `self._update_phy(w["post_step_blocked"])` trên một buffer gain cuối bước tách biệt (hoặc sau khi kết thúc cửa sổ MAC) để trạng thái kênh đồng bộ với vị trí cuối tick cho observation bước sau, và ghi nhận thời điểm truyền `tx_gain` tại `ST_TX` thay vì đọc `s.gain` tại thời điểm giải mã.
- **Non-Mocked Regression Test:** Tạo `World` với `source_dynamic_phy_v330=True` và `max_events` nhỏ để kích hoạt tràn ở slice giữa tick: xác nhận `step_blocked` đóng băng ngay slice tiếp theo và `_v330_last_sample_us` không tăng thêm sau thời điểm tràn; đồng thời vị trí cuối tick `fraction=1.0` khớp `positions` sau khi di chuyển.

---

### [Y4-C08] `roof_diffraction_v250.py` trả về `0.00 dB` cho liên kết nội khối và lệch góc 2D/3D (`+4.53 dB` ở `45°`, `+9.05 dB` ở `60°`)
- **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30-49, 54-90`
- **Root Cause:**
  1. Dòng `:30` dùng `dist = math.hypot(dx, dy)` (khoảng cách chiếu 2D trên mặt đất) thay vì khoảng cách xiên 3D `dist_3d = math.sqrt(dx*dx + dy*dy + dz*dz)` để tính $d_1, d_2$ trong tham số Fresnel-Kirchhoff $v$, gây sai số lệch góc `+4.53 dB` ở `45°` và `+9.05 dB` ở `60°`.
  2. Dòng `:44-49` và `:88-90` trả về `0.00 dB` khi `t0 <= 0` và `t1 >= 1` (liên kết có ít nhất một đầu nằm bên trong/trên hình chiếu khối tòa nhà với `z < roof`, tức liên kết nội khối).
- **Root-Cause Fix (Code Diff):**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
-    dist=math.hypot(dx,dy)
-    if dist<=1e-6:
+    dist_3d=math.sqrt(dx*dx+dy*dy+dz*dz)
+    if dist_3d<=1e-6:
         return 0.0
...
-    if min(1.0,t1)-max(0.0,t0)<=1e-6:
-        return 0.0
+    # Nếu đoạn tia đi qua phần trong tòa nhà (t0 <= 0 < t1 hoặc t0 < 1 <= t1) và đầu mút thấp hơn mái -> suy hao nội khối
+    if (t0 <= 0.0 and t1 >= 1.0) and (z < roof or (z + dz) < roof):
+        return 30.0  # Indoor/through-building attenuation floor (dB)
+    if min(1.0,t1)-max(0.0,t0)<=1e-6:
+        return 0.0
     out=0.0
     for t in (t0,t1):
         if 0.0<t<1.0:
-            d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
+            d1,d2=max(0.01,dist_3d*t),max(0.01,dist_3d*(1.0-t))
             v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
             out=max(out,knife_edge_db(v))
```
  Áp dụng tương tự cho `@wp.func _roof_edge_v250` và `_roof_loss_rect_v250` (truyền `dist_3d` thay cho `d` 2D).
- **Non-Mocked Regression Test:** So sánh `roof_loss_rect_db` và `_roof_loss_rect_v250` tại góc nâng `45°` và `60°` với công thức ITU-R P.526-16 dùng khoảng cách xiên 3D (sai số `< 1e-4 dB`), và kiểm chứng liên kết có cả 2 đầu bên trong tòa nhà dưới mái (`t0 <= 0, t1 >= 1, z < roof`) trả về suy hao `>= 30.0 dB` thay vì `0.00 dB`.

---

### [Y4-C09] `update_gcs_info_v387` không kiểm tra `failed[e]` hoặc `post_step_blocked[e]`, vẫn cập nhật `gcs_min_u_v387` và cộng `gcs_info_gain_v387` trên world đã failed
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `NEW_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `scripts/gpu/gcs_information_gain_v387.py:26-61`, `scripts/gpu/train_one_hop_power_v365.py:345-350`
- **Root Cause:** `update_gcs_info_v387` không nhận mảng `failed` và `post_step_blocked`, nên khi một world đã thất bại hoặc bị khóa ở bước hiện tại, kernel vẫn ghi đè `minimum[e, c]` và đặt `delta[e, c] > 0`, làm `sum_fields['gcs_info_gain_v387']` cộng dồn điểm từ world đã chết.
- **Root-Cause Fix (Code Diff):**
```python
# scripts/gpu/gcs_information_gain_v387.py
 @wp.kernel
 def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
          minimum:wp.array2d(dtype=wp.float32),
          delta:wp.array2d(dtype=wp.float32),
+         blocked:wp.array(dtype=wp.uint8),
+         failed:wp.array(dtype=wp.uint8),
          logmf:float,logme:float,raw_count:int,zhang_max:int):
     e,c=wp.tid()
+    delta[e,c]=0.0
+    if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
+        return
```
```python
# Trong gcs_information_gain_v387(world):
     world._launch(update_gcs_info_v387,(world.envs,400),[
         world.network.state,world.network.dims,b['gcs_min_u_v387'],
-        b['gcs_info_delta_v387'],float(world.logmf),float(world.logme),
+        b['gcs_info_delta_v387'],b['post_step_blocked'],b['failed'],
+        float(world.logmf),float(world.logme),
         int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
```
- **Non-Mocked Regression Test:** Tạo 2 env trong `OneHopWorldV365` (`network_information_gain_reward_v387=True`), chèn bằng chứng DS mới vào `ledger_pos` của GCS nhưng đặt `failed[0]=1, failed[1]=0`: xác nhận `gcs_information_gain_v387(world)[0] == 0.0`, `gcs_min_u_v387[0]` giữ nguyên `1.0`, còn env `1` có gain `> 0.0`.

---

### [Y4-C10] `train_joint_radio_v345.py` bỏ qua hoàn toàn `one_hop_energy_ledger_v386.py`, trộn TX chưa kẹp với `radio_listen_energy_j` đã kẹp, thiếu `radio_idle_baseline_j`, và chia sai mẫu số công suất
- **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `HIGH`
- **File & Line:** `scripts/gpu/train_joint_radio_v345.py:58-69, 183-190, 212-215, 261-273`
- **Root Cause:** Script legacy `train_joint_radio_v345.py` tự tính `_frame_radio_energy_j_per_world` bằng phép nhân thủ công không kẹp theo pin và thiếu ACK extra, không truyền `radio_idle_baseline_j` vào `_reward_from_novel_gcs_evidence_v362`, chia `mean_hello_power_w` / `mean_data_power_w` cho `envs * 6 * steps` thay vì số mẫu UAV đang hoạt động, và giữ `caveat` lỗi thời ở dòng `:273`.
- **Root-Cause Fix (Code Diff):**
  Chuyển `train_joint_radio_v345.py` sang dùng `decompose_step_energy_v386`, `funded_idle_baseline_v386`, và `post_preflight_active_mask` từ `one_hop_energy_ledger_v386.py` (giống `train_one_hop_power_v365.py`), đồng thời cập nhật mẫu số `active_samples = max(1, count_active)` và sửa `caveat`:
```python
# scripts/gpu/train_joint_radio_v345.py
+from scripts.gpu.one_hop_energy_ledger_v386 import (
+    decompose_step_energy_v386, funded_idle_baseline_v386, post_preflight_active_mask,
+)
# Trong vòng lặp step:
+        battery_pre = world.buffers['battery'].numpy().copy()
         ...
+        ledger = decompose_step_energy_v386(world, battery_pre, ack_power_w=float(world.params.ack_power_w_v373))
+        radio_energy = torch.as_tensor(ledger['radio_per_uav'].sum(axis=-1), dtype=torch.float32)
+        idle_baseline = funded_idle_baseline_v386(world, active, radio_idle_power_w)
         reward = _reward_from_novel_gcs_evidence_v362(
             mission, novel, peer, radio_energy, tries,
             failed=wp.to_torch(world.buffers['failed']),
+            radio_idle_baseline_j=idle_baseline,
         )
```
  Và cập nhật `mean_hello_power_w`: `hello_power_sum / max(1, active_power_samples)`, cùng `caveat` phản ánh đúng Mode-2 union-merged CCA-busy RX exposure.
- **Non-Mocked Regression Test:** Chạy `train_joint_radio_v345.py` trong `2` bước với 1 UAV gần cạn pin (`battery=0.5 J`): kiểm chứng `radio_energy <= battery_pre.sum()` (không vượt pin) và tổng `drain_j` khớp `hello_j + data_j + ack_j + listen_j + pure_flight_j + avionics_sense_j + retired_j`.

---

## PHẦN 2: CÁC LỖI ĐƯỢC TRỌNG TÀI XÁC MINH ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [Y4-C11] `flight_j = float(prop.sum())` có dấu che giấu ngưỡng âm per-UAV; `radio_energy_v383.py` dùng `actual` trước Kahan `comp`; và `unattributed_radio_j` bị bỏ qua ở mọi caller
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` | **Mức độ:** `HIGH`
- **File & Line:** `scripts/gpu/one_hop_energy_ledger_v386.py:48-62`, `scripts/gpu/train_one_hop_power_v365.py:296`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-58`, `scripts/gpu/moving_network_endurance_v372.py:78-90`
- **Root Cause:**
  1. `radio_energy_v383.py:49-58` tính `actual[e, u] = wp.min(battery[e, u], joules)` *trước* khi trừ Kahan `comp[e, u]`, nên khi `battery` lớn (~220,000 J), phần dư `comp` bị bỏ qua tạo sai lệch tới `±0.0078 J` giữa `actual[e, u]` và `bat_before - bat_after`.
  2. `one_hop_energy_ledger_v386.py:55-59` chỉ báo lỗi khi `prop < -2e-3`, để lọt các giá trị âm nhỏ cục bộ per-UAV vào `float(prop.sum())` trong khi `train_one_hop_power_v365.py:296` kiểm tra `propulsion_j < -1e-3`.
  3. Trường `unattributed_radio_j` được trả về ở dòng `:62` nhưng không được caller (`train_one_hop_power_v365.py`, `moving_network_endurance_v372.py`) kiểm tra hay ghi nhận.
- **Root-Cause Fix (Code Diff):**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py (dòng 49-61)
+    bat_before = battery[e, u]
     y = -joules - comp[e, u]
     value = bat_before + y
     comp[e, u] = (value - bat_before) - y
     battery[e, u] = wp.max(0.0, value)
     if battery[e, u] <= 0.0:
         comp[e, u] = 0.0
         net.radio_alive[e, u] = wp.uint8(0)
+    actual[e, u] = wp.max(0.0, bat_before - battery[e, u])
     if dims.radio_listen_energy != 0:
         funded_fraction = wp.min(1.0, actual[e, u] / joules) if joules > 0.0 else 0.0
         net.radio_listen_energy_j[e, u] = listen_j * funded_fraction
```
```python
# scripts/gpu/one_hop_energy_ledger_v386.py
+    if bool((prop < -1e-4).any()):
+        raise RuntimeError(f'V387 per-UAV negative flight energy: min_flight={prop.min()}')
# Trong train_one_hop_power_v365.py & moving_network_endurance_v372.py:
+    if ledger['unattributed_radio_j'] > 1e-4:
+        raise RuntimeError(f"V387 unattributed radio debit: {ledger['unattributed_radio_j']}")
```
- **Non-Mocked Regression Test:** Đặt `battery = 220_000.0`, `comp = -0.005`, `joules = 1.5`: chạy `debit_actual_radio_v383` và kiểm chứng `actual[e, u] == pytest.approx(bat_before - battery[e, u], abs=1e-7)`. Đặt 1 UAV có `prop = -5e-4` và 5 UAV dương: xác nhận `decompose_step_energy_v386` ném `RuntimeError` thay vì che giấu trong `prop.sum()`.

---

### [Y4-C12] Các kernel Warp vẫn hardcode độ dốc PA `5.0e-6` (`1/0.20`) dù `mission_v79` truyền `pa_slope` cho ledger, và `debit_actual_radio_v383` trộn `pa_dc_w` với `tx_power_current`
- **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `PARTIAL_FIX_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:138-140`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:89, 93`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:156, 160, 428, 432`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
- **Root Cause:** `mission_v79.py:139` định nghĩa `self.pa_static_w = 0.5` và `self.pa_slope = 1.0 / 0.20`, nhưng `SimDimsV67` / các kernel Warp không nhận `pa_static_w` và `pa_slope`, mà viết cứng `5.0e-6` (`5.0 * 1e-6`). Ngoài ra `radio_energy_v383.py:32-37` cộng `pa_dc_w * total_us * 1e-6` rồi lại cộng `(ack_tx_w - tx_power_current) * 5e-6 * ack_us`, dễ gây lệch nếu `pa_dc_w` không đồng bộ với `tx_power_current`.
- **Root-Cause Fix (Code Diff):**
  Thêm `pa_static_w: float` và `pa_slope: float` vào `SimDimsV67` (mặc định `0.5` và `5.0`), truyền từ `WarpParallelMissionV79.__init__`, và thay toàn bộ hằng số `5.0e-6` / `5.e-6` trong `radio_energy_v383.py`, `event_finish_v383.py`, `events_v67.py`, `ack_power_v373.py` bằng `dims.pa_slope * 1.e-6`:
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
-    joules=pa_dc_w*float(total_us)*1.e-6
+    pa_dc_live=dims.pa_static_w+dims.pa_slope*net.tx_power_current[e]
+    joules=pa_dc_live*float(total_us)*1.e-6
     if dims.hello_power_control!=0:
         joules+=net.hello_extra_energy_j[e,u]
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
-    joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
+    joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*dims.pa_slope*1.e-6*float(ack_us)
```
  Đồng bộ tương tự `dims.pa_slope * 1.e-6` trong `event_finish_v383.py:89, 93`, `events_v67.py:156, 160, 428, 432`, và `ack_power_v373.py:34`.
- **Non-Mocked Regression Test:** Khởi tạo `world` với `pa_slope = 4.0` (hiệu suất PA `0.25`) và `ack_power_w = 0.25`: chạy 1 bước thật có HELLO/DATA/ACK và xác nhận `step_radio_energy_j` trên GPU khớp `decompose_step_energy_v386` với `slope = 4.0` sai số `< 1e-5 J`.

---

### [Y4-C13] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và coi tòa nhà là lăng trụ 2D cao vô hạn
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:75-96, 154-182`
- **Root Cause:** `_zhang_penalty_v284:77` kiểm tra `x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0` (cứng `1000.0`), và cả hai kernel chỉ kiểm tra `(x, y)` trong `buildings` mà không kiểm tra `pos[e, i, 2] < building_height` (trong khi tòa nhà chữ nhật có chiều cao thực tế `rect_building_height_m`, ví dụ `75.0 m` ở cột thứ 5 khi `buildings.shape[1] >= 5`).
- **Root-Cause Fix (Code Diff):**
  Truyền `map_size_m: float` và `default_building_h: float` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306` (từ `mission_v80.py` và `run_v284_zhang_reward_no_shield.py`):
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
# Biên AoI:
-            if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
+            if x<0.0 or x>map_size_m or y<0.0 or y>map_size_m:
# Kiểm tra chiều cao Z cho tòa nhà:
+            z_u = pos[e, i, 2]
+            b_h = buildings[idx, 4] if buildings.shape[1] >= 5 else default_building_h
+            if fourth < 0.0 and z_u >= b_h:
+                continue
```
  (Áp dụng điều kiện `z_u < b_h` tương ứng cho cả `_extra_swept_penalty_v306` với `z0, z1`).
- **Non-Mocked Regression Test:** Đặt UAV tại tâm tòa nhà chữ nhật cao `75 m` với độ cao `z = 100 m`: xác nhận `violation_counts[e, 0] == 0`. Đặt `map_size_m = 1500.0` và UAV tại `x = 1200.0`: xác nhận `violation_counts[e, 2] == 0`.

---

### [Y4-C14] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh làm triệt tiêu công suất các kênh còn lại
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Root Cause:** Ở chế độ đơn kênh (`source_multichannel == 0`), tất cả lưu lượng đều trên một phổ nên cộng `p_ch1 + p_ch6 + p_ch11`. Ở chế độ đa kênh (`source_multichannel != 0`), mỗi node chỉ có **1 bộ thu vô tuyến duy nhất** đang lắng nghe trên kênh riêng của nó `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` (hoặc kênh mặc định `SOURCE_CH_0`), nhưng dòng `:100` lại lấy `wp.max(p_ch1, wp.max(p_ch6, p_ch11))`. Điều này khiến 1 kênh khác bận lại kích hoạt CCA-busy cho kênh của `rx`, đồng thời khi nhiều kênh cùng có tín hiệu thì triệt tiêu công suất của các kênh không đạt `max`.
- **Root-Cause Fix (Code Diff):**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py (dòng 96-102)
             if dims.radio_listen_energy != 0 and not rx_txing:
                 # One radio, one busy-listen debit per microsecond; never add
                 # per decoded packet. Covers failed RX and overheard frames.
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
+                    busy_rf_w = (p_ch1 if rx_ch == SOURCE_CH_0
+                                 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11))
                 if busy_rf_w >= cca_th:
                     s.rx_decoded_airtime_us[e,rx] += dt
```
- **Non-Mocked Regression Test:** Bật `source_multichannel=1`, đặt node `rx` đang nghe trên `SOURCE_CH_0` (không có phát), trong khi `SOURCE_CH_1` có phát vượt `cca_th`: xác nhận `rx_decoded_airtime_us[e, rx] == 0`. Sau đó phát trên `SOURCE_CH_0` vượt `cca_th`: xác nhận `rx_decoded_airtime_us[e, rx] == dt`.

---

### [Y4-C15] Shield V80/V96 hardcode biên `[10, 990]`, `dt=1.0`, và nhánh return sớm khi `phys_fail != 0` không hoàn lại radio debit
- **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:80-160` (tổng **507 LOC** — đang vượt trần 500 LOC; lưu ý `mission_v96_backup.py` đã không còn trong V387), `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:250-345`
- **Root Cause:**
  1. `mission_v80_shield.py` viết cứng biên an toàn `[10.0, 990.0]` (`margin = 10.0` và `map_size = 1000.0`) và một số bước chiếu dùng `dt = 1.0`.
  2. Trong `_move_v80_open`, khi `phys_fail != 0`, kernel thoát sớm ở nhánh thất bại mà không hoàn tác `step_radio_energy_j` / `battery` hoặc ghi nhận write-off nhất quán với ledger.
  3. `mission_v80_shield.py` hiện có **507 dòng**, vượt chuẩn `<= 500 LOC/file`.
- **Root-Cause Fix (Code Diff & Refactor `<= 500 LOC`):**
  1. Tách các hàm tiện ích chiếu đĩa V215 và công suất đẩy ra `rotary_energy_wp_v387.py` (giảm `mission_v80_shield.py` từ `507` xuống `~475 LOC <= 500 LOC`).
  2. Tham số hóa `map_size_m: float = 1000.0`, `boundary_margin_m: float = 10.0`, dùng `[boundary_margin_m, map_size_m - boundary_margin_m]` và `dt_s` thực tế.
  3. Khi `phys_fail != 0` trong `_move_v80_open` / `mission_v80.py`, hoàn tác (rollback) khoản trừ `step_radio_energy_j` hoặc chuyển phần pin mất vào `step_retired_writeoff_j` trước khi kết thúc episode để sổ cái bảo toàn năng lượng không bị âm/lệch.
- **Non-Mocked Regression Test:** Chạy `WarpParallelMissionV80` với `map_size_m=1500.0`, `dt_s=0.5` và kích hoạt `phys_fail != 0` sau bước radio: kiểm chứng UAV có thể bay qua `x = 1200.0` (không bị kẹt ở `990.0`), và phương trình bảo toàn `drain_j == radio_j + flight_j + retired_j` vẫn cân bằng.

---

### [Y4-C16] Các kernel radio và nghỉ hưu legacy (`radio_listen_v345.py`, `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`) vẫn tồn tại với công thức khấu trừ không đồng nhất
- **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `LOW`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py`, `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`
- **Root Cause:** Các kernel khấu trừ năng lượng tách lẻ từ V252–V373 vẫn giữ phép trừ trực tiếp vào `battery` với công thức PA `5.0e-6` cứng và không ghi vào `step_radio_energy_j`, gây nguy cơ bất nhất nếu caller legacy gọi nhầm.
- **Root-Cause Fix (Code Diff):**
  1. Chuẩn hóa tham số `pa_slope` (mặc định từ `dims.pa_slope`) và xóa `battery_comp[e, u] = 0.0` khi cạn pin trong cả 5 kernel legacy.
  2. Thêm cảnh báo `DeprecationWarning` ở wrapper Python hoặc chuyển tiếp đường dẫn hiện đại sang `debit_actual_radio_v383` (`radio_energy_v383.py`) để đảm bảo chỉ có một nguồn sự thật cho kế toán năng lượng radio.
- **Non-Mocked Regression Test:** So sánh tổng khấu trừ pin của tập kernel legacy (khi bật cùng cấu hình) với `debit_actual_radio_v383`: sai lệch `<= 1e-5 J`.

---

### [Y4-C17] `third_party/UavNetSim/energy/energy_model.py` dùng hệ số không khớp và trừ pin tuyến tính tách rời khỏi Warp
- **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `LOW`
- **File & Line:** `third_party/UavNetSim/energy/energy_model.py:1-96`
- **Root Cause:** Mô hình năng lượng CPU trong `UavNetSim` dùng các hằng số riêng (`rx=0.25 W`, `idle=0.20 W` hoặc các hệ số legacy `0.25`/`0.35`) và khấu trừ tuyến tính không đồng bộ với `ZengBatteryConfig` & `rf_pa_dc_power_w` trong `rotary_energy.py`.
- **Root-Cause Fix (Code Diff):**
  Đồng bộ `third_party/UavNetSim/energy/energy_model.py` để nhập (hoặc nhận qua config với giá trị mặc định khớp) `ZengBatteryConfig` (`avionics_w=15.0`, `p_circuit_w=0.5`, `eta_pa=0.20`) và `rf_pa_dc_power_w` từ `rotary_energy.py`, đảm bảo parity 1-1 giữa mô phỏng CPU `UavNetSim` và GPU Warp.
- **Non-Mocked Regression Test:** Chạy một bước bay + phát TX/RX trên `UavNetSim` `EnergyModel` và `uav_step_energy_j` (`rotary_energy.py`) với cùng `(v, tx_airtime_s, tx_power_w)`: kiểm chứng mức tiêu hao năng lượng khớp nhau sai số `< 1e-6 J`.

---

### [Y4-C18] Thiếu xóa `battery_comp[e, u] = 0.0` khi kẹp `battery` về `0.0` trong cả 3 kernel đẩy và `radio_listen_v345.py`
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:145-175` (và phần kernel đẩy trong `mission_v79_kernels.py` / `mission_v80_shield.py`), `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:45-50`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:30-34`
- **Root Cause:** Khi `t_k <= 0.0` và `battery[e, u]` bị kẹp về `0.0`, biến bù Kahan `battery_comp[e, u]` vẫn giữ giá trị âm/dương tồn dư từ phép trừ cuối cùng thay vì được đặt lại `0.0` (như `radio_energy_v383.py:60` và `ack_power_v373.py:40` đã làm).
- **Root-Cause Fix (Code Diff):**
  Bổ sung `battery_comp[e, u] = 0.0` ngay tại nhánh `if battery[e, u] <= 0.0:` trong mọi kernel đẩy (`_move_nominal_force_v284`, `_move_v79`, `_move_v80_open`) và `radio_listen_v345.py`:
```python
# Trong zhang_no_shield_v284.py:48-50, mission_v80_shield.py, mission_v79_kernels.py, radio_listen_v345.py:
             battery[e, u] = wp.max(0.0, t_k)
             if battery[e, u] <= 0.0:
+                battery_comp[e, u] = 0.0
                 net.radio_alive[e, u] = wp.uint8(0)
```
- **Non-Mocked Regression Test:** Khởi tạo `battery = 5.0 J`, `battery_comp = 0.004`, cho UAV bay 1 bước tiêu tốn `150.0 J`: xác nhận sau bước này cả `battery[e, u] == 0.0` và `battery_comp[e, u] == 0.0`.

---

### [Y4-C19] 4 bộ đệm V383/V384 không được reset trong `_reset_with_device_mask` (`mission_v79.py` & `one_hop_world_v365.py`)
- **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:156-160`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:243-256`, `scripts/gpu/one_hop_world_v365.py:150-155`
- **Root Cause:** `mission_v80.py:156-160` cấp phát `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j` (và trong `network.data` có `radio_listen_energy_j`), nhưng `_reset_with_device_mask` ở `mission_v79.py` và `one_hop_world_v365.py` không xóa các bộ đệm này theo `done_wp` khi reset từng environment.
- **Root-Cause Fix (Code Diff):**
  Mở rộng `clear_v383_buffers_masked` trong `diagnostic_reset_v383.py` để xóa có chọn lọc theo `done_wp[e] != 0` toàn bộ 4 bộ đệm của `mission_v80.py` (`step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, `battery_pre_motion_v384`) và `radio_listen_energy_j` (cũng như `step_radio_idle_baseline_j` / `step_radio_rx_decode_j` nếu hiện diện), gọi từ `mission_v79.py:_reset_with_device_mask`:
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v79.py (trong _reset_with_device_mask)
+        for buf_name in ("step_radio_energy_j", "step_retired_writeoff_j", "battery_pre_motion_v384"):
+            if buf_name in w:
+                self._launch(clear_f32_uav6_v383, (self.envs, 6), [done_wp, w[buf_name]])
+        if "preflight_retire_v383" in w:
+            self._launch(clear_u8_uav6_v383, (self.envs, 6), [done_wp, w["preflight_retire_v383"]])
+        if hasattr(n, "data") and "radio_listen_energy_j" in n.data:
+            self._launch(clear_f32_uav6_v383, (self.envs, 6), [done_wp, n.data["radio_listen_energy_j"]])
```
- **Non-Mocked Regression Test:** Cho `envs=2`, chạy 1 bước để cả 2 env có `step_radio_energy_j > 0`, `step_retired_writeoff_j > 0`, `radio_listen_energy_j > 0`. Gọi `_reset_with_device_mask` với `done_wp = [1, 0]`: kiểm chứng env `0` sạch về `0.0` toàn bộ, còn env `1` giữ nguyên giá trị cũ.

---

### [Y4-C20] Khai thác lặp "discovery farming" vẫn mở trên DSDV V365 & `train_joint_radio_v345.py`, cùng các lỗi legacy `_move_v79`, `_v232_unit_counter` và AoI decay trong `mission_v288.py`
- **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `PARTIAL_FIX_V387` | **Mức độ:** `HIGH`
- **File & Line:** `scripts/gpu/one_hop_world_v365.py:209-212`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 66-88`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:228`, `scripts/gpu/train_joint_radio_v345.py:15-30`
- **Root Cause:**
  1. `one_hop_world_v365.py:212` đặt mặc định `zhang_once_per_cell_v387 = False`, khiến DSDV V365 và `train_joint_radio_v345.py` tiếp tục cho phép discovery farming (`above[e, c]` reset về `0` khi bằng chứng suy giảm).
  2. Khi `ds_aoi_eta > 0`, `mission_v288.py:66-68` đọc trực tiếp `ledger_pos`/`ledger_neg` mà chưa nhân hệ số suy giảm AoI theo thời gian giống `_reward_v79`, làm `v288` bỏ qua AoI decay.
  3. `_move_v79` trong `mission_v79.py` / `mission_v79_kernels.py` thiếu `* dt_s` ở bước cập nhật vị trí; `_v232_unit_counter` bị XOR aliasing khi trộn chỉ số `(e, u, step)`.
- **Root-Cause Fix (Code Diff):**
  1. Đổi mặc định trong `one_hop_world_v365.py:209-212` thành `zhang_once_per_cell_v387 = True` (chỉ tắt khi truyền tường minh `zhang_once_per_cell_v387=False` để tái hiện ablation gốc).
  2. Trong `mission_v288.py`, áp dụng hệ số suy giảm AoI `wp.pow(1.0 - ds_aoi_eta, age)` khi `ds_aoi_eta > 0.0` (đồng bộ với `_reward_v79`).
  3. Nhân `dt_s` trong `_move_v79` và thay XOR aliasing trong `_v232_unit_counter` bằng hàm băm SplitMix64/Murmur3 không đụng độ theo `(seed, episode_id, step, e, u)`.
- **Non-Mocked Regression Test:** Khởi tạo `make_one_hop_world_v365(neighbor82_v377=False)` (DSDV V365 mặc định): xác nhận `world.params.zhang_once_per_cell_v387 is True` và khi UAV bay qua lại cùng 1 ô có `ds_aoi_eta > 0`, `v288_discovery_bonus` chỉ cộng tối đa `1` lần trong suốt episode.

---

### [Y4-C21] Kiến trúc Global Oracle Team-Belief chia sẻ tức thời bản đồ niềm tin không qua mạng 802.11
- **Phân loại:** `RESEARCH_DESIGN` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Mức độ:** `CRITICAL`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` (GPUWorldV79Params)
- **Root Cause:** Đây là giả định kiến trúc nghiên cứu (`RESEARCH_DESIGN`): `mission_v288.py:65` cộng dồn `net.ledger_gen[e, u, u, c]` (bằng chứng tự thân của mọi UAV `u`) ngay tức thì vào một tensor niềm tin toàn đội bất chấp gói tin có đi qua mạng 802.11 tới GCS hay peer hay không, làm vô hiệu hóa vai trò của truyền thông mạng đối với phần thưởng đội.
- **Root-Cause Fix (Ablation Opt-In Switch — Tách bạch `RESEARCH_DESIGN`):**
  Thêm tham số cấu hình tường minh `zhang_oracle_team_belief: bool = False` (mặc định `False` cho mọi cấu hình huấn luyện có mạng thực tế; chỉ đặt `True` khi chạy ablation tái hiện giả định chia sẻ tức thì của Zhang 2024):
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
# Khi zhang_oracle_team_belief == 0 (mặc định thực tế): hợp nhất từ sổ cái GCS (holder = d.gcs_id = 6)
# Khi zhang_oracle_team_belief != 0 (ablation Zhang 2024): hợp nhất từ self-origin ledger (holder = u)
        if oracle_team_belief != 0:
            for u in range(N_UAV):
                if net.ledger_gen[e, u, u, c] >= 0:
                    ...
        else:
            for org in range(N_UAV):
                if net.ledger_gen[e, N_UAV, org, c] >= 0:  # GCS holder = 6
                    ...
```
- **Non-Mocked Regression Test:** Tạo 2 env giống hệt nhau, chỉ cho UAV 0 cảm biến ô `c=10` nhưng **tắt TX** (không truyền qua 802.11 tới GCS):
  - Với `zhang_oracle_team_belief=False` (mặc định): xác nhận `v288_cognitive_bonus == 0.0` và `v288_discovery_bonus == 0.0`.
  - Với `zhang_oracle_team_belief=True` (opt-in ablation): xác nhận nhận thưởng toàn cục tức thì.

---

## TỔNG KẾT KIỂM SOÁT `<= 500 LOC/FILE` & BỘ REGRESSION SUITE

1. **Tuân thủ `<= 500 LOC/file`:**
   - `mission_v80_shield.py` (`507 LOC` -> giảm còn `~475 LOC`) bằng cách tách hàm năng lượng cánh quay Warp sang `rotary_energy_wp_v387.py` (~45 LOC).
   - `train_one_hop_power_v365.py` (`494 LOC` -> giữ `<= 490 LOC`) bằng cách đặt `post_preflight_active_mask` và kiểm tra ngưỡng `prop`/`unattributed` trong `one_hop_energy_ledger_v386.py` (`87` -> `~115 LOC`).
   - `mission_v80.py` (`409` -> `~425 LOC`), tách `_obstacle3_v385` dùng chung ra `obstacle3_v387.py` (~95 LOC).
   - Toàn bộ các file còn lại (`mission_v79.py`, `mission_v288.py`, `zhang_no_shield_v284.py`, `radio_energy_v383.py`, `gcs_information_gain_v387.py`, `roof_diffraction_v250.py`, `source_overlap_v383.py`, `train_joint_radio_v345.py`, `rotary_energy.py`) đều nằm gọn dưới ngưỡng `500 LOC`.
2. **Đề xuất file kiểm thử hồi quy mới (Non-Mocked):** `tests/test_v387_domain_y4_regressions.py` (~280 LOC) chạy trực tiếp kernel Warp & `OneHopWorldV365` / `WarpParallelMissionV80` / `WarpParallelMissionV288` không dùng mock, kiểm chứng đủ 21 bất biến vật lý và bảo toàn năng lượng trên cả CPU và CUDA.
