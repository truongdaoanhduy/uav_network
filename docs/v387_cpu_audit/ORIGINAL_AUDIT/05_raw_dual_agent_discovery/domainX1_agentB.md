# Báo Cáo Kiểm Toán Độc Lập Delta V385 → V386 — Domain X1 (Discovery Agent B)

- **Vai trò:** Phase 1 Discovery Agent B (Kiểm toán độc lập về Hợp đồng Khoa học, Schema, Kế toán Năng lượng & Chất lượng Kiểm thử)
- **Phạm vi:** Toàn bộ Delta V385 → V386 gồm **9 file sản xuất sửa đổi**, **1 module sản xuất mới** (`scripts/gpu/one_hop_energy_ledger_v386.py`), **10 file test mới** (`tests/test_v386_*.py`), đối chiếu với `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv` và `docs/v386_cpu_audit/99_ISSUE_ROOT_CAUSES_ACTIONS_AND_OPEN_GAPS_V386.md`.
- **Nguyên tắc:** Độc lập hoàn toàn (không đọc báo cáo của Agent A), chỉ đọc mã nguồn V386/V385, mọi phản ví dụ số học đều được kiểm chứng thực thi trực tiếp bằng Python/NumPy trên logic thực của V386.

---

## Tóm Tắt Điều Hành

| Mức độ | Số lượng | Mã lỗi |
|---|---:|---|
| **P0 (Critical)** | 0 | — |
| **P1 (High)** | 4 | `X1-B-01`, `X1-B-02`, `X1-B-03`, `X1-B-04` |
| **P2 (Medium)** | 4 | `X1-B-05`, `X1-B-06`, `X1-B-07`, `X1-B-08` |
| **P3 (Low)** | 1 | `X1-B-09` |
| **Tổng cộng** | **9** | `X1-B-01` .. `X1-B-09` |

Trong 12 mục V386 tuyên bố `CPU_FIX_REPRODUCED`, kiểm toán độc lập xác nhận **4 cụm đã đóng sạch phần lõi** (`W1-C07`, `W3-C20`, cơ chế loại `preflight_retire`/chống bù chéo giữa UAV của `W1-C01`/`W4-C10`, và tách `retired_reserve_writeoff` trong `moving_network_endurance_v372.py`), nhưng phát hiện **9 vấn đề còn tồn đọng hoặc hồi quy mới**, bao gồm **1 lỗi crash tức thì khi resume checkpoint V385** (`KeyError: 'counts'`), **1 tuyên bố đóng sai phạm vi nghiêm trọng trên PHY reciprocity** (bỏ ngỏ toàn bộ 4 mode `0, 1, 2, 4` gồm mode production `uavnetsim_a2a`), **1 lỗi làm vô hiệu hóa phần lớn cơ chế ưu tiên E2E ACK khi nghẽn**, và **1 lỗi crash + mã chết trong bộ hạch toán năng lượng mới `one_hop_energy_ledger_v386.py`**.

---

## Phần 1: Chi Tiết Các Lỗi & Hồi Quy Phát Hiện Trong Delta V385 → V386

### [X1-B-01] Bản vá đối xứng điện từ `phy_v67.py` chỉ sửa mode 3 (rooftop), bỏ mở 4 mode còn lại (`0, 1, 2, 4` gồm `uavnetsim_a2a` đang chạy production) và probe 2048-world không kiểm thử hình trụ

- **Severity:** `P1`
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V386_Status:** `INCOMPLETE_V386_FIX` (V386 CSV gắn nhãn sai là `CPU_FIX_REPRODUCED`)
- **Prior_V385_ID:** `V385-W1-C02`, `V385-W3-C07`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-239`
  - `docs/v386_cpu_audit/evidence/013_probe_phy_reciprocity_cpu.py:11-28`
  - `tests/test_v386_phy_reciprocity.py:1-29`

#### Bằng chứng mã nguồn V386
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-220
            ax,ay,az=float(xi),float(yi),float(zi)
            bx1,by1,bz1=float(xj),float(yj),float(zj)
            if obstacle_model_id == 3 and i > j:
                ax,ay,az=float(xj),float(yj),float(zj)
                bx1,by1,bz1=float(xi),float(yi),float(zi)
            dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
            ...
            for b in range(n_bld):
                bx, by, br, bh = buildings[e * b_stride + b, 0], ...
                if obstacle_model_id == 3:
                    if bh < 0.0:
                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(ax,ay,az,dx,dy,dz,...))
                    continue
                if bh < 0.0:
                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                        n_blocks += 1
                        ...
                fx, fy = xi - bx, yi - by
```

#### Nguyên nhân gốc
1. V386 chỉ hoán đổi đầu mút chuẩn `(ax,ay,az) -> (bx1,by1,bz1)` khi `obstacle_model_id == 3 and i > j`. Toàn bộ 4 mode còn lại (`0: binary_nlos`, `1: multi_obstacle`, `2: rf_opaque`, `4: uavnetsim_a2a` — vốn là mode hoạt động của Neighbor82) vẫn truyền thẳng `(xi, yi, zi, xj, yj, zj)` vào `_segment_hits_rect3d_height_v251` (dòng 214) và phương trình bậc hai giao hình trụ (dòng 219–239).
2. Hơn nữa, script kiểm chứng `013_probe_phy_reciprocity_cpu.py:11` chỉ tạo **tòa nhà hình chữ nhật** (`b[e] = [bx, by, hx, -hy, bh]`, hoàn toàn không sinh vật cản hình trụ `bh >= 0`) và đặt cặp điểm theo các bước dịch cố định (`e % 5 == 0..3`) thay vì tia tiếp tuyến/sượt góc 1-ULP. Do đó log `016_W3_C07_2048_WORLD_GREEN.log` báo `0 asym in 5 modes` là **âm tính giả**, khiến `V385-W1-C02` và `V385-W3-C07` bị đánh dấu đóng nhầm.

#### Phản ví dụ số học (đã thực thi kiểm chứng FP32)
- **Tòa nhà hình chữ nhật** tâm `(500.0, 500.0)`, nửa cạnh `(hx=30.0, hy=30.0)`, chiều cao `bh=50.0` (áp dụng cho mode `0, 1, 2, 4`):
  - `P0 = (581.4868774414062, 487.3565368652344, 20.0)`
  - `P1 = (449.1680908203125, 596.9481811523438, 20.0)`
  - Kết quả slab FP32: `hit(P0 → P1) = 0` (LoS) nhưng `hit(P1 → P0) = 1` (NLoS) ⇒ `G(i, j) ≠ G(j, i)` (chênh lệch biên độ > 20 dB giữa chiều đi và chiều về).
- **Tòa nhà hình trụ** tâm `(500.0, 500.0)`, bán kính `r=30.0`, chiều cao `bh=50.0` (áp dụng cho mode `0, 1, 2, 4`):
  - `P0 = (426.75335693359375, 425.6029052734375, 20.0)`
  - `P1 = (602.1033935546875, 521.7920532226562, 20.0)`
  - Kết quả giao trụ FP32: `hit(P0 → P1) = 1` (NLoS) nhưng `hit(P1 → P0) = 0` (LoS) ⇒ `G(i, j) ≠ G(j, i)`.

#### Tác động
Vi phạm đối xứng kênh vật lý điện từ vẫn còn nguyên trên cấu hình `uavnetsim_a2a` (mode 4) và `binary_nlos` (mode 0): một nút có thể giải mã DATA theo đường LoS nhưng nút nhận lại bị suy hao NLoS khi gửi Direct ACK ngược lại.

---

### [X1-B-02] Hồi quy crash `KeyError: 'counts'` khi resume checkpoint V385 trong `one_hop_episode_metrics_v383.py:29` và vẫn còn schema drift khi mọi episode có `targets == 0`

- **Severity:** `P1`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `NEW_REGRESSION_IN_V386` (kèm `INCOMPLETE_V386_FIX` cho schema drift)
- **Prior_V385_ID:** `V385-W1-C04`, `V385-W2-C01`
- **File:Line:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:6, 24-29, 37-42`
  - `scripts/gpu/train_one_hop_power_v365.py:195`

#### Bằng chứng mã nguồn V386
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:24-29
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                # Coverage has no sample if a world contains no targets;
                # other metrics have one sample per completed episode.
                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
```
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:37-42
def episode_summary(state):
    n=state['episodes']
    return dict(episodes=n,
        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
        ...)
```

#### Nguyên nhân gốc
1. **Crash `KeyError('counts')` khi resume checkpoint V385:** Trong Python, biểu thức vế phải của phép gán luôn được đánh giá **trước** đích gán ở vế trái. Khi `train_one_hop_power_v365.py:195` nạp `episode_state = saved['episode_state']` từ một checkpoint lưu ở V385 (không chứa khóa `'counts'`), câu lệnh ở dòng 29 đánh giá `state['counts'].get(key, 0) + 1` trước khi `state.setdefault('counts', {})` được gọi, lập tức ném `KeyError: 'counts'` ở episode hoàn tất đầu tiên!
2. **Sai lệch trung bình gấp `(N_old + 1)×` nếu chỉ khởi tạo `counts = {}` rỗng:** Ngay cả khi sửa thứ tự đánh giá thành `counts = state.setdefault('counts', {}); counts[key] = counts.get(key, 0) + 1`, các khóa đã tích lũy `N_old` episode trong `state['totals']` từ checkpoint V385 sẽ bị gán `counts[key] = 1` ở episode mới đầu tiên, khiến `mean_return` bị chia cho `1` thay vì `N_old + 1`.
3. **Schema drift khi toàn bộ episode đều có `targets == 0`:** `episode_summary` chỉ duyệt `for key, total in state['totals'].items()`. Nếu mọi episode đã xong đều có `targets == 0`, `'target_coverage'` không bao giờ được ghi vào `state['totals']`, nên khóa `'mean_target_coverage'` bị mất hoàn toàn khỏi từ điển trả về (thay vì xuất hiện với giá trị `None`).

#### Phản ví dụ số học (đã thực thi kiểm chứng)
- **Case 1 (Resume V385 checkpoint với 10 episode cũ, `totals['return'] = 1000.0`):** Gọi dòng 29 trên `v385_state` ném ngay `KeyError('counts')`. Nếu giả lập đã gán sẵn `counts = {}` rồi hoàn tất thêm 1 episode `return = 100.0`, `episode_summary` trả `mean_return = 1100.0 / 1 = 1100.0` và `mean_length_steps = 550.0 / 1 = 550.0` (sai lệch `11×` so với giá trị đúng `100.0` và `50.0`).
- **Case 2 (1 episode hoàn tất với `targets == 0`):** Các khóa trả về chỉ gồm `['mean_length_steps', 'mean_return', 'mean_gcs_true_positives', 'mean_gcs_false_positives']`; `'mean_target_coverage' in summary == False`.

#### Tác động
Mọi lần chạy huấn luyện resume từ checkpoint V385 sẽ sập ngay khi có episode đầu tiên kết thúc; và pipeline đọc JSON summary sẽ gặp `KeyError` khi chạy cấu hình 0-target.

---

### [X1-B-03] Cấm tuyệt đối eviction `PKT_E2E_ACK` ở trạng thái `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` trong `mac_storage_v383.py:87-105` làm vô hiệu hóa ưu tiên ACK đúng lúc hàng đợi nghẽn

- **Severity:** `P1`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `INCOMPLETE_V386_FIX` (V386 CSV gắn nhãn `CPU_FIX_REPRODUCED` cho `W3-C01` & `W3-C17`)
- **Prior_V385_ID:** `V385-W3-C01`, `V385-W3-C17`, `V385-W1-C17`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:87-105`
  - `tests/test_v386_w3_c01_ack_eviction_pending.py:21-40`

#### Bằng chứng mã nguồn V386
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:87-95
        if (dims.neighbor82_v377 != 0 and ptype == PKT_E2E_ACK
                and state != ST_DIFS and state != ST_BACKOFF and state != ST_SIFS):
            active_slot = int(s.tx_slot[e, r]) if (state == ST_TX or state == ST_WAIT_ACK) else -1
            victim_pos = -1
            for p in range(cnt):
                ph = int(s.q_order[e, r, p])
                if ph != active_slot and int(s.q_type[e, r, ph]) == PKT_DATA:
                    victim_pos = p
                    break
```

#### Nguyên nhân gốc
- Đúng là ở V385 (`W3-C17`), việc đẩy nhầm gói đầu hàng `q_order[e, r, 0]` trong lúc radio đang ở `ST_DIFS` hoặc `ST_BACKOFF` gây hỏng trạng thái MAC. Tuy nhiên, thay vì chỉ bảo vệ gói đầu hàng đang tranh chấp (`protected_slot = q_order[e, r, 0]` khi `state in {ST_DIFS, ST_BACKOFF}`), V386 lại **cấm hoàn toàn eviction** mỗi khi `state in {ST_DIFS, ST_BACKOFF, ST_SIFS}`.
- Về bản chất CSMA/CA, khi một UAV có hàng đợi đầy (`cnt == q_cap`), nó gần như **luôn luôn** ở trong chu kỳ `ST_DIFS → ST_BACKOFF → ST_TX → ST_WAIT_ACK` và hầu như không bao giờ rảnh ở `ST_IDLE`. Do đó, bất kỳ gói `PKT_E2E_ACK` nào đến trong toàn bộ khoảng thời gian DIFS + Backoff (chiếm phần lớn thời gian khi kênh bận) sẽ **vẫn bị drop** do `victim_pos == -1` không chạy. Các vị trí `p = 1 .. cnt-1` hoàn toàn chưa tham gia tranh chấp MAC và có thể bị thay thế an toàn.
- Ngoài ra, điều kiện `dims.neighbor82_v377 != 0` vẫn bỏ qua hoàn toàn nhánh DSDV (`route_mode == 2`, vốn đã được ghi nhận `PARTIAL_CPU_FIX` ở `W1-C17`).

#### Phản ví dụ số học
Xét UAV đang có `cnt = 16` (`q_cap = 16`) gói `PKT_DATA` trong hàng đợi, vừa xong gói trước và đang đếm lùi `ST_BACKOFF` với `cw = 31` (trung bình `15.5 × 20 µs = 310 µs`, cộng `DIFS = 50 µs` = `360 µs`). Trong suốt `360 µs` này, 15 slot `p = 1..15` hoàn toàn nhàn rỗi, nhưng nếu 1 gói `PKT_E2E_ACK` xuất hiện từ tầng ứng dụng, điều kiện `state != ST_BACKOFF` chặn ngay từ đầu ⇒ `PKT_E2E_ACK` bị vứt bỏ (`_qpush_v67` trả về 0), kéo dài chu kỳ timeout nguồn tới 10 giây.

#### Tác động
Giảm mạnh hiệu quả chống drop `PKT_E2E_ACK` của `V3-C18` dưới tải cao (chỉ hoạt động trong khe hẹp `ST_TX`/`ST_WAIT_ACK` hoặc `ST_IDLE`).

---

### [X1-B-04] `one_hop_energy_ledger_v386.py` crash khi `ack_power_w == 0.0` (chế độ kế thừa) và biến guard năng lượng âm Python 3.11 ở `train_one_hop_power_v365.py:292-293` thành mã chết

- **Severity:** `P1`
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V386_Status:** `NEW_BUG_IN_V386`
- **Prior_V385_ID:** `V385-W4-C02`, `V385-W1-C09`, `D1-C16`
- **File:Line:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:24-26, 37-41, 46-50`
  - `scripts/gpu/train_one_hop_power_v365.py:282-293`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:37`
  - `tests/test_v380_d1_c16_py311_fstring.py:14-35`

#### Bằng chứng mã nguồn V386
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:22-26, 37-41, 46-50
    base_pa=float(world.pa_dc_w)
    base_rf=float(world.params.tx_power_w)
    h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
    d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
    ...
    tx_funded=np.maximum(0.,radio-l)
    tx_nom=h+d+a
    tx_scale=np.divide(tx_funded,np.maximum(tx_nom,1e-30),out=np.zeros_like(tx_nom),where=tx_nom>0)
    if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
        raise RuntimeError('V386 radio TX ledger does not balance')
    ...
    prop=drain-radio-retired
    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
    return dict(..., flight_j=float(np.maximum(0.,prop).sum()), ...)
```
```python
# scripts/gpu/train_one_hop_power_v365.py:282-293
        ledger=decompose_step_energy_v386(world,battery_pre,ack_power_w)
        hello_j,data_j,ack_j,listen_j,propulsion_j=(
            ledger['hello_j'],ledger['data_j'],ledger['ack_j'],
            ledger['listen_j'],ledger['flight_j'])
        ...
        if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
            raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; over={n["overflow"].numpy().tolist()}; ...')
```

#### Nguyên nhân gốc
1. **Sai ngữ nghĩa `ack_power_w == 0.0` (inherit):** Trong kernel Warp (`radio_energy_v383.py:37`), `ack_tx_w_v383(dims, base_w)` quy ước `ack_tx_power_w <= 0.0` là **kế thừa `base_w`** (nên chênh lệch công suất ACK = `0`, công suất PA của ACK = `base_pa`). Ngược lại, `one_hop_energy_ledger_v386.py:26` dùng thẳng `ack_power_w` mà không chuẩn hóa `eff_ack = base_rf if ack_power_w <= 0.0 else ack_power_w`, dẫn tới `base_pa + 5*(0.0 - base_rf)` giảm một nửa công suất PA danh định và làm nổ `RuntimeError('V386 radio TX ledger does not balance')`.
2. **Guard `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:292-293` là mã chết (dead code):** Ở `one_hop_energy_ledger_v386.py:50`, `flight_j` đã bị kẹp bằng `np.maximum(0., prop).sum()` nên `propulsion_j >= 0.0` luôn luôn đúng (ngoại trừ `NaN`). Sau khi log `023_first_full_regression_1FAIL.log` báo fail test từ vựng `test_v380_d1_c16_py311_fstring.py` vì V386 ban đầu đã xóa dòng `raise RuntimeError(f'V373 negative energy: ...')`, tác giả V386 chèn lại dòng kiểm tra `propulsion_j < -1e-3` nhưng không nhận ra nhánh `< -1e-3` không bao giờ chạm tới được. Đồng thời, nếu `prop` của từng UAV âm nhỏ trong `[-2e-3, 0)`, dòng 47 cho qua nhưng dòng 50 âm thầm kẹp về `0.0`, làm sai lệch cân bằng `drain == flight + radio + retired` tới `2e-3 J` mỗi UAV mỗi bước.

#### Phản ví dụ số học (đã thực thi kiểm chứng)
- Với `base_pa = 1.0 W`, `base_rf = 0.1 W`, `ack_power_w = 0.0` (chế độ kế thừa), `ack_us = 1000 µs`, `hu = du = 0`, `l = 0`:
  - Kernel Warp trừ: `radio = 0.001 J` (`tx_funded = 0.001 J`).
  - `one_hop_energy_ledger_v386.py:26` tính: `a = 1000e-6 * (1.0 + 5.0*(0.0 - 0.1)) = 0.0005 J` (`tx_nom = 0.0005 J`).
  - Tỉ số `tx_scale = 0.001 / 0.0005 = 2.0 > 1.001` ⇒ lập tức crash `RuntimeError('V386 radio TX ledger does not balance')`.

#### Tác động
Làm sập mọi cấu hình dùng `ack_power_w <= 0.0` (kế thừa công suất nền) gọi qua `decompose_step_energy_v386`, đồng thời khiến thông điệp chẩn đoán `V373 negative energy` với đầy đủ ngữ cảnh `overflow/blocked/failed/done` không còn hoạt động cho năng lượng âm.

---

### [X1-B-05] `funded_idle_baseline_v386` miễn trừ quá mức phần năng lượng RX phụ trội thành IDLE khi cạn pin một phần, và chưa được nối vào `train_joint_radio_v345.py`

- **Severity:** `P2`
- **Reachability:** `ACTIVE_NEIGHBOR82` (và `LEGACY` cho `train_joint_radio_v345.py`)
- **V386_Status:** `INCOMPLETE_V386_FIX` (V386 CSV gắn nhãn `CPU_FIX_REPRODUCED` cho `W1-C01`, `W2-C03`, `W4-C10`, `W5-C04`)
- **Prior_V385_ID:** `V385-W1-C01`, `V385-W2-C03`, `V385-W4-C10`, `V385-W5-C04`
- **File:Line:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:51-53`
  - `scripts/gpu/train_joint_radio_v345.py:72-95`

#### Bằng chứng mã nguồn V386
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:62-65
    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
```

#### Nguyên nhân gốc
1. Khi UAV cạn pin một phần (`energy_full_step_preflight=False` hoặc pin còn ít hơn tổng năng lượng radio danh định) và `rx_power_w > idle_power_w`, kernel `radio_energy_v383.py:51-53` scale `radio_listen_energy_j` theo `funded_fraction = actual / joules`. Do đó phần IDLE thực sự được tài trợ chỉ là `idle_exposure * funded_fraction`, còn phần còn lại trong `listen` là năng lượng phụ trội của quá trình thu (RX excess).
2. Thế nhưng `funded_idle_baseline_v386:65` lại lấy `torch.minimum(listen, idle_exposure)` mà **không** nhân `idle_exposure` với `funded_fraction`, dẫn tới toàn bộ phần năng lượng RX phụ trội được quy đổi thành miễn trừ IDLE (`0 J` bị phạt).
3. Ngoài ra, `scripts/gpu/train_joint_radio_v345.py` không hề được sửa trong V386 — vẫn sử dụng cách trừ `idle_baseline` cũ chưa gọi `funded_idle_baseline_v386`.

#### Phản ví dụ số học (đã thực thi kiểm chứng)
Xét UAV với `dt_s = 1.0 s`, `tx_us = 0`, `idle_w = 0.2 W`, `rx_w = 0.4 W`, thu sóng toàn bước:
- Năng lượng nghe danh định: `nom_listen = 0.40 J` (`0.20 J` IDLE + `0.20 J` phụ trội RX).
- Pin còn lại trước radio: `battery = 0.20 J` ⇒ `funded_fraction = 0.5`.
- Kernel Warp ghi: `radio_listen_energy_j = 0.20 J` (thực tế gồm `0.10 J` IDLE + `0.10 J` phụ trội RX).
- `funded_idle_baseline_v386` tính: `idle_exposure = 0.20 J` ⇒ `exempt = min(0.20, 0.20) = 0.20 J`.
- Năng lượng radio bị phạt trong reward: `0.20 - 0.20 = 0.00 J` thay vì `0.10 J` (miễn trừ sai **100%** chi phí RX phụ trội).

#### Tác động
Làm méo tín hiệu phạt năng lượng RX ở bước cuối trước khi UAV cạn pin khi `rx_power_w > idle_power_w`, và giữ nguyên lỗi cũ trên nhánh `train_joint_radio_v345.py`.

---

### [X1-B-06] `radio_energy_v383.py` chỉ scale pro-rata `radio_listen_energy_j`, bỏ quên `hello_extra_energy_j`/`data_extra_energy_j` ở mức chưa tài trợ và chưa đồng bộ dư bù Kahan `comp[e, u]`

- **Severity:** `P2`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `INCOMPLETE_V386_FIX`
- **Prior_V385_ID:** `V385-W4-C02`, `V385-W1-C09`, `V385-W4-C11`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:47-59`

#### Bằng chứng mã nguồn V386
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:47-59
        actual[e, u] = wp.min(battery[e, u], joules)
        if joules > 1.0e-12 and actual[e, u] < joules:
            funded_fraction = actual[e, u] / joules
            net.radio_listen_energy_j[e, u] = net.radio_listen_energy_j[e, u] * funded_fraction
        y = -joules - comp[e, u]
        value = battery[e, u] + y
        comp[e, u] = (value - battery[e, u]) - y
        battery[e, u] = wp.max(0.0, value)
```

#### Nguyên nhân gốc
1. Khi `actual[e, u] < joules`, kernel Warp chỉ nhân `funded_fraction` vào `net.radio_listen_energy_j[e, u]` mà **không** nhân vào `net.hello_extra_energy_j[e, u]` và `net.data_extra_energy_j[e, u]`. Chỉ có `one_hop_energy_ledger_v386.py` tự tính lại `tx_scale` ở tầng Python; mọi caller/script/test khác đọc trực tiếp `hello_extra_energy_j` hoặc `data_extra_energy_j` từ `world.network.data` vẫn đọc phải số năng lượng ảo chưa được pin tài trợ (bất nhất ngay trong cùng struct `NetworkBuffersV67`).
2. `actual[e, u] = wp.min(battery[e, u], joules)` bỏ qua số dư Kahan `comp[e, u]` trong phép trừ `y = -joules - comp[e, u]`, và khi `value <= 0.0`, `comp[e, u]` vẫn giữ phần dư âm lớn thay vì đặt về `0.0` (lỗi `W4-C11` vẫn mở).

#### Phản ví dụ số học
Giả sử UAV có `battery = 0.5 J`, phát DATA ở công suất cao khiến `joules = 1.0 J` (trong đó `data_extra_energy_j = 0.4 J`, `radio_listen_energy_j = 0.2 J`). Sau kernel:
- `actual = 0.5 J` (`funded_fraction = 0.5`), `radio_listen_energy_j` được giảm còn `0.1 J`, nhưng `data_extra_energy_j` trong `world.network.data` vẫn là `0.4 J` (gấp `2×` phần thực chi `0.2 J`).

#### Tác động
Tạo bất nhất dữ liệu nội tại trong `NetworkBuffersV67` giữa trường RX đã tài trợ và các trường TX extra chưa tài trợ.

---

### [X1-B-07] Bản vá UQ8.8 `/256.0` trong `mission_v288.py:66-68` vẫn thiếu hệ số suy giảm AoI `wp.exp(-eta * age)` khi `static_raw_count == 0`

- **Severity:** `P2`
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V386_Status:** `INCOMPLETE_V386_FIX` (V386 CSV ghi nhận `PARTIAL_CPU_FIX` cho `W4-C03`, `W5-C02`, `W5-C14`)
- **Prior_V385_ID:** `V385-W4-C03`, `V385-W5-C02`, `V385-W5-C14`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56-75, 120-127`
  - Đối chiếu chuẩn: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:442-444`

#### Bằng chứng mã nguồn V386
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75
        for u in range(N_UAV):
            if net.ledger_gen[e,u,u,c] >= 0:
                factor=1.0 if static_raw_count!=0 else 1.0/256.0
                plus=float(net.ledger_pos[e,u,u,c])*factor
                minus=float(net.ledger_neg[e,u,u,c])*factor
```

#### Nguyên nhân gốc
V386 đã sửa đúng lỗi thiếu `/256.0` khi `static_raw_count == 0` (tránh phóng đại 256× bằng chứng UQ8.8), nhưng khác với kernel chuẩn `mission_v79_kernels.py:442` (`discount = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)`), `_compute_zhang_reward_v288` không truyền `ds_aoi_eta` và `t` nên không suy giảm bằng chứng theo tuổi `age = max(0, t - ledger_ts)`. Ngoài ra, 2 lỗ hổng thiết kế P0 đã nêu ở V385 (`above[e,c]` bị unlatch gây farm thưởng `r2` lặp và hợp nhất toàn cục omniscient bỏ qua mạng 802.11b) vẫn giữ nguyên (được V386 đánh dấu mở có chủ đích).

#### Phản ví dụ số học
Khi `static_raw_count = False`, `ds_aoi_eta = 0.05`, bằng chứng `ledger_pos = 256` (tức `1.0` tại `t_0 = 0`) được đọc ở `t = 40 s`:
- `mission_v79_kernels.py:442`: `plus = 1.0 * exp(-0.05 * 40) = 0.1353`.
- `mission_v288.py:67`: `plus = 1.0` (phóng đại `7.39×` so với chuẩn DS-AoI).

#### Tác động
Sai lệch thưởng nhận thức `r1` và thưởng khám phá `r2` giữa `mission_v288.py` và `mission_v79_kernels.py` trên mọi kịch bản bật `ds_aoi_eta > 0`.

---

### [X1-B-08] Bảng phân định V386 gán nhầm nhãn `PARTIAL_CPU_FIX` cho 2 lỗi hoàn toàn chưa được sửa (`V385-W2-C02` và `V385-W5-C15`)

- **Severity:** `P2`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `MISATTRIBUTED_ADJUDICATION`
- **Prior_V385_ID:** `V385-W2-C02`, `V385-W5-C15`
- **File:Line:**
  - `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv` (dòng `V385-W2-C02` và `V385-W5-C15`)
  - `scripts/gpu/train_one_hop_power_v365.py:249-258, 375-465`

#### Bằng chứng
1. **`V385-W2-C02`** (lỗi `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất bộ đếm per-episode): Bảng CSV V386 ghi `V386_Adjudication = PARTIAL_CPU_FIX` với giải thích `"Coverage checkpoint counts corrected; post-reset neighbor metrics still not independently audited"`. Thực tế, việc sửa mẫu số coverage thuộc `V385-W2-C01`; mã đọc `read_neighbor82_gcs_metrics_v381` sau `auto_reset_gpu()` không thay đổi một dòng nào trong V386.
2. **`V385-W5-C15`** (lỗi UAV chết bị ép `P_MIN = 0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w`): Bảng CSV V386 ghi `V386_Adjudication = PARTIAL_CPU_FIX` với bằng chứng `005_W1_C01_initial.log` và ghi chú `"Per-world IDLE discount funded-only; UAV dead in power mean still untested"`. Phép cộng `power_hello_sum`/`power_data_sum` hoàn toàn không được đụng tới trong V386.

#### Tác động
Thổi phồng số lượng mục được coi là đã vá một phần (`11` thay vì thực chất `9`), dễ gây bỏ sót khi lập kế hoạch vá V387.

---

### [X1-B-09] Điểm mù trong bộ 10 file test mới `tests/test_v386_*.py` và danh sách giám sát 500 LOC (`test_v383_owned_module_sizes.py`)

- **Severity:** `P3`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `TEST_COVERAGE_GAP`
- **Prior_V385_ID:** `V385-W1-C06`
- **File:Line:**
  - `tests/test_v383_owned_module_sizes.py:5-8`
  - `tests/test_v386_phy_reciprocity.py:1-29`
  - `tests/test_v386_w2_c01_coverage_checkpoint.py:1-30`
  - `tests/test_v386_w1_c01_funded_idle_baseline.py:1-35`

#### Bằng chứng & Phân tích
1. `tests/test_v383_owned_module_sizes.py:5-8` vẫn chỉ kiểm tra 4 file cũ, chưa bổ sung module sản xuất mới `scripts/gpu/one_hop_energy_ledger_v386.py` (68 dòng) vào danh sách giám sát trần 500 dòng.
2. `tests/test_v386_phy_reciprocity.py` chỉ kiểm tra mode 3 (`rooftop_knife_edge`) với hình chữ nhật — bỏ qua hoàn toàn 4 mode `0, 1, 2, 4` và vật cản hình trụ (`X1-B-01`).
3. `tests/test_v386_w2_c01_coverage_checkpoint.py` chỉ kiểm thử checkpoint mới tạo từ V386 (đã có sẵn khóa `'counts'`), không có test tải checkpoint định dạng V385 cũ (không có `'counts'`), nên bỏ lọt crash `KeyError('counts')` ở `X1-B-02`.
4. `tests/test_v386_w1_c01_funded_idle_baseline.py` không có ca kiểm thử `rx_power_w > idle_power_w` kèm cạn pin một phần (`X1-B-05`), và không có test cho `decompose_step_energy_v386` với `ack_power_w = 0.0` (`X1-B-04`).

---

## Phần 2: Xác Nhận Minh Bạch Các Hạng Mục Thực Sự Đã Đóng Sạch Trong V386

Kiểm toán độc lập xác nhận các thay đổi sau trong Delta V385 → V386 là **đúng bản chất, gọn sạch và không gây hồi quy**:

1. **`V385-W1-C07` — Tách phân loại airtime HELLO / DATA / E2E-ACK độc lập cờ power control (`event_finish_v383.py:78-94`, `events_v67.py:151-161, 423-433`):**
   - Cả khung hoàn tất trong bước lẫn khung vắt qua biên bước (`carry`) nay đều phân loại `PKT_DATA` vào `data_tx_airtime_us`, broadcast (`next_hop < 0`) vào `hello_tx_airtime_us`, và chỉ để `PKT_E2E_ACK` + `ST_TX_ACK` + direct PHY ACK rơi vào phần dư `ack_us`, hoàn toàn không phụ thuộc `hello_power_control` / `data_power_control`. Đóng sạch lỗi nghiêm trọng nhất của V385.
2. **`V385-W3-C20` — Guard ngoài biên Manhattan Blackout trong NumPy oracle `_in_bo` (`phy_v67.py:55-56`):**
   - Khớp chính xác 1-1 với Warp `_in_blackout_v67` (`phy_v67.py:138-139`) cho chế độ `manhattan`, đồng thời giữ nguyên hành vi nhất quán giữa NumPy và Warp ở hai chế độ `circle`/`circle_m`.
3. **Phần lõi của `V385-W1-C01` / `V385-W4-C10` (`one_hop_energy_ledger_v386.py:59-67`):**
   - Loại bỏ triệt để việc UAV đã `preflight_retire_v383 != 0` hoặc world `failed` nhận trợ cấp `idle_baseline`, và kẹp `exempt <= listen` theo từng UAV trước khi cộng tổng (triệt tiêu hoàn toàn lỗi bù chéo `250%` giữa các UAV khác nhau trong cùng đội). Chỉ còn góc khuất `rx_power_w > idle_power_w` khi cạn pin một phần (`X1-B-05`).
4. **Hạch toán `retired_reserve_writeoff` và bảo vệ chia 0 trong `moving_network_endurance_v372.py:46, 78-89, 125-126, 145`:**
   - Tách rõ `retired_reserve_writeoff` khỏi `flight_energy`, dùng chung `decompose_step_energy_v386` và chặn lỗi chia cho `0` khi `total_battery_drain == 0`.
5. **Tuân thủ giới hạn 500 LOC:**
   - `scripts/gpu/train_one_hop_power_v365.py` giảm xuống `482` dòng (an toàn 18 dòng dưới trần 500) và `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` giữ ở `483` dòng nhờ tách `one_hop_energy_ledger_v386.py` (`68` dòng).
