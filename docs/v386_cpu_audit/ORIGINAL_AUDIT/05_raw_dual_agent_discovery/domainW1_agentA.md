# BÁO CÁO KIỂM TOÁN ĐỘC LẬP — DOMAIN W1 (AGENT A: DELTA V382 → V385)

- **Phạm vi kiểm toán**: Toàn bộ delta `V382 → V385` (48 file sửa đổi, 18 module nguồn mới V383–V385, 61 file test mới `test_v383_*.py` / `test_v384_*.py` / `test_v385_*.py`, 58 mục tác giả gắn nhãn `FIX_REPRODUCED_CPU`, và quyết định bác bỏ `ALLEGATION_REFUTED_BY_CPU`).
- **Nguồn mã kiểm toán (READ-ONLY)**:
  - V385: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
  - V382 (đối chiếu diff): `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v382/UAV_NETWORK_V382_149_STATUS_FULL_SOURCE`
  - Báo cáo & bảng phân định V385: `SOURCE/docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md`, `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`

## Tóm tắt điều hành

| Mã lỗi | Mức độ | Reachability | V385_Status | Vị trí chính (V385) | Tóm tắt ngắn |
|---|---|---|---|---|---|
| `W1-A-01` | CRITICAL | `SHARED_CORE` | `BRAND_NEW_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37` | `ack_us = total_us - hello_us - data_us` nuốt trọn HELLO/DATA airtime khi `hello_power_control==0` hoặc `data_power_control==0` rồi tính sai tiền điện theo `ack_tx_power_w` |
| `W1-A-02` | HIGH | `ACTIVE_NEIGHBOR82` | `BRAND_NEW_BUG` | `scripts/gpu/train_one_hop_power_v365.py:260,356` | `idle_baseline` của bản vá V385 `V2-C15` tính cả UAV bị preflight-retire (`0 J` radio), tạo khấu trừ ma `0.2 J/UAV` xóa phạt TX/RX của các UAV còn sống |
| `W1-A-03` | HIGH | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `scripts/gpu/train_one_hop_power_v365.py:287-307` | Tính `propulsion_j` bằng năng lượng radio chưa kẹp thay vì `step_radio_energy_j`, gây âm và crash `RuntimeError` khi UAV cạn pin ngay trong pha debit radio |
| `W1-A-04` | HIGH | `SHARED_CORE` | `OPEN_UNFIXED_FROM_V382` | `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:155-239` | Bác bỏ `V3-C24` sai sự thật (và mâu thuẫn giữa `FINAL_REPORT` vs CSV); chứng minh được phản ví dụ FP32 bất đối xứng kênh PHY cho trụ và `rooftop_knife_edge` |
| `W1-A-05` | HIGH | `SHARED_CORE` | `INCOMPLETE_V385_FIX` | `uav_network/algorithms/masac/learner.py:382-387` | Tác giả âm thầm vá `V382-V2-C12` trong V383 nhưng lại gắn nhãn `ALLEGATION_REFUTED_BY_CPU` trong CSV; nhánh `learn_power=True` vẫn còn lệch mục tiêu entropy khi mặc định `-2.0` |
| `W1-A-06` | MEDIUM | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:73-77` | Guard `dsdv_control_lost > 0` chỉ kiểm tra episode hiện tại, bỏ sót `v383_control_lost_total` của các episode đã hoàn tất trước khi dừng |
| `W1-A-07` | MEDIUM | `ACTIVE_NEIGHBOR82` | `BRAND_NEW_BUG` | `scripts/gpu/one_hop_episode_metrics_v383.py:19,24-26,37` | `mean_target_coverage` chia cho tổng `state['episodes']` gồm cả episode có `targets==0` (`None`), làm sai lệch trung bình và rơi key |
| `W1-A-08` | MEDIUM | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `scripts/gpu/train_joint_radio_v345.py:30-49` | Bản vá `V5-C06` (`FIX_REPRODUCED_CPU`) bỏ sót `run_joint_radio_cpu_v345` và kẹp mất thông tin khi `fixed_hello_w_override > max_learned_power_w` |
| `W1-A-09` | MEDIUM | `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | `scripts/gpu/train_one_hop_power_v365.py:264-265` | Guard trần `d > max_learned_power_w + 1e-6` thiếu `fixed_d`/`POWER_REF`, làm crash `power_mode='fixed_100mw'` khi `max_learned_power_w < 0.1` |
| `W1-A-10` | MEDIUM | `SHARED_CORE` | `BRAND_NEW_BUG` | `uav_network/algorithms/core/optimization.py:68,104` | Vô hiệu hóa âm thầm tham số `check_finite=False`, ép đồng bộ host-GPU `torch.isfinite(loss)` vô điều kiện |
| `W1-A-11` | MEDIUM | `ACTIVE_NEIGHBOR82` | `BRAND_NEW_BUG` | `tests/test_v383_*.py`, `tests/test_v385_*.py` | Điểm mù hệ thống trong bộ 61 test mới (quét ngẫu nhiên bỏ sót biên `V3-C24`, test ngược lịch sử cho `V2-C12`, thiếu biên preflight/radio-debit/targets=0) |

---

## Chi tiết từng phát hiện

### [W1-A-01] `debit_actual_radio_v383` nuốt trọn HELLO/DATA airtime vào `ack_us` và tính sai năng lượng PA theo `ack_tx_power_w`

- **Mức độ**: `CRITICAL`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `BRAND_NEW_BUG`
- **File:Line (V385)**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:78-86`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:420-428`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:151,302-308`

**Trích đoạn code (`radio_energy_v383.py:25-37`)**:
```python
    total_us=net.tx_airtime[e,u]
    hello_us=net.hello_tx_airtime_us[e,u]
    data_us=net.data_tx_airtime_us[e,u]
    ack_us=total_us-hello_us-data_us
    ...
    joules=pa_dc_w*float(total_us)*1.e-6
    if dims.hello_power_control!=0:
        joules+=net.hello_extra_energy_j[e,u]
    if dims.data_power_control!=0:
        joules+=net.data_extra_energy_j[e,u]
    joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
```

**Trích đoạn code (`event_finish_v383.py:78-86`)**:
```python
        s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
            slot=int(s.active_slot[e,tx])
            if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
                s.data_tx_airtime_us[e,tx] += finished_us
                ...
        if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
            s.hello_tx_airtime_us[e,tx] += finished_us
```

**Nguyên nhân gốc**:
`debit_actual_radio_v383` (module mới trong V383, thay thế 4 kernel cũ trong `mission_v80.py:302`) suy ra thời gian phát ACK bằng phép trừ `ack_us = total_us - hello_us - data_us`, ngầm giả định `hello_tx_airtime_us` và `data_tx_airtime_us` luôn ghi nhận mọi khung HELLO và DATA đã phát. Thực tế, cả `event_finish_v383.py:79-86` lẫn carry-airtime tại `events_v67.py:421-428` chỉ cộng `hello_tx_airtime_us` khi `dims.hello_power_control != 0` và chỉ cộng `data_tx_airtime_us` khi `dims.data_power_control != 0`, trong khi `tx_airtime` (`total_us`) luôn cộng mọi khung. Hơn nữa `mission_v80.py:151` kích hoạt `self._actual_radio_v383 = True` bất cứ khi nào `ack_power_w_v373 != 0.1` hoặc `radio_listen_energy_v345=True`, kể cả khi `hello_power_control_v337=False` hoặc `data_power_control_v343=False`.

**Bằng chứng / Phản ví dụ cụ thể**:
Xét `MissionV80` chạy với `hello_power_control_v337=False`, `data_power_control_v343=False`, `ack_power_w_v373=0.5`, `tx_power_w=0.1` (giả sử `pa_dc_w=1.0 W`). Một UAV phát 2 khung HELLO (tổng `880 us`) và 1 khung DATA (`1000 us`), không phát ACK nào:
- `total_us = 1880`, `hello_us = 0`, `data_us = 0` → `ack_us = 1880 us` (thực tế phải là `0 us`).
- Dòng 37 cộng thêm `(0.5 - 0.1) * 5e-6 * 1880 = +3.76 mJ` vào `joules` (tính oan toàn bộ HELLO và DATA với công suất PA của ACK `0.5 W` thay vì `0.1 W`).
- Ngược lại, nếu `ack_power_w_v373 = 0.025`, dòng 37 **trừ đi** `(0.025 - 0.1) * 5e-6 * 1880 = -0.705 mJ` cho các khung HELLO/DATA phát thực tế ở `0.1 W`.

---

### [W1-A-02] Bản vá V385 `V2-C15` tính `idle_baseline` cả cho UAV đã bị preflight-retire (`0 J` radio), xóa phạt TX/RX của đồng đội

- **Mức độ**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `BRAND_NEW_BUG`
- **File:Line (V385)**:
  - `scripts/gpu/train_one_hop_power_v365.py:260,354-361`
  - `scripts/gpu/train_joint_radio_v345.py:72-90,189-190`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:271-278`

**Trích đoạn code (`train_one_hop_power_v365.py:260,354-361`)**:
```python
        active=obs[...,9].detach().cpu()>.5
...
        # V385: the static radio-IDLE draw is not actor-controllable.
        # Active-mask snapshot came from the observation BEFORE this step.
        idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
        sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
        reward=_reward_from_novel_gcs_evidence_v362(mission,
            torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32),
            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),joules,tries,
            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
```

**Nguyên nhân gốc**:
1. `obs[..., 9] > 0.5` phản ánh `battery > 0` **trước** khi gọi `world.step_radio_power(...)`. Khi `energy_full_step_preflight=True` (mặc định trên `ACTIVE_NEIGHBOR82`), mọi UAV có `0 < battery < full_step_reserve_j` vẫn có `active == True`, nhưng ngay đầu bước sẽ bị `snapshot_preflight_v383` đánh dấu `preflight_retire_v383 = 1` và `mute_unfunded_v252` tắt radio trước MAC, nên `debit_actual_radio_v383` ghi `0.0 J` cho UAV đó.
2. Tuy nhiên `idle_baseline` vẫn cộng `idle_power_w * dt_s` (mặc định `0.2 J`) cho UAV đã retire đó, rồi trừ vào **tổng năng lượng radio toàn đội** (`torch.clamp(radio_energy - idle, min=0.)` tại `train_joint_radio_v345.py:85`).
3. Ngoài ra, trong `train_joint_radio_v345.py:189-190`, `run_joint_radio_cpu_v345` không hề truyền `radio_idle_baseline_j` vào `_reward_from_novel_gcs_evidence_v362`.

**Bằng chứng / Phản ví dụ cụ thể**:
Trong 1 world gồm 6 UAV (`idle_power_w=0.2`, `dt_s=1.0`): UAV 0 có `battery = 10.0 J < full_step_reserve_j` (bị mute & retire ở preflight, tiêu `0 J` radio); 5 UAV còn lại tiêu tổng `1.0 J` IDLE + `0.2 J` TX/RX = `1.2 J`.
- `active.sum() == 6` → `idle_baseline = 6 * 0.2 = 1.2 J` (dù IDLE thực tế của đội chỉ là `1.0 J`).
- `avoidable_energy = clamp(1.2 - 1.2, min=0) = 0.0 J` → toàn bộ `0.2 J` năng lượng TX/RX thực tế của 5 UAV còn sống bị xóa sạch khỏi hàm thưởng (mất hoàn toàn phạt `-10 * 0.2 = -2.0`), và `sum_fields['radio_idle_baseline_exempt_j']` ghi khống `+0.2 J`.

---

### [W1-A-03] `train_one_hop_power_v365.py` tính `propulsion_j` từ năng lượng radio chưa kẹp thay vì `step_radio_energy_j`, gây âm và crash khi UAV cạn pin ở pha radio

- **Mức độ**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `INCOMPLETE_V385_FIX`
- **File:Line (V385)**:
  - `scripts/gpu/train_one_hop_power_v365.py:287-307`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-53`

**Trích đoạn code (`train_one_hop_power_v365.py:287-307`)**:
```python
        hello_j=float((hu*1e-6+hx).sum())
        data_j=float((du*1e-6+dx).sum())
        ack_us=(us-hu-du)
        ...
        ack_j=float((ack_us*1e-6*(.5+ack_power_w/.2)).sum())
        other_j=ack_j
        listen_j=float(listen.sum())
        battery_post=world.buffers['battery'].numpy().astype(np.float64)
        drain=float((battery_pre-battery_post).sum())
        ...
        retired_j=float(world.buffers['step_retired_writeoff_j'].numpy().astype(np.float64).sum())
        propulsion_j=drain-retired_j-(hello_j+data_j+other_j+listen_j)
        if min(hello_j,data_j,other_j,listen_j,propulsion_j)<-1e-3:
            raise RuntimeError(f"V373 negative energy: ...")
```

**Nguyên nhân gốc**:
`debit_actual_radio_v383` (`radio_energy_v383.py:49`) đã tính chính xác năng lượng radio thực bị trừ khỏi pin `actual[e,u] = wp.min(battery[e,u], joules)` vào buffer `step_radio_energy_j` (nhưng `net.radio_listen_energy_j[e,u]` tại dòng 44 vẫn lưu `listen_j` **chưa kẹp**, và `tx_airtime`/`extra_energy` cũng chưa kẹp). Khi UAV có `battery_pre` nhỏ hơn tổng `joules` radio (xảy ra ngay khi `energy_full_step_preflight=False`, hoặc khi pin vừa đủ thấp để pha radio xả về `0`), `drain` bị kẹp tại `battery_pre` trong khi `hello_j + data_j + other_j + listen_j` bằng `joules > battery_pre`. Vì `train_one_hop_power_v365.py:305` bỏ qua `step_radio_energy_j`, `propulsion_j` trở thành số âm `battery_pre - joules < -1e-3` và ném `RuntimeError("V373 negative energy")`.

**Bằng chứng / Phản ví dụ cụ thể**:
Giả sử UAV 0 có `battery_pre = 0.05 J` (với `energy_full_step_preflight=False`), `idle_power_w=0.2 W`, `dt_s=1.0 s`:
- `debit_actual_radio_v383` tính `listen_j = 0.2 J`, `joules >= 0.2 J`, ghi `actual[e,0] = 0.05 J`, `battery_post = 0.0`, `drain = 0.05 J`, `retired_j = 0.0`.
- `train_one_hop_power_v365.py:305` tính `propulsion_j = 0.05 - 0.0 - 0.20 = -0.15 J < -1e-3` → **crash `RuntimeError`**.

---

### [W1-A-04] Kiểm toán bác bỏ `V3-C24`: `FINAL_REPORT` gán sai nhãn `ALLEGATION_REFUTED_BY_CPU` và kênh PHY Warp thực sự bất đối xứng ở biên trụ & nhiễu xạ mái

- **Mức độ**: `HIGH`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `OPEN_UNFIXED_FROM_V382`
- **File:Line (V385)**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:155-239`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:21-41,66-72`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:66-90`
  - `tests/test_v385_wave1_red.py:34-55`
  - `docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md:33,40`
  - `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V3-C24`)

**Trích đoạn code (`phy_v67.py:206-226`)**:
```python
                fx, fy = xi - bx, yi - by
                ...
                bb = 2.0 * (fx * dx + fy * dy)
                cc = fx * fx + fy * fy - br * br
                disc = bb * bb - 4.0 * a * cc
                if disc < 0.0:
                    continue
```

**Trích đoạn code (`roof_diffraction_v250.py:72-75`)**:
```python
        if wp.abs(dx)<1.0e-6:
            if x<=bx-hx or x>=bx+hx:
                return 0.0
```

**Nguyên nhân gốc**:
1. **Mâu thuẫn tài liệu nội bộ V385**: `FINAL_REPORT_V385_CPU_20261210.md:33` khẳng định 1 mục `ALLEGATION_REFUTED_BY_CPU` là `V3-C24 reciprocal PHY`, nhưng bảng thống kê dòng 40 lại đặt số `1` vào hàng `V2`, và `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` thực tế ghi `V382-V3-C24` là `NOT_INDEPENDENTLY_VERIFIED` (còn mục bị đánh `ALLEGATION_REFUTED_BY_CPU` trong CSV là `V382-V2-C12`).
2. **Lỗi bất đối xứng trong Warp PHY là có thật**: Khác với bản NumPy `compute_channel_gain_v67_np` (`phy_v67.py:123-124`) tính một lần cho `j > i` rồi gán `gain[e,i,j] = gain[e,j,i]`, kernel Warp `_compute_channel_gain_v67_lane` tính độc lập chiều `i → j` và chiều `j → i` mà không chuẩn hóa thứ tự đầu mút (`(min(i,j), max(i,j))`). Điều này gây bất đối xứng tại **3 nhánh**:
   - **Hình trụ (`bh >= 0`, `phy_v67.py:206-226`)**: Phép tính `disc = bb*bb - 4*a*cc` trong FP32 không bất biến khi đảo `(xi,yi) ↔ (xj,yj)` gần tiếp tuyến (`disc ≈ 0`), làm một chiều dương (NLoS) và chiều kia âm (LoS).
   - **Nhiễu xạ mái (`obstacle_model_id == 3`, `roof_diffraction_v250.py:72-82`)**: Khi `|dx| < 1e-6` (hoặc `|dy| < 1e-6`), hàm chỉ kiểm tra đầu phát `x` (không kiểm tra `x + dx`). Nếu `xi` nằm trong cạnh mái còn `xj` nằm trên/ngoài cạnh mái với `|xj - xi| < 1e-6`, chiều `i → j` có suy hao nhiễu xạ còn chiều `j → i` trả về `0.0 dB`.
   - **Hình hộp 3D (`rect_geometry_v234.py:21-23,31-33,66-72`)**: Khi `|dx| < 1e-9` (hoặc `|dy|, |dz| < 1e-9`), nhánh nhánh kiểm tra chỉ so sánh `x0`/`y0`/`z0` mà bỏ qua `x1`/`y1`/`z1`.
3. **Điểm mù của test tác giả (`test_v385_wave1_red.py:34-55`)**: Test chỉ sinh 128 tòa nhà hình chữ nhật (`bh < 0`, `obstacle_model_id = 1`) với nhiễu Gaussian `rng.normal(0, 3)` — hoàn toàn không kiểm thử hình trụ, không kiểm thử `obstacle_model_id = 3`, và xác suất rơi vào biên `|dx| < 1e-9` trên 128 mẫu ngẫu nhiên gần như bằng `0`.

**Bằng chứng / Phản ví dụ cụ thể (đã tái hiện trực tiếp bằng FP32 `numpy.float32`)**:
- **Phản ví dụ 1 (Hình trụ, `phy_v67.py:206-226`)**: Trụ `(bx=500.0, by=500.0, br=50.0, bh=75.0)`; hai UAV ở `p_i = (277.38482666015625, 599.5075073242188, 50.0)` và `p_j = (680.5734252929688, 511.9527893066406, 50.0)`:
  - Chiều `i → j`: `disc < 0` → `n_blocks = 0` (**LoS**).
  - Chiều `j → i`: `disc >= 0`, `t_lo <= t_hi`, `z ∈ [0, 75]` → `n_blocks = 1` (**NLoS**, giảm công suất kênh >10–20 dB hoặc về `0` ở `rf_opaque`).
- **Phản ví dụ 2 (`rooftop_knife_edge`, `roof_diffraction_v250.py:72-75`)**: Tòa nhà `(bx=5.0, hx=1.0)` (cạnh phải `6.0`), `xi = np.float32(6.0 - 4.7683716e-7)`, `xj = np.float32(6.0)`: `|xj - xi| = 4.76837e-7 < 1e-6`, `xi < 6.0` (chịu suy hao mái) nhưng `xj >= 6.0` (trả về `0.0 dB`).

---

### [W1-A-05] Phân định `V382-V2-C12` sai lệch (`ALLEGATION_REFUTED_BY_CPU` cho lỗi đã âm thầm vá trong V383) và vẫn sót sai mục tiêu entropy khi `learn_power=True`

- **Mức độ**: `HIGH`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `INCOMPLETE_V385_FIX`
- **File:Line (V385)**:
  - `uav_network/algorithms/masac/learner.py:382-387`
  - `tests/test_v383_masac_entropy_target.py:6-18`
  - `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V2-C12`)

**Diff V382 → V385 (`uav_network/algorithms/masac/learner.py:376-387`)**:
```diff
                 controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
                             else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
-                targets_c.append((a.target_continuous_entropy / self.continuous_dim * controls * active).mean())
+                target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
+                          if self.learn_power else a.target_continuous_entropy * active)
+                targets_c.append(target_c.mean())
```

**Nguyên nhân gốc**:
1. **Gắn nhãn `ALLEGATION_REFUTED_BY_CPU` sai sự thật**: Trong V382, trên `LearnerConfig()` mặc định (`continuous_dim=3`, `motion_dim=2`, `learn_power=False`, `target_continuous_entropy=-2.0`), công thức cũ tính `controls = 3 - 1 = 2` và `(-2.0 / 3) * 2 = -1.333333` — cáo buộc `V382-V2-C12` là **hoàn toàn đúng trên V382**. Tác giả đã vá trực tiếp lỗi này trong V383 bằng nhánh `else a.target_continuous_entropy * active`, nhưng lại chạy `test_v383_masac_entropy_target.py` trên bản đã vá rồi kết luận trong CSV rằng cáo buộc bị bác bỏ (`ALLEGATION_REFUTED_BY_CPU`) thay vì `FIX_REPRODUCED_CPU`.
2. **Bản vá vẫn chưa triệt để cho nhánh `learn_power=True`**: Khi `learn_power=True`, `continuous_dim=3`, và giữ `target_continuous_entropy=-2.0` (giá trị mặc định vốn là `-motion_dim` chứ không phải `-continuous_dim`), công thức `(-2.0 / 3) * (3 - probs[:, 0])` vẫn kéo mục tiêu entropy xuống `-1.3333` khi agent chọn im lặng (`probs[:, 0] == 1`), dù 2 chiều chuyển động vẫn hoạt động đầy đủ.

**Bằng chứng / Phản ví dụ cụ thể**:
Với `continuous_dim=3`, `motion_dim=2`, `learn_power=True`, `target_continuous_entropy=-2.0`, `active=1`, `probs[:, 0]=1.0`:
- `controls = 3 - 1.0 = 2.0`.
- `target_c = (-2.0 / 3.0) * 2.0 = -1.333333` thay vì `-2.0` cho 2 bậc tự do chuyển động đang hoạt động.

---

### [W1-A-06] `metrics_v313.py` bỏ sót kiểm tra `v383_control_lost_total` từ các episode đã hoàn tất

- **Mức độ**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `INCOMPLETE_V385_FIX`
- **File:Line (V385)**:
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:73-77,121`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:37-38`

**Trích đoạn code (`metrics_v313.py:73-77,121`)**:
```python
    control_enqueued = get('dsdv_control_enqueued')
    control_lost = get('dsdv_control_lost')
    control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
        raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
...
        'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
```

**Nguyên nhân gốc**:
V383 bổ sung bộ đếm tích lũy `v383_control_lost_total` trong `reset_v67.py:38` để không mất số gói điều khiển bị rớt sau mỗi lần reset episode, và xuất tổng `v383_control_lost_total + dsdv_control_lost` tại dòng 121. Tuy nhiên, điều kiện fail-closed tại dòng 76 chỉ kiểm tra `control_lost` (tức `dsdv_control_lost` của riêng episode cuối chưa reset). Nếu một episode trước đó trong cùng phiên chạy DSDV đã bị tràn control FIFO (`dsdv_control_lost > 0`) rồi kết thúc và reset về `0`, `metrics_v313` sẽ không ném `RuntimeError`, dù `all_at_stop_control_fifo_lost > 0` và parity đã hỏng.

**Bằng chứng / Phản ví dụ cụ thể**:
Episode 1 chạy `routing_profile='dsdv'` bị `dsdv_control_lost = 2` → reset episode gập vào `v383_control_lost_total = 2` và xóa `dsdv_control_lost = 0`. Episode 2 kết thúc với `dsdv_control_lost = 0`. Khi gọi `read_v313_production_metrics`: `np.any(control_lost > 0)` là `False` (không raise), nhưng `all_at_stop_control_fifo_lost == 2`.

---

### [W1-A-07] `one_hop_episode_metrics_v383.py` chia `mean_target_coverage` cho tổng số episode bao gồm cả episode `targets == 0` (`None`)

- **Mức độ**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `BRAND_NEW_BUG`
- **File:Line (V385)**: `scripts/gpu/one_hop_episode_metrics_v383.py:19,23-26,34-39`

**Trích đoạn code (`one_hop_episode_metrics_v383.py:19,23-26,34-39`)**:
```python
            target_coverage=tp/targets if targets else None,
            ...
        state['episodes']+=1
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
...
def episode_summary(state):
    n=state['episodes']
    return dict(episodes=n,
        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
```

**Nguyên nhân gốc**:
`capture_completed_episodes` bỏ qua việc cộng `totals['target_coverage']` khi `targets == 0` (`record['target_coverage'] is None`), nhưng không lưu mẫu số đếm riêng (`counts[key]`) mà luôn chia cho `n = state['episodes']`.

**Bằng chứng / Phản ví dụ cụ thể**:
Nếu Episode 1 có `targets = 0` (`target_coverage = None`) và Episode 2 có `targets = 4, tp = 4` (`target_coverage = 1.0`):
- `state['episodes'] = 2`, `state['totals']['target_coverage'] = 1.0`.
- `episode_summary` trả về `mean_target_coverage = 1.0 / 2 = 0.5` thay vì `1.0`. Nếu cả 2 episode đều có `targets = 0`, key `'mean_target_coverage'` biến mất hoàn toàn khỏi dict kết quả.

---

### [W1-A-08] Bản vá `V5-C06` (`FIX_REPRODUCED_CPU`) bỏ sót `run_joint_radio_cpu_v345` và kẹp mất công suất `fixed_hello_w_override > max_learned_power_w`

- **Mức độ**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `INCOMPLETE_V385_FIX`
- **File:Line (V385)**:
  - `scripts/gpu/train_joint_radio_v345.py:30-49,130,174`
  - `scripts/gpu/train_one_hop_power_v365.py:141-143,203,319`

**Trích đoạn code (`train_joint_radio_v345.py:30-49`)**:
```python
def _normalize_prior_power_v385(power, max_power_w:float):
    ...
    if max_power_w == .025:
        return torch.zeros_like(power)
    return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)

def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
    ...
    h=_normalize_prior_power_v385(last_hello,max_power_w).unsqueeze(-1)
    d=_normalize_prior_power_v385(last_data,max_power_w).unsqueeze(-1)
```

**Nguyên nhân gốc**:
1. Trong CSV, `V382-V5-C06` được đánh `FIX_REPRODUCED_CPU` tại `scripts/gpu/train_joint_radio_v345.py:34-36`, nhưng `run_joint_radio_cpu_v345` không truyền `max_power_w` khi gọi `_obs95` (giữ mặc định `0.5`).
2. Trong `train_one_hop_power_v365.py:203,319`, cả `prior_hello` lẫn `prior_data` đều dùng chung một trần `max_power_w=max_learned_power_w`. Khi người dùng chạy ablation `power_mode='fixed_hello_learn_data'` với `max_learned_power_w=0.1` và `--fixed-hello-w-override 0.5` (hoặc `0.25`), `_normalize_prior_power_v385` kẹp `prior_hello` về `+1.0`, làm observation của HELLO `0.5 W` đồng nhất với `0.1 W`.

**Bằng chứng / Phản ví dụ cụ thể**:
`power_mode='fixed_hello_learn_data'`, `max_learned_power_w=0.1`, `fixed_hello_w_override=0.5` (hợp lệ theo CLI và `v380_neighbor82_schema.py`): `_normalize_prior_power_v385(0.5, 0.1) == 1.0 == _normalize_prior_power_v385(0.1, 0.1)`.

---

### [W1-A-09] Hồi quy guard trần công suất DATA trong `train_one_hop_power_v365.py` làm crash `fixed_100mw` khi `max_learned_power_w < 0.1`

- **Mức độ**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_REGRESSION`
- **File:Line (V385)**: `scripts/gpu/train_one_hop_power_v365.py:141-144,241-244,264-265`

**Trích đoạn code (`train_one_hop_power_v365.py:241-244,264-265`)**:
```python
        if power_mode=='fixed_100mw':
            normalized=2.*(POWER_REF-P_MIN)/(P_MAX-P_MIN)-1.
            act[...,2:]=normalized
        ...
        if bool((h>max(float(fixed_h or P_MIN),max_learned_power_w)+1e-6).any()) or bool((d>max_learned_power_w+1e-6).any()):
            raise RuntimeError('RF cap violated by actual radio commands')
```

**Nguyên nhân gốc**:
Ở V385, điều kiện kiểm tra trần công suất được mở rộng ra mọi mode (bỏ `if float(max_learned_power_w)<P_MAX:`), nhưng nhánh `fixed_100mw` gán `fixed_h = None, fixed_d = None` (dòng 141-144) rồi ép `act[..., 2:]` tương ứng `0.1 W` (`POWER_REF`). Nếu gọi `run_one_hop_cpu_v365(..., power_mode='fixed_100mw', updates_per_step=0, max_learned_power_w=0.05)`, cả `h` và `d` đều bằng `0.1 W > 0.05 W`, kích hoạt `RuntimeError('RF cap violated by actual radio commands')` dù `fixed_100mw` không học công suất nào.

---

### [W1-A-10] `optimization.py` âm thầm vô hiệu hóa tham số `check_finite=False`, ép đồng bộ host-GPU vô điều kiện

- **Mức độ**: `MEDIUM`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `BRAND_NEW_BUG`
- **File:Line (V385)**:
  - `uav_network/algorithms/core/optimization.py:67-69,100-105`
  - `tests/test_v383_optimizer_safety.py:20-28`

**Trích đoạn code (`optimization.py:67-69,100-105`)**:
```python
def step_optimizer(loss, optimizer, parameters, grad_clip, check_finite=True, grad_clip_mode="global"):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite learner loss")
...
def step_actor_optimizers(losses, optimizers, parameter_groups, grad_clip, check_finite=True,
                          grad_clip_mode="global"):
    if not torch.isfinite(torch.stack(losses)).all():
        raise FloatingPointError("Non-finite actor loss")
```

**Nguyên nhân gốc**:
Trong V383, tác giả xóa kiểm tra `check_finite and` ở cả hai hàm nhưng vẫn giữ nguyên tham số `check_finite=True` trong chữ ký hàm (vốn được truyền `collect_metrics` từ `MATD3`/`MASAC` để tránh đồng bộ CPU-GPU trên mỗi bước CUDA khi tắt metrics). Hệ quả là tham số `check_finite=False` trở thành mã chết gây hiểu lầm API, đồng thời gây stall CUDA stream trên mọi bước cập nhật khi `collect_metrics=False`.

---

### [W1-A-11] Kiểm toán chất lượng bộ 61 file test mới (`test_v383_*.py`, `test_v384_*.py`, `test_v385_*.py`)

- **Mức độ**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `BRAND_NEW_BUG`
- **File:Line (V385)**:
  - `tests/test_v385_wave1_red.py:34-55`
  - `tests/test_v383_masac_entropy_target.py:6-18`
  - `tests/test_v383_actual_radio_debit.py:5-20`
  - `tests/test_v383_preflight_snapshot.py:19-32`
  - `tests/test_v383_episode_snapshot.py:4-20`
  - `tests/test_v383_owned_module_sizes.py:3-10`

**Đánh giá tổng quan 61 file test mới** (52 `test_v383_*.py`, 5 `test_v384_*.py`, 4 `test_v385_*.py`):
Phần lớn test mới chạy trên Warp CPU / PyTorch thật chứ không phải mock hoàn toàn (khá hơn đáng kể so với kiểm thử tĩnh đơn thuần), **nhưng tồn tại 5 nhóm điểm mù nghiêm trọng trực tiếp che khuất các lỗi đã phát hiện ở trên**:
1. **Test ngẫu nhiên bỏ sót toàn bộ trường hợp biên (`test_v385_wave1_red.py:34-55`)**: Quét 128 hình chữ nhật với nhiễu chuẩn cho `V3-C24`, hoàn toàn không test hình trụ, không test `rooftop_knife_edge`, không test tia sát trục `|dx|<1e-9`/`1e-6`, dẫn tới kết luận sai trong `FINAL_REPORT`.
2. **Test hậu-vá dùng làm bằng chứng bác bỏ (`test_v383_masac_entropy_target.py:6-18`)**: Chạy trên `masac/learner.py` đã được vá nhánh `learn_power=False` trong V383, rồi trích dẫn để gắn nhãn `ALLEGATION_REFUTED_BY_CPU` cho `V382-V2-C12`; đồng thời không có test nào cho `learn_power=True`.
3. **Thiếu tổ hợp cờ cấu hình cho kernel mới (`test_v383_actual_radio_debit.py:5-20`)**: Chỉ kiểm tra `max(battery) <= initial` trên cấu hình bật sẵn cả `hello_power_control` và `data_power_control` ở mức pin dồi dào `1000 J`; không kiểm tra trường hợp tắt một trong hai cờ với `ack_power_w != 0.1` (`W1-A-01`) và không kiểm tra UAV cạn pin trong pha radio (`W1-A-03`).
4. **Test dùng `monkeypatch` bỏ qua kiểm tra thưởng miễn trừ (`test_v383_preflight_snapshot.py:19-32`)**: Kiểm tra `energy_flight_j ≈ 0` và `energy_retired_reserve_j ≈ 60` khi cả 6 UAV cùng retire, nhưng không assert `radio_idle_baseline_exempt_j == 0` hay kịch bản hỗn hợp 1 UAV retire + 5 UAV sống (`W1-A-02`).
5. **Thiếu biên dữ liệu rỗng / quá khứ (`test_v383_episode_snapshot.py`, `test_v383_neighbor_metric_validity.py`, `test_v383_owned_module_sizes.py`)**: Không test `targets == 0` (`W1-A-07`), không test `v383_control_lost_total > 0` sau reset (`W1-A-06`), và `test_v383_owned_module_sizes.py` chỉ kiểm tra độ dài 4 file `<= 500` dòng (kiểm tra hình thức).
