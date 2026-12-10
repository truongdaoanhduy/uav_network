# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V387 — DOMAIN Y1 (DELTA AUDIT V386 → V387)

- **Vai trò:** Phase 1 Discovery Agent A (Độc lập)
- **Phạm vi kiểm toán:** Toàn bộ delta V386 → V387 gồm **11 file production sửa đổi**, **2 module production mới** (`scripts/gpu/gcs_information_gain_v387.py`, `scripts/gpu/one_hop_metrics_v387.py`), **1 file test sửa đổi** (`tests/test_v386_w3_c01_ack_pending.py`), **12 file test mới** (`tests/test_v387_*.py`), kiểm tra ngưỡng `<= 500 LOC/file`, và chấm điểm độc lập toàn bộ **13 `CPU_FIX_REPRODUCED`** + **14 `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`** trong `docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv`.
- **Nguồn đối chiếu (READ-ONLY):**
  - V387: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
  - V386: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`

---

## 1. TỔNG QUAN KẾT QUẢ & KIỂM TRA GIỚI HẠN `<= 500 LOC/FILE`

- **Tổng số vấn đề phát hiện:** **8** (`0 CRITICAL`, **5 HIGH**, **3 MEDIUM**, `0 LOW`).
  - `REGRESSION_V387` (lỗi hồi quy mới sinh trong V387): **1** (`Y1-A-01`)
  - `NEW_IN_V387` (lỗi mới trong module/test V387): **2** (`Y1-A-06`, `Y1-A-08`)
  - `INCOMPLETE_V387_FIX` (bản vá chưa trọn vẹn / đóng nhãn `CPU_FIX_REPRODUCED` sớm): **5** (`Y1-A-02`, `Y1-A-03`, `Y1-A-04`, `Y1-A-05`, `Y1-A-07`)
- **Kiểm tra ngưỡng `<= 500 LOC/file` (12/13 file ĐẠT, 1 file VI PHẠM):**

| File production (V387) | LOC V386 | LOC V387 | Chênh lệch | Trạng thái (`<= 500`) |
|---|---:|---:|---:|---|
| `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` | 536 | **550** | +14 | **VI PHẠM (+50 LOC)** |
| `scripts/gpu/train_one_hop_power_v365.py` | 481 | 494 | +13 | Đạt (sát trần 98.8%) |
| `uav_network/algorithms/masac/learner.py` | 468 | 494 | +26 | Đạt (sát trần 98.8%) |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` | 451 | 453 | +2 | Đạt |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` | 403 | 409 | +6 | Đạt |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` | 291 | 290 | -1 | Đạt |
| `scripts/gpu/one_hop_world_v365.py` | 227 | 250 | +23 | Đạt |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | 228 | 232 | +4 | Đạt |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 163 | 171 | +8 | Đạt |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 67 | 87 | +20 | Đạt |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 42 | 61 | +19 | Đạt |
| `scripts/gpu/gcs_information_gain_v387.py` (mới) | 0 | 61 | +61 | Đạt |
| `scripts/gpu/one_hop_metrics_v387.py` (mới) | 0 | 55 | +55 | Đạt |

---

## 2. CÁC BẢN VÁ V387 ĐÃ ĐÓNG SẠCH (GHI NHẬN CÔNG BẰNG)

1. **Chuẩn hóa tọa độ vật lý `(x, y, z)` trên Warp PHY cho toàn bộ modes `0..4` (`X1-C01`, `X3-C02` — phần Warp):**
   - `phy_v67.py:195-234` sắp xếp đầu mút theo thứ tự từ điển `(xi, yi, zi)` thay vì chỉ `obstacle_model_id == 3 and i > j`, truyền `(ax, ay, az, bx1, by1, bz1)` thống nhất cho cả rooftop, hình chữ nhật (`_segment_hits_rect3d_height_v251`) và hình trụ.
2. **Tỷ lệ `funded_fraction` trong `funded_idle_baseline_v386` (`X1-C03`, `X4-C01`):**
   - `one_hop_energy_ledger_v386.py:73-85` tính `requested_listen = idle_exposure + (rx_w - idle_w) * decoded_s` và nhân `idle_exposure * funded_fraction`, triệt tiêu việc hoàn lại phần giải mã RX khi cạn pin cục bộ.
3. **Kế thừa `ack_power_w <= 0`, dùng `world.pa_slope`, và giữ dấu `flight_j = float(prop.sum())` (`X1-C02`, `X2-C01` — phần lõi):**
   - `mission_v79.py:138-140` + `one_hop_energy_ledger_v386.py:28-30, 59` sửa triệt để lỗi crash `ack_power_w == 0.0`, bỏ hardcode `5.0`, và bỏ kẹp `np.maximum(0., prop)` che giấu residual âm.
4. **Phân tách telemetry `r2` sang `components[e, 0] += r1 + r2` & cờ opt-in `zhang_once_per_cell_v387` (`X5-C03`, phần opt-in `X5-C02`/`X4-C07`):**
   - `mission_v288.py:84-88, 124` giữ nguyên hành vi mặc định Zhang Eq.(28) trong `make_one_hop_world_v365`, chỉ bật `zhang_once_per_cell_v387=True` trong trainer Neighbor82, và chuyển `r2` về `components[e, 0]` đúng bản chất (từ chối hợp lý đề xuất chuyển sang `components[e, 6]`).
5. **Loại UAV chết khỏi `mean_p_hello_w`/`mean_p_data_w` (`one_hop_metrics_v387.py:6-17` — phần RF mean của `X5-C07`/`X2-C07`):**
   - `powered_sample_v387` và `mean_active_power_v387` chỉ tính trên `alive.bool()` và trả `None` khi `active_samples == 0`.
6. **Thu hẹp bảo vệ contention chỉ cho vị trí đầu `p == 0` trên UAV (`mac_storage_v383.py:92-98`):**
   - Giải quyết lỗi hồi quy V386 chặn toàn radio đang `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`, cho phép đẩy gói DATA đuôi trên UAV.
7. **Thu hồi slot own dư cho peer trong data mule (`inject_v67.py:492-501` — phần work-conserving của `X3-C04`):**
   - Khi `own_eligible < k_entries - peer_quota`, nâng `peer_quota = k_entries - own_eligible`, lấp đầy đủ `62/62` mục thay vì lãng phí 75.8% payload.
8. **Kẹp `log_alpha` `[-10, 5]`, bỏ qua khi toàn đội chết, mask `next_alive` ở soft Bellman target và chỉ step optimizer agent còn sống (`masac/learner.py:270-272, 287-288, 301-302, 343-349, 419-428, 457-459`):**
   - Đóng sạch các nhánh con tương ứng của `X2-C15`.

---

## 3. CHI TIẾT CÁC VẤN ĐỀ PHÁT HIỆN (Y1-A-01 → Y1-A-08)

### [Y1-A-01] Lỗi hồi quy mới trong `one_hop_episode_metrics_v383.py:42`: làm sai mẫu số `counts['target_coverage']` trên lượt chạy mới khi các episode đầu có `targets == 0`
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `REGRESSION_V387`
- **Prior_V386_ID:** `X1-C06`, `X2-C03`, `X2-C04` (cả 3 bị đánh nhãn `CPU_FIX_REPRODUCED`)
- **File:Line (V387):** `scripts/gpu/one_hop_episode_metrics_v383.py:35-42`
- **Trích đoạn code V387:**
```python
        state['episodes']+=1
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                # Coverage has no sample if a world contains no targets;
                # other metrics have one sample per completed episode.
                counts=state.setdefault('counts',{})
                counts[key]=counts.get(key,int(state['episodes'])-1)+1
```
- **Nguyên nhân gốc:**
  Trong khi cố gắng sửa `KeyError: 'counts'` cho checkpoint legacy (`X2-C03`), tác giả đổi giá trị mặc định của `counts.get(key, ...)` từ `0` thành `int(state['episodes']) - 1` tại dòng 42. Trên một lượt chạy V387 hoàn toàn mới (`counts = {}`), nếu $K$ episode đầu tiên có `targets == 0` (`record['target_coverage'] is None`), khóa `'target_coverage'` chưa được ghi vào `counts`. Đến episode thứ $K+1$ có `targets > 0`, `counts.get('target_coverage', (K+1) - 1)` trả về **`K`** thay vì `0`, khiến `counts['target_coverage']` nhảy thẳng lên **`K + 1`**!
- **Tác động & Phản ví dụ định lượng:**
  - Episode 1: `targets = 0` (`target_coverage = None`) $\Rightarrow$ `episodes = 1`, `counts` không có `'target_coverage'`.
  - Episode 2: `targets = 1, tp = 1` (`target_coverage = 1.0`) $\Rightarrow$ `episodes = 2`, `totals['target_coverage'] = 1.0`, `counts['target_coverage'] = counts.get('target_coverage', 1) + 1 = 2`.
  - `episode_summary(state)['mean_target_coverage']` trả về **`1.0 / 2 = 0.5`** thay vì **`1.0`** — tái diễn chính xác lỗi chia sai mẫu số `W1-C04`/`W2-C01` ngay trên lượt chạy mới! (Đúng ra dòng 42 phải là `counts.get(key, 0) + 1` vì bước migrate legacy đã được xử lý xong ở dòng 14–21.)

---

### [Y1-A-02] `masac/learner.py:403` vẫn chia `targets_c` theo toàn bộ batch size `B` (`target_c.mean()`) thay vì `count = active.sum()`, làm lệch cập nhật `alpha_continuous` khi UAV chết giữa tập
- **Mức độ:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `INCOMPLETE_V387_FIX`
- **Prior_V386_ID:** `X2-C15` (`PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`)
- **File:Line (V387):** `uav_network/algorithms/masac/learner.py:397-416`
- **Trích đoạn code V387:**
```python
                entropies_c.append(-(logp.detach()*active).sum()/count)
                entropies_d.append(-((probs.detach()*log_probs.detach()).sum(-1)*active).sum()/count)
                controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
                            else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
                target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
                          if self.learn_power else a.target_continuous_entropy * active)
                targets_c.append(target_c.mean())
                if a.mask_aware_discrete_entropy_target:
                    choices = valid_destinations(obs, self.destinations).sum(-1).float()
                    target_d = (target_discrete_ratio * choices.log()*active).sum()/count
```
- **Nguyên nhân gốc:**
  V387 đã đổi `entropies_c` (dòng 397), `entropies_d` (dòng 398) và `target_d` (dòng 406) sang trung bình chỉ trên mẫu còn sống `(... * active).sum() / count`, nhưng **quên đổi dòng 403**, vẫn giữ nguyên `target_c.mean()` (chia cho toàn bộ batch size `B`). Ngoài ra, ở chế độ `share_actor_parameters=True` (dòng 415), `torch.stack(actor_losses).mean()` vẫn chia trung bình cho cả các agent chết (`loss = 0.0`), làm suy giảm độ lớn gradient actor chung theo tỷ lệ `n_alive_agents / num_uavs`.
- **Tác động & Phản ví dụ định lượng:**
  - Xét batch `B = 64` trong đó UAV `i` còn sống ở `16` mẫu (`active_frac = 0.25`) và `target_continuous_entropy = -4.0`:
    - `hc` (dòng 397) tính trên 16 mẫu sống $\approx -4.0$.
    - `tc` (dòng 403) tính `target_c.mean()` $= -4.0 \times 0.25 = -1.0$.
    - Hiệu trong `alpha_loss`: `hc - tc = -3.0 < 0` $\Rightarrow$ cực tiểu hóa `alpha_c * (hc - tc)` đẩy `alpha_continuous` **tăng vọt về trần `exp(5) = 148.4`** một cách có hệ thống mỗi khi có UAV hết pin giữa tập!

---

### [Y1-A-03] `mac_storage_v383.py:78-101` vẫn vô tác dụng trên GCS (`r == gcs_id`), bỏ sót cờ `frozen` và DSDV (`route_mode == 2`), dù `X1-C05`/`X3-C01` bị đóng nhãn `CPU_FIX_REPRODUCED`
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V387_Status:** `INCOMPLETE_V387_FIX`
- **Prior_V386_ID:** `X1-C05`, `X3-C01` (cả 2 bị đánh nhãn `CPU_FIX_REPRODUCED`)
- **File:Line (V387):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-101`
  - `tests/test_v387_x3_c01_ack_no_starve.py:11-12, 31`
- **Trích đoạn code V387 (`mac_storage_v383.py:78-101`):**
```python
        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
                and dims.neighbor82_v377 != 0):
            ...
            for p in range(cnt-1, -1, -1):
                ph = int(s.q_order[e, r, p])
                protects_head=(int(s.state[e,r])==ST_DIFS or
                               int(s.state[e,r])==ST_BACKOFF or
                               int(s.state[e,r])==ST_SIFS)
                if (s.q_used[e, r, ph] != wp.uint8(0)
                        and int(s.q_type[e, r, ph]) == PKT_DATA
                        and ph != int(s.active_slot[e, r])
                        and not (protects_head and p==0)):
```
- **Nguyên nhân gốc:**
  1. **GCS không hề được sửa:** Trên GCS (`r == dims.gcs_id`), hàng đợi thực tế chỉ chứa `PKT_E2E_ACK` (và khung điều khiển), **không bao giờ chứa `PKT_DATA`**. Dòng 96 chỉ tìm nạn nhân có `q_type == PKT_DATA` nên khi hàng đợi GCS đầy `PKT_E2E_ACK`, `victim_pos` luôn bằng `-1` và gói ACK mới vẫn bị đánh rơi. Test `test_v387_x3_c01_ack_no_starve.py:11-12, 31` đã tự nhồi giả `PKT_DATA` vào `radio = 2` (GCS) để test qua rồi tuyên bố trong CSV *"including GCS"*!
  2. **Thiếu bảo vệ `s.frozen[e, r] != 0`:** Dòng 92–94 không kiểm tra `s.frozen[e, r] != 0` dù tiêu đề `X3-C01` nêu rõ.
  3. **Bỏ sót DSDV (`route_mode == 2`):** Dòng 79 vẫn khóa `dims.neighbor82_v377 != 0`, không sửa phần DSDV mà `X1-C05` yêu cầu.
- **Tác động:** Khi 6 UAV đồng loạt gửi DATA tới GCS làm đầy hàng đợi ACK của GCS, mọi `PKT_E2E_ACK` mới trên GCS vẫn bị drop (gây nghẽn `pending_valid` 10 giây ở UAV nguồn).

---

### [Y1-A-04] `inject_v67.py` vi phạm ngưỡng `<= 500 LOC` (`550 LOC`, tăng +14 dòng) và giữ nguyên xoay vòng theo giây + quét thừa $O(400 \times p_{\text{cap}})$
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `INCOMPLETE_V387_FIX`
- **Prior_V386_ID:** `X3-C04` (`PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`)
- **File:Line (V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:343, 485-503, 550`
- **Trích đoạn code V387 (`inject_v67.py:492-503`):**
```python
                    own_eligible=int(0)
                    for cid in range(dims.num_cells):
                        g=int(s.ledger_gen[e,u,u,cid])
                        if g<0 or g<=int(s.ack_origin_gen[e,u,dst,u*dims.num_cells+cid]):
                            continue
                        if _inflight_covers_v305(s,dims,e,u,dst,u,cid,g)!=0:
                            continue
                        own_eligible+=1
                    if own_eligible<dims.k_entries-peer_quota:
                        peer_quota=dims.k_entries-own_eligible
```
- **Nguyên nhân gốc & Tác động:**
  1. Thay vì tách module đóng gói data-mule ra file riêng để đưa `inject_v67.py` về `<= 500 LOC`, V387 chèn thêm 14 dòng trực tiếp vào `inject_v67.py`, đẩy kích thước file từ **536 → 550 LOC** (vượt trần 50 LOC).
  2. Vòng lặp dòng 493–499 lặp lại đúng phép quét `own` (`400 × p_cap`) ngay sau khi vòng lặp dòng 462–481 đã quét qua `pass_id == 0`, làm tăng chi phí trên mỗi luồng Warp GPU/CPU.
  3. Dòng 343 vẫn giữ `cid = (jj + (int(s.now[e]) // 1000000)) % dims.num_cells` (xoay vòng theo giây thay vì theo `next_seq`), nên nhiều gói DATA trong cùng 1 giây vẫn thiên lệch cùng một dải `cid`.

---

### [Y1-A-05] `train_one_hop_power_v365.py`: `X5-C07` đóng nhãn `CPU_FIX_REPRODUCED` nhưng vẫn quên nhân `dt_s` vào `active_uav_seconds`; `X2-C02` vẫn giữ import chết; `neighbor82_gcs_metrics` vẫn đọc sau `auto_reset_gpu()`
- **Mức độ:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `INCOMPLETE_V387_FIX`
- **Prior_V386_ID:** `X5-C07` (`CPU_FIX_REPRODUCED`), `X2-C02` (`CPU_FIX_REPRODUCED`), `X2-C06`/`X5-C18` (`PARTIAL`)
- **File:Line (V387):**
  - `scripts/gpu/train_one_hop_power_v365.py:24, 311, 386-390, 459-463`
  - `scripts/gpu/one_hop_metrics_v387.py:47-54`
- **Trích đoạn code V387:**
```python
# train_one_hop_power_v365.py:24 (import chết _frame_radio_energy_j_per_world vẫn còn)
from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,_reward_from_novel_gcs_evidence_v362,_sample
# train_one_hop_power_v365.py:311 (vẫn thiếu * float(world.params.dt_s) và không loại preflight_retire)
        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
# train_one_hop_power_v365.py:462 (vẫn đọc SAU auto_reset_gpu ở dòng 390)
        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
```
- **Nguyên nhân gốc & Tác động:**
  1. Tiêu đề `X5-C07` (được V387 đánh nhãn `CPU_FIX_REPRODUCED`) nêu đích danh *"`active_uav_seconds` thiếu nhân `dt_s`"* nhưng dòng 311 hoàn toàn chưa sửa — nếu `dt_s != 1.0`, đơn vị giây bị sai hệ số `1 / dt_s` (và đếm cả UAV bị `preflight_retire_v383 != 0`).
  2. Tiêu đề `X2-C02` (được V387 đánh nhãn `CPU_FIX_REPRODUCED`) nêu rõ *"giữ import chết trong `train_one_hop_power_v365.py`"* nhưng `_frame_radio_energy_j_per_world` vẫn còn ở dòng 24.
  3. Tại dòng 462, `result['neighbor82_gcs_metrics']` vẫn đọc sau `world.auto_reset_gpu()` (dòng 390), nên mọi world kết thúc ở bước cuối vẫn trả về toàn số 0. Riêng bộ tích lũy mới `one_hop_metrics_v387.py:52-54` gán `mean_e2e_delay_ms = None` và `completed_pdr_percent = None` cho **toàn bộ lượt chạy** chỉ cần có **1** episode duy nhất bị `cohort_invalid == True`, khiến mất hết số liệu PDR/delay của hàng nghìn episode hợp lệ còn lại.

---

### [Y1-A-06] Module mới `gcs_information_gain_v387.py:26-49` không kiểm tra `failed` / `post_step_blocked`, làm bẩn `gcs_min_u_v387` và `sum_fields['gcs_info_gain_v387']`
- **Mức độ:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_IN_V387`
- **Prior_V386_ID:** `X5-C01` (`PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`)
- **File:Line (V387):**
  - `scripts/gpu/gcs_information_gain_v387.py:26-49`
  - `scripts/gpu/train_one_hop_power_v365.py:345-351, 451, 466-486`
- **Trích đoạn code V387 (`gcs_information_gain_v387.py:26-48`):**
```python
@wp.kernel
def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
         minimum:wp.array2d(dtype=wp.float32),
         delta:wp.array2d(dtype=wp.float32),
         logmf:float,logme:float,raw_count:int,zhang_max:int):
    e,c=wp.tid()
    ...
    u=_ds_v79(p,n,logmf,logme)[2]
    was=minimum[e,c]
    now=wp.min(was,u)
    delta[e,c]=wp.max(0.0,was-now)
    minimum[e,c]=now
```
- **Nguyên nhân gốc & Tác động:**
  1. Khác với `_compute_zhang_reward_v288` (`mission_v288.py:60`), kernel `update_gcs_info_v387` **không nhận và không kiểm tra `post_step_blocked` hay `failed`**. Khi một world bị `failed` hoặc `blocked`, `delta[e, c]` vẫn khác 0, `gcs_min_u_v387` vẫn bị cập nhật, và tại `train_one_hop_power_v365.py:350`, `sum_fields['gcs_info_gain_v387'] += float(novel.sum())` vẫn cộng phần điểm ảo của world `failed` vào telemetry `gcs_information_bonus` (dòng 451) dù `_reward_from_novel_gcs_evidence_v362` đã triệt tiêu shaping cho world `failed`.
  2. Ngoài ra, `train_one_hop_power_v365.py:466-486` (`make_effective_manifest_v378` `run_settings`) không ghi 2 cờ mới `zhang_once_per_cell_v387` và `network_information_gain_reward_v387` vào `run_settings` (dù chúng có trong `world.params`).

---

### [Y1-A-07] NumPy oracle `compute_channel_gain_v67_np` chưa chuẩn hóa tọa độ vật lý như Warp, và `one_hop_energy_ledger_v386.py:49-51` có nhánh kiểm tra chết + lệch `tx_power_current`
- **Mức độ:** `MEDIUM`
- **Reachability:** `SHARED_CORE` / `ACTIVE_NEIGHBOR82`
- **V387_Status:** `INCOMPLETE_V387_FIX`
- **Prior_V386_ID:** `X1-C01`, `X3-C02`, `X1-C02`, `X2-C01` (đều bị đánh nhãn `CPU_FIX_REPRODUCED`)
- **File:Line (V387):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:82-116`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:23, 28, 44-51`
- **Nguyên nhân gốc & Tác động:**
  1. `compute_channel_gain_v67_np` (`phy_v67.py:82-116`) vẫn duyệt `for j in range(i + 1, r_n)` theo thứ tự chỉ số gốc `p[e, i] -> p[e, j]` mà không chuẩn hóa tọa độ `(x, y, z)` như Warp (`phy_v67.py:197-199`). Khi hoán vị chỉ số nút `0 <-> 1` ở tia biên hình trụ hoặc hình chữ nhật, bản NumPy và bản Warp có thể cho kết quả LoS/NLoS khác nhau.
  2. Trong `one_hop_energy_ledger_v386.py:44-51`, nhánh mới dòng 49–51 (`if bool((unattributed > 1e-4).any()): raise RuntimeError('V387 paid radio joules...')`) là **dead code** (ngoại trừ đúng giá trị `tx_nom == 1e-10`) vì dòng 44 ngay phía trên đã raise `RuntimeError('V386 radio TX ledger does not balance')` khi `(tx_nom < 1e-10) & (tx_funded > 1e-4)`. Đồng thời, dòng 23 & 28 vẫn đọc `world.params.tx_power_w` tĩnh thay vì `n['tx_power_current']` động của kernel `radio_energy_v383.py:37`.

---

### [Y1-A-08] Điểm mù trong bộ test mới `tests/test_v387_*.py` (5/12 file) che lấp trực tiếp các lỗi `Y1-A-01`, `Y1-A-02`, `Y1-A-03`, `Y1-A-06`, `Y1-A-07`
- **Mức độ:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `NEW_IN_V387`
- **Prior_V386_ID:** `NONE`
- **File:Line (V387):**
  - `tests/test_v387_x3_c01_ack_no_starve.py:11-12, 31`: Nhồi giả `PKT_DATA` vào `radio = 2` (GCS) để pass, che lấp lỗi GCS thực sự chỉ chứa `PKT_E2E_ACK` (`Y1-A-03`).
  - `tests/test_v387_x2_c03_checkpoint_counts.py:32-37`: Chỉ chạy 1 episode `targets == 0`, không chạy tiếp 1 episode `targets > 0`, bỏ lọt hoàn toàn hồi quy `Y1-A-01`.
  - `tests/test_v387_x2_c15_masac_inactive.py:8-50`: Chỉ kiểm tra batch 100% chết hoặc 100% sống, không kiểm tra batch hỗn hợp (ví dụ 25% sống) hoặc `share_actor_parameters=True`, bỏ lọt hoàn toàn lỗi `target_c.mean()` (`Y1-A-02`).
  - `tests/test_v387_x3_c02_phy_all_modes.py:8-21`: Chỉ kiểm tra tòa nhà chữ nhật (`bh = -20.0`), không kiểm tra hình trụ (`bh > 0`) và không đối chiếu Warp vs NumPy khi hoán vị chỉ số nút (`Y1-A-07`).
  - `tests/test_v387_x4_c01_funded_idle.py:11-18` & `tests/test_v387_x5_c01_information_credit.py:8-37`: Test `funded_idle` mock tay `radio_listen_energy_j` không chạy qua `debit_actual_radio_v383`; test `gcs_information_gain_v387` không thử world `failed` / `post_step_blocked` (`Y1-A-06`).

---

## 4. CHẤM ĐIỂM ĐỘC LẬP 13 `CPU_FIX_REPRODUCED` VÀ 14 `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`

### 4.1. 13 mục tác giả đánh nhãn `CPU_FIX_REPRODUCED`

| V386 ID | Phán quyết tác giả V387 | Chấm điểm độc lập Agent A | Ghi chú / Tham chiếu |
|---|---|---|---|
| `X1-C01` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH TRÊN WARP**, còn lệch NumPy oracle khi hoán vị chỉ số | `Y1-A-07` |
| `X1-C02` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN LÕI** (`ack_power_w <= 0` & `flight_j`), còn `tx_power_current` & dead branch L49–51 | `Y1-A-07` |
| `X1-C03` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH 100%** — `funded_idle_baseline_v386` nhân đúng `funded_fraction` | Mục 2 (#2) |
| `X1-C05` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — sửa được UAV tail eviction, nhưng bỏ sót DSDV & GCS | `Y1-A-03` |
| `X1-C06` | `CPU_FIX_REPRODUCED` | **HỒI QUY MỚI** — sửa `KeyError` & schema drift nhưng dòng 42 làm sai mẫu số `counts['target_coverage']` | `Y1-A-01` |
| `X2-C01` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN LÕI** (`flight_j` có dấu), còn dead branch `unattributed` L49–51 | `Y1-A-07` |
| `X2-C02` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — đã bỏ hardcode `5.0`, nhưng còn import chết `_frame_radio_energy_j_per_world` L24 | `Y1-A-05` |
| `X2-C03` | `CPU_FIX_REPRODUCED` | **HỒI QUY MỚI** — hết `KeyError` nhưng dòng 42 hỏng mẫu số coverage trên run mới | `Y1-A-01` |
| `X2-C04` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN SCHEMA** (khóa `mean_target_coverage` luôn hiện diện), nhưng bị ảnh hưởng bởi hồi quy dòng 42 | `Y1-A-01` |
| `X3-C01` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — test GCS nhồi giả `PKT_DATA`; GCS thật & `frozen == 1` chưa sửa | `Y1-A-03`, `Y1-A-08` |
| `X3-C02` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH TRÊN WARP** (đủ 5 mode `0..4`), còn NumPy oracle chưa chuẩn hóa tọa độ | `Y1-A-07` |
| `X4-C01` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH 100%** — không còn hoàn lại RX decode premium khi cạn pin cục bộ | Mục 2 (#2) |
| `X5-C07` | `CPU_FIX_REPRODUCED` | **CHƯA ĐÓNG SẠCH** — đã sửa `mean_p_hello_w`/`mean_p_data_w`, nhưng `active_uav_seconds` vẫn thiếu `* dt_s` | `Y1-A-05` |

### 4.2. 14 mục tác giả đánh nhãn `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`

| V386 ID | Đánh giá độc lập Agent A |
|---|---|
| `X1-C07`, `X4-C10` | **Trung thực.** Phần `one_hop_energy_ledger_v386.py` đã sửa; phần `radio_energy_v383.py` (extra PA & Kahan `comp`) vẫn còn mở đúng như tác giả nêu. |
| `X1-C08`, `X4-C07`, `X5-C02` | **Trung thực (opt-in ablation).** Cờ `zhang_once_per_cell_v387` gọn sạch, giữ nguyên Zhang Eq.(28) mặc định; AoI decay vẫn mở đúng như nêu. |
| `X1-C09`, `X2-C07` | **Trung thực.** Đã sửa `mean_p_*_w`; `active_uav_seconds * dt_s` và trễ 1 bước `prior_*` vẫn còn mở (`Y1-A-05`). |
| `X2-C06`, `X5-C18` | **Trung thực nhưng còn lỗ hổng phụ.** Đã thêm `neighbor82_completed_gcs_v387`, nhưng `neighbor82_gcs_metrics` vẫn đọc sau reset và 1 episode `cohort_invalid` làm `None` toàn bộ PDR/delay tích lũy (`Y1-A-05`). |
| `X2-C15` | **Trung thực nhưng còn lỗi toán học quan trọng.** Đã chặn all-dead, clamp alpha và mask `next_alive`, nhưng `target_c.mean()` ở L403 vẫn làm lệch `alpha_continuous` trên batch hỗn hợp sống/chết (`Y1-A-02`). |
| `X3-C04` | **Trung thực nhưng vi phạm LOC.** Đã sửa work-conserving peer quota (62/62), nhưng đẩy `inject_v67.py` lên **550 LOC > 500** và giữ nguyên xoay vòng theo giây (`Y1-A-04`). |
| `X5-C01` | **Trung thực (opt-in ablation) nhưng có lỗi mới.** `gcs_information_gain_v387.py` thiết kế tốt về mặt chặn hover/gossip farming, nhưng thiếu guard `failed`/`post_step_blocked` làm bẩn `gcs_min_u_v387` và `gcs_info_gain_v387` (`Y1-A-06`). |
| `X5-C03` | **Trung thực.** Phần telemetry `components[e, 0] += r1 + r2` đóng sạch; phần team-vs-GCS reward là lựa chọn nghiên cứu. |
| `X5-C04` | **Trung thực.** Đã sửa Neighbor82; `train_joint_radio_v345.py` vẫn chưa sửa đúng như tác giả thừa nhận. |
