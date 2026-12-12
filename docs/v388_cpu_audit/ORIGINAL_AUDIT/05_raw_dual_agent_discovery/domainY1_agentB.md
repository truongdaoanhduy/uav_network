# Báo Cáo Kiểm Toán Độc Lập Delta V386 → V387 — Domain Y1 (Discovery Agent B)

- **Vai trò:** Phase 1 Discovery Agent B (Kiểm toán độc lập về Hợp đồng Khoa học, Schema, Kế toán Năng lượng, Giới hạn 500 LOC & Chất lượng Kiểm thử)
- **Phạm vi:** Toàn bộ Delta V386 → V387 gồm **11 file sản xuất sửa đổi**, **2 module sản xuất mới** (`scripts/gpu/gcs_information_gain_v387.py`, `scripts/gpu/one_hop_metrics_v387.py`), **1 file test sửa đổi** (`tests/test_v386_w3_c01_ack_pending.py`) và **12 file test mới** (`tests/test_v387_*.py`), đối chiếu với `docs/v387_cpu_audit/FINAL_REPORT_V387_DEEP_CPU_FIXES_20261210.md` và `docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv`.
- **Nguyên tắc:** Độc lập hoàn toàn (chỉ đọc mã nguồn V387/V386, không sửa mã nguồn), mọi phản ví dụ số học đều được kiểm chứng thực thi trực tiếp bằng Python/NumPy trên đúng logic của V387.

---

## Tóm Tắt Điều Hành

| Mức độ | Số lượng | Mã lỗi |
|---|---:|---|
| **P0 (Critical)** | 0 | — |
| **P1 (High)** | 2 | `Y1-B-01`, `Y1-B-02` |
| **P2 (Medium)** | 4 | `Y1-B-03`, `Y1-B-04`, `Y1-B-05`, `Y1-B-06` |
| **P3 (Low)** | 1 | `Y1-B-07` |
| **Tổng cộng** | **7** | `Y1-B-01` .. `Y1-B-07` |

V387 có bước tiến thực chất rõ rệt so với V386 — giải quyết sạch phần lõi của nhiều lỗi P1 lớn từ V386 (chuẩn hóa tọa độ vật lý cho Warp PHY trên cả 5 mode, sửa crash `ack_power_w <= 0.0` và `pa_slope`, sửa miễn trừ IDLE theo tỷ lệ tài trợ, sửa eviction đuôi hàng đợi cho `PKT_E2E_ACK` khi ở `ST_DIFS`/`ST_BACKOFF`, khôi phục work-conserving Data Mule, tách `r2` về `components[:,0]`, loại bỏ UAV chết khỏi `mean_p_hello_w`/`mean_p_data_w`, và sửa `KeyError: 'counts'` khi migrate checkpoint cũ). Tuy nhiên, kiểm toán độc lập phát hiện **2 lỗi P1 mới sinh trong chính các bản vá V387** (1 hồi quy làm hỏng lại mẫu số `mean_target_coverage` ngay trên lần chạy V387 mới, 1 lỗi bất nhất mẫu số `entropies_c` vs `targets_c` trong bản vá `MASAC`), cùng **4 lỗi P2** (gồm vi phạm trần 500 LOC tại `inject_v67.py = 550 LOC` và bỏ sót đăng ký trong `test_v383_owned_module_sizes.py`, lệch NumPy oracle vs Warp ở `phy_v67.py`, `gcs_information_gain_v387.py` bỏ qua `failed`/`blocked`, và nhánh legacy chưa port).

---

## Phần 1: Chi Tiết Các Lỗi & Hồi Quy Phát Hiện Trong Delta V386 → V387

### [Y1-B-01] Hồi quy mới trong `one_hop_episode_metrics_v383.py:41-42`: khởi tạo mặc định `int(state['episodes']) - 1` làm sai lại mẫu số `mean_target_coverage` ngay trên lần chạy V387 mới khi các episode đầu có `targets == 0`

- **Severity:** `P1`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_REGRESSION_IN_V387` (V387 CSV gắn nhãn `CPU_FIX_REPRODUCED` cho `X1-C06`, `X2-C03`, `X2-C04`)
- **Prior_V386_ID:** `X1-C06`, `X2-C03`, `X2-C04`
- **File:Line:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:37-42, 49-59`
  - `tests/test_v387_x2_c03_checkpoint_counts.py:22-37`

#### Bằng chứng mã nguồn V387
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:36-43
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                # Coverage has no sample if a world contains no targets;
                # other metrics have one sample per completed episode.
                counts=state.setdefault('counts',{})
                counts[key]=counts.get(key,int(state['episodes'])-1)+1
```

#### Nguyên nhân gốc
Để hỗ trợ tương thích ngược cho các khóa thiếu trong `counts`, V387 đổi giá trị mặc định của `counts.get(key, ...)` từ `0` thành `int(state['episodes']) - 1`. Nhưng điều này tạo ra **hồi quy trực tiếp trên lần chạy V387 hoàn toàn mới** (`new_episode_state` khởi tạo `counts = {}`, `episodes = 0`):
- Nếu $k \ge 1$ episode đầu tiên đều có `targets == 0` (`record['target_coverage'] is None`), khóa `'target_coverage'` bị bỏ qua và **chưa tồn tại** trong `state['counts']`.
- Khi episode thứ $k + 1$ hoàn tất với `targets > 0`, `state['episodes']` đã được tăng lên $k + 1$ ở dòng 35, nên `counts.get('target_coverage', (k + 1) - 1) + 1` cho kết quả là **`k + 1` thay vì `1`**!
- Test mới `tests/test_v387_x2_c03_checkpoint_counts.py` bỏ lọt lỗi này vì chỉ kiểm thử đơn lẻ `[targets=1]` sau migrate và `[targets=0]` đứng một mình, không kiểm thử chuỗi `[targets=0, ..., targets=4]`.

#### Phản ví dụ số học (đã thực thi kiểm chứng)
Chạy mới trên V387 với 3 episode hoàn tất tuần tự `(targets=0, tp=0)`, `(targets=0, tp=0)`, `(targets=4, tp=4)` (coverage thực của episode duy nhất có mục tiêu là `1.0`):
- Sau episode 3: `state['totals']['target_coverage'] = 1.0`, nhưng `state['counts']['target_coverage'] = 3` (đáng lẽ là `1`).
- `episode_summary(state)['mean_target_coverage'] = 0.3333333333333333` (sai lệch `3×` so với giá trị đúng `1.0`, tái phát chính xác lỗi `V385-W1-C04`/`V385-W2-C01`).

#### Tác động
Mọi lần chạy có ít nhất một episode 0-target hoàn tất trước episode có target đầu tiên sẽ bị pha loãng `mean_target_coverage` theo tổng số episode đã qua, làm sai lệch báo cáo đánh giá mục tiêu.

---

### [Y1-B-02] Bản vá `MASAC` (`uav_network/algorithms/masac/learner.py:397-416`) bất nhất mẫu số giữa `entropies_c` (`/ count`) và `targets_c` (`.mean()` toàn batch), làm lệch nhiệt độ `alpha_c` tăng giả khi có UAV chết

- **Severity:** `P1`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `INCOMPLETE_V387_FIX` / `NEW_BUG_IN_V387` (V387 CSV gắn nhãn `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE` cho `X2-C15`)
- **Prior_V386_ID:** `X2-C15`
- **File:Line:**
  - `uav_network/algorithms/masac/learner.py:392-416, 453-459`
  - `tests/test_v387_x2_c15_masac_inactive.py:1-50`

#### Bằng chứng mã nguồn V387
```python
# uav_network/algorithms/masac/learner.py:392-416
                active=active_mask[:,i].to(logp.dtype)
                count=active.sum().clamp_min(1.0)
                policy_term=alpha_c[i]*logp+(probs*(alpha_d[i]*log_probs-q)).sum(-1)
                loss=(policy_term*active).sum()/count
                actor_losses.append(loss)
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
                ...
            if self.share_actor_parameters:
                step_losses = [torch.stack(actor_losses).mean()]
```

#### Nguyên nhân gốc
1. **Bất nhất mẫu số `entropies_c` vs `targets_c`:** V387 sửa dòng 397 (`entropies_c`), dòng 398 (`entropies_d`) và dòng 406 (`target_d`) sang chuẩn hóa theo số mẫu sống **`/ count`**, nhưng dòng 403 (`targets_c.append(target_c.mean())`) lại giữ nguyên **`.mean()`** (chia cho toàn bộ batch size `B`, gồm cả các mẫu chết có `active == 0`). Do `a.target_continuous_entropy < 0`, phép `.mean()` làm giảm độ lớn tuyệt đối của `tc[i]` theo tỷ lệ sống $p = \text{count} / B \in (0, 1)$, trong khi `hc[i]` vẫn giữ nguyên thang đo trên các mẫu sống.
2. **Pha loãng gradient khi `share_actor_parameters=True` (dòng 415):** Khi dùng actor dùng chung tham số và có $m$ trong tổng số $N$ UAV đã chết hoàn toàn trong batch (`actor_losses[i] = 0.0`), `torch.stack(actor_losses).mean()` vẫn chia cho toàn bộ `N` thay vì chỉ trung bình trên các agent `eligible`, làm suy giảm bước cập nhật gradient theo tỷ lệ $(N - m) / N$.
3. `tests/test_v387_x2_c15_masac_inactive.py` chỉ kiểm tra trường hợp 100% UAV chết hoặc 100% UAV sống, không kiểm tra batch hỗn hợp (ví dụ 50% mẫu sống / 50% mẫu chết).

#### Phản ví dụ số học (đã thực thi kiểm chứng)
Với batch `B = 64`, 32 mẫu sống (`active = 1`) và 32 mẫu chết (`active = 0`), `target_continuous_entropy = -3.0`:
- Giả sử policy liên tục trên các mẫu sống đã hội tụ đúng entropy mục tiêu: `hc = -(logp * active).sum() / 32 = -3.0`.
- Dòng 403 tính `tc_v387 = (target_c * active).mean() = -96.0 / 64 = -1.5` (đáng lẽ phải là `-96.0 / 32 = -3.0`).
- Sai số nhiệt độ đưa vào `alpha_loss`: `hc - tc_v387 = -3.0 - (-1.5) = -1.5 ≠ 0.0`, khiến optimizer liên tục tăng `log_alpha_continuous` lên trần `+5.0` (`alpha_c ≈ 148.4`) dù entropy thực đã đạt chuẩn.

#### Tác động
Làm biến dạng hoàn toàn cơ chế tự điều chỉnh nhiệt độ entropy liên tục của MASAC trên mọi giai đoạn huấn luyện có UAV cạn pin từng phần trong replay buffer.

---

### [Y1-B-03] Module mới `gcs_information_gain_v387.py` không kiểm tra `failed[e]`/`blocked[e]`, hardcode `400` ô ở 4 vị trí và chưa áp dụng suy giảm AoI `wp.exp(-eta * age)`

- **Severity:** `P2`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `INCOMPLETE_V387_FIX` / `NEW_BUG_IN_V387`
- **Prior_V386_ID:** `X5-C01`, `X1-C08`
- **File:Line:**
  - `scripts/gpu/gcs_information_gain_v387.py:25-61`
  - `scripts/gpu/one_hop_world_v365.py:145-155`
  - `scripts/gpu/train_one_hop_power_v365.py:345-352, 451`

#### Bằng chứng mã nguồn V387
```python
# scripts/gpu/gcs_information_gain_v387.py:26-48, 56-61
@wp.kernel
def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
         minimum:wp.array2d(dtype=wp.float32),
         delta:wp.array2d(dtype=wp.float32),
         logmf:float,logme:float,raw_count:int,zhang_max:int):
    e,c=wp.tid()
    ...
    factor=1.0 if raw_count!=0 else 1.0/256.0
    ...
    u=_ds_v79(p,n,logmf,logme)[2]
    was=minimum[e,c]
    now=wp.min(was,u)
    delta[e,c]=wp.max(0.0,was-now)
    minimum[e,c]=now
...
    world._launch(update_gcs_info_v387,(world.envs,400),[...])
```
```python
# scripts/gpu/train_one_hop_power_v365.py:349-352
        if world.params.network_information_gain_reward_v387:
            sum_fields['gcs_info_gain_v387']+=float(novel.sum())
        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer_novel,joules,tries,
            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
```

#### Nguyên nhân gốc
1. `update_gcs_info_v387` không nhận cờ `failed` và `post_step_blocked` như `_compute_zhang_reward_v288` (`mission_v288.py:60`). Nếu một world bị `failed[e] != 0` hoặc `post_step_blocked[e] != 0`, kernel vẫn ghi `gcs_info_delta_v387[e, c] > 0` và cập nhật `gcs_min_u_v387[e, c]`. Sau đó `train_one_hop_power_v365.py:350` cộng thẳng `float(novel.sum())` vào `sum_fields['gcs_info_gain_v387']` (và báo cáo `result['gcs_information_bonus'] = 2.0 * gcs_info_gain_v387` ở dòng 451), khiến telemetry `gcs_information_bonus` lệch so với phần thưởng thực đã bị triệt tiêu cho world `failed` ở dòng 352.
2. Kích thước lưới `400` bị gắn cứng ở 4 vị trí (`gcs_information_gain_v387.py:56`, `one_hop_world_v365.py:146, 147, 153`) thay vì dùng `NUM_CELLS` / `world.network.dims.num_cells`.
3. Khi `static_raw_count == 0` (`ds_aoi_eta > 0`), dòng 33 chỉ chia `1.0 / 256.0` mà không nhân `wp.exp(-eta * age)` như `mission_v79_kernels.py:442`.

#### Tác động
Lệch giữa `gcs_information_bonus` và `reward_total` khi có world `failed`, thiếu an toàn khi thay đổi kích thước lưới, và bất nhất với mô hình suy giảm AoI-DS.

---

### [Y1-B-04] Bản vá đối xứng PHY `phy_v67.py:197-200` chỉ chuẩn hóa kernel Warp, bỏ quên bản đối chiếu NumPy `compute_channel_gain_v67_np` và thiếu kiểm thử hình trụ

- **Severity:** `P2`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `INCOMPLETE_V387_FIX` (V387 CSV gắn nhãn `CPU_FIX_REPRODUCED` cho `X1-C01` và `X3-C02`)
- **Prior_V386_ID:** `X1-C01`, `X3-C02`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-128, 192-239`
  - `tests/test_v387_x3_c02_phy_all_modes.py:1-21`

#### Bằng chứng mã nguồn V387
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-96 (NumPy reference)
            for j in range(i + 1, r_n):
                ...
                dx = float(p[e, j, 0]) - float(p[e, i, 0])
                ...
                for b in range(len(b_arr)):
                    bx, by, br, bh = (float(v) for v in b_arr[b, :4])
                    if bh < 0.0:
                        hit=segment_box_hit(p[e,i],p[e,j],b_arr[b])
```
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:195-200 (Warp kernel)
            ax,ay,az=float(xi),float(yi),float(zi)
            bx1,by1,bz1=float(xj),float(yj),float(zj)
            if xi>xj or (xi==xj and (yi>yj or (yi==yj and zi>zj))):
                ax,ay,az=float(xj),float(yj),float(zj)
                bx1,by1,bz1=float(xi),float(yi),float(zi)
```

#### Nguyên nhân gốc
1. Trong kernel Warp (`phy_v67.py:197`), V387 đã sửa rất tốt bằng cách sắp xếp đầu mút theo tọa độ vật lý `(x, y, z)` cho cả 5 mode `0..4` (bảo đảm cả đối xứng `G(i,j) == G(j,i)` lẫn bất biến khi hoán vị chỉ số UAV).
2. Tuy nhiên, hàm đối chiếu NumPy `compute_channel_gain_v67_np` (`phy_v67.py:77-128`, docstring khẳng định *"matching `compute_channel_gain_v67` bit-for-bit"*) vẫn duyệt `for j in range(i + 1, r_n):` theo thứ tự chỉ số `i < j` mà **không** sắp xếp theo tọa độ vật lý. Nếu hoán vị 2 UAV `0` và `1` trên một tia biên, bản Warp giữ nguyên kết quả nhưng bản NumPy có thể đổi hướng tia và lệch với Warp.
3. `tests/test_v387_x3_c02_phy_all_modes.py` chỉ kiểm thử 1 tòa nhà hình chữ nhật (`bh = -20.0`), chưa có test nào cho nhánh vật cản hình trụ (`bh >= 0.0`, dòng 218–239).

#### Tác động
Mất tính bất biến hoán vị chỉ số trên oracle NumPy và thiếu độ phủ kiểm thử tự động cho nhánh hình trụ trong `phy_v67.py`.

---

### [Y1-B-05] Vi phạm giới hạn `<= 500 LOC` trên `inject_v67.py` (`550 LOC`) và `test_v383_owned_module_sizes.py` chưa đăng ký các module mới V386/V387

- **Severity:** `P2`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `LOC_VIOLATION_AND_TEST_GAP`
- **Prior_V386_ID:** `X1-C09`, `V385-W1-C06`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:1-550` (`550 LOC`)
  - `scripts/gpu/train_one_hop_power_v365.py:1-495` (`495 LOC`)
  - `uav_network/algorithms/masac/learner.py:1-495` (`495 LOC`)
  - `tests/test_v383_owned_module_sizes.py:3-10`

#### Bằng chứng mã nguồn V387
```python
# tests/test_v383_owned_module_sizes.py:3-10
def test_v383_edited_large_modules_are_split_under_repository_500_line_limit():
    root=Path(__file__).resolve().parents[1]
    paths=['scripts/gpu/train_one_hop_power_v365.py',
        'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
    for rel in paths:
        assert len((root/rel).read_text().splitlines())<=500,rel
```

#### Nguyên nhân gốc
1. `inject_v67.py` được chỉnh sửa trực tiếp trong V387 (+14 dòng cho `own_eligible`), nâng tổng số dòng lên **550 LOC** (vượt trần 500 dòng 50 dòng). Dù báo cáo tác giả có ghi nhận cảnh báo LOC ở mục 5, mã nguồn vẫn chưa tách phần packing Data Mule ra module riêng.
2. `tests/test_v383_owned_module_sizes.py` vẫn giữ nguyên danh sách 4 file từ V383, **chưa đăng ký**:
   - `scripts/gpu/gcs_information_gain_v387.py` (62 dòng)
   - `scripts/gpu/one_hop_metrics_v387.py` (56 dòng)
   - `scripts/gpu/one_hop_energy_ledger_v386.py` (88 dòng)
   - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` (550 dòng — đang vi phạm)
   - `uav_network/algorithms/masac/learner.py` (495 dòng — chỉ còn cách trần 5 dòng, tương tự `train_one_hop_power_v365.py` đang ở 495 dòng).

#### Tác động
Quy tắc kiểm soát kích thước module `<= 500 LOC` bị lọt qua CI đối với `inject_v67.py`, `masac/learner.py` và 3 module mới V386/V387.

---

### [Y1-B-06] `neighbor82_gcs_metrics` ở cuối run vẫn bị xóa sau `auto_reset_gpu()`, schema rỗng `{}` cho `neighbor82_completed_gcs_v387`, và nhánh legacy (`train_joint_radio_v345.py`, `Vanilla`) bị bỏ quên hoàn toàn

- **Severity:** `P2`
- **Reachability:** `ACTIVE_NEIGHBOR82` & `LEGACY`
- **V387_Status:** `INCOMPLETE_V387_FIX`
- **Prior_V386_ID:** `X2-C06`, `X5-C18`, `X5-C04`, `X2-C25`, `X2-C26`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:177, 386-390, 459-463`
  - `scripts/gpu/train_joint_radio_v345.py` (0 thay đổi trong V387)
  - `uav_network/algorithms/baselines/vanilla.py`, `vanilla_masac.py` (0 thay đổi trong V387)

#### Bằng chứng mã nguồn V387
```python
# scripts/gpu/train_one_hop_power_v365.py:177, 386-390, 459-463
'neighbor82_completed_gcs_v387':{}
...
        if bool(done.any()):
            if neighbor82_v377:
                sum_fields['neighbor82_completed_gcs_v387']=accumulate_neighbor82_completed_v387(
                    world.network,done,sum_fields['neighbor82_completed_gcs_v387'])
            world.auto_reset_gpu()
...
    if neighbor82_v377:
        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
        result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```

#### Nguyên nhân gốc
1. Dù V387 bổ sung bộ tích lũy `neighbor82_completed_gcs_v387` trước `auto_reset_gpu()`, hai trường cấp cao `result['neighbor82_gcs_metrics']` và `result['neighbor82_production_metrics']` (dòng 462–463) vẫn đọc trực tiếp trạng thái **sau** `auto_reset_gpu()`. Nếu bước cuối cùng của đợt chạy trùng vào ranh giới hoàn tất episode, cả hai trường này vẫn trả về bộ đếm 0.
2. Khi một lần chạy ngắn chưa có episode nào hoàn tất (`done.any()` luôn `False`), `sum_fields['neighbor82_completed_gcs_v387']` vẫn là `{}` rỗng (không có các khóa chuẩn `completed_episodes: 0`, `completed_pdr_percent: None`, ...), gây bất nhất schema giữa run có và chưa có episode hoàn tất.
3. Toàn bộ nhánh legacy `train_joint_radio_v345.py` và các baseline `VanillaMATD3`/`VanillaMASAC` không nhận bất kỳ bản vá nào từ V386/V387 (`funded_idle_baseline_v386`, `decompose_step_energy_v386`, active-only power mean, dead-agent masking trong MASAC).

#### Tác động
Các script phân tích đọc `neighbor82_gcs_metrics` hoặc `neighbor82_completed_gcs_v387` có nguy cơ nhận số 0 hoặc `KeyError`, và so sánh công bằng giữa Neighbor82 với nhánh legacy/Vanilla bị lệch cơ chế kế toán.

---

### [Y1-B-07] Nhánh kiểm tra chết trong `one_hop_energy_ledger_v386.py:49-51` và vòng lặp 400 ô không thoát sớm trong `inject_v67.py:492-501`

- **Severity:** `P3`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `MINOR_CODE_QUALITY`
- **Prior_V386_ID:** `X1-C02`, `X3-C04`
- **File:Line:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:44-51`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:492-501`

#### Bằng chứng mã nguồn V387
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:44-51
    if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
        raise RuntimeError('V386 radio TX ledger does not balance')
    hh,dd,aa=h*tx_scale,d*tx_scale,a*tx_scale
    unattributed=np.where(tx_nom<=1e-10,tx_funded,0.)
    if bool((unattributed>1e-4).any()):
        raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
```
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:492-501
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

#### Nguyên nhân gốc
1. Ở `one_hop_energy_ledger_v386.py:44`, điều kiện `(tx_nom < 1e-10) & (tx_funded > 1e-4)` đã ném `RuntimeError('V386 radio TX ledger does not balance')` trước, nên lệnh kiểm tra ở dòng 50–51 (`unattributed > 1e-4` với `tx_nom <= 1e-10`) chỉ có thể kích hoạt trong trường hợp duy nhất `tx_nom == 1e-10` chính xác từng bit — về thực tế là nhánh chết.
2. Ở `inject_v67.py:493`, vòng lặp quét đủ 400 ô và gọi `_inflight_covers_v305` (duyệt qua hàng đợi đang bay) cho từng ô, mặc dù chỉ cần biết `own_eligible < dims.k_entries - peer_quota` (`< 47`). Thêm `if own_eligible >= dims.k_entries - peer_quota: break` sẽ cắt giảm đáng kể chi phí trên GPU/CPU khi UAV đã thu thập nhiều ô riêng.

#### Tác động
Dư thừa logic kiểm tra và chi phí quét không cần thiết trong kernel nóng `inject_v67`.

---

## Phần 2: Xác Nhận Minh Bạch Các Hạng Mục Thực Sự Đã Đóng Sạch Trong V387

Kiểm toán độc lập xác nhận các bản vá sau trong Delta V386 → V387 đã **giải quyết đúng nguyên nhân gốc và vượt qua kiểm tra đối chứng**:

1. **`X1-C02` / `X2-C01` / `X2-C02` (`one_hop_energy_ledger_v386.py:26-30, 59`, `mission_v79.py:138-140`):**
   - `ack_rf = float(ack_power_w) if float(ack_power_w) > 0. else base_rf` xử lý đúng ngữ nghĩa kế thừa `ack_power_w <= 0.0`, dùng chung `world.pa_slope` thay vì hằng số ma thuật `5.0`, và trả về `flight_j = float(prop.sum())` có dấu (khôi phục hoàn toàn hiệu lực của guard `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:295`).
2. **`X1-C03` / `X4-C01` (`one_hop_energy_ledger_v386.py:73-85`):**
   - Tính đúng `requested_listen = idle_exposure + (rx_w - idle_w) * decoded_s`, `funded_fraction = clamp(listen / requested_listen, 0, 1)`, và chỉ miễn trừ `min(listen, idle_exposure * funded_fraction)` — triệt tiêu hoàn toàn lỗi miễn trừ phụ trội RX thành IDLE khi cạn pin một phần.
3. **`X1-C05` / `X3-C01` (`mac_storage_v383.py:78-100`):**
   - Gỡ bỏ lệnh cấm toàn radio ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` và thay bằng bảo vệ chính xác gói đầu hàng đang tranh chấp (`protects_head and p == 0`), cho phép `PKT_E2E_ACK` đẩy các gói `PKT_DATA` phía sau (`p >= 1`) trên cả UAV và GCS, đồng thời giữ nguyên kiểm tra bảo vệ `q_cap = 1`.
4. **`X1-C01` / `X3-C02` phần Warp (`phy_v67.py:195-239`):**
   - Chuẩn hóa đầu mút theo thứ tự từ điển tọa độ vật lý `(x, y, z)` cho cả 5 mode `0..4` (`_segment_hits_rect3d_height_v251`, hình trụ `ax, ay, az`, và rooftop mode 3), đảm bảo `G(i, j) == G(j, i)` bit-for-bit và bất biến hoán vị chỉ số trên Warp.
5. **`X3-C04` (`inject_v67.py:488-503`):**
   - Thực hiện phân bổ work-conserving đúng bản chất: `peer_quota` là mức sàn tối thiểu, phần slot `own` không dùng được chuyển cho `peer` tới đủ `62/62` mục mà vẫn tôn trọng `ack_origin_gen` và `_inflight_covers_v305`.
6. **`X5-C02` & `X5-C03` (`mission_v288.py:56, 82-88, 120-124`, `one_hop_world_v365.py:207-214`, `train_one_hop_power_v365.py:142`):**
   - Bật opt-in `zhang_once_per_cell_v387=True` trong trainer Neighbor82 mà vẫn bảo toàn mặc định `False` (Zhang Eq. 28) ở factory; chuyển `r2` sang `components[e, 0]` (`r1 + r2`) thay vì làm bẩn `components[e, 1]` (GCS delivery) hay `components[e, 6]` (năng lượng).
7. **`X5-C07` (`one_hop_metrics_v387.py:6-17`, `train_one_hop_power_v365.py:270-274, 449-450`):**
   - Chỉ tính tổng/trung bình/cực đại công suất RF `HELLO`/`DATA` trên các UAV còn sống (`active`), trả `None` khi không có UAV nào sống, loại bỏ hoàn toàn sai lệch do placeholder `P_MIN = 0.025 W`.
8. **`X2-C03` phần `KeyError` (`one_hop_episode_metrics_v383.py:14-21`):**
   - Đã loại bỏ hoàn toàn crash `KeyError: 'counts'` do thứ tự đánh giá RHS-trước-LHS khi migrate state checkpoint V385 cũ, và bảo toàn khóa `mean_target_coverage` (giá trị `None`) khi mọi episode có `targets == 0` (chỉ cần sửa dòng 42 về `counts.get(key, 0) + 1` để triệt tiêu hồi quy `Y1-B-01`).
