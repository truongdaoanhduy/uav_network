# Báo Cáo Kiểm Toán Độc Lập V387 — Domain Y2 (Discovery Agent A)

- **Phiên bản kiểm toán**: V387 (`V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`, chỉ đọc)
- **Phân hệ**: Domain Y2 — Active Neighbor82 Training Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Optimization & Checkpointing (26 tệp mục tiêu + `gcs_information_gain_v387.py`)
- **Vai trò**: Phase 1 Discovery Agent A (Độc lập — không tham chiếu báo cáo của Agent B)
- **Ngày kiểm toán**: 2026-12-10

---

## 1. Tóm Tắt Thay Đổi V386 → V387 Trong Phạm Vi Domain Y2

Đối chiếu SHA-256 byte-level trên 26 tệp mục tiêu giữa V386 và V387 cho thấy **6 tệp được sửa đổi/thêm mới** (cùng tệp hỗ trợ `scripts/gpu/gcs_information_gain_v387.py`) và **20 tệp còn lại giữ nguyên từng byte so với V386**:

| Trạng thái | Đường dẫn tệp trong V387 `SOURCE/` | Tóm tắt thay đổi |
|---|---|---|
| `MODIFIED` | `uav_network/algorithms/masac/learner.py` (468 → 494 LOC) | Thêm `log_alpha` clamp `[-10, 5]`, mask `next_alive` cho `entropy_bonus`, mask `active_mask` cho `actor_loss`/`entropies`/`targets`, bỏ qua actor chết hoàn toàn khi không share tham số. **Phát sinh lỗi hồi quy P0 ở `targets_c.mean()`.** |
| `MODIFIED` | `scripts/gpu/train_one_hop_power_v365.py` (481 → 494 LOC) | Dùng `powered_sample_v387`/`mean_active_power_v387`, tích lũy `neighbor82_completed_gcs_v387` trước `auto_reset_gpu()`, tích hợp `gcs_information_gain_v387`. |
| `MODIFIED` | `scripts/gpu/one_hop_world_v365.py` (227 → 250 LOC) | Thêm bộ đệm `gcs_min_u_v387`, `gcs_info_delta_v387` và cờ `zhang_once_per_cell_v387`, `network_information_gain_reward_v387` (được `world_arrays()` trong checkpoint tự động lưu). |
| `MODIFIED` | `scripts/gpu/one_hop_episode_metrics_v383.py` (42 → 61 LOC) | Sửa trôi lược đồ `episode_summary()` bằng danh sách khóa cố định và thêm logic nâng cấp state V385. **Phát sinh lỗi hồi quy P1 ở dòng 43 làm hỏng mẫu số `mean_target_coverage`.** |
| `NEW_IN_V387` | `scripts/gpu/one_hop_metrics_v387.py` (55 LOC) | Tách hàm tính công suất trung bình theo UAV sống và tích lũy GCS metrics trước reset. |
| `MODIFIED` | `scripts/gpu/one_hop_energy_ledger_v386.py` (67 → 87 LOC) | Sửa hardcode hệ số PA `5.` → `world.pa_slope`, thêm `unattributed_radio_j`, bỏ kẹp `flight_j = float(prop.sum())`, thêm `funded_fraction` cho RX/IDLE. **Bỏ kẹp `flight_j` phát sinh lỗi hồi quy P1 gây crash với ngưỡng `< -1e-3` trong trainer.** |
| `UNCHANGED` | 20 tệp còn lại (`matd3/learner.py`, `one_hop_checkpoint_v383.py`, `one_hop_cli_v383.py`, `one_hop_action_units_v383.py`, `v380_neighbor82_schema.py`, `train_joint_radio_v345.py`, `train_localobs_v376.py`, `hybrid_matd3_v344.py`, `masked_adam_v383.py`, `one_hop_replay_v383.py`, `models.py`, `precision.py`, `optimization.py`, `checkpoints.py`, `hybrid_replay.py`, `canonical_continuous.py`, `vanilla.py`, `vanilla_masac.py`, `schema.py`, `action_utils.py`) | Giữ nguyên 100% từ V386. |

### Các hạng mục đã được V387 sửa dứt điểm
- Pha loãng `mean_p_hello_w` / `mean_p_data_w` bởi UAV chết (`X2-A-10` phần 1) → đã sửa qua `powered_sample_v387` + `mean_active_power_v387`.
- Hardcode hệ số PA `5.` (`X2-A-02` phần 1) → đã sửa sang `float(world.pa_slope)` và xử lý `ack_power_w <= 0` kế thừa `base_rf`.
- Trôi lược đồ JSON khi mọi episode có `targets == 0` (`X2-A-04`) → `episode_summary()` đã cố định đủ 5 khóa `mean_*`.

### Tổng Hợp Số Lượng Vấn Đề Phát Hiện Trên V387 (22 mục: `Y2-A-01` → `Y2-A-22`)
- **Theo Severity**: `P0`: **1** (`Y2-A-01`) | `P1`: **12** (`Y2-A-02` → `Y2-A-13`) | `P2`: **7** (`Y2-A-14` → `Y2-A-20`) | `P3`: **2** (`Y2-A-21`, `Y2-A-22`).
- **Theo V387_Status**:
  - `REGRESSION_V387`: **3** (`Y2-A-01`, `Y2-A-03`, `Y2-A-04`)
  - `PARTIAL_FIX_V387`: **4** (`Y2-A-02`, `Y2-A-05`, `Y2-A-06`, `Y2-A-14`)
  - `UNFIXED_IN_V387`: **15** (`Y2-A-07` → `Y2-A-13`, `Y2-A-15` → `Y2-A-22`)
- **Theo Bug_Class**: `CODE_BUG` thuần túy: **17** | `CODE_BUG` kèm `RESEARCH_DESIGN` tách biệt rõ: **5** (`Y2-A-05`, `Y2-A-08`, `Y2-A-12`, `Y2-A-17`, `Y2-A-18`).

---

## 2. Danh Sách Chi Tiết Các Lỗi Trong V387

### [Y2-A-01] Hồi quy P0 trong bản vá `masac/learner.py`: `entropies_c` chia theo số mẫu sống (`count`) nhưng `targets_c` chia theo toàn batch (`.mean()`), đẩy `alpha_c` bão hòa lên `+5.0`

- **Severity**: `P0`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `REGRESSION_V387`
- **Prior_V386_ID**: `X2-A-11` (bản vá V387 gây hồi quy mới)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/masac/learner.py:392-403, 453`

**Trích đoạn code (V387):**
```python
# uav_network/algorithms/masac/learner.py:392-403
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
```

**Nguyên nhân gốc**:
- V387 đổi mẫu số của `entropies_c` (dòng 397), `entropies_d` (dòng 398), và `target_d` (dòng 406) sang `count = active.sum().clamp_min(1.0)` (trung bình có điều kiện trên các mẫu đang sống).
- Tuy nhiên, dòng 403 **quên đổi `target_c.mean()` sang `target_c.sum() / count`**, vẫn chia cho toàn bộ kích thước batch $B$ (gồm cả các mẫu đã chết có `target_c == 0`).
- Do `target_continuous_entropy < 0` (ví dụ `-4.0`), `tc = target_c.mean()` bị co về `0` theo tỷ lệ sống $p_{\text{alive}} = \text{count} / B$: $t_c = p_{\text{alive}} H_{\text{target}}$. Trong khi đó $h_c \approx H_{\text{target}}$, dẫn đến độ lệch thường trực $h_c - t_c = (1 - p_{\text{alive}}) H_{\text{target}} < 0$ ngay cả khi chính sách đã đạt đúng entropy mục tiêu! Tổn thất nhiệt độ `temperature_c * (hc - tc)` lập tức kéo `log_alpha_continuous` tăng không ngừng cho tới trần `+5.0` ($\alpha_c \approx 148.4$).

**Bằng chứng định lượng** ($B = 100$, $H_{\text{target}} = -4.0$, chính sách đang ở đúng entropy mục tiêu $-\log \pi = -4.0$ trên mọi mẫu sống):
- `alive = 100/100`: `hc = -4.000`, `tc = -4.000`, `hc - tc = +0.000` (đúng).
- `alive = 50/100`: `hc = -4.000`, `tc = -2.000`, `hc - tc = -2.000` (lệch nghiêm trọng dù đã hội tụ!).
- `alive = 10/100`: `hc = -4.000`, `tc = -0.400`, `hc - tc = -3.600` (đẩy $\alpha_c$ kịch trần `+5.0`).

---

### [Y2-A-02] Bản vá mask UAV chết trong `masac/learner.py` còn 2 kẽ hở: `expected_q` trong `update_critic` không che UAV chết và `share_actor_parameters=True` chia đều cho cả tác tử chết toàn batch

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `PARTIAL_FIX_V387`
- **Prior_V386_ID**: `X2-A-11`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/masac/learner.py:274-305, 414-416`

**Trích đoạn code (V387):**
```python
# uav_network/algorithms/masac/learner.py:286-290, 303
                expected_q = (probs * q).sum(-1).mean(-1)
                entropy_bonus = -((alpha_d[None, :] * (probs * log_probs).sum(-1)
                                  + alpha_c[None, :] * logs)*next_alive).sum(-1)
                target = soft_bellman_target(data["reward"], data["terminated"],
                                             expected_q + entropy_bonus, a.gamma)
...
                    soft = (probs[:, i] * q).sum(-1) + entropy_bonus

# uav_network/algorithms/masac/learner.py:414-416
            if self.share_actor_parameters:
                step_losses = [torch.stack(actor_losses).mean()]
                parameter_groups = [self.actors[0].parameters()]
```

**Nguyên nhân gốc**:
1. Trong `update_critic` (dòng 286), V387 chỉ nhân `next_alive` vào `entropy_bonus`, nhưng `expected_q = (probs * q).sum(-1).mean(-1)` vẫn lấy trung bình đều trên toàn bộ $N$ tác tử kể cả các UAV đã chết ở `next_observation` (sử dụng `probs` từ actor trên trạng thái chết dù UAV chết không thể thực thi hành động).
2. Trong `update_actor` (dòng 415), nhánh `share_actor_parameters=True` tính `torch.stack(actor_losses).mean()` trên toàn bộ `num_uavs`. Nếu $k < N$ tác tử chết hoàn toàn trong batch, `actor_losses[i] == 0.0` vẫn bị tính vào mẫu số `/ num_uavs`, làm giảm tỷ lệ bước học hiệu dụng của shared actor theo hệ số $(N - k)/N$.

---

### [Y2-A-03] Hồi quy P1 trong `one_hop_episode_metrics_v383.py`: `counts.get(key, int(state['episodes']) - 1) + 1` làm sai lệch mẫu số `mean_target_coverage` lên tới 10×

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `REGRESSION_V387`
- **Prior_V386_ID**: `X2-A-04` (bản vá V387 gây hồi quy mới)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_episode_metrics_v383.py:35-44`

**Trích đoạn code (V387):**
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:35-44
        state['episodes']+=1
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                # Coverage has no sample if a world contains no targets;
                # other metrics have one sample per completed episode.
                counts=state.setdefault('counts',{})
                counts[key]=counts.get(key,int(state['episodes'])-1)+1
```

**Nguyên nhân gốc**:
- Do dòng 35 tăng `state['episodes'] += 1` **trước** vòng lặp, khi các episode đầu tiên (ví dụ 1..9) đều có `targets == 0` (`target_coverage is None`), khóa `'target_coverage'` chưa tồn tại trong `state['counts']`.
- Đến episode thứ 10 có `targets > 0`, `counts.get('target_coverage', int(state['episodes']) - 1) + 1` rơi vào giá trị mặc định `10 - 1 = 9`, cộng `1` thành **`10`** thay vì **`1`**! Toàn bộ các episode không có mục tiêu trước đó bị tính nhầm vào mẫu số của `mean_target_coverage`.

**Bằng chứng định lượng**:
- 9 episode có `targets = 0` (`target_coverage = None`) theo sau bởi 1 episode có `target_coverage = 1.0`: giá trị đúng `true_mean = 1.000`, nhưng V387 gán `counts['target_coverage'] = 10` và báo cáo `mean_target_coverage = 0.100` (**sai lệch 10×**).

---

### [Y2-A-04] Hồi quy P1 trong `one_hop_energy_ledger_v386.py`: bỏ kẹp `flight_j = float(prop.sum())` gây crash `RuntimeError: V373 negative energy` với sai số làm tròn nhỏ nằm trong ngưỡng cho phép

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `REGRESSION_V387`
- **Prior_V386_ID**: `X2-A-01` (bản vá V387 gây hồi quy mới)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:55-61`, `scripts/gpu/train_one_hop_power_v365.py:295-297`

**Trích đoạn code (V387):**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:55-61
    prop=drain-radio-retired
    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
    return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
        listen_j=float(l.sum()),flight_j=float(prop.sum()), ...)

# scripts/gpu/train_one_hop_power_v365.py:296-297
        if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
            raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; ...')
```

**Nguyên nhân gốc**:
- V387 bỏ `np.maximum(0., prop)` để giữ bảo toàn tổng `flight_j + funded_radio_j == drain - retired`, trả về `flight_j = float(prop.sum())` có thể âm.
- Tuy nhiên, ngưỡng dung sai trong `decompose_step_energy_v386` vẫn là `-2e-3 J` **trên mỗi UAV**, trong khi `train_one_hop_power_v365.py:296` kiểm tra tổng toàn bộ `envs × 6` UAV với ngưỡng chặt hơn **`< -1e-3 J`**. Do đó chỉ cần sai số làm tròn nhỏ hợp lệ ở từng UAV cộng dồn lại là lập tức làm sập quá trình huấn luyện.

**Bằng chứng định lượng**:
- 1 world với 6 UAV, mỗi UAV có `prop = -3e-4 J` (nhỏ hơn ngưỡng `-2e-3` tới 6.6×, vượt qua kiểm tra ở dòng 56). Tổng `flight_j = prop.sum() = -0.001800 J < -1e-3 J` → ném `RuntimeError: V373 negative energy` và dừng huấn luyện.

---

### [Y2-A-05] `funded_idle_baseline_v386` vẫn phạt toàn bộ năng lượng TX DC thay vì phần vượt biên và đảo dấu 200% khi `idle_power_w > P_TX_DC`

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `PARTIAL_FIX_V387`
- **Prior_V386_ID**: `X2-A-03`
- **Bug_Class**: `RESEARCH_DESIGN` (phạt toàn bộ TX DC vs phần vượt biên) + `CODE_BUG` (biên schema `idle_power_w ∈ [0, 10]` cho phép đảo dấu reward)
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:71-86`, `scripts/gpu/v380_neighbor82_schema.py:93`

**Trích đoạn code (V387):**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:74-85
    non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
    decoded_s=torch.minimum(non_tx_s,torch.clamp(decoded_us*1e-6,min=0.))
    idle_exposure=float(idle_w)*non_tx_s
    rx_w=float(world.params.radio_rx_power_w_v345)
    requested_listen=idle_exposure+(rx_w-float(idle_w))*decoded_s
    funded_fraction=torch.where(requested_listen>0.,
        torch.clamp(listen/torch.clamp(requested_listen,min=1e-12),0.,1.),
        torch.zeros_like(listen))
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure*funded_fraction),
                       torch.zeros_like(listen))
```

**Nguyên nhân gốc**:
- V387 bổ sung tỷ lệ `funded_fraction` để không hoàn lại phần phụ trội `(RX - IDLE)` cho UAV sắp cạn pin.
- Tuy nhiên, `idle_exposure = idle_w * (dt - t_tx)` vẫn trừ `t_tx`, nên khi phát sóng trong `t_tx`, `avoidable = radio - exempt = P_TX_DC * t_tx` thay vì chi phí biên `(P_TX_DC - idle_w) * t_tx`. Khi `idle_w > P_TX_DC` (hợp lệ theo `v380_neighbor82_schema.py:93`), phát sóng tiết kiệm pin nhưng vẫn bị phạt âm (sai lệch `+200.0%`, đảo dấu).

---

### [Y2-A-06] `neighbor82_production_metrics` vẫn bị đọc SAU `world.auto_reset_gpu()`, và 1 episode lỗi trong `one_hop_metrics_v387.py` xóa trắng PDR/delay toàn đợt chạy

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `PARTIAL_FIX_V387`
- **Prior_V386_ID**: `X2-A-05`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:386-391, 460-463`, `scripts/gpu/one_hop_metrics_v387.py:47-54`

**Trích đoạn code (V387):**
```python
# scripts/gpu/train_one_hop_power_v365.py:386-391, 460-463
        if bool(done.any()):
            if neighbor82_v377:
                sum_fields['neighbor82_completed_gcs_v387']=accumulate_neighbor82_completed_v387(
                    world.network,done,sum_fields['neighbor82_completed_gcs_v387'])
            world.auto_reset_gpu()
...
    if neighbor82_v377:
        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
        from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
        result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```

**Nguyên nhân gốc**:
1. V387 mới bổ sung `accumulate_neighbor82_completed_v387` cho `read_neighbor82_gcs_metrics_v381` trước khi gọi `world.auto_reset_gpu()`, nhưng **hoàn toàn bỏ qua `read_neighbor82_production_metrics_v381`** — trường `result['neighbor82_production_metrics']` (và cả snapshot `result['neighbor82_gcs_metrics']`) ở dòng 462-463 vẫn bị reset về 0 nếu episode kết thúc ở bước cuối.
2. Trong `one_hop_metrics_v387.py:52, 54`, chỉ cần `r['invalid_episodes'] >= 1` trên 1 episode bất kỳ thì toàn bộ `mean_e2e_delay_ms` và `completed_pdr_percent` của hàng trăm episode hợp lệ còn lại đều bị đặt thành `None` thay vì tách riêng số liệu hợp lệ.

---

### [Y2-A-07] `_normalize_prior_power_v385` lệch hệ tọa độ observation/action và reset `POWER_REF = 0.1 W` gây bão hòa khi `max_learned_power_w < 0.1`

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-06`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:30-45`, `scripts/gpu/train_one_hop_power_v365.py:38, 154-155, 395-396`

**Nguyên nhân gốc**:
- Giữ nguyên từ V386: khi `max_learned_power_w ∈ (0.025, 0.1)`, `prior_hello`/`prior_data` vẫn khởi tạo và reset về `POWER_REF = 0.1 W > max_learned_power_w`, bị kẹp cứng vào `+1.0`; đồng thời chiều công suất trong obs chuẩn hóa theo `[0.025, max_learned_power_w]` còn `executed[..., 2:4]` trong replay chuẩn hóa theo `[0.025, 0.5]`.

---

### [Y2-A-08] Warmup gọi thừa `model.act` + lệch RNG, chiếu vuông→đĩa dồn 21.46% mẫu tại biên, và target smoothing thiên lệch hướng tâm

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-07`
- **Bug_Class**: `CODE_BUG` (gọi thừa `model.act` + chồng đống 21.46% tại biên) + `RESEARCH_DESIGN` (chiếu đĩa trong target smoothing)
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:221-233`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py`

**Nguyên nhân gốc**:
- Giữ nguyên từ V386: dòng 221 vẫn chạy `model.act(obs, epsilon=1.0)` trước khi ghi đè hoàn toàn `act` trong warmup; chiếu đều hình vuông `[-1, 1]^2` lên đĩa đơn vị dồn $1 - \pi/4 \approx 21.46\%$ mẫu vào đường biên $\|xy\| = 1$.

---

### [Y2-A-09] Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py`: `uint32` MT19937, `set_rng_state_all()` lệch số GPU, thiếu kiểm tra `isfinite`

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-08`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_checkpoint_v383.py:23, 50, 86`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386: `torch.from_numpy()` lỗi `TypeError` với mảng `uint32` trong trạng thái RNG NumPy; `torch.cuda.set_rng_state_all()` crash khi số GPU khi resume khác lúc lưu; không kiểm tra `isfinite` khi lưu/nạp.

---

### [Y2-A-10] `matd3/learner.py`: Forward lặp 7×/bước trên shared actor khi bật BatchNorm và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ 2 tầng EMA (15.86×)

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-12`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/matd3/learner.py:112-169, 337-405, 428-448`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386: shared actor chạy chế độ `train()` tới 7 lần/bước cập nhật và `target_buffer.lerp_(source_buffer, tau)` tạo bộ lọc EMA 2 tầng trên thống kê chạy BN.

---

### [Y2-A-11] `masked_adam_v383.py` gắn `self.masks` theo `id(p)` không lưu trong `state_dict()`, và `vanilla_masac.py` dùng Adam thường làm trôi đầu đóng băng

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-13`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/core/masked_adam_v383.py:12-29`, `uav_network/algorithms/baselines/vanilla_masac.py`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386: `self.masks` không được tuần tự hóa trong `state_dict()` và khóa theo địa chỉ `id(p)`, dễ âm thầm rơi về mask toàn `True` sau resume/chuyển thiết bị (ảnh hưởng cả `HybridMATD3V344` lẫn `MASACLearner.alpha_optimizer`). `vanilla_masac.py` vẫn dùng Adam thường.

---

### [Y2-A-12] Các baseline (`vanilla.py`, `vanilla_masac.py`, `canonical_continuous.py`) thiếu che UAV chết & chiếu đĩa XY; `VanillaMATD3` dùng gradient đội chung

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-14`
- **Bug_Class**: `CODE_BUG` (thiếu che UAV chết và chiếu đĩa XY) + `RESEARCH_DESIGN` (gradient đội chung trong `VanillaMATD3`)
- **File:Line**: `uav_network/algorithms/baselines/vanilla.py`, `uav_network/algorithms/baselines/vanilla_masac.py`, `uav_network/algorithms/baselines/canonical_continuous.py`

**Nguyên nhân gốc**:
- Cả 3 tệp giống hệt byte-level với V386: thiếu chiếu đĩa đơn vị XY (vận tốc chéo đạt $\sqrt{2}\times v_{\max}$) và thiếu mask UAV chết trong tổn thất actor/critic.

---

### [Y2-A-13] `precision.py` tăng `count["applied"] += 1` vô điều kiện và underflow `scale` về 0 làm hỏng trạng thái scaler/checkpoint

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-15`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/core/precision.py:50, 120, 145-165`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386: `count["applied"] += 1` không kiểm tra bước bỏ qua ở nhánh không-FP16, và khi `scale` underflow về `0.0` thì điều kiện `scaler.get_scale() >= before` đánh giá `True` sai lệch.

---

### [Y2-A-14] `unattributed_radio_j` được tính trong `one_hop_energy_ledger_v386.py` nhưng bị bỏ qua hoàn toàn trong `train_one_hop_power_v365.py`

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `PARTIAL_FIX_V387`
- **Prior_V386_ID**: `X2-A-01`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:48-51, 63`, `scripts/gpu/train_one_hop_power_v365.py:285-311`

**Trích đoạn code (V387):**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:48-51, 63
    unattributed=np.where(tx_nom<=1e-10,tx_funded,0.)
    if bool((unattributed>1e-4).any()):
        raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
...
        funded_radio_j=float(radio.sum()),unattributed_radio_j=float(unattributed.sum()))
```

**Nguyên nhân gốc**:
- V387 bổ sung trường chẩn đoán `unattributed_radio_j` vào dictionary trả về của `decompose_step_energy_v386`, nhưng `train_one_hop_power_v365.py` **không hề đọc hay cộng dồn `ledger['unattributed_radio_j']` vào `sum_fields`**. Mọi khoản năng lượng TX chưa quy gán nằm trong `(0, 1e-4] J/UAV` vẫn bị thất thoát khỏi báo cáo tổng hợp (`energy_hello_tx_j + energy_data_tx_j + energy_ack_tx_j + energy_rx_idle_j != funded_radio_j`).

---

### [Y2-A-15] `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và `train_one_hop_power_v365.py` cấp phát trước 2.31 GB RAM trước khi kiểm tra `start_step >= end_step`

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-09`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_cli_v383.py:125-144`, `scripts/gpu/train_one_hop_power_v365.py:156, 202-203`

**Nguyên nhân gốc**:
- Giữ nguyên từ V386: `replay_capacity` không nằm trong `operational`, và `JointTensorReplayV383` vẫn cấp phát toàn bộ RAM ở dòng 156 trước bước kiểm tra `start_step >= end_step` ở dòng 203.

---

### [Y2-A-16] `active_uav_seconds` trong `train_one_hop_power_v365.py` vẫn đếm số bước nguyên mà bỏ qua `world.params.dt_s`

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-10` (phần 2)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:311`

**Trích đoạn code (V387):**
```python
# scripts/gpu/train_one_hop_power_v365.py:311
        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
```

**Nguyên nhân gốc**:
- Dù V387 đã sửa pha loãng `mean_p_hello_w`/`mean_p_data_w`, dòng 311 vẫn cộng số bước nguyên thay vì nhân `float(world.params.dt_s)`, sai đơn vị giây mỗi khi `dt_s != 1.0`.

---

### [Y2-A-17] `hybrid_replay.py` cấp phát `pin_memory()` mỗi bước khi `UAV_HYBRID_PINNED_STAGING=0` và lấy mẫu có hoàn lại khác `JointTensorReplayV383`

- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-16`
- **Bug_Class**: `CODE_BUG` (cấp phát `pin_memory()` lặp mỗi bước) + `RESEARCH_DESIGN` (lấy mẫu có hoàn lại)
- **File:Line**: `uav_network/algorithms/core/hybrid_replay.py:144, 172-177`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386.

---

### [Y2-A-18] `_relaxed_destination` trong `matd3/learner.py` nhầm underflow FP16 thành mask và `target_actions()` dùng Gumbel ngẫu nhiên

- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-17`
- **Bug_Class**: `CODE_BUG` (underflow FP16) + `RESEARCH_DESIGN` (Gumbel trong `target_actions`)
- **File:Line**: `uav_network/algorithms/matd3/learner.py:100-112, 146-169`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386.

---

### [Y2-A-19] `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng

- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-18`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/configuration/schema.py:12, 130`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386.

---

### [Y2-A-20] `train_joint_radio_v345.py` thiếu `radio_idle_baseline_j`, khóa cứng `steps <= 1000`, replay `4096` và pha loãng công suất UAV chết

- **Severity**: `P2`
- **Reachability**: `LEGACY`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-19`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:1-300`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386.

---

### [Y2-A-21] Import chết (`_frame_radio_energy_j_per_world`, `_sample`) tồn đọng trong `train_one_hop_power_v365.py`

- **Severity**: `P3`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-02` (phần 2)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:24`

**Trích đoạn code (V387):**
```python
# scripts/gpu/train_one_hop_power_v365.py:24
from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,_reward_from_novel_gcs_evidence_v362,_sample
```

**Nguyên nhân gốc**:
- Dù V387 đã sửa hardcode hệ số PA `5.` trong `one_hop_energy_ledger_v386.py`, dòng 24 của `train_one_hop_power_v365.py` vẫn giữ 2 import không sử dụng từ script legacy V345.

---

### [Y2-A-22] `train_localobs_v376.py` giữ giới hạn `steps <= 1000`, `learning_starts` kiểu legacy và thiếu checkpoint/resume

- **Severity**: `P3`
- **Reachability**: `LEGACY`
- **V387_Status**: `UNFIXED_IN_V387`
- **Prior_V386_ID**: `X2-A-20`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_localobs_v376.py:1-101`

**Nguyên nhân gốc**:
- Tệp giống hệt byte-level với V386.
