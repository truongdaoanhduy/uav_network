# Báo Cáo Kiểm Toán Độc Lập V386 — Domain X2 (Discovery Agent A)

- **Phiên bản kiểm toán**: V386 (`V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`, chỉ đọc)
- **Phân hệ**: Domain X2 — Active Neighbor82 Training Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Optimization & Checkpointing (25 tệp mục tiêu)
- **Vai trò**: Phase 1 Discovery Agent A (Độc lập — không tham chiếu báo cáo của Agent B)
- **Ngày kiểm toán**: 2026-12-10

---

## 1. Tóm Tắt Thay Đổi V385 → V386 Trong Phạm Vi Domain X2

So sánh đối chiếu byte-level trên toàn bộ 25 tệp mục tiêu giữa V385 và V386 cho thấy **chỉ 3/25 tệp thay đổi hoặc được thêm mới ở V386**; **22/25 tệp còn lại giống hệt từng byte so với V385**:

| Trạng thái | Đường dẫn tệp trong V386 `SOURCE/` | Tóm tắt thay đổi |
|---|---|---|
| `NEW_IN_V386` | `scripts/gpu/one_hop_energy_ledger_v386.py` (67 dòng) | Tách logic phân rã năng lượng `decompose_step_energy_v386` và nền idle được cấp pin `funded_idle_baseline_v386` theo từng UAV. |
| `MODIFIED` | `scripts/gpu/train_one_hop_power_v365.py` (481 dòng) | Chuyển sang gọi `decompose_step_energy_v386` và `funded_idle_baseline_v386`; phần còn lại (auto-reset, prior power, warmup, metrics, replay) giữ nguyên. |
| `MODIFIED` | `scripts/gpu/one_hop_episode_metrics_v383.py` (42 dòng) | Thêm bộ đếm `counts` theo từng khóa để sửa mẫu số trung bình khi có episode không có mục tiêu (`targets == 0`). |
| `UNCHANGED` | 22 tệp còn lại (`one_hop_checkpoint_v383.py`, `one_hop_cli_v383.py`, `one_hop_action_units_v383.py`, `one_hop_world_v365.py`, `v380_neighbor82_schema.py`, `train_joint_radio_v345.py`, `train_localobs_v376.py`, toàn bộ 15 tệp trong `uav_network/algorithms/`) | Giữ nguyên 100% từ V385 — mọi lỗi mở ở V385 trên 22 tệp này vẫn còn nguyên trong V386. |

### Tổng Hợp Số Lượng Vấn Đề Phát Hiện (20 mục: `X2-A-01` → `X2-A-20`)

- **Theo Severity**: `P0`: **1** (`X2-A-11`) | `P1`: **10** (`X2-A-01`, `X2-A-03`, `X2-A-05`, `X2-A-06`, `X2-A-07`, `X2-A-08`, `X2-A-12`, `X2-A-13`, `X2-A-14`, `X2-A-15`) | `P2`: **8** (`X2-A-02`, `X2-A-04`, `X2-A-09`, `X2-A-10`, `X2-A-16`, `X2-A-17`, `X2-A-18`, `X2-A-19`) | `P3`: **1** (`X2-A-20`).
- **Theo V386_Status**:
  - `BRAND_NEW_BUG`: **2** (`X2-A-01`, `X2-A-02`)
  - `INCOMPLETE_V386_FIX`: **2** (`X2-A-03`, `X2-A-04`)
  - `OPEN_UNFIXED_FROM_V385`: **16** (`X2-A-05` → `X2-A-20`)
- **Theo Bug_Class**:
  - `CODE_BUG` thuần túy: **15** (`X2-A-01`, `X2-A-02`, `X2-A-04`, `X2-A-05`, `X2-A-06`, `X2-A-08`, `X2-A-09`, `X2-A-10`, `X2-A-11`, `X2-A-12`, `X2-A-13`, `X2-A-15`, `X2-A-18`, `X2-A-19`, `X2-A-20`)
  - `CODE_BUG` kèm thành phần `RESEARCH_DESIGN` (tách biệt rõ trong từng mục): **5** (`X2-A-03`, `X2-A-07`, `X2-A-14`, `X2-A-16`, `X2-A-17`)

---

## 2. Danh Sách Chi Tiết Các Lỗi Trong V386

### [X2-A-01] Bất nhất quán bảo toàn sổ cái năng lượng trong `decompose_step_energy_v386` (kẹp `flight_j` nhưng không kẹp `energy_total_consumed_j`, rớt `tx_funded` khi `tx_nom == 0`)

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `BRAND_NEW_BUG`
- **Prior_V385_ID**: `NONE`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:37-53`, `scripts/gpu/train_one_hop_power_v365.py:297-305`

**Trích đoạn code (V386):**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:37-53
    tx_funded=np.maximum(0.,radio-l)
    tx_nom=h+d+a
    tx_scale=np.divide(tx_funded,np.maximum(tx_nom,1e-30),out=np.zeros_like(tx_nom),where=tx_nom>0)
    if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
        raise RuntimeError('V386 radio TX ledger does not balance')
    hh,dd,aa=h*tx_scale,d*tx_scale,a*tx_scale
    post=w['battery'].numpy().astype(np.float64)
    retired=w['step_retired_writeoff_j'].numpy().astype(np.float64)
    drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
    prop=drain-radio-retired
    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
    return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
        listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()),
        drain_j=float(drain.sum()),retired_j=float(retired.sum()), ...)

# scripts/gpu/train_one_hop_power_v365.py:302-305
        sum_fields['energy_flight_j']+=propulsion_j
        sum_fields['energy_total_battery_drain_j']+=drain
        sum_fields['energy_retired_reserve_j']+=retired_j
        sum_fields['energy_total_consumed_j']+=drain-retired_j
```

**Nguyên nhân gốc**:
1. Khi `prop = drain - radio - retired` rơi vào khoảng `[-2e-3, 0)` (vượt qua ngưỡng kiểm tra `-2e-3` ở dòng 47), `flight_j` kẹp từng phần tử về `0` qua `np.maximum(0., prop).sum()`, trong khi `train_one_hop_power_v365.py:305` cộng trực tiếp `drain - retired_j` mà không điều chỉnh đồng bộ. Kết quả là tổng các thành phần tiêu thụ (`energy_flight_j + funded_radio_j`) **lớn hơn** `energy_total_consumed_j` và sai số tích lũy tuyến tính theo số bước.
2. Khi `tx_nom == 0` nhưng `tx_funded ∈ (0, 1e-4]` (vượt qua ngưỡng `tx_funded > 1e-4` ở dòng 40), `tx_scale` bị gán `0`, khiến `hh + dd + aa = 0` và toàn bộ phần `tx_funded` bị "bốc hơi" khỏi sổ cái (`hello_j + data_j + ack_j + listen_j < funded_radio_j`).

**Bằng chứng định lượng**:
- Với 6 UAV trong 1 world, mỗi UAV có `prop = -1.5e-3 J` (qua ngưỡng `-2e-3 J`), `drain = 0.5 J`, `retired = 0`: `flight_j = 0.000000 J`, `funded_radio_j = 3.009000 J`, `flight_j + funded_radio_j = 3.009000 J` trong khi `energy_total_consumed_j = 3.000000 J` → lệch `+0.009000 J/step` (**+9.00 J** sau 1000 bước, phá vỡ đồng nhất thức bảo toàn năng lượng).
- Với 6 UAV có `tx_nom = 0` và `tx_funded = 8e-5 J` (qua ngưỡng `1e-4 J`): mỗi bước thất thoát `4.80e-4 J` khỏi tổng `hello_j + data_j + ack_j`.

---

### [X2-A-02] Hardcode hệ số PA `5.` trong `one_hop_energy_ledger_v386.py` và import chết trong `train_one_hop_power_v365.py`

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `BRAND_NEW_BUG`
- **Prior_V385_ID**: `NONE`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:22-26`, `scripts/gpu/train_one_hop_power_v365.py:24`

**Trích đoạn code (V386):**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:22-26
    base_pa=float(world.pa_dc_w)
    base_rf=float(world.params.tx_power_w)
    h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
    d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))

# scripts/gpu/train_one_hop_power_v365.py:24
from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,_reward_from_novel_gcs_evidence_v362,_sample
```

**Nguyên nhân gốc**:
- Dòng 26 gán cứng hằng số `5.` (giả định ngầm hiệu suất PA tuyến tính `eta_PA = 0.2`) thay vì đọc hệ số PA từ `world.params` / hằng số vật lý của kernel radio. Nếu bất kỳ cấu hình thử nghiệm nào thay đổi hiệu suất PA trong mô hình vật lý, phần `ack_j` (`a`) sẽ lệch tỷ lệ so với năng lượng trừ thực tế trên pin, làm kích hoạt ngoại lệ `V386 radio TX ledger does not balance` (dòng 41) hoặc chia sai tỷ trọng `hh / dd / aa`.
- Sau khi tách sổ cái sang `one_hop_energy_ledger_v386.py`, dòng 24 của `train_one_hop_power_v365.py` vẫn giữ 2 import không còn sử dụng (`_frame_radio_energy_j_per_world`, `_sample`), tạo phụ thuộc ẩn vào script legacy V345.

---

### [X2-A-03] `funded_idle_baseline_v386` trừ `tx_us` làm reward phạt toàn bộ công suất TX DC thay vì phần vượt biên, và đảo dấu khi `idle_power_w > P_TX_DC`

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `INCOMPLETE_V386_FIX`
- **Prior_V385_ID**: `W2-A-03`
- **Bug_Class**: `RESEARCH_DESIGN` (lựa chọn trừ toàn bộ TX DC vs vượt biên) + `CODE_BUG` (biên kiểm tra cấu hình cho phép `idle_power_w > P_TX_DC` gây đảo dấu reward)
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `scripts/gpu/train_one_hop_power_v365.py:335-342`, `scripts/gpu/v380_neighbor82_schema.py:93`

**Trích đoạn code (V386):**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:62-66
    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))

# scripts/gpu/v380_neighbor82_schema.py:93
    for key,lo,hi in (('epsilon',0,1),('idle_power_w',0,10),('rx_power_w',0,10)):
        _finite_number(raw[key],key,low=lo,high=hi)
```

**Nguyên nhân gốc**:
- **Phần đã sửa tốt ở V386**: Lỗi bù chéo giữa các UAV (`cross-agent idle masking`) ở V385 đã được giải quyết nhờ kẹp `exempt_u = min(listen_u, idle_exposure_u) <= listen_u <= radio_u` theo từng UAV trước khi cộng tổng.
- **Phần chưa hoàn thiện / bất nhất**:
  1. *(RESEARCH_DESIGN)* Vì `idle_exposure = idle_w * (dt - t_tx)` trừ thời gian phát `t_tx`, khi một UAV phát sóng trong khoảng `t_tx`, phần được miễn giảm `exempt` giảm đi `idle_w * t_tx` đồng thời `radio` tăng thêm `P_TX_DC * t_tx`. Do đó `avoidable = radio - exempt = P_TX_DC * t_tx` (phạt **toàn bộ** năng lượng TX DC) thay vì chi phí biên thực sự so với đứng im nghe idle là `(P_TX_DC - idle_w) * t_tx`.
  2. *(CODE_BUG biên cấu hình)* `v380_neighbor82_schema.py:93` cho phép `idle_power_w ∈ [0, 10]` W không ràng buộc với `pa_dc_w`. Khi `idle_w > P_TX_DC`, phát sóng thực tế tiêu tốn *ít* pin hơn đứng im (`true_marginal < 0`), nhưng `avoidable_v386 = +P_TX_DC * t_tx > 0` vẫn phạt âm trong reward (đảo dấu hoàn toàn so với vật lý).

**Bằng chứng định lượng** (`dt = 1.0 s`, `t_tx = 0.05 s`, `P_TX_DC = 0.50 W`):
- Trường hợp bình thường (`idle_w = 0.05 W`): `true_marginal = +0.022500 J`, `v386_avoidable = +0.025000 J` → phạt dư `+0.002500 J` (**+11.1%**).
- Trường hợp hợp lệ theo schema (`idle_w = 1.00 W > P_TX_DC`): `true_marginal = -0.025000 J` (tiết kiệm pin), nhưng `v386_avoidable = +0.025000 J` → sai lệch `+0.050000 J` (**+200.0%**, đảo dấu).

---

### [X2-A-04] `one_hop_episode_metrics_v383.py` vẫn bị trôi lược đồ JSON (`mean_target_coverage` biến mất khi mọi episode có `targets == 0`)

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `INCOMPLETE_V386_FIX`
- **Prior_V385_ID**: `W2-A-01`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_episode_metrics_v383.py:24-29, 37-42`

**Trích đoạn code (V386):**
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:24-29, 37-42
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
...
def episode_summary(state):
    n=state['episodes']
    return dict(episodes=n,
        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()}, ...)
```

**Nguyên nhân gốc**:
- V386 đã sửa đúng mẫu số khi có hỗn hợp episode có `targets > 0` và `targets == 0` bằng `state['counts'][key]`.
- Tuy nhiên, `episode_summary()` duyệt theo `state['totals'].items()` thay vì danh sách 5 khóa chuẩn cố định. Nếu mọi episode hoàn thành trong một lượt chạy đều có `targets == 0` (`record['target_coverage'] is None`), khóa `'target_coverage'` không bao giờ được thêm vào `state['totals']`, khiến khóa `'mean_target_coverage'` **biến mất hoàn toàn** khỏi output JSON thay vì xuất hiện với giá trị `None`.

**Bằng chứng định lượng**:
- Mô phỏng 3 episode với `targets = 0`: `'mean_target_coverage' in episode_summary(state) == False`; các khóa trả về chỉ gồm `['episodes', 'mean_length_steps', 'mean_return', 'mean_gcs_true_positives', 'mean_gcs_false_positives']` (làm vỡ mọi downstream parser/bảng tổng hợp kỳ vọng khóa `mean_target_coverage`).

---

### [X2-A-05] `neighbor82_gcs_metrics` và `neighbor82_production_metrics` bị đọc SAU `world.auto_reset_gpu()` làm mất số liệu cuối kỳ

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-02`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:376-381, 446-450`

**Trích đoạn code (V386):**
```python
# scripts/gpu/train_one_hop_power_v365.py:376-381
        if bool(done.any()):
            world.auto_reset_gpu()
            counters=_counters(world)
            peer_counter=world.network.data['stats_peer'].numpy().astype(np.int64).copy()
            previous={key:world.network.data[key].numpy().astype(np.int64).copy()
                      for key in previous}
...
# scripts/gpu/train_one_hop_power_v365.py:446-450
    if neighbor82_v377:
        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
        from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
        result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```

**Nguyên nhân gốc**:
- Vòng lặp huấn luyện gọi `world.auto_reset_gpu()` ngay trong bước `t` khi `done.any()` là `True`, xóa sạch bộ đệm trạng thái mạng/sản xuất của các world vừa kết thúc episode.
- Đến khi kết thúc toàn bộ vòng lặp (dòng 446-450), `read_neighbor82_gcs_metrics_v381` và `read_neighbor82_production_metrics_v381` chỉ đọc snapshot hiện tại của `world.network`. Nếu một hoặc nhiều world kết thúc đúng ở bước cuối `t = end_step - 1` (hoặc trải qua nhiều episode), toàn bộ số liệu của episode vừa kết thúc bị reset về 0 hoặc bị mất sạch các episode trước đó thay vì cộng dồn trước khi reset.

---

### [X2-A-06] `_normalize_prior_power_v385` lệch hệ tọa độ observation/action và reset `POWER_REF = 0.1 W` gây bão hòa khi `max_learned_power_w < 0.1`

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-04`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:30-45`, `scripts/gpu/train_one_hop_power_v365.py:38, 151-152, 382-383`

**Trích đoạn code (V386):**
```python
# scripts/gpu/train_one_hop_power_v365.py:38, 151-152, 382-383
POWER_REF=.1
...
    prior_hello=torch.full((envs,6),POWER_REF)
    prior_data=torch.full((envs,6),POWER_REF)
...
        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
```

**Nguyên nhân gốc**:
- `train_one_hop_power_v365.py:72` cho phép `max_learned_power_w ∈ (0.025, 0.5]`, tức các trần thấp hơn `0.1 W` (ví dụ `0.05 W` hoặc `0.075 W`) là hợp lệ. Tuy nhiên, khi khởi tạo và sau mỗi lần reset episode (`done`), `prior_hello` và `prior_data` đều bị gán cứng về `POWER_REF = 0.1 W > max_learned_power_w`, khiến `_normalize_prior_power_v385` kẹp cứng giá trị vào `+1.0` (báo sai cho actor là công suất trước đó đang ở mức tối đa dù chưa từng phát).
- Ngoài ra, chiều công suất trong observation được chuẩn hóa trên khoảng `[0.025, max_learned_power_w]` trong khi action executed lưu trong replay buffer (`executed[..., 2:4]`) lại mã hóa trên khoảng `[0.025, 0.5]`, tạo hai hệ tọa độ không đồng nhất giữa obs và action khi `max_learned_power_w < 0.5`.

---

### [X2-A-07] Warmup lãng phí `model.act` + lệch RNG, chiếu vuông→đĩa gây chồng đống 21.46% tại biên, và target smoothing thiên lệch hướng tâm

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-05`
- **Bug_Class**: `CODE_BUG` (gọi thừa `model.act` + phân phối warmup không đều trên đĩa) + `RESEARCH_DESIGN` (chiếu đĩa trong target smoothing)
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:218-231`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py`

**Trích đoạn code (V386):**
```python
# scripts/gpu/train_one_hop_power_v365.py:218-230
        action=model.act(obs,epsilon=1. if in_warmup else epsilon)
        act=action['continuous'].detach().clone()
        if in_warmup:
            if float(max_learned_power_w)<P_MAX:
                policy_random=torch.rand(
                    (*act.shape[:2],model.actor_policy_cont_dim),device=act.device,
                    dtype=act.dtype)*2-1
                act=model._policy_to_executed_cont(policy_random)
            else:
                act=model._project_executed_xy(torch.rand_like(act)*2-1)
```

**Nguyên nhân gốc**:
1. *(CODE_BUG)* Trong giai đoạn warmup (`in_warmup == True`), dòng 218 vẫn thực thi đầy đủ `model.act(obs, epsilon=1.0)` (tốn forward pass + tiêu thụ trạng thái RNG cho hành động liên tục), sau đó vứt bỏ hoàn toàn `act` ở dòng 225-230.
2. *(CODE_BUG)* Lấy mẫu đều trên hình vuông `[-1, 1]^2` rồi chiếu bán kính `_project_executed_xy` lên đĩa đơn vị làm toàn bộ phần góc ngoài hình tròn (diện tích $4 - \pi$, chiếm $1 - \pi/4 \approx \mathbf{21.46\%}$) dồn thành khối Dirac trên đường biên $\|xy\| = 1$ thay vì phủ đều đĩa vận tốc.
3. *(RESEARCH_DESIGN)* Áp dụng chiếu đĩa sau khi cộng nhiễu Gaussian đối xứng trong TD3 target policy smoothing kéo kỳ vọng mẫu hướng vào tâm đĩa tại các hành động gần biên vận tốc cực đại.

---

### [X2-A-08] Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py`: `uint32` NumPy MT19937, `set_rng_state_all()` lệch số GPU, thiếu kiểm tra `isfinite`

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-06`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_checkpoint_v383.py:23, 47-55, 66-86`

**Trích đoạn code (V386):**
```python
# scripts/gpu/one_hop_checkpoint_v383.py:23, 86
        return {'__numpy_array__':torch.from_numpy(value.copy())}
...
    if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
```

**Nguyên nhân gốc**:
1. `rng.bit_generator.state` (khi dùng `MT19937` hoặc `PCG64` với mảng `uint32`) chứa mảng `np.ndarray` kiểu `uint32`. PyTorch `torch.from_numpy()` **không hỗ trợ `uint32`** (ném `TypeError: can't convert np.ndarray of type numpy.uint32`), làm sập quá trình lưu checkpoint.
2. Dòng 86 gọi `torch.cuda.set_rng_state_all(saved['cuda_rng'])` mà không kiểm tra số lượng thiết bị CUDA hiện tại khớp với độ dài `saved['cuda_rng']` (crash khi lưu trên máy 2×GPU rồi resume trên máy 1×GPU hoặc CPU).
3. Không có kiểm tra `isfinite` trên tham số mô hình, trạng thái optimizer hay replay khi lưu/nạp checkpoint, cho phép NaN/Inf bị đóng băng âm thầm vào checkpoint.

---

### [X2-A-09] `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và `train_one_hop_power_v365.py` cấp phát trước 2.31 GB RAM trước khi kiểm tra `start_step >= end_step`

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-07`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/one_hop_cli_v383.py:125-144`, `scripts/gpu/train_one_hop_power_v365.py:153, 199-200`

**Trích đoạn code (V386):**
```python
# scripts/gpu/one_hop_cli_v383.py:129
        operational={'help','config','output','learner_device','checkpoint_path','resume','checkpoint_interval','stop_after_steps'}

# scripts/gpu/train_one_hop_power_v365.py:153, 199-200
    replay=JointTensorReplayV383(replay_capacity,actor_obs_dim);last={}
...
    end_step=min(steps,stop_after_steps) if stop_after_steps is not None else steps
    if start_step>=end_step:raise ValueError('Resume must request steps beyond the saved checkpoint')
```

**Nguyên nhân gốc**:
- `replay_capacity` không nằm trong tập `operational` ở dòng 129, nên người dùng không thể ghi đè dung lượng replay trên máy ít RAM khi chạy qua `--config` (các cấu hình pilot mặc định giữ capacity lớn 1,000,000 → cấp phát cố định ~2.31 GB RAM cho pilot 16 bước).
- Trong `train_one_hop_power_v365.py`, bộ đệm `JointTensorReplayV383` được cấp phát toàn bộ ở dòng 153 **trước** khi khôi phục checkpoint và kiểm tra `start_step >= end_step` ở dòng 200 — gây OOM không cần thiết ngay cả với lệnh resume sai tham số.

---

### [X2-A-10] `mean_p_hello_w`/`mean_p_data_w` bị pha loãng bởi UAV chết và `active_uav_seconds` bỏ qua `dt_s`

- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-08`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:263-270, 307, 436-437`

**Trích đoạn code (V386):**
```python
# scripts/gpu/train_one_hop_power_v365.py:263-270, 307, 436-437
        h=torch.where(active,h,torch.full_like(h,P_MIN))
        d=torch.where(active,d,torch.full_like(d,P_MIN))
...
        power_hello_sum+=float(h.sum())
        power_data_sum+=float(d.sum())
...
        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
...
            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
            'mean_p_data_w':power_data_sum/(envs*6*end_step),
```

**Nguyên nhân gốc**:
1. UAV không hoạt động (`~active`) bị gán `P_MIN = 0.025 W` rồi cộng thẳng vào `power_hello_sum`/`power_data_sum` và chia cho `envs * 6 * end_step` thay vì chỉ lấy trung bình trên các UAV đang sống (`active`). Khi 50% UAV chết trong nửa sau episode, công suất phát trung bình bị kéo tụt giả tạo về phía `0.025 W`.
2. `active_uav_seconds` cộng `int((battery_pre > 0).sum())` (đơn vị: *bước-UAV*), bỏ qua hệ số thời gian bước `float(world.params.dt_s)` — sai đơn vị vật lý bất cứ khi nào `dt_s != 1.0 s`.

---

### [X2-A-11] `masac/learner.py` không che UAV chết trong phân phối rời rạc, `actor_loss`, và cập nhật entropy `hd`/`td`

- **Severity**: `P0`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-09`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/masac/learner.py:97, 128-141, 342-411`

**Trích đoạn code (V386):**
```python
# uav_network/algorithms/masac/learner.py:97, 371-411
        logs = logs.masked_fill(probs == 0, 0)
...
        for i, actor in enumerate(self.actors):
            ...
            continuous, logp, probs, log_probs = ...
            actor_losses.append(loss)
...
        hc, hd, tc, td = (torch.stack(v) for v in (entropies_c, entropies_d, targets_c, targets_d))
```

**Nguyên nhân gốc**:
- Trong `MASACLearner`, không có mặt nạ trạng thái sống/chết (`active_mask`) loại trừ UAV đã hết pin khỏi `actor_loss`, `entropies_c`, `entropies_d`, `targets_c`, và `targets_d`.
- Khi một UAV chết, mẫu observation của nó vẫn đóng góp vào tổn thất actor và vào phép trừ entropy tự động `(hd - td)` để cập nhật hệ số nhiệt độ $\alpha_c, \alpha_d$. Kết quả là $\alpha$ bị kéo lệch có hệ thống theo tỷ lệ UAV chết và gradient từ trạng thái chết làm nhiễu chính sách dùng chung (`shared_actor`).

---

### [X2-A-12] `matd3/learner.py`: Forward lặp 7×/bước trên shared actor khi bật BatchNorm và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ 2 tầng EMA (15.86×)

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-10`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/matd3/learner.py:112-169, 337-405, 428-448`

**Trích đoạn code (V386):**
```python
# uav_network/algorithms/matd3/learner.py:438, 448
                        target_buffer.lerp_(source_buffer, self.config.matd3.tau)
```

**Nguyên nhân gốc**:
1. Trong một bước cập nhật actor khi bật `actor_batch_norm`, actor dùng chung bị gọi ở chế độ `train()` lặp đi lặp lại trong vòng lặp qua 6 tác tử + bước tính `_actor_output_regularization` + chẩn đoán (lên tới 7 lần/bước), làm `running_mean`/`running_var` bị cập nhật quá tốc độ và thiên lệch theo thứ tự tác tử.
2. Áp dụng `target_buffer.lerp_(source_buffer, tau)` trực tiếp lên `running_mean` và `running_var` (vốn đã là EMA với momentum BN) tạo thành bộ lọc EMA 2 tầng, gây độ trễ đáp ứng phương sai lớn (~15.86× so với cập nhật đồng bộ chuẩn) khiến target actor bị lệch phân phối trong giai đoạn đầu huấn luyện.

---

### [X2-A-13] `masked_adam_v383.py` gắn `self.masks` theo `id(p)` không lưu trong `state_dict()`, và `vanilla_masac.py` dùng Adam thường làm trôi đầu đóng băng

- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-11`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/core/masked_adam_v383.py:12-29`, `uav_network/algorithms/baselines/vanilla_masac.py`

**Trích đoạn code (V386):**
```python
# uav_network/algorithms/core/masked_adam_v383.py:12-29
        self.masks={}
...
        self.masks={id(p):torch.as_tensor(m,dtype=torch.bool,device=p.device) for p,m in zip(params,masks)}
...
                mask=self.masks.get(id(p),torch.ones_like(p,dtype=torch.bool))
```

**Nguyên nhân gốc**:
- `MaskedAdamV383` tra cứu mask theo địa chỉ bộ nhớ `id(p)` và không tuần tự hóa `masks` trong `state_dict()` / `load_state_dict()`. Nếu tham số bị chuyển thiết bị, tái cấp phát, hoặc optimizer được khôi phục mà không gọi lại `set_masks`, `self.masks.get(id(p), ...)` âm thầm rơi về mặt nạ toàn `True`, phá vỡ việc đóng băng các đầu công suất cố định.
- `vanilla_masac.py` vẫn dùng `torch.optim.Adam` thông thường thay vì `MaskedAdamV383`, nên weight decay và trạng thái momentum vẫn làm trôi trọng số của các đầu hành động bị đóng băng.

---

### [X2-A-14] Các baseline (`vanilla.py`, `vanilla_masac.py`, `canonical_continuous.py`) thiếu che UAV chết & chiếu đĩa XY; `VanillaMATD3` dùng gradient đội chung

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-12`
- **Bug_Class**: `CODE_BUG` (thiếu che UAV chết và thiếu chiếu đĩa XY) + `RESEARCH_DESIGN` (gradient đội chung trong `VanillaMATD3`)
- **File:Line**: `uav_network/algorithms/baselines/vanilla.py`, `uav_network/algorithms/baselines/vanilla_masac.py`, `uav_network/algorithms/baselines/canonical_continuous.py`

**Nguyên nhân gốc**:
- *(CODE_BUG)* Các lớp baseline chuẩn hóa hành động XY trên hình vuông `[-1, 1]^2` mà không chiếu đĩa đơn vị (cho phép vận tốc chéo vượt ngưỡng $\sqrt{2}\times v_{\max}$ so với `HybridMATD3V344`), và không loại trừ UAV đã chết khỏi tổn thất actor/critic, làm sai lệch phép so sánh công bằng với mô hình chính.
- *(RESEARCH_DESIGN)* `VanillaMATD3` tối ưu gradient theo tổng hành động đội đồng thời thay vì tách gradient từng tác tử như MATD3 chuẩn — đây là lựa chọn thiết kế thuật toán cần ghi rõ trong giao thức thực nghiệm để tránh nhầm lẫn với lỗi triển khai.

---

### [X2-A-15] `precision.py` tăng `count["applied"] += 1` vô điều kiện và underflow `scale` về 0 làm hỏng trạng thái scaler/checkpoint

- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-13`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/core/precision.py:50, 120, 145-165`

**Trích đoạn code (V386):**
```python
# uav_network/algorithms/core/precision.py:120, 145-158
            count["applied"] += 1
...
                count["applied"] += 1
                before = scaler.get_scale()
                ...
                if scaler.get_scale() >= before:
                    ...
                    state = scaler.state_dict()
                    scaler.load_state_dict(state)
```

**Nguyên nhân gốc**:
- Nhánh không dùng FP16 scaler tăng `count["applied"] += 1` ở dòng 120 ngay cả khi gradient không hữu hạn hoặc bước tối ưu bị bỏ qua bởi cơ chế cắt/kiểm tra khác.
- Ở nhánh FP16, khi nhiều overflow liên tiếp kéo `scaler.get_scale()` tụt về `0.0` (underflow), điều kiện `scaler.get_scale() >= before` (`0.0 >= 0.0`) trở thành `True` sai lệch, ghi nhận bước bị bỏ qua thành đã áp dụng và làm hỏng checkpoint scaler.

---

### [X2-A-16] `hybrid_replay.py` cấp phát `pin_memory()` mỗi bước khi `UAV_HYBRID_PINNED_STAGING=0` và lấy mẫu có hoàn lại khác `JointTensorReplayV383`

- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-14`
- **Bug_Class**: `CODE_BUG` (cấp phát `pin_memory()` lặp mỗi bước) + `RESEARCH_DESIGN` (lấy mẫu có hoàn lại vs không hoàn lại)
- **File:Line**: `uav_network/algorithms/core/hybrid_replay.py:144, 172-177`

**Trích đoạn code (V386):**
```python
# uav_network/algorithms/core/hybrid_replay.py:144, 172-177
        indices = torch.randint(self.size, (batch_size,), generator=self.rng)
...
        rows = rows.pin_memory().to(self.hot_device, non_blocking=True)
```

**Nguyên nhân gốc**:
- *(CODE_BUG)* Khi tắt staging (`UAV_HYBRID_PINNED_STAGING=0`), dòng 177 gọi `rows.pin_memory()` trên từng mini-batch mới mỗi bước huấn luyện, gây chi phí khóa trang bộ nhớ hệ điều hành (`cudaHostAlloc`) và phân mảnh host memory liên tục.
- *(RESEARCH_DESIGN)* `HybridReplay` dùng `torch.randint` (lấy mẫu có hoàn lại), trong khi `JointTensorReplayV383` dùng cách lấy mẫu khác — cần lưu ý khi đối chiếu phương sai gradient giữa hai đường chạy.

---

### [X2-A-17] `_relaxed_destination` bị nhầm lẫn underflow FP16 thành mask và `target_actions()` dùng Gumbel ngẫu nhiên

- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-15`
- **Bug_Class**: `CODE_BUG` (underflow FP16 bị hiểu nhầm là mask) + `RESEARCH_DESIGN` (Gumbel ngẫu nhiên trong `target_actions`)
- **File:Line**: `uav_network/algorithms/matd3/learner.py:100-112, 146-169`

**Nguyên nhân gốc**:
- *(CODE_BUG)* Trong `_relaxed_destination(probs)`, các xác suất hợp lệ nhưng cực nhỏ bị làm tròn về `0.0` dưới FP16 không được phân biệt với các hành động bị cấm bởi mask, dẫn tới gán `log(0)` / loại bỏ nhầm hành động hợp lệ khỏi tập hỗ trợ Gumbel-Softmax.
- *(RESEARCH_DESIGN)* `target_actions()` áp dụng `_relaxed_destination` (ngẫu nhiên theo Gumbel) khi tính mục tiêu Bellman thay vì hành động tất định của target actor như TD3 chuẩn, làm tăng phương sai ước lượng Q-target.

---

### [X2-A-18] `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng

- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-16`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `uav_network/algorithms/configuration/schema.py:12, 130`

**Trích đoạn code (V386):**
```python
# uav_network/algorithms/configuration/schema.py:12, 130
    actor_batch_norm: bool = False
...
            if c.actor_layer_norm and c.actor_batch_norm:
```

**Nguyên nhân gốc**:
- `validate()` chỉ kiểm tra xung đột giữa `actor_layer_norm` và `actor_batch_norm`, không từ chối `actor_batch_norm=True` cho cấu hình MASAC dù kiến trúc stochastic actor của MASAC không hỗ trợ ổn định hóa BatchNorm an toàn với tính `log_prob`.

---

### [X2-A-19] `train_joint_radio_v345.py` thiếu `radio_idle_baseline_j`, khóa cứng `steps <= 1000`, replay `4096` và pha loãng công suất UAV chết

- **Severity**: `P2`
- **Reachability**: `LEGACY`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-17`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:1-300`

**Nguyên nhân gốc**:
- Script legacy V345 chưa được đồng bộ cơ chế `radio_idle_baseline_j` (nên phạt cả năng lượng nghe idle không tránh được), khóa cứng `steps <= 1000` và dung lượng replay `4096`, đồng thời chia công suất trung bình cho toàn bộ 6 UAV kể cả UAV đã chết.

---

### [X2-A-20] `train_localobs_v376.py` giữ giới hạn `steps <= 1000`, `learning_starts` kiểu legacy và thiếu checkpoint/resume

- **Severity**: `P3`
- **Reachability**: `LEGACY`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `W2-A-18`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_localobs_v376.py:1-101`

**Nguyên nhân gốc**:
- Trình chạy độc lập V376 vẫn ràng buộc schema với `learning_starts` theo đơn vị bước vector cũ thay vì `learning_starts_transitions`, giới hạn trần `steps <= 1000`, và không truyền/hỗ trợ `checkpoint_path`, `resume_path`, `stop_after_steps` như `train_one_hop_power_v365.py`.
