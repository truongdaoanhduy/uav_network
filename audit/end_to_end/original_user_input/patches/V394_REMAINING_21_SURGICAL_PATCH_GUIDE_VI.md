# Hướng Dẫn Vá Phẫu Thuật 21 Vấn Đề Tồn Đọng V394 (Mở Khóa Toàn Phần Warp CUDA & Kaggle 2×T4 FP32)

**Cơ sở thẩm định:** Báo cáo Phân xử 2+1 (`track1_adjudicated.md`, `track3_adjudicated.md`) đối chiếu trực tiếp trên mã nguồn sống `work_v394_v2`.  
**Mục tiêu:** Mở khóa chạy 100% trên GPU (`world_device='cuda:0'/'cuda:1'`), xóa bão đồng bộ Host-Device (~95–110 sync/step & đỉnh 8.192 sync khi kết thúc episode), gia cố 6 mục đúng đắn/parity Tier 2, và chốt hồ sơ đóng 11 mục Tier 3.

| Nhóm (Tier) | Số lượng | Danh sách mã ID | Hành động |
|---|---:|---|---|
| **Tier 1 (MUST-FIX Blockers)** | **4** | `D5-01`, `D5-02`, `D5-11`, `D1-03` | Vá bắt buộc trước khi chạy Kaggle 2×T4 |
| **Tier 2 (Correctness & T4 Gates)** | **6** | `D5-17`, `D5-07`, `D4-02`, `D4-08`, `D2-21`, `D5-10` | Vá mã (4 mục) + Nghiệm thu cổng T4 (2 mục MAC) |
| **Tier 3 (Deferred / Closed)** | **11** | `D1-07`, `D1-19`, `D2-18`, `D3-11`, `D3-13`, `D3-14`, `D4-06`, `D4-10`, `D5-13`, `D5-12`, `D5-23` | **Không sửa mã** (bảo vệ hợp đồng ABI/khoa học V394) |

---

## Phần 1. Tier 1 — 4 Điểm Nghẽn Bắt Buộc Phải Vá Trước Khi Chạy Kaggle 2×T4

### 1.1 `D5-01` — Mở Khóa `world_device`, Đa GPU (`cuda:0`/`cuda:1`), Replay Trên GPU & Sửa Toàn Bộ Crash Sai Thiết Bị

#### Bước 1.1a — Thêm hàm chuẩn hóa thiết bị (`scripts/gpu/one_hop_action_units_v383.py`)
```diff
+def resolve_torch_device_v395(name: str, label: str = 'device') -> torch.device:
+    if not isinstance(name, str) or not (
+        name == 'cpu' or name == 'cuda' or (name.startswith('cuda:') and name[5:].isdigit())
+    ):
+        raise ValueError(f'{label} must be cpu, cuda, or cuda:<index>, got {name!r}')
+    dev = torch.device(name)
+    if dev.type == 'cuda':
+        if not torch.cuda.is_available():
+            raise RuntimeError(f'{label}={name} requested but no CUDA GPU is available')
+        idx = torch.cuda.current_device() if dev.index is None else dev.index
+        if idx >= torch.cuda.device_count():
+            raise RuntimeError(f'{label}={name} out of range (device_count={torch.cuda.device_count()})')
+        return torch.device(f'cuda:{idx}')
+    return dev
```

#### Bước 1.1b — `scripts/gpu/train_one_hop_power_v365.py` (Dòng 48–65, 150–158, 183–186, 216–240, 301–327, 389–398, 418–420, 465–468)
```diff
@@ -48,6 +48,9 @@ def run_one_hop_cpu_v365(*, envs:int=8, steps:int=12, ...
     learner_device:str='cpu',
+    world_device:str='cpu',
+    replay_device:str|None=None,
+    strict_host_checks:bool|None=None,
 ):
@@ -150,9 +153,19 @@
-    if learner_device not in ('cpu', 'cuda:0'):
-        raise ValueError(...)
-    world = make_one_hop_world_v365(envs=envs, seed=seed, ...)
+    learner_dev = resolve_torch_device_v395(learner_device, 'learner_device')
+    world_dev = resolve_torch_device_v395(world_device, 'world_device')
+    learner_device, world_device = str(learner_dev), str(world_dev)
+    if world_dev.type == 'cuda' and not wp.is_cuda_available():
+        raise RuntimeError('CUDA world requested but Warp CUDA is not available')
+    replay_dev = (resolve_torch_device_v395(replay_device, 'replay_device')
+                  if replay_device is not None else
+                  (learner_dev if world_dev == learner_dev else torch.device('cpu')))
+    if strict_host_checks is None:
+        strict_host_checks = (world_dev.type == 'cpu')
+    world = make_one_hop_world_v365(envs=envs, seed=seed, device=world_device, ...)
@@ -183,6 +196,9 @@
-    prior_hello = torch.full((envs, 6), init_hello, dtype=torch.float32)
-    prior_data  = torch.full((envs, 6), init_data,  dtype=torch.float32)
-    replay = JointTensorReplayV383(replay_capacity, actor_obs_dim, continuous_dim=model.cont_dim)
+    prior_hello = torch.full((envs, 6), init_hello, dtype=torch.float32, device=world_dev)
+    prior_data  = torch.full((envs, 6), init_data,  dtype=torch.float32, device=world_dev)
+    prior_ack   = (torch.full((envs, 6), ack_power_w, dtype=torch.float32, device=world_dev)
+                   if ack_power_mode == 'learned' else None)
+    replay = JointTensorReplayV383(replay_capacity, actor_obs_dim,
+                                   continuous_dim=model.cont_dim, device=str(replay_dev))
@@ -239,3 +255,6 @@
-    prior_hello, prior_data = saved['prior_hello'], saved['prior_data']
+    prior_hello = saved['prior_hello'].to(device=world_dev, dtype=torch.float32)
+    prior_data  = saved['prior_data'].to(device=world_dev, dtype=torch.float32)
+    if ack_power_mode == 'learned':
+        prior_ack = saved['prior_ack'].to(device=world_dev, dtype=torch.float32)
@@ -301,27 +320,22 @@
-    chosen = action['destination'].detach().cpu().to(torch.int32).contiguous()
-    ... # xóa toàn bộ .cpu() trên executed_w, active, h, d, a
+    chosen = action['destination'].detach().to(device=world_dev, dtype=torch.int32).contiguous()
+    allowed = hop_mask_v365(world, learner_device=world_device)
+    executed_w = act.detach().to(device=world_dev, dtype=torch.float32).contiguous()
+    active = obs[..., 9].detach().to(device=world_dev) > 0.5
+    h = (torch.full((envs, 6), fixed_h, dtype=torch.float32, device=world_dev)
+         if fixed_h is not None else normalized_power_w_v365(executed_w[..., 2], strict=strict_host_checks))
+    d = (torch.full((envs, 6), fixed_d, dtype=torch.float32, device=world_dev)
+         if fixed_d is not None else normalized_power_w_v365(executed_w[..., 3], strict=strict_host_checks))
+    h = torch.where(active, h, torch.full_like(h, P_MIN))
+    d = torch.where(active, d, torch.full_like(d, P_MIN))
+    if ack_power_mode == 'learned':
+        a = torch.where(active, normalized_power_w_v365(executed_w[..., 4], strict=strict_host_checks),
+                        torch.full_like(h, P_MIN))
+        world.set_ack_power_v392(a, strict=strict_host_checks)
+    world.step_radio_power(wp.from_torch(executed_w[..., :2].contiguous()),
+                           wp.from_torch(chosen), h, d, strict=strict_host_checks)
```
*Lưu ý bổ sung trong cùng file:*
- **L216–231:** Thêm `world_device=world_device` vào `contract`.
- **L236, 257, 362:** Truyền `learner_device=learner_device` vào `hop_observation95_v365(...)`.
- **L389–398:** Giữ `joules`, `tries`, `novel`, `peer_novel` trên `world_dev` (`dtype=torch.float32`).
- **L418–420:** Truyền thẳng `executed_w` và `action['one_hot'].detach()` vào `replay.add_batch` (bỏ `.cpu()`).
- **L465–468:** Đảm bảo `done`, `h`, `d`, `a` cùng `world_dev` khi chạy `torch.where(done[:, None], ...)`.

#### Bước 1.1c — Sửa 4 lỗi crash thiết bị & metadata
1. **`scripts/gpu/one_hop_metrics_v387.py:28`:**
   ```diff
   -    mask = np.asarray(done_mask, dtype=bool)
   +    mask = (done_mask.detach().to(device='cpu', dtype=torch.bool).numpy()
   +            if isinstance(done_mask, torch.Tensor) else np.asarray(done_mask, dtype=bool))
   ```
2. **Kiểm tra khớp chính xác `cuda:0` vs `cuda:1` tại 3 file World (`scripts/gpu/data_power_world_v343.py:93-95`, `scripts/gpu/hello_telemetry_world_v339.py:38-39`, `scripts/gpu/one_hop_world_v365.py:170-171`):**
   ```diff
   -    if tensor.device.type != ('cuda' if 'cuda' in self.device else 'cpu'):
   +    expected_dev = torch.device(self.device)
   +    if expected_dev.type == 'cuda' and expected_dev.index is None:
   +        expected_dev = torch.device(f'cuda:{torch.cuda.current_device()}')
   +    if tensor.device != expected_dev:
            raise ValueError(f'Tensor device {tensor.device} must match world device {expected_dev}')
   ```
3. **`scripts/gpu/one_hop_cli_v383.py:136-173` & `scripts/gpu/v380_neighbor82_schema.py:116-118`:**
   - Gỡ `choices=('cpu','cuda:0')` khỏi `--learner-device` (L136); thêm `--world-device` (default `'cpu'`) và `--replay-device` (default `None`); thêm cả hai vào `operational` (L145).
   - Tại `v380_neighbor82_schema.py:116-118`: thay `raise ValueError('V380 trainer does not yet support a non-CPU World...')` bằng xác thực chuỗi `cpu`/`cuda`/`cuda:<digits>` và xuất `parsed['world_device'] = raw['world_device']`.
4. **`scripts/gpu/one_hop_checkpoint_v383.py:60` & `scripts/gpu/one_hop_final_metrics_v392.py:135,171`:**
   - `one_hop_checkpoint_v383.py:60`: `'cuda_rng': torch.cuda.get_rng_state_all() if (model.device.type == 'cuda' or 'cuda' in wdev) else []`.
   - `one_hop_final_metrics_v392.py:135`: `'replay_storage': f'{replay.device.type}_fp32_tensor_ring'`, và bổ sung `'world_device': world_device` ở L171.
5. **`uav_network/algorithms/core/one_hop_replay_v383.py:5-69`:**
   - Thêm `device: str = 'cpu'` vào `__init__`; cấp phát toàn bộ tensor với `device=self.device` (L15); `add_batch` chuyển `.to(device=self.device, dtype=torch.float32)` (L27); `sample` đưa `ix` lên `self.device` (L46); `state_dict` xuất `.detach().cpu().clone()` (L53); `load_state_dict` copy `.to(self.device)` (L69). *(Hoặc khuyến nghị thay trực tiếp bằng `baselines_clean/gpu_ring_replay_1m_fp32.py` tiết kiệm 2× VRAM: 2.185 GiB cho 1M bước FP32).*

---

### 1.2 `D5-02` — Xóa Bão Đồng Bộ Host-Device (~95–110 Sync/Step & Đỉnh 8.192 Sync)

1. **`scripts/gpu/one_hop_episode_metrics_v383.py:22-48` (Vá đỉnh 8.192 `.numpy()` khi `envs=1024`):**
   ```diff
   -    done = b['done'].numpy().astype(bool)
   -    for e in np.flatnonzero(done):
   -        ... # 8 lệnh .numpy() trong vòng lặp O(N_done)
   +    done_t = wp.to_torch(b['done']).bool()
   +    ret_t = state.get('_returns_t')
   +    if ret_t is None or ret_t.device != done_t.device:
   +        ret_t = torch.as_tensor(state['returns'], dtype=torch.float32, device=done_t.device)
   +    ret_t = ret_t + reward.detach().to(device=done_t.device, dtype=torch.float32)
   +    if bool(done_t.any()):
   +        idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)
   +        packed = torch.stack((
   +            idx.to(torch.int64),
   +            wp.to_torch(b['episode_id']).index_select(0, idx).to(torch.int64),
   +            wp.to_torch(b['episode_step']).index_select(0, idx).to(torch.int64),
   +            wp.to_torch(b['truth']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
   +            wp.to_torch(b['gcs_tp']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
   +            wp.to_torch(b['gcs_fp_ever']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
   +            wp.to_torch(b['termination_reason']).index_select(0, idx).to(torch.int64),
   +            wp.to_torch(b['terminated']).index_select(0, idx).to(torch.int64),
   +            wp.to_torch(b['truncated']).index_select(0, idx).to(torch.int64),
   +        ), dim=1).cpu().tolist()
   +        rets = ret_t.index_select(0, idx).cpu().tolist()
   +        ret_t.index_fill_(0, idx, 0.0)
   +    state['_returns_t'] = ret_t
   ```
2. **`scripts/gpu/train_one_hop_power_v365.py:254-256, 187-192, 373-383, 437-464`:**
   - Thay 3 lệnh `.numpy().copy()` tại L254–256 bằng on-device `.clone()` (`wp.to_torch(world.buffers['battery']).clone()`, `battery_comp`, `positions[:, :, :2]`) — xóa lỗi tải ngược CPU→GPU ở `one_hop_energy_ledger_v386.py:51,57` và `one_hop_energy_stats_v388.py:22`.
   - Thay `_counters(world)` (13 `.numpy()` ở `hello_data_experiment_v338.py:55`) + 6 khóa `previous` bằng bộ đếm tensor trên GPU (`wp.to_torch(n[k]).to(torch.int64).clone()`); cộng dồn toàn bộ scalar tổng vào `gpu_sums` 0-D, **xóa 4 lệnh `.numpy()` thừa ở L437–439, L450**, chỉ `.cpu().tolist()` **1 lần** khi log/checkpoint.
3. **Gộp hoặc tắt guard sync khi `strict_host_checks=False`:**
   - `scripts/gpu/data_power_world_v343.py:67-99` & `hello_telemetry_world_v339.py:34-36`: gộp 6 điều kiện thành 1 `torch.stack([...]).cpu().tolist()` khi `strict=True`; truyền `_skip_hello_validation=True` tại L99 (xóa 2 sync trùng lặp).
   - `one_hop_world_v365.py:166-168`, `one_hop_action_units_v383.py:8`, `one_hop_energy_ledger_v386.py:60-89`, `one_hop_energy_stats_v388.py:25,39`, `one_hop_replay_v383.py:29`: thêm `strict: bool = True` (mặc định `False` trên CUDA hot-loop).
4. **`uav_network/algorithms/baselines/hybrid_matd3_v344.py:105-282`:**
   - Thêm `strict_checks: bool = (device.type == 'cpu')`.
   - `_as_obs` (L107–115): vector hóa kiểm tra đường chéo `torch.diagonal(mask[:, :, 1:N+1], dim1=1, dim2=2)` (8 sync → 0/1 sync).
   - `_validated` (L201–228): gộp 12 điều kiện thành 1 cờ khi `strict_checks=True`.
   - `update` (L257–282): đổi `error_if_nonfinite=self.strict_checks` tại L266 (bỏ 6 sync/update); tích lũy `critic_loss_acc` 0-D trên GPU (bỏ `float(loss.detach())` ở L268); tính trước `active_agents = (o[:, :, 9] > 0.5).any(dim=0).cpu().tolist()` ở L274 (6 sync → 1 sync).

---

### 1.3 `D5-11` — Đóng Băng 4 Biến Môi Trường `os.environ` Tại `__init__` & Ghi Vào Hợp Đồng Checkpoint

1. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:145-155, 306-330`:**
   - Tạo `_resolve_motion_ablation_v80(zhang_force_action: bool) -> dict` đọc 4 biến `UAV_V215_DISK_MODE`, `UAV_V215_DISK_PENALTY_WEIGHT`, `UAV_V215_DISK_PENALTY_SQUARED`, `UAV_V218_ACCEL_MODE` **1 lần duy nhất** trong `WarpParallelMissionV80.__init__` và lưu `self._motion_ablation_v80`.
   - Xóa toàn bộ 4 lệnh `os.environ.get(...)` trong `step()` (L306–330), đọc từ `self._motion_ablation_v80`.
2. **`scripts/gpu/data_power_world_v343.py:27-53, 71`:** Xóa 4 lệnh `os.environ.get(...)` trùng lặp trong `_preflight_v80_motion_flags()`, kiểm tra `hasattr(self, '_motion_ablation_v80')`.
3. **`scripts/gpu/effective_runtime_manifest_v378.py:77-80` & `train_one_hop_power_v365.py:216-231`:** Đọc từ `dict(world._motion_ablation_v80['env_snapshot'])` thay vì `os.environ.get` cuối run, và đưa vào `training_contract(...)`.
4. **`uav_network/algorithms/matd3/learner.py:260, 329, 333, 413`:** Cache `self._fast_training = os.environ.get("UAV_FAST_TRAINING", "false").lower() in ("1", "true")` một lần trong `__init__`.

---

### 1.4 `D1-03` — Mở Khóa Opt-In Cho V330 Moving PHY Trên CUDA (`mission_v80.py:120-123`)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -118,6 +118,7 @@ class GPUWorldV80Params:
+    allow_unverified_cuda_v330: bool = False
@@ -122,2 +123,2 @@
-        if self.source_dynamic_phy_v330 and self.device != "cpu":
-            raise ValueError("V330 moving PHY is not yet verified on CUDA")
+        if self.source_dynamic_phy_v330 and self.device != "cpu" and not self.allow_unverified_cuda_v330:
+            raise ValueError("V330 moving PHY requires allow_unverified_cuda_v330=True until CUDA parity passes")
```
*(Ghi chú: Neighbor82 không dùng `source_dynamic_phy_v330`, nên không chịu ảnh hưởng vòng lặp 100 slice tại L238.)*

---

## Phần 2. Tier 2 — 6 Mục Đúng Đắn / Parity & Cổng Nghiệm Thu Trên Kaggle 2×T4

### 2.1 `D5-17` — Vá Thứ Tự Khởi Tạo `ack_power_control_v392` & Bất Biến Dự Phòng Năng Lượng ACK Mode-2

1. **`scripts/gpu/one_hop_world_v365.py:148-153` (Lỗi thứ tự khởi tạo — phải gán cờ TRƯỚC `super()`):**
   ```diff
    def _configure_before_initial_reset(self) -> None:
   +    if self._learned_ack_power_v392:
   +        self.network.dims.ack_power_control_v392 = 1
        super()._configure_before_initial_reset()
        params = self.params
   -    if self._learned_ack_power_v392:
   -        self.network.dims.ack_power_control_v392 = 1
   ```
2. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:201-203`:**
   - Đổi `ack_streams = min(max(0, self.network.radio_n - 1), SOURCE_PHY_ACK_CAP)` thành `ack_streams = SOURCE_PHY_ACK_CAP` vô điều kiện để giữ chặt cận trên đại số $E_{\text{radio}} \le dt \cdot \max(P_{\text{rx}}, (1 + N_{\text{ack}}) P_{\text{tx,max}})$.
3. **`research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:10, 28-31, 116-119`:**
   - Import `SOURCE_PHY_ACK_CAP` từ `zhang_xue.gpu.state_v67` (L10) và thêm kiểm tra tràn trong `validate_radio_energy_v383` & `debit_actual_radio_v383`:
   ```python
   if dims.route_mode == 2:
       if float(ack_us) > float(SOURCE_PHY_ACK_CAP) * dt_s * 1.e6 + float(SOURCE_PHY_ACK_CAP):
           net.overflow[e] = wp.uint8(1)
           return
   ```

### 2.2 `D5-07` — Đồng Nhất Xử Lý `zhang_max` Trong `_fuse_uq88_v364` (`mission_v79_fusion_v395.py:42-52`)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py
@@ -46,4 +46,11 @@
             weight = wp.exp(-eta * age) * (1.0 / 256.0)
-            p += float(net.ledger_pos[e, receiver, org, cid]) * weight
-            n += float(net.ledger_neg[e, receiver, org, cid]) * weight
+            plus = float(net.ledger_pos[e, receiver, org, cid]) * weight
+            minus = float(net.ledger_neg[e, receiver, org, cid]) * weight
+            if zhang_max != 0:
+                p = wp.max(p, plus)
+                n = wp.max(n, minus)
+            else:
+                p += plus
+                n += minus
         return _ds_v79(p, n, logmf, logme)
```

### 2.3 `D4-02` & `D4-08` — Cổng Kiểm Chứng Parity 6-Barrier MAC & 1 µs Direct-ACK Poll

- **Mã nguồn lõi đã hoàn chỉnh** (`event_phases_v395.py:28-218`, `events_v67.py:234-247`, `event_queue_v383.py:363-366`), không cần viết lại kernel MAC.
- **Nghiệm thu bắt buộc trên T4 thật:** Chạy `audit_v2/deliverables/patches/kaggle_2xt4_parity_gate.py --device cuda:0` để xác nhận `GATE_C_D4_02_MAC` (parity `event_count`, `stats_retry`, `tx_airtime`, `battery`, `overflow == 0`) và `GATE_C_D4_08_ACK_POLL` (parity `source_listen_poll_due`, `source_direct_ack_phy_ok`, `overflow == 0`).

### 2.4 `D2-21` — Tham Số Hóa `device` Cho `scripts/gpu/peer_ds_evidence_v340.py` (Dòng 59–122)

```diff
-def run_peer_then_mule_v340(..., seed:int=44):
+def run_peer_then_mule_v340(..., seed:int=44, device:str='cpu'):
     # L67, L68, L69, L71, L84: thay 'cpu' cứng bằng device=device
     # L89: thêm 'device': device vào dict báo cáo
     # L110 (main): thêm parser.add_argument('--device', default='cpu')
```

### 2.5 `D5-10` — Bọc Guard `if HAS_WARP:` Cho Các Module Active & Core Kernels

- **`scripts/gpu/one_hop_world_v365.py:24, 32-136`** và **`scripts/gpu/gcs_information_gain_v387.py:4-59`**: thay `import warp as wp` bằng `from zhang_xue.gpu.state_v67 import HAS_WARP, wp, ...` và bọc toàn bộ `@wp.func` / `@wp.kernel` trong khối `if HAS_WARP:`.
- Áp dụng tương tự cho 3 file kernel lõi: `research/zhang_xue/src/zhang_xue/gpu/kernels/{events.py, injection.py, reset.py}`.

---

## Phần 3. Tier 3 — Bảng Đóng Hồ Sơ 11 Mục Hoãn Theo Hợp Đồng V394 Hoặc Đã Đóng / Bác Bỏ

| # | Mã ID | Trạng thái thẩm định 2+1 | Lý do giữ nguyên (Không chỉnh sửa mã) |
|---|---|---|---|
| 1 | **D1-07** | `CONSENSUS_CONFIRMED` (Hoãn) | Khóa hợp đồng `dt_s == 1.0` (`mission_v80.py:138-139`); thay đổi phá vỡ toàn bộ MAC/sensing/energy V394. |
| 2 | **D1-19** | `CONSENSUS_CONFIRMED` (Hoãn) | `zhang_omega3`/`zhang_omega4` đã tham số hóa; hằng số lực đẩy Zeng là hằng số vật lý chuẩn của benchmark V394. |
| 3 | **D2-18** | `CONSENSUS_CONFIRMED` (Hoãn) | Giới hạn bitfield 19-bit (`524.288` episode) vượt xa quy mô V394; đổi mã hóa phá vỡ khả năng tái lập RNG. |
| 4 | **D3-11** | `CONSENSUS_CONFIRMED` (Hoãn) | `communication/channel.py` là bản tham chiếu NumPy CPU cũ, không nằm trên đường chạy Warp GPU. |
| 5 | **D3-13** | `CONSENSUS_CONFIRMED` (Hoãn) | 4 kernel năng lượng cũ (`radio_listen_v345`, `ack_power_v373`, `hello_power_v337`, `data_power_v343`) không được gọi trong production (đã thay bằng `radio_energy_v383.py`). |
| 6 | **D3-14** | `CONSENSUS_CONFIRMED` (Hoãn) | Khóa cấu trúc 6 UAV / 7 radio cố định; mở rộng `n_uav` phá vỡ shape Actor/Critic và checkpoint ABI. |
| 7 | **D4-06** | `CONSENSUS_CONFIRMED` (Hoãn) | Nhánh DSDV relay (`route_mode == 2`, `routing_profile == 'dsdv'`) là legacy; production V394 dùng `neighbor82`. |
| 8 | **D4-10** | `CONSENSUS_CONFIRMED` (Hoãn) | Cùng phạm vi khóa ABI 6 UAV / 7 radio như `D3-14` và `D5-13`. |
| 9 | **D5-13** | `CONSENSUS_CONFIRMED` (Hoãn) | Hằng số bản đồ `1000 m`, lưới `20×20`, `6` UAV, `7` radio cố định theo đặc tả thí nghiệm V394. |
| 10 | **D5-12** | `CONSENSUS_CONFIRMED` (**Đóng**) | `NOT_REPRODUCED`: xác minh `zhang_no_shield_v284.py:72-131` không có mã lực đẩy FP32 chết, gọi thẳng `_zeng_accel_power_w_v393`. |
| 11 | **D5-23** | `CONSENSUS_CONFIRMED` (**Đóng**) | `REJECTED_CONFLICT`: xác minh `metrics_v313.py:76-78` cố ý chỉ ném ngoại lệ FIFO control cho `dsdv`, còn `neighbor82` ghi nhận qua `all_at_stop_control_fifo_lost`. |

---

## Phần 4. Quy Trình Kiểm Chứng & Khởi Chạy Trên Kaggle 2×T4

1. **Áp dụng vá theo thứ tự:** Tier 1 (`D5-01` → `D5-11` → `D1-03` → `D5-02`) → Tier 2 (`D5-17` → `D5-07` → `D2-21` → `D5-10`).
2. **Chạy cổng nghiệm thu phần cứng, VRAM FP32 1M & Parity Warp CPU-vs-CUDA:**
   ```bash
   python3 audit_v2/deliverables/patches/kaggle_2xt4_parity_gate.py \
       --device cuda:0 --expected-gpus 2 --json-out parity_gate_report.json
   ```
3. **Chạy huấn luyện song song 2×T4 Mode A (2 seed độc lập, 0 B/step PCIe sync, strict FP32):**
   ```bash
   python3 audit_v2/deliverables/baselines_clean/fast_train_eval_2xt4.py \
       --algo matd3 --share-param --mode dual_seed \
       --num-envs 1024 --replay-steps-per-env 977 --batch-size 2048 --utd 2 \
       --eval-envs 256 --eval-interval 50 --compile --use-warp-world
   ```
4. **Hoặc chạy Mode B (GPU 0 train + GPU 1 non-blocking vectorized eval):**
   ```bash
   python3 audit_v2/deliverables/baselines_clean/fast_train_eval_2xt4.py \
       --algo masac --independent-param --mode train_plus_async_eval \
       --num-envs 1024 --replay-steps-per-env 977 --batch-size 2048 --utd 2 \
       --eval-envs 256 --eval-interval 50 --compile --use-warp-world
   ```
