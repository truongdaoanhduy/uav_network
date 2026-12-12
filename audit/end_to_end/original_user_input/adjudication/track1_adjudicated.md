# Báo Cáo Thẩm Định & Kế Hoạch Vá Phẫu Thuật Track 1 (Adjudicated 2+1) — 21 Vấn Đề Tồn Đọng & Mở Khóa Toàn Phần Warp CUDA (V394 `work_v394_v2`)

**Vai trò:** Agent 1C — Adjudicator & Root-Cause Verifier (Track 1)  
**Cơ sở đối chiếu (Giao thức 2+1):**
- Discovery 1A: `/working_dir/c_1576c711e877ab7e/audit_v2/discovery/track1_A.md`
- Discovery 1B: `/working_dir/c_1576c711e877ab7e/audit_v2/discovery/track1_B.md`
- Mã nguồn xác minh trực tiếp (Live Code): `/working_dir/c_1576c711e877ab7e/work_v394_v2/`
- Hạ tầng mục tiêu: Kaggle 2×T4 GPUs (`cuda:0`, `cuda:1`) / Vast.ai CUDA — Huấn luyện MARL Neighbor82 One-Hop (`scripts/gpu/train_one_hop_power_v365.py`)

**Quy ước nhãn thẩm định 2+1:**
- `CONSENSUS_CONFIRMED`: Cả Agent 1A và 1B đều đồng thuận phát hiện và phân loại.
- `ADJUDICATOR_CONFIRMED`: Chỉ 1A hoặc chỉ 1B báo cáo (hoặc có bất đồng phân loại giữa 1A và 1B), đã được Agent 1C đọc trực tiếp mã nguồn sống và xác nhận có bằng chứng `file:line`.
- `REJECTED_FALSE_POSITIVE`: Phát hiện đơn lẻ không tái hiện được trong mã nguồn sống. *(Ghi chú: Toàn bộ các phát hiện đơn lẻ kỹ thuật của 1A và 1B đều tái hiện được trong mã nguồn sống; không có false positive kỹ thuật nào bị bác bỏ, chỉ có 3 mục bất đồng phân loại mức độ ưu tiên `D5-07`, `D2-21`, `D5-10` đã được phân xử dứt điểm dưới đây.)*

---

## 1. Bảng Đối Chiếu & Phân Xử Toàn Bộ 21 Mục (1A vs 1B vs 1C Live Proof)

| # | Mã ID | Trạng thái cũ | 1A | 1B | Phán quyết 2+1 (1C) | Nhóm (Tier) | Bằng chứng Live Code & Lý do phân xử |
|---|---|---|---|---|---|---|---|
| 1 | **D5-01** | `PARTIAL_CPU_PASS` | MUST-FIX (P0) | Cat 1 (P0) | `CONSENSUS_CONFIRMED` (+6 sub-findings `ADJUDICATOR_CONFIRMED`) | **Tier 1** | Cả 1A & 1B đồng thuận khóa CPU ở `train_one_hop_power_v365.py:48-65,158,183-185,301-327`, `v380_neighbor82_schema.py:116-117`, `one_hop_cli_v383.py:136,145,171`, `one_hop_replay_v383.py:15,27`. **1C xác nhận thêm 5 lỗi crash từ 1A** (`cuda:1` bị chặn L150-153; crash thiết bị ở `L390,396,398,465-468`; `one_hop_metrics_v387.py:28` gọi `np.asarray(done_mask)` crash CUDA tensor; kiểm tra `.device.type` bỏ sót index `cuda:0` vs `cuda:1` ở `data_power_world_v343.py:93-95`, `hello_telemetry_world_v339.py:38-39`, `one_hop_world_v365.py:170-171`; `one_hop_checkpoint_v383.py:60,88-89` thiếu `cuda_rng` khi chỉ World trên CUDA và resume `prior_*` về CPU) **và 1 lỗi từ 1B** (`one_hop_final_metrics_v392.py:67-72,135` hardcode `'cpu_fp32_tensor_ring'`). |
| 2 | **D5-02** | `PARTIAL_CPU_PASS` | MUST-FIX (P0) | Cat 1 (P0) | `CONSENSUS_CONFIRMED` (+4 sub-findings `ADJUDICATOR_CONFIRMED`) | **Tier 1** | Cả 1A & 1B đồng thuận bão đồng bộ ~95–110 sync/step + vòng lặp thảm họa `8 * N_done` lần gọi `.numpy()` trong `one_hop_episode_metrics_v383.py:22-33` (lên tới 8.192 stall ở `envs=1024`). **1C xác nhận thêm 4 phát hiện đơn lẻ của 1B:** `one_hop_energy_ledger_v386.py:51,57` & `one_hop_energy_stats_v388.py:22` tải ngược mảng NumPy từ CPU lên lại GPU mỗi bước; `one_hop_action_units_v383.py:8` gây 2 sync/lần gọi; `train_one_hop_power_v365.py:346-350,419` (3 sync learned ACK + `.cpu()` one_hot); `hybrid_matd3_v344.py:266` (`clip_grad_norm_(..., error_if_nonfinite=True)` gây 6 sync/update). |
| 3 | **D5-11** | `PARTIAL_CPU_PASS` | MUST-FIX (P1) | Cat 1 (P1) | `CONSENSUS_CONFIRMED` (+1 sub-finding `ADJUDICATOR_CONFIRMED`) | **Tier 1** | Cả 1A & 1B đồng thuận 8 lần đọc `os.environ.get()` mỗi step (`mission_v80.py:306-324` + bản sao trùng lặp ở `data_power_world_v343.py:34-37`) và đọc muộn cuối run ở `effective_runtime_manifest_v378.py:77-80`. **1C xác nhận thêm từ 1B:** `uav_network/algorithms/matd3/learner.py:260,329,333,413` đọc `UAV_FAST_TRAINING` 4 lần/update (cache luôn ở `__init__`). |
| 4 | **D1-03** | `DEFERRED_GPU` | MUST-FIX (P1) | Cat 1 (P1) | `CONSENSUS_CONFIRMED` (+1 sub-finding `ADJUDICATOR_CONFIRMED`) | **Tier 1** | Cả 1A & 1B đồng thuận `mission_v80.py:122-123` chặn CUDA cho V330 moving PHY dù các kernel trong `phy_motion_v330.py` không có race (ghi rời rạc theo `(e,u)`/`(e,tx,rx)`). Neighbor82 không dùng V330 nên không chặn train chính; mở khóa qua cờ opt-in `allow_unverified_cuda_v330` chờ cổng kiểm chứng T4. **1C xác nhận từ 1B:** `source_workload_v330.py:100-101,117` là benchmark 1-env DSDV (giữ nguyên) và `mission_v80.py:238` chạy vòng lặp 100 slice (500 kernel launch/step, chỉ ở V330). |
| 5 | **D5-17** | `PARTIAL_CPU_PASS` | MUST-FIX (P1) | Cat 2 | `CONSENSUS_CONFIRMED` (+2 sub-findings `ADJUDICATOR_CONFIRMED`) | **Tier 2** | Cả 1A & 1B đều yêu cầu gia cố cận trên dự phòng năng lượng ACK Mode-2 + test đối kháng. **1C xác nhận lỗi thứ tự khởi tạo nghiêm trọng từ 1A:** `one_hop_world_v365.py:148-153` gọi `super()._configure_before_initial_reset()` **trước khi** gán `self.network.dims.ack_power_control_v392 = 1`, khiến `mission_v80.py:196` đọc giá trị `0`! Đồng thời **xác nhận từ 1A** `mission_v80.py:201` nên dùng `SOURCE_PHY_ACK_CAP` vô điều kiện, và **xác nhận từ 1B** `radio_energy_v383.py:28-31` thiếu kiểm tra bất biến `ack_us <= ack_streams * dt_s * 1e6`. |
| 6 | **D5-07** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 2 | `ADJUDICATOR_CONFIRMED` (**Bất đồng → Nâng lên Tier 2**) | **Tier 2** | **1B đúng, 1A bỏ sót.** Kiểm tra live code tại `mission_v79_fusion_v395.py:42-52` cho thấy nhánh `static_raw_count == 0` **bỏ qua tham số `zhang_max`** (luôn cộng `p += ...; n += ...`), mâu thuẫn trực tiếp với `_compute_zhang_reward_v288` (`mission_v288.py:79-84`, nhánh `enforce_c3 == 0`) có áp dụng `wp.max` khi `zhang_max != 0`. Cần vá 6 dòng + ma trận kiểm thử không nhân đôi suy giảm `exp(-eta*age)`. |
| 7 | **D4-02** | `PARTIAL_CPU_PASS` | MUST-FIX (Gate) | Cat 2 (Gate) | `CONSENSUS_CONFIRMED` | **Tier 2** | Cả 1A & 1B xác nhận 6-barrier (`events_v67.py:234-247`, `event_phases_v395.py:28-218`) đã được cài đặt hoàn chỉnh và chạy 1 luồng/env (không race chéo radio). Chỉ cần cổng kiểm chứng hoán vị ID radio & parity CPU-vs-CUDA trên T4 thật. |
| 8 | **D4-08** | `PARTIAL_CPU_PASS` | MUST-FIX (Gate) | Cat 2 (Gate) | `CONSENSUS_CONFIRMED` | **Tier 2** | Cả 1A & 1B xác nhận cơ chế lịch `source_listen_poll_due = now + 1` (`event_queue_v383.py:363-366`) đã được cài đặt. Cần kịch bản đối kháng va chạm đồng thời main-TX & nhiều sidecar ACK cùng micro-giây trên T4 CUDA. |
| 9 | **D2-21** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 1 | `ADJUDICATOR_CONFIRMED` (**Bất đồng → Xếp Tier 2**) | **Tier 2** | Kiểm tra live code tại `scripts/gpu/peer_ds_evidence_v340.py:66-84` xác nhận hardcode `device='cpu'` 4 chỗ. **Phân xử 1C:** 1A đúng là file này không được `train_one_hop_power_v365.py` gọi (nên không phải Tier 1 blocker), nhưng 1B đúng là chỉ cần vá 5 dòng thêm tham số `device: str = 'cpu'` để chạy parity test peer-then-mule trên GPU. Xếp Tier 2. |
| 10 | **D5-10** | `DEFERRED` | OPTIONAL | Cat 2 | `ADJUDICATOR_CONFIRMED` (**Bất đồng → Xếp Tier 2**) | **Tier 2** | Kiểm tra live code tại `one_hop_world_v365.py:24,32,63,76,105` và `gcs_information_gain_v387.py:4,7,16,24,47` xác nhận thiếu `if HAS_WARP:` (dùng `import warp as wp` trực tiếp). **Phân xử 1C:** Không chặn train Kaggle T4 (vì luôn có `warp-lang`), nhưng dễ gây lỗi import trên CI/tooling không có Warp. Xếp Tier 2 (vá sạch 5 file chính). |
| 11 | **D1-07** | `DEFERRED_FIXED_DT` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Khóa hợp đồng `dt_s == 1.0` tại `mission_v80.py:138-139`. Đổi `dt_s` phá vỡ toàn bộ MAC/sensing/energy V394. |
| 12 | **D1-19** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | `zhang_omega3`/`zhang_omega4` đã tham số hóa; hằng số lực đẩy Zeng là hằng số vật lý cố định của benchmark V394. |
| 13 | **D2-18** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Mask bitfield & RNG per-cell đã sửa; giới hạn 19-bit (`524.288` episode) vượt xa quy mô run V394. Đổi mã hóa phá vỡ tái lập RNG (chỉ kiểm tra CRN parity trong cổng T4). |
| 14 | **D3-11** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | `communication/channel.py` là bản tham chiếu NumPy CPU cũ, không nằm trên đường chạy Warp GPU. |
| 15 | **D3-13** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | 4 kernel năng lượng cũ (`radio_listen_v345`, `ack_power_v373`, `hello_power_v337`, `data_power_v343`) không được gọi trong production (đã thay bằng `radio_energy_v383.py`). |
| 16 | **D3-14** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Khóa cấu trúc 6-UAV / 7-radio cố định trong V394; mở rộng `n_uav` phá vỡ shape Actor/Critic và checkpoint ABI. |
| 17 | **D4-06** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | DSDV relay (`route_mode == 2`, `routing_profile == 'dsdv'`) là nhánh legacy; production V394 dùng `neighbor82`. |
| 18 | **D4-10** | `PARTIAL_CPU_PASS` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Cùng phạm vi khóa ABI 6-UAV / 7-radio như `D3-14` và `D5-13`. Ngoài phạm vi V394. |
| 19 | **D5-13** | `DEFERRED` | OPTIONAL | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Hằng số bản đồ `1000m`, lưới `20×20`, `6` UAV, `7` radio cố định theo đặc tả thí nghiệm V394. |
| 20 | **D5-12** | `NOT_REPRODUCED` | CLOSED | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Đã xác minh trực tiếp tại `zhang_no_shield_v284.py:72-131`: không tồn tại mã lực đẩy FP32 chết; gọi thẳng `_zeng_accel_power_w_v393`. **Đóng vĩnh viễn.** |
| 21 | **D5-23** | `REJECTED_CONFLICT` | CLOSED | Cat 3 | `CONSENSUS_CONFIRMED` | **Tier 3** | Đã xác minh trực tiếp tại `metrics_v313.py:76-78`: cố ý chỉ ném ngoại lệ FIFO control cho `dsdv`, còn `neighbor82` ghi nhận qua chỉ số `all_at_stop_control_fifo_lost`. **Giữ nguyên bác bỏ.** |

**Tổng kết phân bổ 21 vấn đề:**
- **Tier 1 (MUST-FIX CUDA/GPU & Zero-Sync Blockers):** **4 mục** (`D5-01`, `D5-02`, `D5-11`, `D1-03`)
- **Tier 2 (Correctness / Parity Fixes & T4 Verification Gates):** **6 mục** (`D5-17`, `D5-07`, `D4-02`, `D4-08`, `D2-21`, `D5-10`)
- **Tier 3 (Scope-Deferred / Rejected / Not Reproduced):** **11 mục** (9 mục hoãn theo hợp đồng V394 + 2 mục đóng/bác bỏ `D5-12`, `D5-23`)

---

## 2. Tier 1 — Kế Hoạch Vá Phẫu Thuật Các Điểm Nghẽn CUDA/GPU & Zero-Sync (Bắt Buộc Trước Khi Chạy Kaggle 2×T4)

### 2.1 `D5-01` — Mở Khóa `world_device` + Đa GPU (`cuda:0`/`cuda:1`) + Device-Resident Replay + Sửa Toàn Bộ Crash Sai Thiết Bị

#### Công thức vá từng tệp theo đúng dòng (Exact Line-Level Patch Recipes)

1. **Tạo hàm tiện ích chuẩn hóa thiết bị (dùng chung trong `scripts/gpu/one_hop_action_units_v383.py` hoặc đầu `train_one_hop_power_v365.py`):**
   ```python
   def resolve_torch_device_v395(name: str, label: str = 'device') -> torch.device:
       if not isinstance(name, str) or not (
           name == 'cpu' or name == 'cuda' or (name.startswith('cuda:') and name[5:].isdigit())
       ):
           raise ValueError(f'{label} must be cpu, cuda, or cuda:<index>, got {name!r}')
       dev = torch.device(name)
       if dev.type == 'cuda':
           if not torch.cuda.is_available():
               raise RuntimeError(f'{label}={name} requested but no CUDA GPU is available')
           idx = torch.cuda.current_device() if dev.index is None else dev.index
           if idx >= torch.cuda.device_count():
               raise RuntimeError(f'{label}={name} out of range (device_count={torch.cuda.device_count()})')
           return torch.device(f'cuda:{idx}')
       return dev
   ```

2. **`scripts/gpu/train_one_hop_power_v365.py`**:
   - **Dòng 48–65 (`run_one_hop_cpu_v365`):** Thêm tham số `world_device: str = 'cpu'`, `replay_device: str | None = None`, `strict_host_checks: bool | None = None`.
   - **Dòng 150–153:** Thay khối chỉ cho phép `('cpu', 'cuda:0')` bằng:
     ```python
     learner_dev = resolve_torch_device_v395(learner_device, 'learner_device')
     world_dev = resolve_torch_device_v395(world_device, 'world_device')
     learner_device = str(learner_dev)
     world_device = str(world_dev)
     if world_dev.type == 'cuda' and not wp.is_cuda_available():
         raise RuntimeError('CUDA world requested but Warp CUDA is not available')
     replay_dev = (resolve_torch_device_v395(replay_device, 'replay_device')
                   if replay_device is not None else
                   (learner_dev if world_dev == learner_dev else torch.device('cpu')))
     if strict_host_checks is None:
         strict_host_checks = (world_dev.type == 'cpu')
     ```
   - **Dòng 158 (`make_one_hop_world_v365`):** Truyền thêm `device=world_device`.
   - **Dòng 183–186:** Cấp phát trên đúng thiết bị:
     ```python
     prior_hello = torch.full((envs, 6), init_hello, dtype=torch.float32, device=world_dev)
     prior_data = torch.full((envs, 6), init_data, dtype=torch.float32, device=world_dev)
     prior_ack = (torch.full((envs, 6), ack_power_w, dtype=torch.float32, device=world_dev)
                  if ack_power_mode == 'learned' else None)
     replay = JointTensorReplayV383(replay_capacity, actor_obs_dim,
                                    continuous_dim=model.cont_dim, device=str(replay_dev))
     ```
   - **Dòng 216–231 (`contract`):** Bổ sung `world_device=world_device` (và `motion_ablation_env=world._motion_ablation_v80['env_snapshot']` từ `D5-11`).
   - **Dòng 236, 257, 362 (`hop_observation95_v365`):** Truyền `learner_device=learner_device` để tránh copy qua CPU khi `world_dev == learner_dev`.
   - **Dòng 239–240 (resume):** Chuyển các tensor phục hồi lên `world_dev`:
     ```python
     prior_hello = saved['prior_hello'].to(device=world_dev, dtype=torch.float32)
     prior_data = saved['prior_data'].to(device=world_dev, dtype=torch.float32)
     if ack_power_mode == 'learned':
         prior_ack = saved['prior_ack'].to(device=world_dev, dtype=torch.float32)
     ```
   - **Dòng 301–327 (xóa toàn bộ hardcode CPU trước `step_radio_power`):**
     ```python
     chosen = action['destination'].detach().to(device=world_dev, dtype=torch.int32).contiguous()
     allowed = hop_mask_v365(world, learner_device=world_device)
     executed_w = act.detach().to(device=world_dev, dtype=torch.float32).contiguous()
     active = obs[..., 9].detach().to(device=world_dev) > 0.5
     h = (torch.full((envs, 6), fixed_h, dtype=torch.float32, device=world_dev)
          if fixed_h is not None else normalized_power_w_v365(executed_w[..., 2], strict=strict_host_checks))
     d = (torch.full((envs, 6), fixed_d, dtype=torch.float32, device=world_dev)
          if fixed_d is not None else normalized_power_w_v365(executed_w[..., 3], strict=strict_host_checks))
     h = torch.where(active, h, torch.full_like(h, P_MIN))
     d = torch.where(active, d, torch.full_like(d, P_MIN))
     if ack_power_mode == 'learned':
         a = normalized_power_w_v365(executed_w[..., 4], strict=strict_host_checks)
         a = torch.where(active, a, torch.full_like(a, P_MIN))
         world.set_ack_power_v392(a, strict=strict_host_checks)
     world.step_radio_power(wp.from_torch(executed_w[..., :2].contiguous()),
                            wp.from_torch(chosen), h, d, strict=strict_host_checks)
     ```
   - **Dòng 389–398 (`compose_information_reward_v393`):** Đảm bảo `joules`, `tries`, `novel`, `peer_novel` đều nằm trên `world_dev` (`device=world_dev, dtype=torch.float32`) để không crash `RuntimeError: Expected all tensors to be on the same device`.
   - **Dòng 418–420 (`replay.add_batch`):** Truyền thẳng `executed_w` và `action['one_hot'].detach()` (không ép `.cpu()`).
   - **Dòng 465–468:** Đảm bảo `done`, `h`, `d`, `a` đều nằm trên `world_dev` khi chạy `torch.where(done[:, None], ...)`.

3. **`scripts/gpu/one_hop_metrics_v387.py` (Dòng 28):**
   - Sửa `mask = np.asarray(done_mask, dtype=bool)` thành:
     ```python
     if isinstance(done_mask, torch.Tensor):
         mask = done_mask.detach().to(device='cpu', dtype=torch.bool).numpy()
     else:
         mask = np.asarray(done_mask, dtype=bool)
     ```

4. **Sửa kiểm tra khớp chính xác chỉ số GPU (`cuda:0` vs `cuda:1`) ở 3 file World:**
   - **`scripts/gpu/data_power_world_v343.py:93-95`**
   - **`scripts/gpu/hello_telemetry_world_v339.py:38-39`**
   - **`scripts/gpu/one_hop_world_v365.py:170-171`**
   - Thay `device.type != ('cuda' if 'cuda' in self.device else 'cpu')` bằng so sánh chính xác `torch.device`:
     ```python
     expected_dev = torch.device(self.device)
     if expected_dev.type == 'cuda' and expected_dev.index is None:
         expected_dev = torch.device(f'cuda:{torch.cuda.current_device()}')
     if tensor.device != expected_dev:
         raise ValueError(f'... must match world device {expected_dev}, got {tensor.device}')
     ```

5. **`scripts/gpu/one_hop_cli_v383.py` (Dòng 136–173) & `scripts/gpu/v380_neighbor82_schema.py` (Dòng 116–118):**
   - Trong `one_hop_cli_v383.py`:
     - Bỏ `choices=('cpu','cuda:0')` ở `--learner-device` (L136), chấp nhận mọi chuỗi `cpu`/`cuda`/`cuda:<idx>` (xác thực qua `resolve_torch_device_v395`).
     - Thêm `--world-device` (default `'cpu'`) và `--replay-device` (default `None`).
     - Bổ sung `'world_device'`, `'replay_device'` vào tập `operational` (L145) và truyền `config['world_device'] = a.world_device` (chỉ ghi đè nếu truyền tường minh trên CLI, hoặc giữ giá trị từ JSON config).
   - Trong `v380_neighbor82_schema.py:116-118`:
     - Thay lệnh `raise ValueError('V380 trainer does not yet support a non-CPU World...')` bằng xác thực định dạng `cpu` / `cuda` / `cuda:<digits>` và xuất `parsed['world_device'] = raw['world_device']` khi có mặt.

6. **`scripts/gpu/one_hop_checkpoint_v383.py` (Dòng 60) & `scripts/gpu/one_hop_final_metrics_v392.py` (Dòng 67–72, 135, 171):**
   - `one_hop_checkpoint_v383.py:60`: Đổi thành `'cuda_rng': torch.cuda.get_rng_state_all() if (model.device.type == 'cuda' or 'cuda' in wdev) else []`.
   - `one_hop_final_metrics_v392.py:135`: Đổi `'replay_storage': 'cpu_fp32_tensor_ring'` thành `'replay_storage': f'{replay.device.type}_fp32_tensor_ring'`, và bổ sung `'world_device': world_device` vào `effective_config['run_settings']` (L171).

7. **`uav_network/algorithms/core/one_hop_replay_v383.py` (Dòng 5–69):**
   - Thêm `device: str = 'cpu'` vào `JointTensorReplayV383.__init__`:
     - L15: `self.device = torch.device(device)` và `self.data = {k: torch.empty((capacity, *v), dtype=torch.float32, device=self.device) for k, v in shapes.items()}`.
     - L27 (`add_batch`): `.to(device=self.device, dtype=torch.float32)` (zero-copy khi cùng GPU).
     - L46 (`sample`): `ix = torch.as_tensor(rng.choice(self.size, size=batch_size, replace=False), dtype=torch.long, device=self.device)`.
     - L53 (`state_dict`): `v[:self.size].detach().cpu().clone()` để checkpoint luôn portable giữa CPU/CUDA.
     - L69 (`load_state_dict`): `self.data[k][:size].copy_(v.to(self.device))`.
   - *Ước tính VRAM trên Kaggle T4 (16 GB):* `capacity=500_000`, `obs_dim=90` chỉ tốn ~`2.31 GB` FP32, còn dư >13 GB cho Warp + MATD3.

---

### 2.2 `D5-02` — Xóa Bão Đồng Bộ Host-Device (~95–110 Sync/Step & Đỉnh 8.192 Sync Ở Bước Kết Thúc Episode)

#### Công thức vá từng tệp theo đúng dòng

1. **Xóa thảm họa `O(N_done)` trong `scripts/gpu/one_hop_episode_metrics_v383.py` (Dòng 5–48):**
   - Lưu `returns_t` dạng tensor trên `world_dev` (`torch.zeros(envs, dtype=torch.float32, device=done_t.device)`) bên trong `state` (khi lưu checkpoint, `pack()` tự chuyển về CPU).
   - Thay toàn bộ L22–48:
     ```python
     done_t = wp.to_torch(b['done']).bool()
     ret_t = state.get('_returns_t')
     if ret_t is None or ret_t.device != done_t.device:
         ret_t = torch.as_tensor(state['returns'], dtype=torch.float32, device=done_t.device)
     ret_t = ret_t + reward.detach().to(device=done_t.device, dtype=torch.float32)
     if bool(done_t.any()):
         idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)
         packed = torch.stack((
             idx.to(torch.int64),
             wp.to_torch(b['episode_id']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['episode_step']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['truth']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
             wp.to_torch(b['gcs_tp']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
             wp.to_torch(b['gcs_fp_ever']).index_select(0, idx).sum(dim=1, dtype=torch.int64),
             wp.to_torch(b['termination_reason']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['terminated']).index_select(0, idx).to(torch.int64),
             wp.to_torch(b['truncated']).index_select(0, idx).to(torch.int64),
         ), dim=1).cpu().tolist()
         rets = ret_t.index_select(0, idx).cpu().tolist()
         ret_t.index_fill_(0, idx, 0.0)
         # Cập nhật state['episodes'], state['totals'], state['counts'], state['recent'] từ packed & rets
     state['_returns_t'] = ret_t
     ```
   - *Hiệu quả:* Giảm từ `2 + 8 × N_done` (tối đa **8.194 sync** khi `envs=1024`) xuống **1 check `done_t.any()`** ở bước thường và **2 transfer nhỏ `(K, 9)` + `(K,)`** ở bước có episode kết thúc!

2. **Chuyển toàn bộ snapshot & bộ đếm trong `scripts/gpu/train_one_hop_power_v365.py` sang trên thiết bị (Device-Resident):**
   - **Dòng 254–256:** Thay 3 lệnh `.numpy().copy()` (vốn lại bị `one_hop_energy_ledger_v386.py:51,57` và `one_hop_energy_stats_v388.py:22` tải ngược lên GPU!) bằng on-device `.clone()`:
     ```python
     battery_pre = wp.to_torch(world.buffers['battery']).clone()
     battery_comp_pre = wp.to_torch(world.buffers['battery_comp']).clone()
     pos_pre = wp.to_torch(world.buffers['positions'])[:, :, :2].clone()
     ```
   - **Dòng 187–192, 373–383, 461–464:** Thay `_counters(world)` (13 `.numpy()` ở `hello_data_experiment_v338.py:55`) + `peer_counter` + 6 khóa `previous` (7 `.numpy()`) bằng 1 từ điển tensor trên GPU (`_counters_device(world)` dùng `wp.to_torch(n[k]).to(torch.int64).clone()`). Tính `delta = now - prev` trên GPU, cộng dồn vào bộ tích lũy 0-D trên GPU (`gpu_sums[k] += delta.sum()`), và chỉ kiểm tra tính đơn điệu bằng 1 cờ gộp `(torch.stack([(d < 0).any() for d in deltas.values()]).any())` khi `strict_host_checks=True` (hoặc định kỳ).
   - **Dòng 305–308, 332, 346–350, 392, 400, 413–415, 437–439, 447–450:** Tích lũy toàn bộ các tổng vô hướng (`candidate_*`, `airtime`, `energy`, `reward`, `power_*_sum`, `overflow`) vào các tensor 0-D trên GPU; **xóa 4 lệnh `.numpy()` thừa ở L437–439, L450** (đã có trong `ledger` và cờ `overflow` ở L332); chỉ gọi `.cpu().tolist()` **1 lần duy nhất** tại thời điểm lưu checkpoint hoặc kết thúc vòng lặp (`end_step`) để điền vào `sum_fields`.

3. **Gộp các kiểm tra guard thành 1 sync duy nhất (hoặc tắt bằng `strict_host_checks=False` trên CUDA):**
   - **`scripts/gpu/data_power_world_v343.py:67–90`** & **`scripts/gpu/hello_telemetry_world_v339.py:34–36`**:
     - Khi `strict=True`: gộp 6 điều kiện ở `data_power_world_v343.py` thành 1 lệnh `torch.stack([...]).cpu().tolist()` (6 sync → 1 sync).
     - Truyền `_skip_hello_validation=True` vào `self.step_hello_power(...)` tại `data_power_world_v343.py:99` để **xóa vĩnh viễn 2 sync kiểm tra trùng lặp** `hello_power_w` ở `hello_telemetry_world_v339.py:34–36`.
   - **`scripts/gpu/one_hop_world_v365.py:166–168`**, **`one_hop_action_units_v383.py:8`**, **`network_peer_observation_v339.py:48`**, **`network_peer_observation_v347.py:79`**, **`train_joint_radio_v345.py:36,95–96`**, **`one_hop_replay_v383.py:29`**:
     - Thêm tham số `strict: bool = True` (mặc định `False` trên CUDA hot-loop khi chạy từ `train_one_hop_power_v365.py`); khi `strict=True`, gộp các điều kiện boolean bằng toán tử bitwise `|` trước khi gọi `.item()` 1 lần duy nhất.
   - **`scripts/gpu/one_hop_energy_ledger_v386.py:60–89`** & **`scripts/gpu/one_hop_energy_stats_v388.py:25,39`**:
     - Thêm tùy chọn `return_tensors: bool = False` (khi `True`, trả về tensor 0-D chưa gọi `.cpu().tolist()`, và chỉ sync 1 cờ `guards.any()` khi `strict=True`). Trong `accumulate_energy_stats_v388`, cộng thẳng tensor `distance` và `valid.sum()` vào `gpu_sums` thay vì gọi `.item()` ở L25, L39.

4. **Tối ưu đồng bộ trong `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (Dòng 105–282):**
   - Thêm `strict_checks: bool = True` vào `__init__` (mặc định `False` khi `device.type == 'cuda'` trừ khi bật debug).
   - **`_as_obs` (L107–115):** Thay vòng lặp 6 lần `for u in range(N): if bool(mask[:,u,u+1].any())` bằng kiểm tra đường chéo vector hóa `diag_self = torch.diagonal(mask[:, :, 1:N+1], dim1=1, dim2=2)` và gộp cả 3 kiểm tra vào 1 cờ duy nhất (`8 sync → 1 sync`, hoặc `0 sync` khi `strict_checks=False`).
   - **`_validated` (L201–228):** Gộp toàn bộ ~12 điều kiện `bool(...all()/any())` thành 1 `torch.stack([...]).any().item()` duy nhất khi `strict_checks=True`.
   - **`update` (L257–282):**
     - Tích lũy `critic_loss_acc` (và `actor_loss_acc`) dạng tensor 0-D trên GPU, chỉ gọi `.item()` khi cần log hoặc cuối bước (`L268`: bỏ `float(loss.detach())` trong vòng lặp 6 agent).
     - Tại L266: đặt `error_if_nonfinite=self.strict_checks` trong `nn.utils.clip_grad_norm_(...)` (tránh 6 sync/update trên CUDA).
     - Tại L274–282: tính trước vòng lặp 1 lần duy nhất `active_agents = (o[:, :, 9] > 0.5).any(dim=0).cpu().tolist()` (6 sync → 1 sync).

---

### 2.3 `D5-11` — Đóng Băng 4 Biến Môi Trường `os.environ` Khi Khởi Tạo World & Ghi Vào Hợp Đồng Checkpoint

#### Công thức vá theo đúng dòng

1. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`**:
   - Thêm hàm tĩnh `_resolve_motion_ablation_v80(zhang_force_action: bool) -> dict` đọc và kiểm tra hợp lệ `UAV_V215_DISK_MODE`, `UAV_V215_DISK_PENALTY_WEIGHT`, `UAV_V215_DISK_PENALTY_SQUARED`, `UAV_V218_ACCEL_MODE` **1 lần duy nhất**.
   - Trong `WarpParallelMissionV80.__init__` (L145–155): gọi `self._motion_ablation_v80 = _resolve_motion_ablation_v80(self.params.zhang_force_action)` ngay sau `super().__init__(params)`. (Có thể cung cấp thêm method `refresh_motion_ablation_from_env()` chỉ dành cho unit test cũ nếu có test đổi `os.environ` giữa chừng.)
   - Tại **L306–330 (`step`)**: Xóa toàn bộ 4 lệnh `os.environ.get(...)` và lấy trực tiếp từ `self._motion_ablation_v80` (`disk_mode`, `disk_weight`, `squared_text`, `accel_mode`).

2. **`scripts/gpu/data_power_world_v343.py` (Dòng 27–53, 71):**
   - Xóa 4 lệnh `os.environ.get(...)` trùng lặp trong `_preflight_v80_motion_flags()`; thay bằng kiểm tra nhẹ `assert hasattr(self, '_motion_ablation_v80')` (hoặc gọi lại `_resolve_motion_ablation_v80` chỉ khi test yêu cầu).

3. **`scripts/gpu/effective_runtime_manifest_v378.py` (Dòng 77–80) & `scripts/gpu/train_one_hop_power_v365.py` (Dòng 216–231):**
   - Tại `effective_runtime_manifest_v378.py:77–80`: thay `__import__('os').environ.get(k, '0')` bằng `dict(world._motion_ablation_v80['env_snapshot'])`.
   - Đưa `motion_ablation_env=dict(world._motion_ablation_v80['env_snapshot'])` vào `training_contract(...)` để resume từ chối ngay nếu cờ môi trường khác lúc lưu checkpoint.

4. **`uav_network/algorithms/matd3/learner.py` (Dòng 260, 329, 333, 413 — từ 1B):**
   - Cache `self._fast_training = os.environ.get("UAV_FAST_TRAINING", "false").lower() in ("1", "true")` một lần trong `__init__` thay vì gọi `os.environ.get` 4 lần mỗi `update()`.

---

### 2.4 `D1-03` — Mở Khóa Có Kiểm Soát Cho V330 Moving PHY Trên CUDA (`mission_v80.py:122`)

#### Công thức vá theo đúng dòng

1. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (Dòng 120–123):**
   - Thêm trường `allow_unverified_cuda_v330: bool = False` vào `GPUWorldV80Params`.
   - Sửa L122–123:
     ```python
     if self.source_dynamic_phy_v330 and self.device != "cpu" and not self.allow_unverified_cuda_v330:
         raise ValueError("V330 moving PHY requires allow_unverified_cuda_v330=True until CUDA parity passes")
     ```
   - *(Lưu ý: Neighbor82 không dùng `source_dynamic_phy_v330`, nên không chịu ảnh hưởng của vòng lặp 100 slice tại L238. Khi chạy cổng kiểm chứng trên T4 thật đạt parity `state.gain`/`event_count`/`pdr_gcs_received` giữa CPU và `cuda:0` qua 10 step `envs=4`, có thể bỏ hẳn điều kiện chặn.)*

---

## 3. Tier 2 — Kế Hoạch Vá Tính Đúng Đắn / Parity & Cổng Kiểm Chứng T4 CUDA (6 Mục)

### 3.1 `D5-17` — Vá Lỗi Thứ Tự Khởi Tạo `ack_power_control_v392`, Cận Trên `full_step_reserve_j`, & Kiểm Tra Kernel Mode-2

#### Công thức vá theo đúng dòng

1. **`scripts/gpu/one_hop_world_v365.py` (Dòng 148–153 — Lỗi thứ tự khởi tạo đã xác minh):**
   - Đảo thứ tự để gán cờ `ack_power_control_v392 = 1` **trước** khi `super()._configure_before_initial_reset()` tính `full_step_reserve_j`:
     ```python
     def _configure_before_initial_reset(self) -> None:
         if self._learned_ack_power_v392:
             self.network.dims.ack_power_control_v392 = 1
         super()._configure_before_initial_reset()
         params = self.params
         ...
     ```

2. **`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (Dòng 201–203):**
   - Dùng `ack_streams = SOURCE_PHY_ACK_CAP` vô điều kiện (thay vì `min(max(0, self.network.radio_n - 1), SOURCE_PHY_ACK_CAP)`), đảm bảo cận trên đại số $E_{\text{radio}} \le dt \cdot \max(P_{\text{rx}}, (1 + N_{\text{ack}}) P_{\text{tx,max}})$ đúng với mọi lịch phát ACK chồng lấn (chỉ tăng ~2.8 J trên mức dự phòng ~300 J, <1%).

3. **`research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (Dòng 28–31 & 116–119):**
   - Thêm bất biến kiểm tra tràn thời lượng ACK Mode-2 ngay trong `validate_radio_energy_v383` và `debit_actual_radio_v383`:
     ```python
     if dims.route_mode == 2:
         if float(ack_us) > float(SOURCE_PHY_ACK_CAP) * dt_s * 1.e6 + float(SOURCE_PHY_ACK_CAP):
             net.overflow[e] = wp.uint8(1)
             return
     ```
     *(Import `SOURCE_PHY_ACK_CAP` từ `zhang_xue.gpu.state_v67` ở dòng 10.)*

4. **Test đối kháng (`tests/test_d5_17_ack_reserve_upper_bound.py`):**
   - Bão hòa đồng thời `SOURCE_PHY_ACK_CAP=8` khe ACK + main TX ở `0.5 W` + `rx_power_w=0.25 W` với pin khởi tạo đúng bằng `full_step_reserve_j`, khẳng định `battery_post >= 0.0` và `overflow == 0` trên cả CPU và CUDA.

---

### 3.2 `D5-07` — Đồng Nhất Xử Lý `zhang_max` Trong `_fuse_uq88_v364` Nhánh `static_raw_count == 0`

#### Công thức vá theo đúng dòng

- **`research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py` (Dòng 42–52):**
  ```python
        # Legacy decaying UQ8.8 compatibility (not Zhang raw-count mode).
        p = float(0.0)
        n = float(0.0)
        for org in range(6):
            if int(net.ledger_gen[e, receiver, org, cid]) < 0:
                continue
            age = wp.max(0.0, float(t - int(net.ledger_gen[e, receiver, org, cid])))
            weight = wp.exp(-eta * age) * (1.0 / 256.0)
            plus = float(net.ledger_pos[e, receiver, org, cid]) * weight
            minus = float(net.ledger_neg[e, receiver, org, cid]) * weight
            if zhang_max != 0:
                p = wp.max(p, plus)
                n = wp.max(n, minus)
            else:
                p += plus
                n += minus
        return _ds_v79(p, n, logmf, logme)
  ```
- Bổ sung ma trận test (`tests/test_d5_07_ds_decay_parity_matrix.py`) kiểm tra `(static_raw_count ∈ {0,1}) × (eta ∈ {0.0, 0.05}) × (zhang_max ∈ {0,1}) × (enforce_c3 ∈ {0,1})`, xác nhận `_compute_zhang_reward_v288`, `update_gcs_info_v387`, và `_reward_v79` khớp nhau và chỉ áp dụng `exp(-eta * age)` tối đa 1 lần.

---

### 3.3 `D2-21` — Tham Số Hóa `device` Cho `peer_ds_evidence_v340.py`

- **`scripts/gpu/peer_ds_evidence_v340.py` (Dòng 59–122):**
  - Thêm `device: str = 'cpu'` vào chữ ký `run_peer_then_mule_v340(...)` (L59–61).
  - Truyền `device=device` tại L67 (`make_peer_world_v340`), L68 (`wp.zeros`), L69 (`torch.full(..., device=device)`), L71 (`wp.full`), L84 (`wp.array`).
  - Thêm cờ `--device` (default `'cpu'`) ở `main()` (L110) và ghi `'device': device` vào báo cáo trả về (L89).

---

### 3.4 `D5-10` — Bọc Guard `if HAS_WARP:` Cho Các Module Active & Core Kernels

- **`scripts/gpu/one_hop_world_v365.py` (L24, L32–136)** và **`scripts/gpu/gcs_information_gain_v387.py` (L4–59):**
  - Đổi `import warp as wp` thành `from zhang_xue.gpu.state_v67 import HAS_WARP, wp, ...`.
  - Bọc toàn bộ `@wp.func` và `@wp.kernel` trong khối `if HAS_WARP:` (đồng bộ theo mẫu `mission_v288.py:13,23`).
- Áp dụng tương tự `if HAS_WARP:` cho 3 file kernel lõi `research/zhang_xue/src/zhang_xue/gpu/kernels/{events.py, injection.py, reset.py}`.

---

### 3.5 `D4-02` & `D4-08` — Cổng Kiểm Chứng Parity & Đối Kháng Trên GPU Thật (`scripts/gpu/audit_v395_cuda_parity_gate.py`)

Cả 2 mục đều đã có mã nguồn lõi hoàn chỉnh (`event_phases_v395.py:28-218`, `events_v67.py:234-247`, `event_queue_v383.py:363-366`), không cần viết lại MAC. Tạo 1 script cổng kiểm chứng chạy trên Kaggle 2×T4 (`cpu` vs `cuda:0` và `cuda:1`):
1. **Cổng `D4-02` (Bất biến hoán vị ID radio):** Hoán vị chỉ số radio trong các va chạm đồng thời TX/ACK/CCA cùng micro-giây → khẳng định tổng `pdr_gcs_received`, `stats_retry`, `event_count`, `tx_airtime` bất biến theo hoán vị và khớp giữa CPU vs CUDA.
2. **Cổng `D4-08` (Direct-ACK 1 µs listener poll):** Kích hoạt đồng thời tranh chấp main-TX và nhiều sidecar direct ACK khi CCA bận tại cùng mốc `t_min` → khẳng định `source_listen_poll_due == t_min + 1` và `source_direct_ack_phy_ok` khớp giữa CPU và CUDA.
3. **Cổng `D5-01`/`D5-02` (End-to-End One-Hop Parity & Throughput):** Chạy `run_one_hop_cpu_v365(..., world_device='cuda:0', learner_device='cuda:0')` vs `('cpu', 'cpu')` cùng seed qua 12–50 step (và kiểm tra chạy độc lập song song 2 tiến trình trên `cuda:0` và `cuda:1`), xác nhận parity phần thưởng/pin/PDR/năng lượng và đo tốc độ bước (steps/sec) sau khi gỡ bão sync.
4. **Cổng `D1-03` & `D2-18` (Phụ trợ):** Kiểm tra 10 step `envs=4` cho V330 (`allow_unverified_cuda_v330=True`) và kiểm tra CRN parity CPU-vs-CUDA cho RNG per-cell.

---

## 4. Tier 3 — Danh Sách 11 Mục Hoãn Theo Phạm Vi V394 Hoặc Đã Đóng / Bác Bỏ (Không Chỉnh Sửa)

- **9 mục hoãn có chủ đích (Bảo vệ hợp đồng ABI/khoa học V394):**
  - `D1-07` (`dt_s = 1.0` cố định), `D1-19` (hằng số lực đẩy Zeng cố định), `D2-18` (giữ nguyên bit-packing RNG để bảo toàn tái lập), `D3-11` (NumPy CPU ref cũ không dùng), `D3-13` (4 kernel năng lượng cũ không gọi), `D3-14` & `D4-10` & `D5-13` (khóa topo 6 UAV / 7 radio / bản đồ 1000m / lưới 20×20), `D4-06` (DSDV relay legacy).
- **2 mục đã đóng / bác bỏ sau khi xác minh mã nguồn sống:**
  - `D5-12` (`NOT_REPRODUCED`): `zhang_no_shield_v284.py:72-131` sạch hoàn toàn, không có mã FP32 chết.
  - `D5-23` (`REJECTED_CONFLICT`): `metrics_v313.py:76-78` cố ý phân tách hành vi ngoại lệ DSDV vs chỉ số `neighbor82`.

---

## 5. Thứ Tự Triển Khai Khuyến Nghị Cho Kaggle 2×T4

1. **Bước 1 (Mở khóa chạy CUDA & Determinism):** Áp dụng công thức vá `D5-01` + `D5-11` + `D1-03` (mở khóa `world_device='cuda:0'` / `'cuda:1'`, `JointTensorReplayV383(device=...)`, sửa mọi crash thiết bị và đóng băng `os.environ` tại `__init__`).
2. **Bước 2 (Đạt Zero-Sync Throughput):** Áp dụng công thức vá `D5-02` (xóa vòng lặp `.numpy()` trong `one_hop_episode_metrics_v383.py`, giữ snapshot/counter/accumulator trên GPU, gộp guard sync ở World và `HybridMATD3V344`).
3. **Bước 3 (Gia cố tính đúng đắn & vệ sinh mã):** Áp dụng công thức vá Tier 2 (`D5-17`, `D5-07`, `D2-21`, `D5-10`).
4. **Bước 4 (Nghiệm thu trên GPU thật):** Chạy `scripts/gpu/audit_v395_cuda_parity_gate.py` + `tests/test_d5_17_ack_reserve_upper_bound.py` + `tests/test_d5_07_ds_decay_parity_matrix.py` trên Kaggle 2×T4 để đóng `D4-02`, `D4-08`, `D1-03`, `D5-01`, `D5-02` trước khi khởi chạy huấn luyện đa seed chính thức.
