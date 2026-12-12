# Kế Hoạch Khắc Phục Tối Ưu — Domain 5 (V394 UAV Simulation Audit)

**Vai trò**: Domain 5 Fix Synthesizer (Tổng hợp & hợp nhất từ `D5_adjudicated.md`, `D5_fixA.md`, `D5_fixB.md`)  
**Phạm vi**: World Orchestration, Observations, Rewards, Action Mapping, Warp Parallel GPU/CPU Safety, FP32 Integrity & Metrics  
**Mã nguồn mục tiêu**: `/working_dir/c_1576c711e877ab7e/work_v394/UAV_NETWORK_V394_SOURCE`  
**Hệ quy chiếu chuẩn (Ground-Truth Hierarchy)**:
1. **Zhang et al. (2024)** — Động học UAV, bản đồ DS, NFZ/va chạm, quan sát (Eq. 26) và phần thưởng (Eq. 27–33).
2. **Xue et al. (2026)** — Chỉ cơ chế vùng mất tín hiệu (blackout zone).
3. **UavNetSim-v1** (`third_party/UavNetSim/`) — Lớp mạng, định tuyến, MAC/PHY.
4. **Mục tiêu thực thi** — Chuẩn **FP32 nghiêm ngặt**, chạy song song **NVIDIA Warp (CPU + GPU/CUDA)** đồng nhất, không có đồng bộ host-device trong hot-loop, giữ quy mô module `<= 500` LOC.

---

## 1. Tổng Quan Phân Loại & Đồng Thuận

| Hạng mục | Số lượng | Danh sách ID | Phân bổ mức độ / Ghi chú |
| :--- | :---: | :--- | :--- |
| **`CONSENSUS_CONFIRMED`** | **13** | `D5-01` – `D5-13` | 3 P0, 5 P1, 5 P2 |
| **`ADJUDICATOR_CONFIRMED`** | **14** | `D5-14` – `D5-27` | 2 P0, 2 P1, 10 P2 |
| **Tổng số lỗi xác nhận cần vá** | **27** | `D5-01` – `D5-27` | **5 P0, 7 P1, 15 P2** |
| **Đồng thuận hoàn toàn (A = B)** | **16** | `D5-04`, `D5-07`, `D5-08`, `D5-10`, `D5-12`, `D5-13`, `D5-18`, `D5-19`, `D5-21`, `D5-22`, `D5-23`, `D5-24`, `D5-25`, `D5-26`, `D5-27`, `D5-03`* | *`D5-03` đồng thuận 100% mục tiêu, chọn `copy=True` tối ưu hơn `.clone()` |
| **Đồng thuận gốc, hợp nhất tối ưu (A + B)** | **11** | `D5-01`, `D5-02`, `D5-05`, `D5-06`, `D5-09`, `D5-11`, `D5-14`, `D5-15`, `D5-16`, `D5-17`, `D5-20` | Cả 2 cùng chẩn đoán đúng gốc rễ; gộp ưu điểm an toàn CUDA/FP32/ABI tốt nhất |
| **`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`** | **4** | `T5-01` – `T5-04` | Không phải lỗi; cần xác nhận quyết định nghiên cứu (Mục 4) |
| **`REJECTED_FALSE_POSITIVE`** | **4 (+1)** | `R5-01` – `R5-05` | Đã bác bỏ bằng mã nguồn thực tế — **không sửa** |

### Bảng Tóm Tắt Điều Hành (Executive Summary Table)

| Bug ID | Severity | Reachability | Đồng thuận Fix A vs Fix B | Target File:Line | Wave |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **`D5-14`** | **P0** | Chắc chắn ở Episode 0 mọi world V80/V345/V365 | **HIGHEST CONFIDENCE** (Chọn Hook của A thay `_defer_reset` của B) | `mission_v79.py:242`; `mission_v80.py:139-175`; `mission_v288.py:144-157`; `radio_listen_world_v345.py:29-53`; `one_hop_world_v365.py:139-152` | **P0** |
| **`D5-15`** | **P0** | Mọi overflow trong `debit_actual_radio_v383` (lệch CPU/CUDA) | **HIGHEST CONFIDENCE** (Gộp thứ tự `validate→reject→commit` của A + guard `overflow` của B) | `kernels/radio_energy_v383.py:9-70`; `mission_v80.py:163, 318-327` | **P0** |
| **`D5-01`** | **P0** | Chắc chắn trên mọi lần chạy CUDA V330–V394 | **HIGHEST CONFIDENCE** (Gộp validator chặt + 3-way profile của A + multi-GPU & `copy=True` của B) | `mission_v80.py:61,82,90,96,105,110`; `hello_data_experiment_v338.py:44-45`; `one_hop_world_v365.py:204-286`; `train_joint_radio_v345.py:44-45`; `train_one_hop_power_v365.py:52,150-169,298`; `one_hop_final_metrics_v392.py:69,131`; `one_hop_checkpoint_v383.py:48` | **P0** |
| **`D5-02`** | **P0** | Mọi bước huấn luyện `train_one_hop_power_v365.py` | **HIGHEST CONFIDENCE** (Gộp FP32 + `returns_t` on-device + `should_sync_check` của B + batched stack của A) | `gcs_information_gain_v387.py:69-70`; `one_hop_energy_ledger_v386.py:13-104`; `one_hop_episode_metrics_v383.py:22-48`; `one_hop_energy_stats_v388.py:5-18`; `one_hop_metrics_v387.py:6-13`; `data_power_world_v343.py:65-95`; `train_one_hop_power_v365.py:250-445` | **P0** |
| **`D5-03`** | **P0** | Chắc chắn khi `world.device == learner_device` | **HIGHEST CONFIDENCE** (Chọn `copy=True` của B, tránh 2 lần cấp phát) | `zhang_building_fov_v285.py:86`; `zhang_eq26_nfz_v286.py:93`; `zhang_peer_fov_v333.py:53`; `zhang_peer_fov_v336.py:36` | **P0** |
| **`D5-04`** | **P1** | Luôn hoạt động ở mọi world V67–V394 | **HIGHEST CONFIDENCE** (A = B 100%, đều phát hiện thêm `mac_delivery_v383.py`) | `state_v67.py:256`; `layout_v67.py:199`; `kernels/reset_v67.py:274`; `kernels/mac_delivery_v383.py:163,173` | **P1** |
| **`D5-16`** | **P1** | Mọi `reset()` khi `tx_power_w`, `ack_power_w_v373` hoặc `gcs_hello_power_w_v373 != 0.1` | **HIGHEST CONFIDENCE** (Gộp hằng `UAVNETSIM_TX_POWER_W` của B + guard GCS của A) | `state_v67.py:109-114`; `mission_v79.py:169`; `mission_v80.py:144`; `kernels/reset_v67.py:74,169,196-198,205` | **P1** |
| **`D5-08`** | **P1** | Mọi selective `reset(done)`, env `blocked`, hoặc V80 trực tiếp | **HIGHEST CONFIDENCE** (A = B 100% trên cả 4 nhánh sửa) | `mission_v80.py:150-155,340`; `mission_v79.py:247-390`; `kernels/gcs_rf_v323.py:9-20`; `kernels/mission_v79_reset_obs.py:188-304`; `kernels/mission_v89_hello_peer.py:53-102`; `kernels/reset_v67.py:212-256` | **P1** |
| **`D5-17`** | **P1** | Mode-2 (`dsdv`/`neighbor82`) có `energy_full_step_preflight=True` gần cạn pin | **HIGHEST CONFIDENCE** (Gộp gom 1 nguồn chân lý của A + cận ACK chặt của B) | `mission_v80.py:166-175`; `radio_listen_world_v345.py:36-39` | **P1** |
| **`D5-05`** | **P1** | Luôn hoạt động khi dùng `v285`/`v286`/`v333`/`v336` | **HIGHEST CONFIDENCE** (Chọn A có thêm `self_alive` & tham số hóa `n_uav`) | `mission_v79_parameters.py:28`; `zhang_peer_fov_v333.py:17-54`; `zhang_peer_fov_v336.py:26-36`; `zhang_building_fov_v285.py:54-55,76`; `zhang_eq26_nfz_v286.py:83` | **P1** |
| **`D5-06`** | **P1** | Khi `ack_power_mode=='learned'` hoặc fixed-power `!= 0.1 W` | **HIGHEST CONFIDENCE** (Gộp `init_ack_w` + `hybrid_matd3_v344` của A + `prior_ack` checkpoint của B) | `train_joint_radio_v345.py:43-50`; `one_hop_world_v365.py:214-219`; `compact_actor_obs_v370.py:10-27`; `local_power_obs_v376.py:15-44`; `train_one_hop_power_v365.py:115,181-182,460-465`; `hybrid_matd3_v344.py:36-47` | **P1** |
| **`D5-07`** | **P1** | Chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) | **HIGHEST CONFIDENCE** (A = B; chọn A có thêm tham số `n_uav`) | `mission_v288.py:48-75,130-135`; `gcs_information_gain_v387.py:26-49,64-68` | **P1** |
| **`D5-10`** | **P2** | Mọi import không cài `warp-lang` | **HIGHEST CONFIDENCE** (Chọn A vì phát hiện thêm `ack_rf_v383.py`) | `diagnostic_reset_v383.py:4`; `radio_energy_v383.py:9`; `energy_preflight_v383.py:4,14`; `ack_rf_v383.py:4,9,16`; `one_hop_world_v365.py:24-105`; `gcs_information_gain_v387.py:15,25` | **P2** |
| **`D5-18`** | **P2** | Khi `step()` gọi lúc có env đã `done` trước `auto_reset_gpu()` | **HIGHEST CONFIDENCE** (A = B 100%) | `zhang_no_shield_v284.py:113-115` | **P2** |
| **`D5-21`** | **P2** | Khi kernel trước đặt `safety_reason` mà chưa `block` | **HIGHEST CONFIDENCE** (A = B 100%) | `zhang_no_shield_v284.py:158`; `kernels/mission_v93_validation.py:59` | **P2** |
| **`D5-19`** | **P2** | Đúng bước UAV cạn pin / về hưu có `battery_comp != 0` | **HIGHEST CONFIDENCE** (A = B 100%) | `kernels/radio_energy_v383.py:57-68`; `kernels/energy_preflight_v383.py:19-22`; `one_hop_energy_ledger_v386.py:62-68` | **P2** |
| **`D5-22`** | **P2** | Mọi bước trong `train_one_hop_power_v365.py:333` | **HIGHEST CONFIDENCE** (A = B; giữ guard `ack_power_control_v392==0` của A) | `one_hop_energy_ledger_v386.py:19-20, 28-34` | **P2** |
| **`D5-25`** | **P2** | Khởi tạo `neighbor82_v377=True, routing_profile='dsdv'` | **HIGHEST CONFIDENCE** (A = B 100%) | `mission_v80.py:61` | **P2** |
| **`D5-27`** | **P2** | Chế độ fixed-ACK (`ack_power_control_v392 == 0`) | **HIGHEST CONFIDENCE** (A = B; giữ fallback `> 0 else 5.0` của A) | `state_v67.py`; `mission_v79.py:141,169`; `kernels/radio_energy_v383.py:40` | **P2** |
| **`D5-09`** | **P2** | Mọi bước huấn luyện `train_one_hop_power_v365.py:356` | **HIGHEST CONFIDENCE** (Gộp FP32 + ABI guard của B + đồng bộ `active_uav_seconds` của A) | `one_hop_energy_stats_v388.py:5-32`; `train_one_hop_power_v365.py:198,348` | **P2** |
| **`D5-20`** | **P2** | Legacy `train_joint_radio_v345.py` hoặc caller ngoài | **HIGHEST CONFIDENCE** (Gộp fallback fixed+learned ACK của A + `should_sync_check` của B) | `train_joint_radio_v345.py:58-69` | **P2** |
| **`D5-23`** | **P2** | Mọi đánh giá `neighbor82` qua `metrics_v313.py` | **HIGHEST CONFIDENCE** (A = B 100%) | `metrics_v313.py:76-77` | **P2** |
| **`D5-24`** | **P2** | Mọi cửa sổ đánh giá có `power_active_samples == 0` | **HIGHEST CONFIDENCE** (A = B 100%) | `train_one_hop_power_v365.py:208-211,338-344`; `one_hop_final_metrics_v392.py:114-123` | **P2** |
| **`D5-12`** | **P2** | Mọi bước khi `accel_energy_optin_v393=True` | **HIGHEST CONFIDENCE** (A = B 100%) | `zhang_no_shield_v284.py:88-92` | **P3** |
| **`D5-26`** | **P2** | Tiềm ẩn khi mở learned ACK cho mode khác | **HIGHEST CONFIDENCE** (Chọn `getattr` phòng thủ của B) | `one_hop_final_metrics_v392.py:96-99` | **P3** |
| **`D5-11`** | **P2** | Mọi lần validate V380, tạo manifest V378 và bước V80 | **HIGHEST CONFIDENCE** (Gộp `world_device` + helper ở `mission_v79_parameters.py` của B + `refresh` của A) | `v380_neighbor82_schema.py:43-45,95-106`; `effective_runtime_manifest_v378.py:34-52,80-87`; `mission_v80.py:260-284`; `data_power_world_v343.py:27-54` | **P3** |
| **`D5-13`** | **P2** | Khi thử nghiệm bản đồ khác `1000 m`, đàn khác `6` UAV hoặc lưới khác `20×20` | **HIGHEST CONFIDENCE** (A = B + ràng buộc `SOURCE_PHY_ACK_CAP` của B) | `zhang_no_shield_v284.py:125`; `mission_v79.py:144-233`; `mission_v80.py:151-256`; `mission_v288.py:19-20`; `one_hop_world_v365.py:71-217`; `compact_actor_obs_v370.py:11-20`; `local_power_obs_v376.py:27` | **P3** |

---

## 2. Lộ Trình Triển Khai Theo 4 Đợt (Waves P0 → P3)

1. **Wave P0 (An toàn lõi, mở khóa CUDA & triệt tiêu Sync Storm)**: `D5-14` → `D5-15` → `D5-03` → `D5-01` → `D5-02`. *(Áp dụng `D5-14` và `D5-15` trước khi chạy test CUDA ở `D5-01`/`D5-02` để bảo đảm Episode 0 và MAC overflow không bị race).*
2. **Wave P1 (Bất biến FP32, Reset cô lập, Quỹ năng lượng & Quan sát/Phần thưởng)**: `D5-04` → `D5-16` → `D5-08` → `D5-17` → `D5-05` → `D5-06` → `D5-07`.
3. **Wave P2 (Guard import, Bất biến chẩn đoán, Kahan & Sổ cái năng lượng)**: `D5-10` → `D5-18` → `D5-21` → `D5-19` → `D5-22` → `D5-25` → `D5-27` → `D5-09` → `D5-20` → `D5-23` → `D5-24`.
4. **Wave P3 (Tối ưu ALU, Schema/Manifest & Tham số hóa mở rộng)**: `D5-12` → `D5-26` → `D5-11` → `D5-13`.

---

## 3. Chi Tiết Khắc Phục Tối Ưu Cho Từng Lỗi (`D5-01` – `D5-27`)

### WAVE P0 — Lỗi Nghiêm Trọng (CUDA Blockers, State Corruption & Concurrency Races)

---

#### `D5-14` [P0 | `ADJUDICATOR_CONFIRMED`] — Thứ tự `__init__` chạy warmup 600 ms trước khi cờ `dims` & buffer lớp con tồn tại

- **Nguyên nhân gốc**: `WarpParallelMissionV79.__init__` gọi `self.reset()` ở dòng 242 — thực thi 600 ms warmup MAC/DSDV qua `step_v67_masked` — *trước* khi các lớp con (`WarpParallelMissionV80`, `WarpParallelMissionV288`, `RadioListenWorldV345`, `OneHopWorldV365`) kịp bật các cờ `self.network.dims` (`hello_power_control`, `data_power_control`, `ack_tx_power_w`, `radio_listen_energy`, `ack_power_control_v392`) hoặc cấp phát các buffer riêng.
- **Bằng chứng**: `mission_v79.py:242` gọi `self.reset()`; `mission_v80.py:139` gọi `super().__init__(params)` trước khi dòng 140–175 thiết lập `dims` và cấp phát `battery_pre_motion_v384`, `step_radio_energy_j`, `full_step_reserve_j`; `one_hop_world_v365.py:144` gọi `super().__init__(params)` trước khi dòng 148 bật `ack_power_control_v392=1` và cấp phát `gcs_min_u_v387`.
- **Đối chiếu Fix A vs Fix B**:
  - **Đồng thuận (`HIGHEST CONFIDENCE`)**: Cả hai đều xác định phải khởi tạo toàn bộ `dims` và buffer lớp con trước khi `self.reset()` chạy đúng 1 lần duy nhất (giữ nguyên `episode_id == 1` ở Episode 0).
  - **Khác biệt**: Fix A dùng **Template Method Hook** `_configure_before_initial_reset(self)` gọi trong `mission_v79.py` ngay trước `self.reset()`; Fix B dùng cờ `_defer_reset: bool = False` truyền tay qua cả 10 lớp `__init__`.
  - **Quyết định chọn**: **Chọn Fix A**. Template Method Hook bảo đảm `self.reset()` chỉ nằm tại 1 điểm duy nhất (`mission_v79.py:242`), tránh rủi ro lớp con trung gian quên truyền `_defer_reset=True` gây reset kép hoặc bỏ sót reset.
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:240-243
         self.logmf = math.log1p(-params.ds_mf)
         self.logme = math.log1p(-params.ds_me)
+        self._configure_before_initial_reset()
         self.reset()
+
+    def _configure_before_initial_reset(self) -> None:
+        """Hook để các lớp con cấu hình network.dims và cấp phát buffer trước warmup Episode 0."""
+        return None
```
```diff
# research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:130-176
     def __init__(self, params: GPUWorldV80Params):
         dynamic_flag=os.environ.get("UAV_V330_DYNAMIC_PHY_CPU", "0")
         if dynamic_flag not in ("0", "1"):
             raise ValueError("UAV_V330_DYNAMIC_PHY_CPU must be 0 or 1")
         if dynamic_flag == "1":
             from dataclasses import replace
             params=replace(params, source_dynamic_phy_v330=True)
         super().__init__(params)
+
+    def _configure_before_initial_reset(self) -> None:
+        super()._configure_before_initial_reset()
+        params = self.params
         if params.hello_power_control_v337:
             self.network.dims.hello_power_control=1
         if params.data_power_control_v343:
             self.network.dims.data_power_control=1
         self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
+        self.network.dims.gcs_hello_tx_power_w = float(params.gcs_hello_power_w_v373)
         if params.radio_listen_energy_v345:
             self.network.dims.radio_listen_energy=1
         # ... cấp phát _v330_*, zhang_violations, battery_pre_motion_v384,
         # step_radio_energy_j, step_radio_req_j, step_listen_req_j,
         # preflight_retire_v383, step_retired_writeoff_j, và tính full_step_reserve_j ...
```
```diff
# scripts/gpu/one_hop_world_v365.py:139-152
     def __init__(self,params,*,learned_ack_power_v392:bool=False):
         if not params.zhang_max_fusion_v364 or not params.enable_peer:
             raise ValueError('V365 requires Zhang MAX and peer networking')
+        if learned_ack_power_v392 and (not params.neighbor82_v377 or params.ack_power_w_v373!=.1):
+            raise ValueError('V392 per-UAV ACK learning requires Neighbor82 and 100mW reference')
         self._v369_hello90_baseline=bool(params.hello90_only_v369)
+        self._learned_ack_power_v392=bool(learned_ack_power_v392)
         super().__init__(params)
+
+    def _configure_before_initial_reset(self) -> None:
+        super()._configure_before_initial_reset()
+        params = self.params
+        if self._learned_ack_power_v392:
+            self.network.dims.ack_power_control_v392=1
+        if params.network_information_gain_reward_v387:
+            n_cells = int(self.network.dims.num_cells)
+            self.buffers['gcs_min_u_v387']=wp.full((self.envs,n_cells),1.0,dtype=wp.float32,device=self.device)
+            self.buffers['gcs_info_delta_v387']=wp.zeros((self.envs,n_cells),dtype=wp.float32,device=self.device)
+        n_uav = int(self.network.dims.n_uav)
+        self._v365_hop_mask=wp.zeros((self.envs,n_uav,n_uav+2),dtype=wp.uint8,device=self.device)
```
*(Chuyển tương tự phần cấp phát buffer vào `_configure_before_initial_reset()` tại `mission_v288.py:144-157`, `recipient_world_v341.py:16-18`, và `radio_listen_world_v345.py:29-53`.)*
- **Kiểm thử xác minh**: `test_d5_14_episode0_warmup_matches_post_reset_dims` — đặt spy trên `step_v67_masked` khi khởi tạo `OneHopWorldV365(..., learned_ack_power_v392=True, gcs_hello_power_w=0.25)`; xác nhận `dims.hello_power_control == 1`, `dims.data_power_control == 1`, `dims.radio_listen_energy == 1`, `dims.ack_power_control_v392 == 1`, `'gcs_min_u_v387' in world.buffers` đều đúng *trong suốt* warmup Episode 0, `episode_id[0] == 1`, và `hello_power_setting[:, 6] == 0.25`.

---

#### `D5-15` [P0 | `ADJUDICATOR_CONFIRMED`] — Race condition ghi đè pin giữa các UAV cùng môi trường khi overflow trong `debit_actual_radio_v383`

- **Nguyên nhân gốc**: `debit_actual_radio_v383` chạy song song trên lưới `(envs, n_uav)` vừa kiểm tra lỗi (`ack_us < 0`, `busy_us > dt_s*1e6+1`, `joules < 0`) vừa trừ trực tiếp `battery[e, u]` mà không có barrier. Khi luồng `(e, u)` gặp lỗi và bật `net.overflow[e] = 1`, các luồng anh em `(e, u')` vẫn ghi đè `battery[e, u']`, `comp[e, u']`, `actual[e, u']`, `radio_alive[e, u']` gây hỏng trạng thái và lệch giữa CPU/CUDA.
- **Bằng chứng**: `kernels/radio_energy_v383.py:9-70` và `mission_v80.py:318-327` không tách pha kiểm tra và pha ghi.
- **Đối chiếu Fix A vs Fix B**:
  - **Đồng thuận (`HIGHEST CONFIDENCE`)**: Cả hai đều tách thành 2 kernel Warp có barrier ngầm ở ranh giới launch: Pha 1 chỉ tính và ghi vào buffer tạm `(req_joules, req_listen)` + bật `net.overflow[e]`; Pha 2 kiểm tra `blocked[e] != 0 or net.overflow[e] != 0` trước khi trừ pin.
  - **Khác biệt & Gộp tối ưu**:
    1. Thứ tự gọi: Chọn Fix A (`validate_radio_energy_v383` → `reject_mac_overflow_v248` → `commit_actual_radio_v383`) để `step_blocked[e]` được cập nhật chuẩn trước khi commit.
    2. Guard Pha 1: Gộp thêm `or net.overflow[e] != wp.uint8(0)` của Fix B ở đầu Pha 1.
    3. Fallback `pa_slope`: Chọn Fix A (`dims.pa_slope if dims.pa_slope > 0.0 else 5.0`) để không nhân với `0.0` nếu test chưa set.
    4. Kahan cạn pin (`D5-19`): Chọn nhánh `if value <= 0.0:` + `wp.clamp(actual/joules, 0.0, 1.0)` của Fix A.
- **Giải pháp tối ưu đề xuất** (`research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` — tích hợp sẵn `D5-10`, `D5-19`, `D5-27`):
```python
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383

if HAS_WARP:
    @wp.kernel
    def validate_radio_energy_v383(
        net: NetworkBuffersV67, dims: SimDimsV67,
        battery: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
        req_joules: wp.array2d(dtype=wp.float32),
        req_listen: wp.array2d(dtype=wp.float32),
        dt_s: float, pa_dc_w: float, idle_w: float, rx_w: float,
    ):
        e, u = wp.tid()
        req_joules[e, u] = 0.0
        req_listen[e, u] = 0.0
        if blocked[e] != wp.uint8(0) or net.overflow[e] != wp.uint8(0):
            return
        if net.radio_alive[e, u] == wp.uint8(0) or battery[e, u] <= 0.0:
            return
        total_us = net.tx_airtime[e, u]
        hello_us = net.hello_tx_airtime_us[e, u]
        data_us = net.data_tx_airtime_us[e, u]
        ack_us = total_us - hello_us - data_us
        if total_us < 0 or hello_us < 0 or data_us < 0 or ack_us < 0:
            net.overflow[e] = wp.uint8(1)
            return
        pa_slope = dims.pa_slope if dims.pa_slope > 0.0 else 5.0
        joules = pa_dc_w * float(total_us) * 1.e-6
        if dims.hello_power_control != 0:
            joules += net.hello_extra_energy_j[e, u]
        if dims.data_power_control != 0:
            joules += net.data_extra_energy_j[e, u]
        if dims.ack_power_control_v392 != 0:
            joules += net.ack_extra_energy_j_v392[e, u]
        else:
            joules += (ack_tx_w_v383(dims, net.tx_power_current[e]) - net.tx_power_current[e]) * (pa_slope * 1.e-6) * float(ack_us)
        listen_j = 0.0
        if dims.radio_listen_energy != 0:
            busy_us = net.tx_union_airtime_us_v388[e, u] if dims.route_mode == 2 else total_us
            if busy_us < 0 or float(busy_us) > dt_s * 1.e6 + 1.0:
                net.overflow[e] = wp.uint8(1)
                return
            listen_s = wp.max(0.0, dt_s - float(busy_us) * 1.e-6)
            decoded_s = wp.min(listen_s, wp.max(0.0, float(net.rx_decoded_airtime_us[e, u]) * 1.e-6))
            listen_j = idle_w * listen_s + (rx_w - idle_w) * decoded_s
            joules += listen_j
        if joules < 0.0 or not wp.isfinite(joules):
            net.overflow[e] = wp.uint8(1)
            return
        req_joules[e, u] = joules
        req_listen[e, u] = listen_j

    @wp.kernel
    def commit_actual_radio_v383(
        net: NetworkBuffersV67, dims: SimDimsV67,
        battery: wp.array2d(dtype=wp.float32), comp: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8), actual: wp.array2d(dtype=wp.float32),
        req_joules: wp.array2d(dtype=wp.float32), req_listen: wp.array2d(dtype=wp.float32),
    ):
        e, u = wp.tid()
        actual[e, u] = 0.0
        net.radio_listen_energy_j[e, u] = 0.0
        if blocked[e] != wp.uint8(0) or net.overflow[e] != wp.uint8(0):
            return
        if net.radio_alive[e, u] == wp.uint8(0) or battery[e, u] <= 0.0:
            comp[e, u] = 0.0
            if battery[e, u] <= 0.0:
                battery[e, u] = 0.0
                net.radio_alive[e, u] = wp.uint8(0)
            return
        joules = req_joules[e, u]
        listen_j = req_listen[e, u]
        y = -joules - comp[e, u]
        value = battery[e, u] + y
        if value <= 0.0:
            actual[e, u] = wp.max(0.0, battery[e, u] - comp[e, u])
            battery[e, u] = 0.0
            comp[e, u] = 0.0
            net.radio_alive[e, u] = wp.uint8(0)
        else:
            actual[e, u] = joules
            comp[e, u] = (value - battery[e, u]) - y
            battery[e, u] = value
        if dims.radio_listen_energy != 0:
            funded_fraction = wp.clamp(actual[e, u] / joules, 0.0, 1.0) if joules > 0.0 else 0.0
            net.radio_listen_energy_j[e, u] = listen_j * funded_fraction
```
```diff
# research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:318-327
         if self._actual_radio_v383:
-            from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383
-            self._launch(debit_actual_radio_v383,(self.envs,6),[
-                n.state,n.dims,w["battery"],w["battery_comp"],w["step_blocked"],
-                w["step_radio_energy_j"],float(p.dt_s),float(self.pa_dc_w),
+            from zhang_xue.gpu.kernels.radio_energy_v383 import (
+                validate_radio_energy_v383, commit_actual_radio_v383,
+            )
+            self._launch(validate_radio_energy_v383,(self.envs,int(n.dims.n_uav)),[
+                n.state,n.dims,w["battery"],w["step_blocked"],
+                w["step_radio_req_j"],w["step_listen_req_j"],float(p.dt_s),float(self.pa_dc_w),
                 float(p.radio_idle_power_w_v345),float(p.radio_rx_power_w_v345),
             ])
             self._launch(reject_mac_overflow_v248,self.envs,[
                 n.data["overflow"],w["step_blocked"],w["failed"],w["safety_reason"],
             ])
+            self._launch(commit_actual_radio_v383,(self.envs,int(n.dims.n_uav)),[
+                n.state,n.dims,w["battery"],w["battery_comp"],w["step_blocked"],
+                w["step_radio_energy_j"],w["step_radio_req_j"],w["step_listen_req_j"],
+            ])
```
- **Kiểm thử xác minh**: `test_d5_15_overflow_preserves_all_sibling_uav_batteries` trên cả `cpu` và `cuda:0` — tiêm `hello_tx_airtime_us[0, 5] = tx_airtime[0, 5] + 400` (`ack_us < 0` trên UAV 5) trong khi UAV 0..4 có airtime hợp lệ; xác nhận `battery[0, 0:6]` và `radio_alive[0, 0:6]` giữ nguyên từng bit, `overflow[0] == 1` và `step_blocked[0] == 1`.

---

#### `D5-03` [P0 | `CONSENSUS_CONFIRMED`] — Aliasing zero-copy bộ đệm scratch làm hỏng quan sát đã lưu ở cả 4 hàm Zhang FOV

- **Nguyên nhân gốc**: Cả 4 hàm FOV tái sử dụng một mảng Warp scratch cố định gắn trên `world` (`_zhang_*_scratch*`) và trả về `wp.to_torch(cache).to(device=learner_device, dtype=torch.float32)`. Khi `world.device == learner_device` (CPU→CPU hoặc CUDA→CUDA), `.to(...)` trả về view không sao chép; bước tiếp theo ghi đè tại chỗ làm hỏng `obs` cũ và replay buffer.
- **Bằng chứng**: `zhang_building_fov_v285.py:86`, `zhang_eq26_nfz_v286.py:93`, `zhang_peer_fov_v333.py:53`, `zhang_peer_fov_v336.py:36`.
- **Đối chiếu Fix A vs Fix B**:
  - **Đồng thuận (`HIGHEST CONFIDENCE`)**: Cả hai sửa đúng 4 dòng trên.
  - **Khác biệt**: Fix A thêm `.clone()` (cấp phát 2 lần nếu khác thiết bị); Fix B truyền `copy=True` vào `.to(...)` (luôn chỉ cấp phát đúng 1 lần trên cả cùng thiết bị và khác thiết bị).
  - **Quyết định chọn**: **Chọn Fix B (`copy=True`)**.
- **Giải pháp tối ưu đề xuất**:
```diff
# zhang_building_fov_v285.py:86
-    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32)
+    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32,copy=True)

# zhang_eq26_nfz_v286.py:93
-    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32)
+    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32,copy=True)

# zhang_peer_fov_v333.py:53
-    return wp.to_torch(output).to(device=learner_device,dtype=torch.float32)
+    return wp.to_torch(output).to(device=learner_device,dtype=torch.float32,copy=True)

# zhang_peer_fov_v336.py:36
-    return wp.to_torch(output).to(device=learner_device,dtype=torch.float32)
+    return wp.to_torch(output).to(device=learner_device,dtype=torch.float32,copy=True)
```
- **Kiểm thử xác minh**: `test_d5_03_fov_helpers_no_aliasing` trên cả `cpu` và `cuda:0` — gọi từng hàm lưu `t0`, thay đổi `positions`, gọi lại lấy `t1`; xác nhận `t0.data_ptr() != t1.data_ptr()` và `torch.equal(t0, snap)`.

---

#### `D5-01` [P0 | `CONSENSUS_CONFIRMED`] — Khóa cứng CPU-only và hardcode thiết bị CPU xuyên suốt Runtime, Factory, Trainer, Checkpoint và Metrics

- **Nguyên nhân gốc**: 6 điều kiện trong `GPUWorldV80Params.validate()` ném `ValueError` khi `self.device != 'cpu'`; `make_world_params` chặn `device != 'cpu'`; `make_one_hop_world_v365` thiếu tham số `device`; `hop_mask_v365` và `_obs95` hardcode `learner_device='cpu'`; `one_hop_final_metrics_v392.py` hardcode `'world_device': 'cpu'` và `'cuda_parity_tested': False`; `one_hop_checkpoint_v383.py:48` khóa cứng `world.device != 'cpu'`.
- **Bằng chứng**: `mission_v80.py:61,82,90,96,105,110`; `hello_data_experiment_v338.py:44-45`; `one_hop_world_v365.py:204-286`; `train_joint_radio_v345.py:44-45`; `train_one_hop_power_v365.py:52,150-169,298`; `one_hop_final_metrics_v392.py:69,131`; `one_hop_checkpoint_v383.py:48`.
- **Đối chiếu Fix A vs Fix B**:
  - **Đồng thuận (`HIGHEST CONFIDENCE`)**: Cả hai sửa cùng 7 tệp (kể cả tự phát hiện khóa CPU ở `one_hop_checkpoint_v383.py:48`).
  - **Gộp tối ưu**:
    1. Kiểm tra chuỗi thiết bị chặt của Fix A (`dev == 'cpu' or dev == 'cuda' or (dev.startswith('cuda:') and dev[5:].isdigit())`) áp dụng cho **cả** `world_device` lẫn `learner_device` (hỗ trợ đa GPU như Kaggle 2×T4 `cuda:1` theo Fix B).
    2. Dùng `copy=True` trong `hop_mask_v365` theo Fix B.
    3. Giữ phân nhánh 3 profile trong `one_hop_final_metrics_v392.py` theo Fix A (`CPU/CPU`, `CPU/CUDA`, `CUDA/*`).
    4. Giữ kiểm tra định dạng thiết bị trong `one_hop_checkpoint_v383.py:48` theo Fix B.
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:59-113 (tích hợp D5-25)
         if self.neighbor82_v377 and (
                 self.hello90_only_v369 or not self.obs_schema_v2 or
-                self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or
+                self.routing_profile != 'neighbor82' or
                 not self.hello_power_control_v337 or
                 self.source_dynamic_phy_v330):
-            raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
+            raise ValueError("V377 neighbor82 requires routing_profile='neighbor82', 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
...
         if self.ack_power_w_v373 != 0.1 and (
             not self.hello_power_control_v337 or
-            not self.data_power_control_v343 or self.device != 'cpu' or
+            not self.data_power_control_v343 or
             self.source_dynamic_phy_v330):
-            raise ValueError('V373 ACK opt-in requires CPU HELLO/DATA power controls, no moving PHY')
+            raise ValueError('V373 ACK opt-in requires HELLO/DATA power controls, no moving PHY')
...
         if self.gcs_hello_power_w_v373!=.1 and (
-            not self.hello_power_control_v337 or self.device!='cpu' or
+            not self.hello_power_control_v337 or
             self.source_dynamic_phy_v330):
-            raise ValueError('V373 GCS HELLO opt-in requires CPU DSDV RF control')
+            raise ValueError('V373 GCS HELLO opt-in requires DSDV/Neighbor82 RF control')
...
         if self.radio_listen_energy_v345:
-            if not self.data_power_control_v343 or self.device!="cpu":
-                raise ValueError("V345 radio listen model requires V343 CPU opt-in")
+            if not self.data_power_control_v343:
+                raise ValueError("V345 radio listen model requires V343 DATA power opt-in")
...
-        if self.data_power_control_v343 and (not self.hello_power_control_v337 or self.device!="cpu"):
-            raise ValueError("V343 DATA power CPU pilot requires V337 HELLO control (CUDA parity untested)")
+        if self.data_power_control_v343 and not self.hello_power_control_v337:
+            raise ValueError("V343 DATA power requires V337 HELLO control")
...
         if self.source_dynamic_phy_v330 and (
-            self.device != "cpu" or not self.zhang_reward_no_shield or
+            not self.zhang_reward_no_shield or
             self.routing_profile != "dsdv" or self.obstacle_model != "uavnetsim_a2a"
         ):
-            raise ValueError("V330 moving PHY is CPU-only, Zhang no-shield, UavNetSim A2A and DSDV")
+            raise ValueError("V330 moving PHY requires Zhang no-shield, UavNetSim A2A and DSDV")
```
```diff
# scripts/gpu/hello_data_experiment_v338.py:41-46
 def make_world_params(*,envs:int,steps:int,seed:int,device:str='cpu'):
     if envs<1 or steps<1 or steps>1000:
         raise ValueError('envs and steps must be positive, steps <= 1000')
-    if device!='cpu':
-        raise ValueError('V338 reference pilot is CPU only until CUDA parity runs')
+    if not isinstance(device, str) or not (device == 'cpu' or device == 'cuda' or (device.startswith('cuda:') and device[5:].isdigit())):
+        raise ValueError(f"Unsupported Warp device: {device!r} (expected 'cpu' or 'cuda[:N]')")
```
```diff
# scripts/gpu/one_hop_world_v365.py:204-286
-def hop_mask_v365(world:OneHopWorldV365,*,learner_device:str='cpu'):
+def hop_mask_v365(world:OneHopWorldV365,*,learner_device:str|None=None):
     if not isinstance(world,OneHopWorldV365):
         raise ValueError('V365 mask may not be used on V364 destination world')
+    target_dev = str(world.device) if learner_device is None else str(learner_device)
+    n_uav = int(world.network.dims.n_uav)
-    world._launch(mask_one_hop_v365,(world.envs,6),[
+    world._launch(mask_one_hop_v365,(world.envs,n_uav),[
         world.network.state,world.network.dims,world.buffers['mask'],
         world._v365_hop_mask,
     ])
-    return wp.to_torch(world._v365_hop_mask).to(learner_device,dtype=torch.bool).clone()
+    return wp.to_torch(world._v365_hop_mask).to(device=target_dev,dtype=torch.bool,copy=True)
...
-def make_one_hop_world_v365(*,envs:int=2,seed:int=44,
+def make_one_hop_world_v365(*,envs:int=2,seed:int=44,device:str='cpu',
...
-    p=make_world_params(envs=envs,steps=12,seed=seed)
+    p=make_world_params(envs=envs,steps=12,seed=seed,device=device)
```
```diff
# scripts/gpu/train_one_hop_power_v365.py:52, 150-169, 297-323
-     learner_device:str='cpu',hello_frame_bytes:int=110,
+     world_device:str='cpu',learner_device:str='cpu',hello_frame_bytes:int=110,
...
+    for dev_name, dev_val in (('world_device', world_device), ('learner_device', learner_device)):
+        if not isinstance(dev_val, str) or not (dev_val == 'cpu' or dev_val == 'cuda' or (dev_val.startswith('cuda:') and dev_val[5:].isdigit())):
+            raise ValueError(f"{dev_name} must be 'cpu' or 'cuda[:N]', got {dev_val!r}")
+        if dev_val.startswith('cuda') and not torch.cuda.is_available():
+            raise RuntimeError(f'{dev_name}={dev_val!r} requested but no CUDA GPU is available')
+    world_torch_dev = torch.device(world_device)
...
-    world=make_one_hop_world_v365(envs=envs,seed=seed,enabled=True,
+    world=make_one_hop_world_v365(envs=envs,seed=seed,device=world_device,enabled=True,
...
-        chosen=action['destination'].detach().to(device='cpu',dtype=torch.int32).contiguous()
-        allowed=hop_mask_v365(world)
+        chosen=action['destination'].detach().to(device=world_torch_dev,dtype=torch.int32).contiguous()
+        allowed=hop_mask_v365(world,learner_device=str(world_torch_dev))
...
-        executed=act.detach().cpu().contiguous()
+        executed=act.detach().to(device=world_torch_dev,dtype=torch.float32).contiguous()
```
```diff
# scripts/gpu/one_hop_final_metrics_v392.py:66-69, 131
-    result={'profile':('V365_OPTIONAL_HOP_BY_HOP_APP_DS_LEARNED_TWO_POWERS_CPU'
-                       if learner_device=='cpu' else
-                       'V367_V365_CPU_WORLD_CUDA_MATD3_LEARNER_PILOT'),
-            'world_device':'cpu','learner_device':learner_device,
+    wdev = str(world.device)
+    result={'profile':('V365_OPTIONAL_HOP_BY_HOP_APP_DS_LEARNED_TWO_POWERS_CPU'
+                       if wdev=='cpu' and learner_device=='cpu' else
+                       'V367_V365_CPU_WORLD_CUDA_MATD3_LEARNER_PILOT'
+                       if wdev=='cpu' else
+                       'V395_ONE_HOP_CUDA_WORLD_PARALLEL_RUNTIME'),
+            'world_device':wdev,'learner_device':learner_device,
...
-            'cuda_parity_tested':False,'full_training_completed':False,
+            'cuda_parity_tested':bool(values.get('cuda_parity_tested', False)),'full_training_completed':False,

# scripts/gpu/one_hop_checkpoint_v383.py:48
-    if world.device!='cpu':raise ValueError('V383 full world checkpoints are CPU verified only')
+    wdev = str(world.device)
+    if not (wdev == 'cpu' or wdev == 'cuda' or (wdev.startswith('cuda:') and wdev[5:].isdigit())):
+        raise ValueError(f'Unsupported checkpoint world device: {world.device!r}')
```
*(Xem `_obs95` và `hop_observation95_v365` đầy đủ ở mục `D5-06`.)*
- **Kiểm thử xác minh**: `test_d5_01_cuda_world_and_cpu_parity` — chạy song song 2 world (`cpu` và `cuda:0`) cùng seed/hành động trong 10 bước với `neighbor82_v377=True, learned_ack_power_v392=True`; xác nhận `battery`, `reward`, `obs` khớp trong `rtol=1e-5, atol=1e-4` và `result['world_device'] == 'cuda:0'`.

---

#### `D5-02` [P0 | `CONSENSUS_CONFIRMED`] — Bão đồng bộ Host-Device (`.numpy()` / `.cpu()` / `bool(...all())`) mỗi bước và trả về tensor CPU bắt buộc

- **Nguyên nhân gốc**: Các hàm trong vòng lặp nóng liên tục chép mảng Warp sang NumPy/CPU (`gcs_information_gain_v387`, `funded_idle_baseline_v386`, `decompose_step_energy_v386`, `post_preflight_active_v388`, `capture_completed_episodes` gọi 8 lần `.numpy()` *bên trong* vòng `for e in np.flatnonzero(done):`, cùng hàng loạt `bool(...all())` trong các hàm kiểm tra đầu vào).
- **Bằng chứng**: `gcs_information_gain_v387.py:69-70`; `one_hop_energy_ledger_v386.py:15-103`; `one_hop_episode_metrics_v383.py:24-33`; `one_hop_energy_stats_v388.py:9,17`; `data_power_world_v343.py:67-90`; `train_one_hop_power_v365.py:250-445`.
- **Đối chiếu Fix A vs Fix B**:
  - **Đồng thuận (`HIGHEST CONFIDENCE`)**: Giữ toàn bộ tính toán trên `world.device` bằng `wp.to_torch(...)`, nhấc chuyển D2H ra ngoài vòng `for` của `capture_completed_episodes`, và gom các bước kiểm tra host-sync.
  - **Gộp tối ưu**:
    1. `gcs_information_gain_v387`: Chọn **Fix B** (`sum(dim=1, dtype=torch.float32)`) — tuân thủ **FP32 nghiêm ngặt** (tránh nghẽn FP64 1/32 trên GPU T4).
    2. `capture_completed_episodes`: Gộp **`returns_t` giữ trên GPU của Fix B** (0 D2H trên bước không có env `done`) + **đóng gói 1 tensor `torch.stack(...).cpu().numpy()` duy nhất của Fix A** (thay vì 10 lần `.cpu().tolist()` rời rạc của Fix B).
    3. `decompose_step_energy_v386`: Chọn **code đầy đủ đã gom 6 guard + 15 scalar của Fix A** (tối đa 2 lượt D2H siêu nhỏ mỗi bước, tích hợp sẵn `D5-19` & `D5-22`).
    4. Guard `isfinite` trong hot-loop: Chọn **`should_sync_check(t)` trong module tách riêng `scripts/gpu/one_hop_device_helpers_v395.py` của Fix B** (mặc định tắt trên CUDA trừ khi đặt `UAV_DEBUG_SYNC_CHECKS=1`, giữ `train_one_hop_power_v365.py <= 480` LOC).
- **Giải pháp tối ưu đề xuất**:
```python
# scripts/gpu/one_hop_device_helpers_v395.py (file mới, giữ hygiene <= 500 LOC)
import os, torch
DEBUG_SYNC_CHECKS = os.environ.get("UAV_DEBUG_SYNC_CHECKS", "0") == "1"

def should_sync_check(t: torch.Tensor) -> bool:
    return DEBUG_SYNC_CHECKS or t.device.type == "cpu"
```
```diff
# scripts/gpu/gcs_information_gain_v387.py:69-70
-    value=np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64),axis=1)
-    return torch.as_tensor(value,dtype=torch.float32)
+    return wp.to_torch(b['gcs_info_delta_v387']).sum(dim=1, dtype=torch.float32)
```
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:22-48 (Hợp nhất Fix B on-device returns + Fix A single stacked D2H)
    done_t = wp.to_torch(b['done']).bool()
    returns_t = state.setdefault(
        '_returns_tensor',
        torch.as_tensor(state['returns'], dtype=torch.float32, device=reward.device),
    )
    returns_t.add_(reward.detach().to(device=returns_t.device, dtype=torch.float32))
    done_idx = torch.nonzero(done_t, as_tuple=False).squeeze(-1)
    if done_idx.numel() == 0:
        return
    ret_done = returns_t[done_idx].cpu().tolist()
    packed = torch.stack((
        done_idx.to(torch.int64),
        wp.to_torch(b['truth'])[done_idx].sum(dim=1, dtype=torch.int64),
        wp.to_torch(b['gcs_tp'])[done_idx].sum(dim=1, dtype=torch.int64),
        wp.to_torch(b['episode_id'])[done_idx].to(torch.int64),
        wp.to_torch(b['episode_step'])[done_idx].to(torch.int64),
        wp.to_torch(b['gcs_fp_ever'])[done_idx].sum(dim=1, dtype=torch.int64),
        wp.to_torch(b['termination_reason'])[done_idx].to(torch.int64),
        wp.to_torch(b['terminated'])[done_idx].to(torch.int64),
        wp.to_torch(b['truncated'])[done_idx].to(torch.int64),
    ), dim=1).cpu().numpy()
    for k, row in enumerate(packed):
        e, targets, tp, ep_id, ep_step, fp_ever, term_reason, term_flag, trunc_flag = (int(v) for v in row)
        record = dict(
            world=e, episode_id=ep_id, length_steps=ep_step,
            return_=float(ret_done[k]), gcs_true_positives=tp,
            gcs_false_positives=fp_ever,
            target_coverage=tp / targets if targets else None,
            termination_reason=term_reason,
            terminated=bool(term_flag), truncated=bool(trunc_flag),
        )
        # ... tích lũy record như cũ ...
    returns_t[done_idx] = 0.0
```
*(Ghi chú: trong `save_one_hop_checkpoint` / `episode_summary`, đồng bộ `if '_returns_tensor' in state: state['returns'] = state['_returns_tensor'].cpu().tolist()` và không serialize `_returns_tensor`.)*

```diff
# scripts/gpu/one_hop_energy_ledger_v386.py:80-104 (funded_idle_baseline_v386)
 def funded_idle_baseline_v386(world,pre_active:torch.Tensor,idle_w:float)->torch.Tensor:
     w,n=world.buffers,world.network.data
-    funded=pre_active.detach().cpu().bool()
+    n_uav=int(world.network.dims.n_uav)
+    listen=wp.to_torch(n['radio_listen_energy_j'])[:,:n_uav].to(torch.float32)
+    funded=pre_active.detach().to(device=listen.device,dtype=torch.bool)
     if 'preflight_retire_v383' in w:
-        funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
-    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
+        funded = funded & (wp.to_torch(w['preflight_retire_v383'])[:,:n_uav]==0)
     tx_key='tx_union_airtime_us_v388' if world.network.dims.route_mode==2 else 'tx_airtime'
-    tx_us=wp.to_torch(n[tx_key]).detach().cpu()[:,:6].float()
+    tx_us=wp.to_torch(n[tx_key])[:,:n_uav].to(torch.float32)
     non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
-    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
+    decoded_us=wp.to_torch(n['rx_decoded_airtime_us'])[:,:n_uav].to(torch.float32)
...
-    failed=wp.to_torch(w['failed']).detach().cpu().bool()
+    failed=wp.to_torch(w['failed']).bool()
     return torch.where(failed,torch.zeros_like(exempt.sum(-1)),exempt.sum(-1))
```
*(Áp dụng phiên bản `decompose_step_energy_v386` gom 6 guard + 15 scalar trên device của Fix A; trong `train_one_hop_power_v365.py`, snapshot `battery_pre`, `battery_comp_pre`, `pos_pre` trên device bằng `wp.to_torch(...).clone()`, tái sử dụng `ledger['hu_sum'/'du_sum'/'us_sum']` thay vì `.numpy()` lại ở dòng 432–434; bọc các check `bool(torch.isfinite(...).all())` trong `one_hop_action_units_v383.py:8`, `compact_actor_obs_v370.py:13`, `local_power_obs_v376.py:31`, `one_hop_world_v365.py:160-163`, `data_power_world_v343.py:67-90` bằng `if should_sync_check(x) and ...`.)*
- **Kiểm thử xác minh**: `test_d5_02_device_locality_and_sync_count` — xác nhận `gcs_information_gain_v387(w)` và `funded_idle_baseline_v386(w, ...)` trả về tensor `cuda:0` kiểu `torch.float32`; profile 50 bước CUDA xác nhận 0 lượt `cudaMemcpyDtoH` trong 2 hàm trên và trong `capture_completed_episodes` khi không có env kết thúc.

---

### WAVE P1 — Lỗi Mức Cao (FP32, Reset Cô Lập, Quỹ Năng Lượng, Quan Sát & Phần Thưởng)

---

#### `D5-04` [P1 | `CONSENSUS_CONFIRMED`] — `ledger_rx_age_s` dùng FP16 (`wp.float16` / `np.float16`), vi phạm chuẩn FP32

- **Nguyên nhân gốc**: `ledger_rx_age_s` là trường dấu phẩy động duy nhất bị lưu bằng IEEE 754 binary16 thay vì FP32, gây lượng tử hóa bước 0.5 s ở chân trời 512–900 s (1.0 s trên 1024 s).
- **Bằng chứng**: `state_v67.py:256`, `layout_v67.py:199`, `kernels/reset_v67.py:274`, và 2 điểm ghi kernel `kernels/mac_delivery_v383.py:163, 173`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 hoàn toàn giống nhau và đều phát hiện thêm 2 điểm ghi trong `mac_delivery_v383.py` (nếu sót sẽ lỗi biên dịch Warp JIT).
- **Giải pháp tối ưu đề xuất**:
```diff
# state_v67.py:256
-        ledger_rx_age_s: wp.array4d(dtype=wp.float16)
+        ledger_rx_age_s: wp.array4d(dtype=wp.float32)

# layout_v67.py:199
-        "ledger_rx_age_s": ((r_n, u_n, cells), np.float16),
+        "ledger_rx_age_s": ((r_n, u_n, cells), np.float32),

# kernels/reset_v67.py:274
-                s.ledger_rx_age_s[e, r, o, cid] = wp.float16(0.0)
+                s.ledger_rx_age_s[e, r, o, cid] = wp.float32(0.0)

# kernels/mac_delivery_v383.py:163, 173
-                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
+                        s.ledger_rx_age_s[e, rx, org, cid] = wp.max(0.0, rx_now_s - float(gen))
```
- **Kiểm thử xác minh**: `test_d5_04_ledger_rx_age_strict_fp32` — kiểm tra `dtype == wp.float32` và lưu chính xác `700.125` (không bị làm tròn thành `700.0`/`700.5`).

---

#### `D5-16` [P1 | `ADJUDICATOR_CONFIRMED`] — `reset_world_v67` hardcode công suất `0.1 W`, làm sai lệch warmup & cấu hình fixed-power khác `0.1 W`

- **Nguyên nhân gốc**: `reset_world_v67` gán cứng `0.1` cho `direct_ack_power_v392`, `hello_power_setting`, `data_power_setting`, `ack_power_setting_v392`, `frame_tx_power`, bỏ qua `dims.tx_power_w`, `dims.ack_tx_power_w` và `gcs_hello_power_w_v373`.
- **Bằng chứng**: `kernels/reset_v67.py:74, 169, 196-198, 205`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 đều bổ sung `tx_power_w`, `gcs_hello_tx_power_w`, `pa_slope` vào `SimDimsV67`. Gộp hằng dự phòng `UAVNETSIM_TX_POWER_W` của Fix B + guard không gán learned ACK cho GCS (`r == dims.gcs_id`) của Fix A.
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/state_v67.py (trong SimDimsV67)
         ack_tx_power_w: wp.float32
+        tx_power_w: wp.float32
+        gcs_hello_tx_power_w: wp.float32
+        pa_slope: wp.float32
         ack_power_control_v392: wp.int32

# research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:169 (trong __init__ trước _configure_before_initial_reset)
+        self.network.dims.tx_power_w = float(params.tx_power_w)
+        self.network.dims.gcs_hello_tx_power_w = float(params.tx_power_w)
+        self.network.dims.pa_slope = float(self.pa_slope)

# research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:74, 169, 196-198, 205
-        s.tx_power_current[e] = UAVNETSIM_TX_POWER_W
+        base_tx = dims.tx_power_w if dims.tx_power_w > 0.0 else UAVNETSIM_TX_POWER_W
+        ack_tx = dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else base_tx
+        gcs_hello_tx = dims.gcs_hello_tx_power_w if dims.gcs_hello_tx_power_w > 0.0 else base_tx
+        s.tx_power_current[e] = base_tx
...
-                s.direct_ack_power_v392[e, ack_ix] = 0.1
+                s.direct_ack_power_v392[e, ack_ix] = ack_tx
...
-            s.hello_power_setting[e, r] = 0.1
-            s.data_power_setting[e, r] = 0.1
-            s.ack_power_setting_v392[e,r] = 0.1
+            s.hello_power_setting[e, r] = gcs_hello_tx if r == dims.gcs_id else base_tx
+            s.data_power_setting[e, r] = base_tx
+            s.ack_power_setting_v392[e, r] = base_tx if (dims.ack_power_control_v392 != 0 and r == dims.gcs_id) else ack_tx
...
-            s.frame_tx_power[e, r] = 0.1
+            s.frame_tx_power[e, r] = base_tx
```
- **Kiểm thử xác minh**: `test_d5_16_reset_honors_configured_tx_and_ack_powers` — khởi tạo `ack_power_w=0.25, gcs_hello_power_w=0.35`, kiểm tra cả 5 mảng công suất khớp ngay sau `reset()`.

---

#### `D5-08` [P1 | `CONSENSUS_CONFIRMED`] — Rò rỉ trạng thái khi selective reset, chạy full-batch không mask & `gcs_hello_power_w_v373` vô hiệu ở V80

- **Nguyên nhân gốc**: (1) `mission_v80.py:340` `wp.copy` toàn bộ `battery` đè lên `battery_pre_motion_v384` của env đã `step_blocked`; (2) `build_rf_positions_v323` và `_observe_*` chạy trên mọi env không lọc `failed`; (3) `_v330_*`, `candidates`, `v_safe`, `q_expiry[0:Q]` và payload `q_word0/1`, `pending_word0/1` không được xóa sạch khi reset; (4) `gcs_hello_power_w_v373` chỉ được áp dụng ở `OneHopWorldV365`, bị bỏ qua khi dùng trực tiếp `WarpParallelMissionV80`.
- **Bằng chứng**: `mission_v80.py:89-92,150-155,340`; `mission_v79.py:247-390`; `kernels/reset_v67.py:212-217,251-256`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 hoàn toàn thống nhất trên cả 4 hạng mục sửa.
- **Giải pháp tối ưu đề xuất**:
```python
# 1. kernels/diagnostic_reset_v383.py (bên trong if HAS_WARP:)
    @wp.kernel
    def copy_unblocked_rows_v395(
        src: wp.array2d(dtype=wp.float32),
        dst: wp.array2d(dtype=wp.float32),
        blocked: wp.array(dtype=wp.uint8),
    ):
        e, u = wp.tid()
        if blocked[e] == wp.uint8(0):
            dst[e, u] = src[e, u]
```
```diff
# 2. mission_v80.py:340 + thêm _capture_hello_offers & _reset_with_device_mask
-            wp.copy(w["battery_pre_motion_v384"],w["battery"])
+            from zhang_xue.gpu.kernels.diagnostic_reset_v383 import copy_unblocked_rows_v395
+            self._launch(copy_unblocked_rows_v395, (self.envs, int(n.dims.n_uav)), [
+                w["battery"], w["battery_pre_motion_v384"], w["step_blocked"],
+            ])
```
```python
# Trong WarpParallelMissionV80 (mission_v80.py) — gỡ bản trùng khỏi OneHopWorldV365._capture_hello_offers
def _capture_hello_offers(self, failed=None):
    if self.params.gcs_hello_power_w_v373 != 0.1:
        from zhang_xue.gpu.kernels.gcs_hello_power_v373 import set_gcs_hello_power_v373
        self._launch(set_gcs_hello_power_v373, self.envs, [
            self.network.state, self.network.dims,
            failed if failed is not None else self.buffers["step_blocked"],
            float(self.params.gcs_hello_power_w_v373),
        ])
    return super()._capture_hello_offers(failed)
```
```diff
# 3. kernels/reset_v67.py:212-217, 251-256
             for q in range(dims.q_cap):
                 s.q_order[e, r, q] = wp.uint8(0)
                 s.q_used[e, r, q] = wp.uint8(0)
+                s.q_type[e, r, q] = wp.uint8(0)
+                s.q_pid[e, r, q] = -1
+                s.q_src[e, r, q] = wp.int8(-1)
+                s.q_dst[e, r, q] = wp.int8(-1)
+                s.q_seq[e, r, q] = -1
                 s.q_arrival[e, r, q] = 0
+                s.q_expiry[e, r, q] = 0
                 s.q_expiry[e, r, q + dims.q_cap] = 0
                 s.q_expiry[e, r, q + 2*dims.q_cap] = wp.int32(1)
+                s.q_visited[e, r, q] = wp.uint32(0)
+                s.q_hops[e, r, q] = wp.uint8(0)
+                s.q_upstream_ttl[e, r, q] = wp.uint16(0)
+                s.q_entries[e, r, q] = wp.uint8(0)
+                for k_ent in range(dims.k_entries):
+                    s.q_word0[e, r, q, k_ent] = wp.uint32(0)
+                    s.q_word1[e, r, q, k_ent] = wp.uint32(0)
...
                 for p in range(dims.p_cap):
                     ...
+                    for k_ent in range(dims.k_entries):
+                        s.pending_word0[e, r, p, k_ent] = wp.uint32(0)
+                        s.pending_word1[e, r, p, k_ent] = wp.uint32(0)
```
4. Bổ sung `build_rf_positions_v323_unfailed(..., gcs_id, failed)` tại `kernels/gcs_rf_v323.py`, cùng các biến thể `_observe_core_v79_unfailed`, `_observe_map_v79_unfailed`, `observe_hello_peers_v89_unfailed` (chỉ chạy khi `failed[e] == 0`), và xóa `candidates`, `v_safe`, `_v330_*` theo mask `done_wp` trong `_reset_with_device_mask`.
- **Kiểm thử xác minh**: `test_d5_08_selective_reset_isolation_and_gcs_hello_v80` — xác nhận selective reset env 0 không chạm tới `obs`/`rf_positions`/`battery_pre_motion_v384` của env 1, xóa sạch `q_expiry[0, :, :q_cap]` & `q_word0[0]`, và `WarpParallelMissionV80(gcs_hello_power_w_v373=0.25)` đặt `hello_power_setting[:, gcs_id] == 0.25`.

---

#### `D5-17` [P1 | `ADJUDICATOR_CONFIRMED`] — `full_step_reserve_j` không đủ chặn trên khi ACK sidecar chồng lấn trong Mode-2

- **Nguyên nhân gốc**: `full_step_reserve_j` giả định airtime TX bị chặn bởi `dt_s` và bù trừ với RX/IDLE, nhưng ở Mode-2 (`dsdv`/`neighbor82`), `radio_energy_v383.py:3-4, 32-53` tính cộng dồn `total_us = main_tx_us + ack_us` đồng thời vẫn tính `listen_s = dt_s - busy_us * 1e-6`. UAV vừa qua preflight vẫn có thể bị âm/cắt pin khi ACK chồng lấn.
- **Bằng chứng**: `mission_v80.py:166-175`, `radio_listen_world_v345.py:36-39`, `kernels/radio_energy_v383.py:3-4, 32-53`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 đều cộng thêm cận trên chặt $\Delta t \cdot P_{\text{PA}}(P_{\text{ack,max}})$ cho Mode-2. **Gộp tối ưu**: Gom phần cộng RX của `radio_listen_world_v345.py:36-39` vào 1 nguồn chân lý duy nhất ở `mission_v80.py` (Fix A) + dùng cận ACK chặt `max(float(params.ack_power_w_v373), 0.1 if getattr(self, '_learned_ack_power_v392', False) else 0.0)` (Fix B).
- **Giải pháp tối ưu đề xuất** (`mission_v80.py` trong `_configure_before_initial_reset`, đồng thời xóa đoạn cộng lặp ở `radio_listen_world_v345.py:36-39`):
```python
if params.energy_full_step_preflight:
    from zhang_xue.mobility.rotary_energy import (
        steady_full_step_reserve_j, accel_full_step_reserve_v393_j, rf_pa_dc_power_w,
    )
    reserve_power_w = 0.5 if params.hello_power_control_v337 else params.tx_power_w
    if params.accel_energy_optin_v393:
        reserve = accel_full_step_reserve_v393_j(
            params.v_max_mps, params.a_max_mps2, params.dt_s, reserve_power_w,
        )
    else:
        reserve = steady_full_step_reserve_j(params.v_max_mps, params.dt_s, reserve_power_w)
    if params.radio_listen_energy_v345:
        max_tx_dc_w = rf_pa_dc_power_w(reserve_power_w)
        reserve += params.dt_s * max(0.0, params.radio_rx_power_w_v345 - max_tx_dc_w)
    if params.routing_profile in ("dsdv", "neighbor82"):
        max_ack_rf_w = max(
            float(params.ack_power_w_v373),
            0.1 if getattr(self, "_learned_ack_power_v392", False) else 0.0,
        )
        reserve += params.dt_s * rf_pa_dc_power_w(max_ack_rf_w)
    self.full_step_reserve_j = reserve
```
- **Kiểm thử xác minh**: `test_d5_17_mode2_ack_overlap_never_overdraws` — đặt `battery = full_step_reserve_j + 1e-3`, tiêm main TX `1e6 us` + ACK sidecar `1e6 us` ở `0.5 W` + vận tốc cực đại; xác nhận `battery >= 0.0` và không xảy ra cắt năng lượng unfunded.

---

#### `D5-05` [P1 | `CONSENSUS_CONFIRMED`] — Nhập nhằng `0.0` trong Peer FOV, hiển thị UAV đã chết, ngược dấu Building FOV & lệch trần bán kính FOV

- **Nguyên nhân gốc**: (1) `_peer_fov_v333` mã hóa peer ngoài tầm là `(0.0, 0.0, 0.0)` trùng hệt va chạm `0 m` và không lọc UAV hết pin (`battery <= 0`); (2) `zhang_building_fov_v285.py:54-55` trả về `(bx - x)/map_m` ngược dấu với Zhang Eq. (26) và `v286` `(px - bx)/map_m`; (3) Trần `fov_radius_m` vênh nhau giữa `250.0 m`, `200.0 m` và `4 * uav_alt_m`.
- **Bằng chứng**: `zhang_peer_fov_v333.py:17-36`, `zhang_peer_fov_v336.py:26,33`, `zhang_building_fov_v285.py:54-55,76`, `zhang_eq26_nfz_v286.py:54-55,83`, `mission_v79_parameters.py:28`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 thống nhất dùng hằng `MAX_FOV_RADIUS_M = 250.0`, đổi sentinel không nhìn thấy/đã chết thành `(1.0, 1.0, 1.0)` (chuẩn padding cực đại Zhang Eq. 26), truyền `battery` vào `_peer_fov_v333`, và đảo dấu `v285` về `(x - bx)/map_m`. **Chọn Fix A** vì kiểm tra thêm `self_alive = battery[e, u] > 0.0` và tham số hóa `n_uav` (`range(n_uav - 1)`).
- **Giải pháp tối ưu đề xuất**:
```diff
# mission_v79_parameters.py
+MAX_FOV_RADIUS_M = 250.0
...
-    if not 0.0 < p.fov_radius_m <= 250.0:
+    if not 0.0 < p.fov_radius_m <= MAX_FOV_RADIUS_M:

# zhang_peer_fov_v333.py:17-36 (caller v333 & v336 truyền thêm world.buffers['battery'], n_uav, map_size_m)
     @wp.kernel
     def _peer_fov_v333(positions:wp.array3d(dtype=wp.float32),
+                       battery:wp.array2d(dtype=wp.float32),
                        output:wp.array3d(dtype=wp.float32),
-                       radius_m:float, map_m:float):
+                       n_uav:int, radius_m:float, map_m:float):
         e,u=wp.tid()
+        self_alive = battery[e,u] > 0.0
         px=positions[e,u,0];py=positions[e,u,1]
-        for slot in range(5):
+        for slot in range(n_uav - 1):
             j=slot
             if slot>=u:
                 j=slot+1
             rx=px-positions[e,j,0]
             ry=py-positions[e,j,1]
             d=wp.sqrt(rx*rx+ry*ry)
-            if d<=radius_m:
+            if self_alive and battery[e,j] > 0.0 and d<=radius_m:
                 output[e,u,slot*3]=d/map_m
                 output[e,u,slot*3+1]=rx/map_m
                 output[e,u,slot*3+2]=ry/map_m
             else:
-                output[e,u,slot*3]=0.
-                output[e,u,slot*3+1]=0.
-                output[e,u,slot*3+2]=0.
+                output[e,u,slot*3]=1.0
+                output[e,u,slot*3+1]=1.0
+                output[e,u,slot*3+2]=1.0

# zhang_building_fov_v285.py:54-55, 76 & zhang_eq26_nfz_v286.py:83
-            output[e,u,off+0]=(bx-x)/map_m
-            output[e,u,off+1]=(by-y)/map_m
+            output[e,u,off+0]=(x-bx)/map_m
+            output[e,u,off+1]=(y-by)/map_m
...
# Thay trần <= uav_alt_m*4.0 (v285) và <= 200.0 (v286) bằng <= MAX_FOV_RADIUS_M
```
- **Kiểm thử xác minh**: `test_d5_05_fov_sentinels_signs_and_bounds` — peer va chạm `0 m` ra `(0,0,0)`, peer đã chết (`battery=0`) hoặc ngoài tầm ra `(1,1,1)`; `v285` và `v286` cùng dấu `(dx, dy)`; `fov_radius_m=220.0` hợp lệ đồng bộ ở cả 4 module.

---

#### `D5-06` [P1 | `CONSENSUS_CONFIRMED`] — Thiếu `prior_ack` trong quan sát Actor khi học công suất ACK & sai giá trị khởi tạo/reset của fixed-power prior

- **Nguyên nhân gốc**: (1) `_obs95` / `hop_observation95_v365` chỉ ghép `[prior_hello, prior_data]`, bỏ qua `prior_ack` khi `ack_power_mode == 'learned'` (phá vỡ tính Markov ở V392); (2) `train_one_hop_power_v365.py:181-182, 460-461` luôn khởi tạo/reset `prior_hello` và `prior_data` về `0.1 W` kể cả khi `fixed_hello_w_override != 0.1`.
- **Bằng chứng**: `train_joint_radio_v345.py:43-50`, `one_hop_world_v365.py:214-219`, `local_power_obs_v376.py:33-43`, `train_one_hop_power_v365.py:181-182, 460-461`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 mở rộng ABI `+1` (`95→96`, `90→91`) khi `prior_ack is not None` và khởi tạo `init_hello`/`init_data` theo giá trị fixed thực tế. **Gộp tối ưu**: Đặt tên tham số thống nhất `prior_ack` + lưu/nạp `prior_ack` trong `one_hop_checkpoint_v383.py` (Fix B) + dùng `init_ack_w = float(ack_power_w)`, tham số `n_mask = n_radio + 1`, và cập nhật `hybrid_matd3_v344.py:36-47` chấp nhận `(91, 96)` khi `learn_ack_power=True` (Fix A).
- **Giải pháp tối ưu đề xuất**:
```diff
# scripts/gpu/train_joint_radio_v345.py:43-50
-def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
-    o=network_actor85_by_recipient_id_v347(world,learner_device='cpu')
-    mask=recipient_mask_v341(world,learner_device='cpu')
-    h=_normalize_prior_power_v385(last_hello,max_power_w).unsqueeze(-1)
-    d=_normalize_prior_power_v385(last_data,max_power_w).unsqueeze(-1)
-    return torch.cat((o,h,d,mask.float()),dim=-1).contiguous()
+def _obs95(world,last_hello,last_data,*,max_power_w:float=.5,learner_device:str|None=None,prior_ack:torch.Tensor|None=None):
+    target_dev = str(world.device) if learner_device is None else str(learner_device)
+    o=network_actor85_by_recipient_id_v347(world,learner_device=target_dev)
+    mask=recipient_mask_v341(world,learner_device=target_dev)
+    h=_normalize_prior_power_v385(last_hello.to(device=o.device,dtype=torch.float32),max_power_w).unsqueeze(-1)
+    d=_normalize_prior_power_v385(last_data.to(device=o.device,dtype=torch.float32),max_power_w).unsqueeze(-1)
+    parts=[o,h,d]
+    if prior_ack is not None:
+        parts.append(_normalize_prior_power_v385(prior_ack.to(device=o.device,dtype=torch.float32),max_power_w).unsqueeze(-1))
+    parts.append(mask.float())
+    return torch.cat(parts,dim=-1).contiguous()

# scripts/gpu/one_hop_world_v365.py:214-219
-def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5):
-    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w).clone()
-    obs[...,-8:]=hop_mask_v365(world,learner_device=str(obs.device)).to(obs.dtype)
-    if obs.shape!=(world.envs,6,95):
-        raise RuntimeError('V365 actor ABI must remain (E,6,95)')
+def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5,learner_device:str|None=None,prior_ack:torch.Tensor|None=None):
+    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w,learner_device=learner_device,prior_ack=prior_ack).clone()
+    n_mask = int(world.network.dims.n_radio) + 1
+    obs[...,-n_mask:]=hop_mask_v365(world,learner_device=str(obs.device)).to(obs.dtype)
+    expected_dim = 96 if prior_ack is not None else 95
+    if obs.shape!=(world.envs,int(world.network.dims.n_uav),expected_dim):
+        raise RuntimeError(f'V365 actor ABI mismatch: expected {expected_dim}D, got {obs.shape}')
     return obs.contiguous()

# scripts/gpu/train_one_hop_power_v365.py:115, 181-182, 460-465
-    actor_obs_base_dim={'full95':95,'compact90':90,'nopeer60':60}[actor_obs_mode]
+    actor_obs_base_dim={'full95':95,'compact90':90,'nopeer60':60}[actor_obs_mode] + (1 if ack_power_mode=='learned' else 0)
...
-    prior_hello=torch.full((envs,6),POWER_REF)
-    prior_data=prior_hello.clone()
+    n_uav = int(world.network.dims.n_uav)
+    init_hello_w = float(fixed_h) if fixed_h is not None else POWER_REF
+    init_data_w = float(fixed_d) if fixed_d is not None else POWER_REF
+    init_ack_w = float(ack_power_w)
+    prior_hello=torch.full((envs,n_uav),init_hello_w,dtype=torch.float32,device=world_torch_dev)
+    prior_data=torch.full((envs,n_uav),init_data_w,dtype=torch.float32,device=world_torch_dev)
+    prior_ack=(torch.full((envs,n_uav),init_ack_w,dtype=torch.float32,device=world_torch_dev)
+               if ack_power_mode=='learned' else None)
...
-        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
-        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
+        prior_hello=torch.where(done[:,None],torch.full_like(h,init_hello_w),h).detach()
+        prior_data=torch.where(done[:,None],torch.full_like(d,init_data_w),d).detach()
+        if prior_ack is not None:
+            prior_ack=torch.where(done[:,None],torch.full_like(a,init_ack_w),a).detach()
```
*(Cập nhật `compact_actor_obs_v370.py:11` chấp nhận `95/96`, `local_power_obs_v376.py:15` thêm `(91, 96)`, `hybrid_matd3_v344.py:36-47` chấp nhận `(91, 96)` khi `learn_ack_power=True`, và lưu/khôi phục `prior_ack` trong `one_hop_checkpoint_v383.py`.)*
- **Kiểm thử xác minh**: `test_d5_06_prior_ack_and_fixed_power_init` — xác nhận `ack_power_mode='learned'` trả về `96D`/`91D` với `obs[..., -9]` khớp `prior_ack` chuẩn hóa, và `fixed_hello_w_override=0.05` xuất đúng `0.05 W` ngay từ bước 0.

---

#### `D5-07` [P1 | `CONSENSUS_CONFIRMED`] — Thiếu hệ số suy giảm theo thời gian `exp(-eta * age)` trong `_compute_zhang_reward_v288` và `update_gcs_info_v387`

- **Nguyên nhân gốc**: Cả 2 kernel chỉ tính `factor = 1.0 if static_raw_count != 0 else 1.0/256.0` và bỏ hoàn toàn `wp.exp(-eta * age)`, khiến chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) lệch khỏi bản đồ niềm tin suy giảm trong `_reward_v79`.
- **Bằng chứng**: `mission_v288.py:64-75`, `gcs_information_gain_v387.py:38-48` (đối chiếu `mission_v79_kernels.py:402-403`).
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 thống nhất tuyệt đối (cả 2 kernel đều chạy sau khi `_reward_v79` đã tăng `ep_step[e]`, nên `t = int(ep_step[e])`). Chọn Fix A vì tham số hóa thêm `n_uav: int` trong `_compute_zhang_reward_v288`.
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-75, 130-135
     @wp.kernel
     def _compute_zhang_reward_v288(net: NetworkBuffersV67,
+                                   ep_step: wp.array(dtype=wp.int32),
                                    prev_u: wp.array2d(dtype=wp.float32),
                                    above: wp.array2d(dtype=wp.uint8),
                                    deltas: wp.array2d(dtype=wp.float32),
                                    crossings: wp.array2d(dtype=wp.uint8),
                                    blocked: wp.array(dtype=wp.uint8),
                                    failed: wp.array(dtype=wp.uint8),
-                                   logmf: float,logme:float,threshold:float,
-                                   zhang_max: int, static_raw_count:int, once_per_cell:int):
+                                   logmf: float,logme:float,eta:float,threshold:float,
+                                   n_uav:int, zhang_max: int, static_raw_count:int, once_per_cell:int):
...
+        t = int(ep_step[e])
-        for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                factor=1.0 if static_raw_count!=0 else 1.0/256.0
+        for u in range(n_uav):
+            gen = int(net.ledger_gen[e,u,u,c])
+            if gen >= 0:
+                age = wp.max(0.0, float(t - gen))
+                factor = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)
```
```diff
# scripts/gpu/gcs_information_gain_v387.py:26-49, 64-68
     def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
+             ep_step:wp.array(dtype=wp.int32),
              minimum:wp.array2d(dtype=wp.float32),
              delta:wp.array2d(dtype=wp.float32),
-             logmf:float,logme:float,raw_count:int,zhang_max:int,
+             logmf:float,logme:float,eta:float,raw_count:int,zhang_max:int,
              failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8),
              post_blocked:wp.array(dtype=wp.uint8)):
...
+        t = int(ep_step[e])
-        factor=1.0 if raw_count!=0 else 1.0/256.0
         for org in range(d.n_uav):
-            if s.ledger_gen[e,d.gcs_id,org,c]>=0:
+            gen = int(s.ledger_gen[e,d.gcs_id,org,c])
+            if gen >= 0:
+                age = wp.max(0.0, float(t - gen))
+                factor = 1.0 if raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)
```
*(Truyền `b['episode_step']` và `float(world.params.ds_aoi_eta)` từ `apply_zhang_reward_v288` và `gcs_information_gain_v387`.)*
- **Kiểm thử xác minh**: `test_d5_07_ewma_decay_parity` — với `static_raw_count=False, zhang_max_fusion_v364=False, ds_aoi_eta=0.05`, xác nhận độ bất định DS khớp `_reward_v79` trong `1e-6`.

---

### WAVE P2 — Lỗi Mức Trung Bình (Guards, Chẩn Đoán, Kahan & Sổ Cái Năng Lượng)

---

#### `D5-10` [P2 | `CONSENSUS_CONFIRMED`] — Decorator `@wp.kernel` / `@wp.func` không có guard `if HAS_WARP:`

- **Nguyên nhân gốc**: Các decorator `@wp.kernel`/`@wp.func` (và `import warp as wp` trực tiếp tại `one_hop_world_v365.py:24`) chạy vô điều kiện khi import, gây lỗi trên môi trường không cài `warp-lang`.
- **Bằng chứng**: `diagnostic_reset_v383.py:4`, `radio_energy_v383.py:9`, `energy_preflight_v383.py:4,14`, `ack_rf_v383.py:4,9,16` (phát hiện thêm ở Fix A), `one_hop_world_v365.py:24-105`, `gcs_information_gain_v387.py:15,25`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — chọn Fix A vì bao phủ thêm tệp phụ thuộc `ack_rf_v383.py`.
- **Giải pháp tối ưu đề xuất**: Import `HAS_WARP, wp` từ `zhang_xue.gpu.state_v67` (xóa `import warp as wp` ở `one_hop_world_v365.py:24`) và bọc toàn bộ các khối `@wp.kernel`/`@wp.func` trong cả 6 tệp dưới `if HAS_WARP:`.
- **Kiểm thử xác minh**: Chạy subprocess với `sys.modules['warp'] = None`, import cả 6 module và xác nhận exit code `0`.

---

#### `D5-18` [P2 | `ADJUDICATOR_CONFIRMED`] — `violation_counts` bị xóa trắng cho env đã `blocked`/`done` trong `_zhang_penalty_v284`

- **Nguyên nhân gốc**: Vòng `for k in range(3): violation_counts[e, k] = 0` chạy *trước* `if blocked[e] != wp.uint8(0): return`.
- **Bằng chứng**: `zhang_no_shield_v284.py:113-115`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:112-116
         e=wp.tid()
-        for k in range(3):violation_counts[e,k]=0
         if blocked[e]!=wp.uint8(0):
             return
+        for k in range(3):violation_counts[e,k]=0
```
- **Kiểm thử xác minh**: Kích hoạt vi phạm ở env 0 (`done[0] = 1`), gọi `step()` thêm 1 lần không reset; xác nhận `zhang_violations[0]` giữ nguyên giá trị cuối tập.

---

#### `D5-21` [P2 | `ADJUDICATOR_CONFIRMED`] — `safety_reason` bị ghi đè bằng `=` thay vì `|=`

- **Nguyên nhân gốc**: Gán trực tiếp `=` xóa mất các bit cờ cảnh báo trước đó (khác với `_extra_swept_penalty_v306` dùng `|`).
- **Bằng chứng**: `zhang_no_shield_v284.py:158` và `kernels/mission_v93_validation.py:59`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất**:
```diff
# zhang_no_shield_v284.py:158
-        safety_reason[e]=wp.uint8(flags)
+        safety_reason[e]=safety_reason[e] | wp.uint8(flags)

# kernels/mission_v93_validation.py:59
-            reason[e] = wp.uint8(128)
+            reason[e] = reason[e] | wp.uint8(128)
```
- **Kiểm thử xác minh**: Đặt sẵn `safety_reason[0] = 32`, kích hoạt vi phạm biên (bit 1) hoặc MAC overflow (bit 128), xác nhận bit `32` vẫn còn nguyên.

---

#### `D5-19` [P2 | `ADJUDICATOR_CONFIRMED`] — Thiếu bù Kahan trong `actual` radio debit và retirement writeoff khi cạn pin

- **Nguyên nhân gốc**: `debit_actual_radio_v383` và `commit_retirement_v383` tính phần năng lượng thực trừ chỉ từ `battery[e, u]` mà bỏ qua `comp[e, u]` trước khi xóa `comp` về `0.0`.
- **Bằng chứng**: `kernels/radio_energy_v383.py:57-68`, `kernels/energy_preflight_v383.py:19-22`, `one_hop_energy_ledger_v386.py:62-68`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất** (phần radio đã tích hợp ở `D5-15`; phần sổ cái ở `D5-02` dùng `checked_prop = prop + comp_delta`):
```diff
# research/zhang_xue/src/zhang_xue/gpu/kernels/energy_preflight_v383.py:19-22
     if blocked[e]==wp.uint8(0) and retire[e,u]!=wp.uint8(0):
-        writeoff[e,u]=wp.max(0.0,battery[e,u])
+        writeoff[e,u]=wp.max(0.0,battery[e,u]-compensation[e,u])
         battery[e,u]=0.0
         compensation[e,u]=0.0
```
- **Kiểm thử xác minh**: Đặt `battery=1.0, battery_comp=-1e-4`, kích hoạt về hưu và cạn pin; xác nhận `drain + comp_delta == actual + writeoff` sai số `< 1e-6 J`.

---

#### `D5-22` [P2 | `ADJUDICATOR_CONFIRMED`] — Sổ cái năng lượng tin `ack_power_w` từ caller và dung thứ airtime ACK âm (`>= -2 us`)

- **Nguyên nhân gốc**: `decompose_step_energy_v386` cho phép `other_us >= -2` (trái với `radio_energy_v383.py:29` bắt lỗi mọi `ack_us < 0`) và dùng `ack_power_w` caller truyền vào thay vì `world.network.dims.ack_tx_power_w`.
- **Bằng chứng**: `one_hop_energy_ledger_v386.py:19-20, 28-34`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 siết `other_us < 0` và đọc chuẩn từ `dims.ack_tx_power_w`. Giữ thêm guard `world.network.dims.ack_power_control_v392 == 0` của Fix A khi so khớp `ack_power_w` caller.
- **Giải pháp tối ưu đề xuất** (tích hợp trong `decompose_step_energy_v386` của `D5-02`):
```python
    other_us = us - hu - du
    # Kiểm tra trong batch guards: (other_us < 0.0).any() -> RuntimeError('V386 negative ACK/other airtime')
    dims_ack = float(world.network.dims.ack_tx_power_w)
    ack_rf = dims_ack if dims_ack > 0.0 else base_rf
    if ack_power_w is not None and world.network.dims.ack_power_control_v392 == 0:
        caller_ack = float(ack_power_w) if float(ack_power_w) > 0.0 else base_rf
        if abs(caller_ack - ack_rf) > 1e-6:
            raise ValueError(f'Caller ack_power_w={caller_ack} disagrees with dims.ack_tx_power_w={ack_rf}')
```
- **Kiểm thử xác minh**: Tiêm `other_us = -1` → bắt buộc ném `RuntimeError`; truyền `ack_power_w=0.5` khi `dims.ack_tx_power_w=0.1` → bắt buộc ném `ValueError`.

---

#### `D5-25` [P2 | `ADJUDICATOR_CONFIRMED`] — Mâu thuẫn kiểm tra `routing_profile` giữa `mission_v80.py` và `runtime_v67.py`

- **Nguyên nhân gốc**: `mission_v80.py:61` cho phép `(neighbor82_v377=True, routing_profile='dsdv')` trong khi `runtime_v67.py:117-118` bác bỏ ngay sau đó.
- **Bằng chứng**: `mission_v80.py:61` vs `runtime_v67.py:117-118`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất**: Đã tích hợp trong diff `D5-01` (`self.routing_profile != 'neighbor82'`).
- **Kiểm thử xác minh**: `GPUWorldV80Params(neighbor82_v377=True, routing_profile='dsdv', obs_schema_v2=True, hello_power_control_v337=True).validate()` phải ném `ValueError` ngay lập tức.

---

#### `D5-27` [P2 | `ADJUDICATOR_CONFIRMED`] — Hardcode `pa_slope = 5.0` (`5.e-6`) trong `radio_energy_v383.py`

- **Nguyên nhân gốc**: Hệ số dốc PA bị ghi cứng `5.e-6` thay vì truyền qua `SimDimsV67.pa_slope`.
- **Bằng chứng**: `kernels/radio_energy_v383.py:40` (đối chiếu `mission_v79.py:141`).
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%, giữ fallback `> 0.0 else 5.0` của Fix A).
- **Giải pháp tối ưu đề xuất**: Đã tích hợp ở `D5-16` (`SimDimsV67.pa_slope`, `mission_v79.py:169`) và `D5-15` (`validate_radio_energy_v383`).
- **Kiểm thử xác minh**: Đổi `dims.pa_slope = 4.0`, `ack_tx_power_w = 0.2`, tiêm `1000 us` ACK → xác nhận delta năng lượng bằng `4.0e-4 J`.

---

#### `D5-09` [P2 | `CONSENSUS_CONFIRMED`] — `accumulate_energy_stats_v388` tính cả GCS & env bị block vào quãng đường + trùng khóa `energy_other_tx_j`

- **Nguyên nhân gốc**: `distance` lấy norm trên cả 7 chỉ số radio (gồm GCS số 6) và mọi env chưa lọc `active & ~step_blocked`; `energy_other_tx_j` trùng hệt `energy_ack_tx_j` dễ gây cộng đúp ở script hậu xử lý.
- **Bằng chứng**: `one_hop_energy_stats_v388.py:9, 14, 16-22`; `train_one_hop_power_v365.py:198, 348`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — gộp **FP32 on-device + guard ABI `if 'energy_other_tx_j' in sum_fields:` của Fix B** với **đồng bộ `active_uav_seconds` theo `uav_mask` + xóa khóa thừa ở `train_one_hop_power_v365.py:198` của Fix A**.
- **Giải pháp tối ưu đề xuất**:
```diff
# scripts/gpu/one_hop_energy_stats_v388.py:5-32
 def post_preflight_active_v388(world,active):
     retired=world.buffers.get('preflight_retire_v383')
     if retired is None or not world.params.energy_full_step_preflight:
         return active.bool()
-    return active.bool() & ~torch.as_tensor(retired.numpy(),device=active.device,dtype=torch.bool)
+    n_uav = int(world.network.dims.n_uav)
+    return active.bool() & (wp.to_torch(retired)[:,:n_uav].to(device=active.device) == 0)

 def accumulate_energy_stats_v388(world,sum_fields,battery_pre,pos_pre,ledger,active):
     hello_j,data_j,ack_j,listen_j,propulsion_j=(ledger[k] for k in
         ('hello_j','data_j','ack_j','listen_j','flight_physical_j'))
-    other_j=ack_j
     drain,retired_j=ledger['drain_j'],ledger['retired_j']
-    distance=float(np.linalg.norm(
-        world.buffers['positions'].numpy()[:,:,:2].astype(np.float64)-pos_pre,
-        axis=-1).sum())
+    n_uav = int(world.network.dims.n_uav)
+    pos_now = wp.to_torch(world.buffers['positions'])[:,:n_uav,:2].to(torch.float32)
+    pos_prev = torch.as_tensor(pos_pre, device=pos_now.device, dtype=torch.float32)[:,:n_uav,:2]
+    uav_mask = active.to(device=pos_now.device, dtype=torch.bool) & (wp.to_torch(world.buffers['step_blocked'])[:,None] == 0)
+    step_dist = torch.linalg.norm(pos_now - pos_prev, dim=-1)
+    distance = float(torch.where(uav_mask, step_dist, torch.zeros_like(step_dist)).sum().item())
     sum_fields['energy_hello_tx_j']+=hello_j
     sum_fields['energy_data_tx_j']+=data_j
-    sum_fields['energy_other_tx_j']+=other_j
     sum_fields['energy_ack_tx_j']+=ack_j
+    if 'energy_other_tx_j' in sum_fields:  # Deprecated legacy checkpoint ABI alias
+        sum_fields['energy_other_tx_j']+=ack_j
...
-    sum_fields['active_uav_seconds']+=int(active.sum())*float(world.params.dt_s)
+    sum_fields['active_uav_seconds']+=int(uav_mask.sum().item())*float(world.params.dt_s)
```
*(Xóa `'energy_other_tx_j'` khỏi `sum_fields` khởi tạo mới ở `train_one_hop_power_v365.py:198` và biến thừa `other_j=ack_j` ở dòng 348.)*
- **Kiểm thử xác minh**: Di chuyển vị trí GCS hoặc UAV thuộc env đã `blocked`; xác nhận `total_uav_distance_m` thay đổi `0.0`.

---

#### `D5-20` [P2 | `ADJUDICATOR_CONFIRMED`] — Hàm legacy `_frame_radio_energy_j_per_world` thiếu năng lượng ACK và hardcode `pa_dc_w = 1.0`

- **Nguyên nhân gốc**: Tính tay `us*1e-6 + hello_extra + data_extra + radio_rx_idle` bỏ qua `step_radio_energy_j`, `world.pa_dc_w`, và phần ACK.
- **Bằng chứng**: `scripts/gpu/train_joint_radio_v345.py:58-69`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — gộp fast-path đọc `step_radio_energy_j`, fallback đầy đủ cho cả fixed-ACK lẫn learned-ACK của Fix A, và guard `should_sync_check(energy)` không gây sync CUDA của Fix B.
- **Giải pháp tối ưu đề xuất**:
```python
def _frame_radio_energy_j_per_world(world):
    from scripts.gpu.one_hop_device_helpers_v395 import should_sync_check
    n_uav = int(world.network.dims.n_uav)
    if getattr(world, '_actual_radio_v383', False) and 'step_radio_energy_j' in world.buffers:
        energy = wp.to_torch(world.buffers['step_radio_energy_j'])[:, :n_uav].to(torch.float32).sum(-1)
    else:
        n = world.network.data
        us = wp.to_torch(n['tx_airtime'])[:, :n_uav].to(torch.float32)
        hu = wp.to_torch(n['hello_tx_airtime_us'])[:, :n_uav].to(torch.float32)
        du = wp.to_torch(n['data_tx_airtime_us'])[:, :n_uav].to(torch.float32)
        ack_us = torch.clamp(us - hu - du, min=0.0)
        correction = (wp.to_torch(n['hello_extra_energy_j'])[:, :n_uav].to(torch.float32)
                      + wp.to_torch(n['data_extra_energy_j'])[:, :n_uav].to(torch.float32))
        if world.network.dims.ack_power_control_v392 != 0:
            correction = correction + wp.to_torch(n['ack_extra_energy_j_v392'])[:, :n_uav].to(torch.float32)
        else:
            ack_rf = float(world.network.dims.ack_tx_power_w) or float(world.params.tx_power_w)
            correction = correction + (ack_rf - float(world.params.tx_power_w)) * float(world.pa_slope) * 1e-6 * ack_us
        radio_rx_idle = wp.to_torch(n['radio_listen_energy_j'])[:, :n_uav].to(torch.float32)
        energy = (us * 1e-6 * float(world.pa_dc_w) + correction + radio_rx_idle).sum(-1)
    if should_sync_check(energy) and (not bool(torch.isfinite(energy).all()) or bool((energy < 0).any())):
        raise RuntimeError('Invalid measured radio TX joules')
    return energy
```
- **Kiểm thử xác minh**: Với `ack_power_w_v373=0.4`, xác nhận `_frame_radio_energy_j_per_world(world)` khớp `step_radio_energy_j.sum(-1)` trong `1e-6`.

---

#### `D5-23` [P2 | `ADJUDICATOR_CONFIRMED`] — `metrics_v313.py` bỏ qua `control_lost > 0` với `neighbor82`

- **Nguyên nhân gốc**: Dòng 76 chỉ kiểm tra `net.routing_profile == 'dsdv'`, bỏ sót `neighbor82` dù dùng chung FIFO điều khiển hữu hạn.
- **Bằng chứng**: `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76-77
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
-        raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
+    if np.any(control_lost > 0) and net.routing_profile in ('dsdv', 'neighbor82'):
+        raise RuntimeError(f'Bounded Warp {net.routing_profile} control FIFO dropped packet(s); source parity INVALID')
```
- **Kiểm thử xác minh**: Đặt `dsdv_control_lost[0] = 1` trên mạng `neighbor82`, xác nhận `read_neighbor82_production_metrics_v381(net)` ném `RuntimeError`.

---

#### `D5-24` [P2 | `ADJUDICATOR_CONFIRMED`] — `min_ack_setting` (`0.1`) và `max_*_setting` (`0.0`) trả giá trị giả khi `power_active_samples == 0`

- **Nguyên nhân gốc**: Khởi tạo biến min/max bằng `0.1`/`0.0` khiến báo cáo cuối xuất giá trị giả thay vì `None` khi không có mẫu hoạt động nào.
- **Bằng chứng**: `train_one_hop_power_v365.py:208-211, 338-344`; `one_hop_final_metrics_v392.py:114-123`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất**:
```diff
# scripts/gpu/train_one_hop_power_v365.py:208-211, 338-344
-    max_hello_setting=max_data_setting=0.
-    power_ack_sum=0.
-    max_ack_setting=0.
-    min_ack_setting=.1
+    max_hello_setting = max_data_setting = None
+    power_ack_sum = 0.0
+    max_ack_setting = min_ack_setting = None
...
-        max_hello_setting=max(max_hello_setting,mh)
-        max_data_setting=max(max_data_setting,md)
+        if na:
+            max_hello_setting = mh if max_hello_setting is None else max(max_hello_setting, mh)
+            max_data_setting = md if max_data_setting is None else max(max_data_setting, md)
         if ack_power_mode=='learned' and na:
             aa=a[active]
             power_ack_sum+=float(aa.sum())
-            max_ack_setting=max(max_ack_setting,float(aa.max()))
-            min_ack_setting=min(min_ack_setting,float(aa.min()))
+            amax, amin = float(aa.max()), float(aa.min())
+            max_ack_setting = amax if max_ack_setting is None else max(max_ack_setting, amax)
+            min_ack_setting = amin if min_ack_setting is None else min(min_ack_setting, amin)
```
- **Kiểm thử xác minh**: Chạy với toàn bộ UAV cạn pin (`power_active_samples == 0`), xác nhận cả 4 trường `min/max_p_*_setting_w` trả về `None`.

---

### WAVE P3 — Tối Ưu Hóa, Schema/Manifest & Tham Số Hóa Mở Rộng

---

#### `D5-12` [P2 | `CONSENSUS_CONFIRMED`] — Tính toán công suất đẩy FP32 thừa (dead code) trong `_move_nominal_force_accel_v393`

- **Nguyên nhân gốc**: Dòng 88–92 tính `v`, `x`, `p_blade`, `p_ind`, `p_par` (gồm 3 phép `wp.sqrt`) rồi bỏ hoàn toàn, dùng `_zeng_accel_power_w_v393(...)` ở dòng 94.
- **Bằng chứng**: `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:88-92`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** (A = B 100%).
- **Giải pháp tối ưu đề xuất**:
```diff
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:87-95
             pos_xy[e,u,1]=pos[e,u,1]
-            v=wp.sqrt(vx*vx+vy*vy)
-            x=v*v/(2.0*4.03*4.03)
-            p_blade=79.86*(1.0+3.0*v*v/14400.0)
-            p_ind=88.63*wp.sqrt(1.0/(wp.sqrt(1.0+x*x)+x))
-            p_par=0.5*0.6*1.225*0.05*0.503*v*v*v
             air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
             p_prop=_zeng_accel_power_w_v393(old_vx,old_vy,vx,vy,dt_s)
```
- **Kiểm thử xác minh**: So sánh `positions`, `velocities`, `battery` trước và sau xóa — phải khớp từng bit.

---

#### `D5-26` [P2 | `ADJUDICATOR_CONFIRMED`] — `actor_continuous_learned_dim` hardcode `0/2/3` thay vì đọc từ `model`

- **Nguyên nhân gốc**: Trả về hằng cứng `2`/`3` cho các mode cố định thay vì đọc thuộc tính thực tế của `model`.
- **Bằng chứng**: `scripts/gpu/one_hop_final_metrics_v392.py:96-99`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — chọn `getattr(model, 'actor_policy_cont_dim', model.cont_dim)` phòng thủ của Fix B.
- **Giải pháp tối ưu đề xuất**:
```diff
# scripts/gpu/one_hop_final_metrics_v392.py:96-99
-            'actor_continuous_learned_dim':(
-                0 if power_mode=='fixed_100mw' else
-                2 if power_mode=='fixed_both_learn_route' else
-                3 if power_mode=='fixed_hello_learn_data' else model.cont_dim),
+            'actor_continuous_learned_dim':(
+                0 if power_mode=='fixed_100mw' else
+                int(getattr(model, 'actor_policy_cont_dim', model.cont_dim))),
```
- **Kiểm thử xác minh**: Xác nhận giá trị khớp `0` ở `fixed_100mw` và `model.actor_policy_cont_dim` trên mọi tổ hợp mode còn lại.

---

#### `D5-11` [P2 | `CONSENSUS_CONFIRMED`] — Trôi lệch Schema/Manifest V378–V394 và đọc `os.environ` mỗi bước trong `mission_v80.py`

- **Nguyên nhân gốc**: (1) `v380_neighbor82_schema.py:45` báo nhầm khóa tùy chọn hợp lệ vào `extra` và thiếu các khóa V392–V394; (2) `effective_runtime_manifest_v378.py` thiếu cờ công suất/lắng nghe/ưu tiên và 4 cờ `os.environ` chuyển động; (3) `mission_v80.py:260-284` đọc 4 biến `os.environ` ở mỗi bước `step()`.
- **Bằng chứng**: `v380_neighbor82_schema.py:43-45`; `effective_runtime_manifest_v378.py:34-52, 80-87`; `mission_v80.py:260-284`; `data_power_world_v343.py:34-37`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — gộp `world_device` vào `OPTIONAL` + đặt helper `parse_v80_motion_ablation_env` trong `mission_v79_parameters.py` (giữ `mission_v80.py <= 500` LOC theo Fix B) + hàm `refresh_motion_ablation_flags()` cho unit test (Fix A).
- **Giải pháp tối ưu đề xuất**:
```diff
# scripts/gpu/v380_neighbor82_schema.py:43-45
-    if set(raw)-{'replay_capacity','dsdv_app_ack_priority_v388','coalesce_queued_app_ack_v388'}!=REQUIRED:
-        raise ValueError('Unknown or missing V380 Neighbor82 fields: '
-                         f'extra={sorted(set(raw)-REQUIRED)}, missing={sorted(REQUIRED-set(raw))}')
+    OPTIONAL = {
+        'replay_capacity', 'dsdv_app_ack_priority_v388', 'coalesce_queued_app_ack_v388',
+        'ack_power_mode', 'reward_information_mode_v393', 'reward_local_weight_v394',
+        'reward_gcs_weight_v394', 'accel_energy_optin_v393', 'world_device',
+    }
+    extra = sorted(set(raw) - REQUIRED - OPTIONAL)
+    missing = sorted(REQUIRED - set(raw))
+    if extra or missing:
+        raise ValueError(f'Unknown or missing V380 Neighbor82 fields: extra={extra}, missing={missing}')
```
- Tách `parse_v80_motion_ablation_env(zhang_force_action: bool) -> dict` vào `mission_v79_parameters.py`; cache 1 lần vào `self._motion_ablation_cfg` trong `WarpParallelMissionV80._configure_before_initial_reset()` (kèm `refresh_motion_ablation_flags()`), dùng trong `step()` (0 lệnh `os.environ.get`/bước).
- Mở rộng `effective_runtime_manifest_v378.py` ghi đầy đủ `hello_power_control`, `data_power_control`, `radio_listen_energy`, `ack_tx_power_w`, `ack_power_control_v392`, `dsdv_app_ack_priority_v388`, `coalesce_queued_app_ack_v388` vào `radio_dimensions_effective`, ghi `motion_ablation_env` vào `resolved_semantics`, và bổ sung `accel_energy_optin_v393`, `routing_profile`, `tx_power_w`, `ack_power_w_v373` vào danh sách đối chiếu `flags`.
- **Kiểm thử xác minh**: Thiếu 1 khóa bắt buộc khi có `replay_capacity` → `extra=[]`; xác nhận manifest chứa đủ toàn bộ cờ RF và `motion_ablation_env`.

---

#### `D5-13` [P2 | `CONSENSUS_CONFIRMED`] — Hardcode biên bản đồ `1000.0` trong `_zhang_penalty_v284` & hằng số cứng `6` UAV / `7` Radio / `20×20` lưới

- **Nguyên nhân gốc**: Biên sân bay `1000.0`, số UAV `6`, số radio `7`, số ô `400` và offset lát quan sát bị ghi cứng thay vì lấy từ `SimDimsV67` / `GPUWorldV79Params`.
- **Bằng chứng**: `zhang_no_shield_v284.py:125`; `mission_v79.py:144-233`; `mission_v80.py:151-256`; `mission_v288.py:19-20`; `one_hop_world_v365.py:71-217`; `compact_actor_obs_v370.py:11-20`; `local_power_obs_v376.py:27`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả 2 thống nhất thêm `num_uavs=6, grid_w=20, map_size_m=1000.0` vào `GPUWorldV79Params` và tham số hóa toàn bộ kernel/slice; gộp thêm ràng buộc `1 <= num_uavs <= SOURCE_PHY_ACK_CAP` ở Mode-2 của Fix B.
- **Giải pháp tối ưu đề xuất**:
```diff
# zhang_no_shield_v284.py:105-127
-        n_buildings:int,b_stride:int,safe_distance:float,
+        n_buildings:int,b_stride:int,safe_distance:float,map_size_m:float,n_uav:int,
...
-        for i in range(6):
+        for i in range(n_uav):
             ...
-            if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
+            if x<0.0 or x>map_size_m or y<0.0 or y>map_size_m:
```
- Thêm `num_uavs: int = 6`, `grid_w: int = 20`, `map_size_m: float = 1000.0` vào `GPUWorldV79Params` (validate `map_size_m > 0`, `grid_w >= 1`, `1 <= num_uavs <= SOURCE_PHY_ACK_CAP` khi `routing_profile in ('dsdv', 'neighbor82')`).
- Thay `6`/`7`/`400` bằng `self.num_uavs`, `self.num_uavs + 1`, `self.grid_w * self.grid_w` tại `mission_v79.py`, `mission_v80.py`, `mission_v288.py`, `one_hop_world_v365.py` (`range(d.n_uav)`, `d.n_uav + 1`), `compact_actor_obs_v370.py` & `local_power_obs_v376.py` (`n_uav = obs.shape[1]`, `n_peers = n_uav - 1`, lát `[47 : 47 + 7 * n_peers]`).
- **Kiểm thử xác minh**: (a) `map_size_m=500.0`, đặt UAV tại `x=510.0` → `violation_counts[0, 2] == 1`; (b) `num_uavs=4` → shape `(E, 4, 2)` và `(E, 5, 3)` chạy sạch không lỗi.

---

## 4. Hướng Dẫn Quyết Định Cho Các Lựa Chọn Thiết Kế / Đánh Đổi Nghiên Cứu (`T5-01` – `T5-04`)

Cả 4 mục dưới đây đều là **lựa chọn thiết kế có chủ đích** (không phải lỗi). **Không tự ý thay đổi mặc định** nếu chưa có quyết định thực nghiệm rõ ràng:

| ID | Hành vi hiện tại trong V394 | Khuyến nghị hợp nhất cho bài báo & thực nghiệm |
| :--- | :--- | :--- |
| **`T5-01`** (`zhang_once_per_cell_v387`) | Mặc định `False` ở factory gốc (giữ đúng Zhang 2024 Eq. 28 cho phép vượt ngưỡng nhiều lần), còn `train_one_hop_power_v365.py:168` bật `True` cho Neighbor82 và `dsdv_anti_farm_v394`. | **Giữ nguyên cấu trúc tách biệt**, đồng thời log `zhang_once_per_cell_v387` nổi bật ở **cả top-level metrics lẫn `effective_config['resolved_semantics']`** để không bao giờ trộn lẫn bảng kết quả Zhang-baseline và anti-farm. |
| **`T5-02`** (NFZ tâm tòa nhà `v286` vs biên footprint `v285`) | `zhang_eq26_nfz_v286.py` dùng điều kiện tâm-trong-FOV; `zhang_building_fov_v285.py` dùng điểm-gần-nhất-trên-footprint. | **Giữ cả hai như 2 biến thể ablation rõ ràng** (sau khi đã sửa dấu và trần bán kính của `v285` ở `D5-05`). Dùng `v286` khi tái lập đúng Zhang Eq. (26); ưu tiên `v285` (hoặc thêm cờ `nfz_detection_mode: Literal['center', 'footprint']`) cho bản đồ đô thị có tòa nhà rộng (`half_width > fov_radius_m`). |
| **`T5-03`** (Preset phần thưởng `one_hop_reward_v393.py`) | 4 preset (`zhang_oracle_v392`, `gcs_delivered_v393`, `gcs_balanced_v393`, `weighted_gcs_v394`) xây trên bộ trọng số Zhang ($\omega_1=30, \omega_2=10, \omega_3=30, \omega_4=20$). | **Giữ bất biến 4 preset** để bảo toàn khả năng tái lập. Khi so sánh chéo giữa các preset trong bài báo, luôn báo cáo các **chỉ số nhiệm vụ không trọng số** (GCS true positives, target coverage, tổng năng lượng, PDR) song song với shaped return và ghi rõ `(reward_information_mode_v393, local_weight, gcs_weight)`. |
| **`T5-04`** (Độ lệch thang chuẩn hóa `prior_power` vs replay buffer) | Actor quan sát `prior_power` chuẩn hóa trên `[0.025, max_learned_power_w]`, trong khi hành động thực thi trong replay buffer giữ thang toàn cục `[0.025, 0.5]` W. | **Giữ nguyên** để bảo vệ tương thích ABI checkpoint và giữ toàn bộ dải động cho Actor ở `max_learned_power_w=0.1`. Ghi chú rõ hợp đồng dual-scale này trong `one_hop_action_units_v383.py` và áp dụng `_normalize_prior_power_v385` đồng nhất cho `prior_ack` (`D5-06`). |

*(Lưu ý: 4+1 phát hiện bị bác bỏ `R5-01`–`R5-05` trong `D5_adjudicated.md` — bao gồm `battery_pre_motion_v384`, giới hạn `0.1 W` của learned ACK, hook `_validate_application_actions`, `SOURCE_PHY_ACK_CAP`, và `_clear_masked_diagnostics_v79` — đã được kiểm chứng là hoạt động đúng, tuyệt đối không chỉnh sửa.)*

---

## 5. Checklist Kiểm Thử Tổng Thể Sau Triển Khai

1. **Bộ kiểm thử đồng nhất CPU vs. CUDA (FP32 Parity)**: Chạy rollout 20 bước (`envs=8`, `neighbor82_v377=True`, `learned_ack_power_v392=True`, `radio_listen_energy_v345=True`, `accel_energy_optin_v393=True`) trên `cpu` và `cuda:0`; kiểm tra `battery`, `reward`, `obs`, `step_radio_energy_j`, `gcs_info_delta_v387` khớp trong `rtol=1e-5, atol=1e-4`.
2. **Kiểm toán CUDA Sync (Nsight / NVTX)**: Profile 50 bước `run_one_hop_cpu_v365(..., world_device='cuda:0', learner_device='cuda:0')`; xác nhận **0 lượt `cudaMemcpyDtoH`** trong `gcs_information_gain_v387`, `funded_idle_baseline_v386`, `post_preflight_active_v388`, và `capture_completed_episodes` (khi không có env `done`).
3. **Kiểm thử Import không cần Warp**: Chạy với `sys.modules['warp'] = None` cho cả 6 tệp ở `D5-10`.
4. **Kiểm tra quy mô module (`<= 500` LOC)**: Kiểm tra `wc -l` trên `mission_v79.py`, `mission_v80.py`, `train_one_hop_power_v365.py` sau khi tách `one_hop_device_helpers_v395.py` và `parse_v80_motion_ablation_env`.
