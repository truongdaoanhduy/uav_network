# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V386 DOMAIN X1 (DELTA AUDIT V385 → V386)

- **Phạm vi thẩm định:** Toàn bộ 9 file production sửa đổi, 1 module production mới (`scripts/gpu/one_hop_energy_ledger_v386.py`), 10 file test mới (`tests/test_v386_*.py`), 12 tuyên bố `CPU_FIX_REPRODUCED`, 11 tuyên bố `PARTIAL_CPU_FIX`, giới hạn `<= 500 LOC` và bản vá V380.
- **Nguồn đối chiếu:**
  - Agent A: `domainX1_agentA.md` (7 ứng viên: `X1-A-01` .. `X1-A-07`)
  - Agent B: `domainX1_agentB.md` (9 ứng viên: `X1-B-01` .. `X1-B-09`)
  - Mã nguồn V386 (READ-ONLY): `V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`

---

## TỔNG HỢP KẾT QUẢ THẨM ĐỊNH

| Chỉ số | Số lượng | Ghi chú |
|---|---:|---|
| Tổng ứng viên Agent A | 7 | `X1-A-01` .. `X1-A-07` |
| Tổng ứng viên Agent B | 9 | `X1-B-01` .. `X1-B-09` |
| **CONSENSUS_ACCEPTED** (Cả A & B, đã xác minh code V386) | **7** | `X1-C01`, `X1-C02`, `X1-C03`, `X1-C04`, `X1-C05`, `X1-C06`, `X1-C10` |
| **ARBITER_CONFIRMED** (Độc lập từ 1 Agent, đã xác minh code V386) | **3** | `X1-C07` (`X1-B-06`), `X1-C08` (`X1-B-07`), `X1-C09` (`X1-B-08`) |
| **ARBITER_REJECTED** (Trích dẫn/tên file/biến sai lệch) | **1** | `X1-R01` (4 tên file test & biến snippet sai trong báo cáo Agent B) |
| **Tổng lỗi duy nhất được xác nhận (Confirmed Unique)** | **10** | `X1-C01` .. `X1-C10` (9 `CODE_BUG`, 1 mục kết hợp `CODE_BUG` + `RESEARCH_DESIGN`) |

### Kiểm tra giới hạn `<= 500 LOC` trên 10 file production thuộc Delta V385 → V386
Tất cả 10 file đều đạt ngưỡng `<= 500 LOC`:
- `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py`: `300 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`: `483 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py`: `228 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`: `291 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`: `61 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`: `163 LOC`
- `scripts/gpu/moving_network_endurance_v372.py`: `192 LOC`
- `scripts/gpu/one_hop_energy_ledger_v386.py`: `67 LOC` *(mới thêm trong V386)*
- `scripts/gpu/one_hop_episode_metrics_v383.py`: `42 LOC`
- `scripts/gpu/train_one_hop_power_v365.py`: `481 LOC`

---

## BẢNG CHẤM ĐIỂM 23 TUYÊN BỐ V386 (`12 CPU_FIX_REPRODUCED` + `11 PARTIAL_CPU_FIX`)

| Mã V385 | Nhãn CSV V386 | Kết luận Trọng tài V386 | Lý do xác minh trực tiếp trên mã nguồn V386 |
|---|---|---|---|
| `V385-W1-C01` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN LÕI / CÒN LỖI PHỤ** (`X1-C03`, `X1-C04`) | Đã loại UAV `preflight_retire_v383 != 0` và world `failed` ở `one_hop_energy_ledger_v386.py:59-67`, nhưng thiếu nhân `funded_fraction` khi `rx_w > idle_w` và chưa nối vào `train_joint_radio_v345.py`. |
| `V385-W1-C02` | `CPU_FIX_REPRODUCED` | **ĐÓNG 1 PHẦN** (`X1-C01`) | `phy_v67.py:196-207` chỉ chuẩn hóa thứ tự đầu mút cho `obstacle_model_id == 3`; modes `0, 1, 2, 4` (`214, 219-239`) vẫn bất đối xứng FP32. |
| `V385-W1-C04` | `CPU_FIX_REPRODUCED` | **ĐÓNG 1 PHẦN / HỒI QUY MỚI** (`X1-C06`) | Tách được `counts[key]`, nhưng `one_hop_episode_metrics_v383.py:29` gây `KeyError: 'counts'` với checkpoint V385 cũ và `episode_summary` (`40`) vẫn rơi mất khóa `mean_target_coverage` khi mọi episode đều `targets == 0`. |
| `V385-W1-C07` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH** | `event_finish_v383.py:81-93` và `events_v67.py:151-160, 423-432` phân loại `PKT_DATA` và `hello` độc lập hoàn toàn với `data_power_control` / `hello_power_control`. |
| `V385-W2-C01` | `CPU_FIX_REPRODUCED` | **ĐÓNG 1 PHẦN / HỒI QUY MỚI** (`X1-C06`) | Cùng gốc với `V385-W1-C04` (`KeyError: 'counts'` khi resume V385 và schema drift khi `targets == 0`). |
| `V385-W2-C03` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN LÕI / CÒN LỖI PHỤ** (`X1-C03`, `X1-C04`) | Đã kẹp `exempt <= listen` theo từng UAV trong `funded_idle_baseline_v386`, nhưng còn hở `funded_fraction` khi cạn pin một phần (`rx_w > idle_w`) và bỏ sót `train_joint_radio_v345.py`. |
| `V385-W3-C01` | `CPU_FIX_REPRODUCED` | **ĐÓNG 1 PHẦN** (`X1-C05`) | Đã xóa `pending_*` khi `q_src == r`, nhưng `mac_storage_v383.py:80-82` vẫn chặn ACK eviction khi UAV đang `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` (gây bỏ đói ACK). |
| `V385-W3-C07` | `CPU_FIX_REPRODUCED` | **ĐÓNG 1 PHẦN** (`X1-C01`) | Mới đóng `obstacle_model_id == 3`; modes `0, 1, 2, 4` trong `phy_v67.py:214, 219-239` vẫn vi phạm đối xứng FP32. |
| `V385-W3-C17` | `CPU_FIX_REPRODUCED` | **ĐÓNG 1 PHẦN** (`X1-C05`) | Bảo vệ toàn bộ trạng thái `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` quá rộng (`mac_storage_v383.py:80-82`) thay vì chỉ bảo vệ slot đầu `q_order[e,r,0]`. |
| `V385-W3-C20` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH** | `phy_v67.py:55-56` thêm guard ngoài biên lưới `[0, grid_w * cell_size_m)` cho `manhattan` trong `_in_bo`, khớp 1-1 với Warp. |
| `V385-W4-C10` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN LÕI / CÒN LỖI PHỤ** (`X1-C03`, `X1-C04`) | Đã loại `preflight_retire_v383 != 0`, nhưng còn hở `funded_fraction` và `train_joint_radio_v345.py`. |
| `V385-W5-C04` | `CPU_FIX_REPRODUCED` | **ĐÓNG SẠCH PHẦN LÕI / CÒN LỖI PHỤ** (`X1-C03`, `X1-C04`) | Giống `W1-C01` / `W2-C03`: phần lõi `one_hop_energy_ledger_v386.py` chuẩn, nhưng còn nhánh `rx_w > idle_w` khi cạn pin một phần và `train_joint_radio_v345.py`. |
| `V385-W1-C09` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL + PHÁT SINH LỖI MỚI** (`X1-C02`, `X1-C07`) | Đọc `step_radio_energy_j` qua `one_hop_energy_ledger_v386.py`, nhưng phát sinh crash `ack_power_w <= 0.0` (`X1-C02`) và dead code `propulsion_j < -1e-3`. |
| `V385-W1-C17` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** (`X1-C05`) | `mac_storage_v383.py:79` vẫn khóa ở `dims.neighbor82_v377 != 0`, chưa mở rộng sang `route_mode == 2` (DSDV). |
| `V385-W2-C02` | `PARTIAL_CPU_FIX` | **GÁN NHẦM (CHƯA SỬA GÌ)** (`X1-C09`) | `read_neighbor82_gcs_metrics_v381` tại `train_one_hop_power_v365.py:449` vẫn đọc sau `world.auto_reset_gpu()` (`377`), hoàn toàn chưa sửa trong V386. |
| `V385-W3-C18` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** | Đã sửa phân loại `hello/data_tx_airtime_us`, nhưng phần ghi đè `dims.ack_tx_power_w = 0.1` ở `mission_v80.py` vẫn giữ nguyên. |
| `V385-W4-C02` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL + PHÁT SINH LỖI MỚI** (`X1-C02`, `X1-C07`) | Đã tách `retired_reserve_writeoff` ở `moving_network_endurance_v372.py`, nhưng `one_hop_energy_ledger_v386.py` crash khi `ack_power_w <= 0.0` và `radio_energy_v383.py` chưa scale `hello_extra_energy_j`/`data_extra_energy_j`. |
| `V385-W4-C03` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** (`X1-C08`) | `mission_v288.py:66-68` đã chia `/ 256.0`, nhưng vẫn thiếu `wp.exp(-eta * age)`; `above` unlatch là `RESEARCH_DESIGN`. |
| `V385-W4-C16` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** | Đã sửa phân loại airtime, nhưng `radio_energy_v383.py:32-37` vẫn dùng `pa_dc_w` tĩnh cùng `net.tx_power_current[e]` động. |
| `V385-W5-C02` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** (`X1-C08`) | Đã chia `/ 256.0` UQ8.8; `r2` unlatch và bỏ qua `truth` được phân loại `RESEARCH_DESIGN`. |
| `V385-W5-C05` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** (`X1-C06`) | Sửa được `counts[key]`, nhưng chưa đổi `gcs_tp` sang active-state và còn lỗi resume `KeyError: 'counts'`. |
| `V385-W5-C14` | `PARTIAL_CPU_FIX` | **ĐÚNG LÀ PARTIAL** (`X1-C08`) | Đã chia `/ 256.0` ở `mission_v288.py:66-68`, nhưng vẫn thiếu `wp.exp(-eta * age)` và chưa đồng bộ `mac_delivery_v383.py`. |
| `V385-W5-C15` | `PARTIAL_CPU_FIX` | **GÁN NHẦM (CHƯA SỬA GÌ)** (`X1-C09`) | `power_hello_sum`/`power_data_sum` tại `train_one_hop_power_v365.py:269-270` và `436-437` vẫn cộng cả UAV chết bị ép `P_MIN = 0.025 W`. |

---

## DANH SÁCH LỖI ĐƯỢC XÁC NHẬN (`CONSENSUS_ACCEPTED` & `ARBITER_CONFIRMED`)

### [X1-C01] Chuẩn hóa đối xứng FP32 trong `phy_v67.py` mới vá mode 3 (rooftop diffraction), bỏ sót các mode `0, 1, 2, 4` và vật cản hình trụ
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W1-C02, W3-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-239`
- **Bằng chứng mã nguồn V386:**
  ```python
  # phy_v67.py:196-214, 219-227
  if obstacle_model_id == 3 and i > j:
      ax, ay, az = xj, yj, zj
      bx1, by1, bz1 = xi, yi, zi
  else:
      ax, ay, az = xi, yi, zi
      bx1, by1, bz1 = xj, yj, zj
  ...
  if obstacle_model_id == 0:
      hits = _segment_hits_rect3d_height_v251(xi, yi, zi, xj, yj, zj, bx, by, bw, bh, btop)
  elif obstacle_model_id == 1: ...
  ```
  Nhánh `obstacle_model_id == 3` dùng `(ax, ay, az) -> (bx1, by1, bz1)`, còn các mode `0, 1, 2, 4` (cả hộp `_segment_hits_rect3d_height_v251` và hình trụ `fx, fy = xi - bx, yi - by`) vẫn truyền trực tiếp `(xi, yi, zi) -> (xj, yj, zj)`.
- **Nguyên nhân gốc (Root Cause):** V386 chỉ hoán đổi cặp đầu mút khi `obstacle_model_id == 3 and i > j`, không chuẩn hóa toàn cục ngay từ đầu cho mọi `obstacle_model_id` (và tương tự trong phép tính vector tia `dx, dy = xj - xi, yj - yi` ở hình trụ). Dưới số học dấu phẩy động `float32`, đảo chiều tia $(i \to j)$ thành $(j \to i)$ gây sai khác làm tròn tại biên cắt vật cản.
- **Tác động:** Kênh vật lý vẫn vi phạm định luật thuận nghịch điện từ (`gain[e, i, j] != gain[e, j, i]`) trên toàn bộ các kịch bản dùng mode `0, 1, 2, 4` hoặc vật cản hình trụ.

### [X1-C02] `one_hop_energy_ledger_v386.py` crash khi `ack_power_w <= 0.0` (chế độ kế thừa) và `train_one_hop_power_v365.py:292-293` chứa nhánh kiểm tra `propulsion_j < -1e-3` là dead code
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** NEW
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:26, 40-41, 46-50`; `scripts/gpu/train_one_hop_power_v365.py:292-293`
- **Bằng chứng mã nguồn V386:**
  ```python
  # scripts/gpu/one_hop_energy_ledger_v386.py:26, 40-41, 46-50
  a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
  ...
  if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
      raise RuntimeError('V386 radio TX ledger does not balance')
  ...
  prop=drain-radio-retired
  if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
      raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
  return dict(..., flight_j=float(np.maximum(0.,prop).sum()), ...)
  ```
  ```python
  # scripts/gpu/train_one_hop_power_v365.py:292-293
  if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
      raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; ...')
  ```
- **Nguyên nhân gốc (Root Cause):**
  1. Trong `ack_rf_v383.py:5-6`, `ack_tx_power_w <= 0.0` có nghĩa là **kế thừa `base_w` (`tx_power_current`)**, tức chênh lệch công suất bằng `0`. Nhưng `one_hop_energy_ledger_v386.py:26` lại thay thẳng `ack_power_w = 0.0` vào `base_pa + 5.*(0.0 - base_rf)`, làm `tx_nom` nhỏ hơn thực tế (`tx_scale = 2.0 > 1.001` khi `base_pa=1.0, base_rf=0.1`) và kích hoạt `RuntimeError('V386 radio TX ledger does not balance')`.
  2. `flight_j` ở dòng 50 đã bị kẹp `np.maximum(0., prop).sum()`, nên `propulsion_j >= 0.0` luôn đúng; nhánh `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:292` trở thành mã chết (và kẹp âm thầm các giá trị `prop` trong `[-2e-3, 0)`).
- **Tác động:** Làm sập mọi cấu hình dùng `ack_power_w <= 0.0` khi gọi `decompose_step_energy_v386`, đồng thời vô hiệu hóa thông điệp chẩn đoán `V373 negative energy`.

### [X1-C03] `funded_idle_baseline_v386` miễn trừ sai phần năng lượng RX phụ trội thành IDLE khi UAV cạn pin một phần (`rx_power_w > idle_power_w`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W1-C01, W2-C03, W4-C10, W5-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:62-65`; `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:53-54`
- **Bằng chứng mã nguồn V386:**
  ```python
  # scripts/gpu/one_hop_energy_ledger_v386.py:62-65
  listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
  tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
  idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
  exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
  ```
- **Nguyên nhân gốc (Root Cause):** Khi `0 < battery < joules`, kernel `radio_energy_v383.py:53-54` nhân `listen_j` với `funded_fraction = actual / joules`, khiến `radio_listen_energy_j` chỉ chứa `idle_exposure * funded_fraction + rx_excess * funded_fraction`. Tuy nhiên, `funded_idle_baseline_v386:64-65` không nhân `idle_exposure` với `funded_fraction` trước khi lấy `torch.minimum(listen, idle_exposure)`, nên phần RX phụ trội được tính gộp vào phần miễn trừ IDLE.
- **Tác động:** Ở bước UAV cạn pin một phần với `rx_power_w > idle_power_w`, chi phí RX phụ trội bị miễn trừ sai vào `idle_baseline` (ví dụ `battery=0.2J`, `idle=0.2W`, `rx=0.4W`, `dt=1s` ⇒ `exempt=0.20J` thay vì `0.10J`, phạt `0.00J` thay vì `0.10J`).

### [X1-C04] `train_joint_radio_v345.py` chưa được cập nhật theo `one_hop_energy_ledger_v386.py`, giữ nguyên cơ chế tính năng lượng hardcode `1.0 W` và không miễn trừ IDLE
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W1-C01, W2-C03, W5-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_joint_radio_v345.py:58-90, 183-190`
- **Bằng chứng mã nguồn V386:**
  ```python
  # scripts/gpu/train_joint_radio_v345.py:66, 183, 189-190
  energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
  ...
  radio_energy=_frame_radio_energy_j_per_world(world)
  ...
  reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
        failed=wp.to_torch(world.buffers['failed']))
  ```
- **Nguyên nhân gốc (Root Cause):** V386 bỏ qua hoàn toàn `train_joint_radio_v345.py`: `_frame_radio_energy_j_per_world` vẫn tự cộng `us*1e-6` (hardcode `1.0 W` DC baseline thay vì dùng `step_radio_energy_j` / `decompose_step_energy_v386`) và gọi `_reward_from_novel_gcs_evidence_v362` với `radio_idle_baseline_j=None`, dù `run_joint_radio_cpu_v345` vẫn nhận `radio_idle_power_w` và `radio_rx_power_w`.
- **Tác động:** Nhánh `train_joint_radio_v345.py` tiếp tục phạt sai toàn bộ năng lượng IDLE và dùng công thức TX hardcode không khớp với `train_one_hop_power_v365.py`.

### [X1-C05] `mac_storage_v383.py:78-100` chặn `PKT_E2E_ACK` eviction quá rộng trên toàn bộ trạng thái `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`, bỏ sót DSDV (`route_mode == 2`) và thiếu fallback tại GCS
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W3-C01, W3-C17, W1-C17
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-115`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mac_storage_v383.py:78-82, 90-98
  if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
          and dims.neighbor82_v377 != 0
          and int(s.state[e,r]) != ST_DIFS
          and int(s.state[e,r]) != ST_BACKOFF
          and int(s.state[e,r]) != ST_SIFS):
      ...
      for p in range(cnt-1, -1, -1):
          ph = int(s.q_order[e, r, p])
          if (s.q_used[e, r, ph] != wp.uint8(0)
                  and int(s.q_type[e, r, ph]) == PKT_DATA
                  and ph != int(s.active_slot[e, r])):
  ```
- **Nguyên nhân gốc (Root Cause):**
  1. Khi hàng đợi đầy `PKT_DATA`, radio thường xuyên nằm ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` để tranh chấp kênh; việc cấm eviction toàn cục ở 3 trạng thái này (thay vì chỉ bảo vệ gói đầu hàng đợi `q_order[e, r, 0]` hoặc `active_slot`) làm `PKT_E2E_ACK` bị từ chối nhập hàng đợi trở lại.
  2. Điều kiện `dims.neighbor82_v377 != 0` bỏ sót nhánh DSDV (`route_mode == 2` khi `neighbor82_v377 == 0`).
  3. Khi 100% hàng đợi là `PKT_E2E_ACK` (đặc biệt tại GCS), không có fallback đẩy ACK cũ nhất.
- **Tác động:** Tái diễn tình trạng đói `PKT_E2E_ACK` dưới nghẽn CSMA/CA thực tế, khiến UAV nguồn tiếp tục bị kẹt `pending_valid=1` trong 10 giây.

### [X1-C06] `one_hop_episode_metrics_v383.py:29, 40` gây `KeyError: 'counts'` khi resume checkpoint V385 cũ và vẫn bị schema drift `mean_target_coverage` khi mọi episode đều `targets == 0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W1-C04, W2-C01, W5-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_episode_metrics_v383.py:29, 39-41`; `scripts/gpu/train_one_hop_power_v365.py:195`
- **Bằng chứng mã nguồn V386:**
  ```python
  # scripts/gpu/one_hop_episode_metrics_v383.py:28-31, 39-41
  if value is not None:
      state['totals'][key]=state['totals'].get(key,0.)+float(value)
      state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
  ...
  out={'episodes':n}
  for key,total in state['totals'].items():
      c=state.get('counts',{}).get(key,n)
      out[f'mean_{key}']=total/c if c>0 else None
  ```
- **Nguyên nhân gốc (Root Cause):**
  1. Ở dòng 29, Python đánh giá biểu thức vế phải `state['counts'].get(key, 0) + 1` **trước** vế trái `state.setdefault('counts', {})[key]`. Khi resume một checkpoint V385 cũ (`train_one_hop_power_v365.py:195`), `episode_state` không có khóa `'counts'`, dẫn đến `KeyError: 'counts'` ngay khi kết thúc episode đầu tiên. (Kể cả khi tách thành `counts = state.setdefault(...)`, `totals` cũ của `N_old` episode sẽ bị chia cho `1` thay vì `N_old + 1`).
  2. Ở dòng 40, `episode_summary` chỉ duyệt `state['totals'].items()`, nên nếu tất cả các episode hoàn thành đều có `targets == 0` (`value is None`), khóa `mean_target_coverage` hoàn toàn không tồn tại trong `out` (schema drift).
- **Tác động:** Crash `KeyError` khi resume checkpoint V385 và làm gãy pipeline đọc log khi tập episode không có mục tiêu.

### [X1-C07] `radio_energy_v383.py:49-60` chỉ scale pro-rata `radio_listen_energy_j`, bỏ quên `hello_extra_energy_j`/`data_extra_energy_j` và bỏ qua dư bù Kahan `comp[e, u]`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W4-C02, W1-C09
- **Nguồn phát hiện:** Agent B (`X1-B-06`)
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:33-36, 49-60`
- **Bằng chứng mã nguồn V386:**
  ```python
  # radio_energy_v383.py:49-58
  actual[e,u]=wp.min(battery[e,u],joules)
  if dims.radio_listen_energy!=0:
      funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
      net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
  y=-joules-comp[e,u]
  value=battery[e,u]+y
  comp[e,u]=(value-battery[e,u])-y
  battery[e,u]=wp.max(0.0,value)
  ```
- **Nguyên nhân gốc (Root Cause):** Khi `0 < battery[e, u] < joules`, kernel chỉ scale `net.radio_listen_energy_j[e, u]` theo `funded_fraction`, trong khi `net.hello_extra_energy_j[e, u]` và `net.data_extra_energy_j[e, u]` (được ghi ở `event_finish_v383.py` / `events_v67.py`) vẫn giữ nguyên giá trị danh định chưa tài trợ. Đồng thời `actual[e, u] = wp.min(battery[e, u], joules)` không tính phần bù `comp[e, u]`.
- **Tác động:** Tạo bất nhất nội tại giữa các trường năng lượng trong `NetworkBuffersV67` cho bất kỳ caller/telemetry nào đọc trực tiếp `hello_extra_energy_j` hoặc `data_extra_energy_j`.

### [X1-C08] `mission_v288.py:66-75` đã chia `/ 256.0` cho UQ8.8 nhưng vẫn thiếu suy giảm AoI `wp.exp(-eta * age)` (và giữ nguyên thiết kế `r2` unlatch / team-belief)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG (thiếu `wp.exp(-eta * age)`) / RESEARCH_DESIGN (`r2` unlatch & team-vs-GCS belief)
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W4-C03, W5-C02, W5-C14
- **Nguồn phát hiện:** Agent B (`X1-B-07`)
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56-82, 120-127` (đối chiếu `mission_v79_kernels.py:441-444`)
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v288.py:65-68
  if net.ledger_gen[e,u,u,c] >= 0:
      factor=1.0 if static_raw_count!=0 else 1.0/256.0
      plus=float(net.ledger_pos[e,u,u,c])*factor
      minus=float(net.ledger_neg[e,u,u,c])*factor
  ```
  So với `mission_v79_kernels.py:441-444`:
  ```python
  age = wp.max(0.0, float(t - int(net.ledger_gen[e, u, u, cid])))
  discount = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)
  ```
- **Nguyên nhân gốc (Root Cause):** `_compute_zhang_reward_v288` đã bổ sung `1.0 / 256.0` khi `static_raw_count == 0`, nhưng chưa truyền `t` và `eta` (`ds_aoi_eta`) nên bỏ qua hệ số suy giảm theo tuổi `wp.exp(-eta * age)`. Riêng việc `above[e, c]` bị unlatch ở dòng 80-82 và hợp nhất trực tiếp `net.ledger_gen[e, u, u, c]` toàn đội được V386 xác định là lựa chọn `RESEARCH_DESIGN` chờ định nghĩa mục tiêu.
- **Tác động:** Phóng đại bằng chứng DS-AoI khi `ds_aoi_eta > 0` và `t` tăng lên (ví dụ `eta = 0.05, t = 40` ⇒ sai lệch `7.39x` so với `mission_v79_kernels.py`).

### [X1-C09] Bảng phân định V386 gán nhầm `PARTIAL_CPU_FIX` cho `V385-W2-C02` và `V385-W5-C15` dù cả hai lỗi hoàn toàn chưa được sửa trong code V386
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C02, W5-C15
- **Nguồn phát hiện:** Agent B (`X1-B-08`)
- **Vị trí (File:Line trong V386):** `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`; `scripts/gpu/train_one_hop_power_v365.py:263-270, 376-377, 436-437, 449`
- **Bằng chứng mã nguồn V386:**
  1. `train_one_hop_power_v365.py:376-377` gọi `world.auto_reset_gpu()` bên trong vòng lặp, rồi đến dòng `449` mới gọi `read_neighbor82_gcs_metrics_v381(world.network)` ⇒ bộ đếm per-episode của world vừa terminal vẫn bị xóa trắng (`V385-W2-C02` chưa hề được chạm tới).
  2. `train_one_hop_power_v365.py:263-270, 436-437` gán `P_MIN = 0.025 W` cho UAV không hoạt động (`h = torch.where(active, h, P_MIN)`) rồi cộng thẳng vào `power_hello_sum`/`power_data_sum` và chia cho `envs * 6 * end_step` (`V385-W5-C15` chưa hề được chạm tới).
- **Nguyên nhân gốc (Root Cause):** Bảng CSV V386 nhầm lẫn việc sửa `episode_state` (`W2-C01`) và sửa `funded_idle_baseline` (`W1-C01`) sang `PARTIAL_CPU_FIX` cho `W2-C02` và `W5-C15`.
- **Tác động:** Thổi phồng số lỗi đã sửa một phần (`11` thay vì thực chất `9`), dễ gây bỏ sót trong kế hoạch vá V387.

### [X1-C10] Thiếu `one_hop_energy_ledger_v386.py` trong `test_v383_owned_module_sizes.py` và các điểm mù trong 10 file `tests/test_v386_*.py`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** W1-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `tests/test_v383_owned_module_sizes.py:5-8`; `tests/test_v386_w3_c07_phy_roof_reciprocity.py:1-20`; `tests/test_v386_w5_coverage_mean.py:1-24`; `tests/test_v386_w1_c01_idle_baseline.py:1-26`; `tests/test_v386_w4_c02_energy_ledger.py:1-29`
- **Bằng chứng mã nguồn V386:** `test_v383_owned_module_sizes.py:5-8` chỉ kiểm tra 4 file cũ, bỏ sót `scripts/gpu/one_hop_energy_ledger_v386.py` (`67 LOC`). Đồng thời 4 file `test_v386_*` tương ứng chỉ kiểm tra happy-path hẹp: mode `3` trong `phy_v67`, checkpoint mới có sẵn `'counts'`, `idle_baseline` khi không có `rx_w > idle_w` lúc cạn pin một phần, và không kiểm tra `ack_power_w = 0.0`.
- **Nguyên nhân gốc (Root Cause):** Các bài test V386 được viết vừa đủ cho kịch bản tái lập đơn lẻ, chưa bao phủ điều kiện biên và checkpoint kế thừa V385.
- **Tác động:** Để lọt các lỗi `X1-C01`, `X1-C02`, `X1-C03`, `X1-C06` ngay cả khi toàn bộ `tests/test_v386_*.py` đều xanh.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X1-R01] Bác bỏ các trích dẫn tên file test và tên biến/số dòng không tồn tại trong báo cáo Agent B (`domainX1_agentB.md`)
- **Trạng thái thẩm định:** ARBITER_REJECTED (Citation / Snippet Error)
- **Nguồn phát hiện:** Agent B (`X1-B-03`, `X1-B-04`, `X1-B-09`, phần 2)
- **Bằng chứng bác bỏ trên mã nguồn V386:**
  1. **Tên file test không tồn tại:** Agent B (`X1-B-09`) trích dẫn `tests/test_v386_phy_reciprocity.py`, `tests/test_v386_w2_c01_coverage_checkpoint.py`, `tests/test_v386_w1_c01_funded_idle_baseline.py` (và tương tự `test_v386_w3_c01_ack_eviction_pending.py`). Trên thực tế, 10 file test trong `tests/` là `test_v386_w1_c01_idle_baseline.py`, `test_v386_w1_c07_e2e_ack_classification.py`, `test_v386_w1_c07_radio_airtime.py`, `test_v386_w3_c01_ack_pending.py`, `test_v386_w3_c07_phy_roof_reciprocity.py`, `test_v386_w3_c20_blackout_np_parity.py`, `test_v386_w4_c02_energy_ledger.py`, `test_v386_w4_c02_radio_clamp.py`, `test_v386_w5_coverage_mean.py`, `test_v386_w5_uq88_count_reward.py`.
  2. **Tên biến/snippet không khớp nguyên văn:** Tại `X1-B-03`, Agent B viết `state != ST_DIFS` và `s.tx_slot`, trong khi mã nguồn V386 thực tế tại `mac_storage_v383.py:80-94` là `int(s.state[e,r]) != ST_DIFS` và `s.active_slot[e, r]` (khớp nguyên văn với Agent A).
  3. **Số dòng chênh 1 dòng:** Agent B ghi `one_hop_energy_ledger_v386.py` là `68` dòng và `train_one_hop_power_v365.py` là `482` dòng; kiểm đếm thực tế trên V386 là `67` và `481` dòng.
  *(Lưu ý: Chỉ bác bỏ phần trích dẫn sai lệch; bản chất kỹ thuật của các lỗi tương ứng đã được Trọng tài xác minh lại trên mã nguồn thật và ghi nhận vào `X1-C05`, `X1-C02`, `X1-C10`.)*
