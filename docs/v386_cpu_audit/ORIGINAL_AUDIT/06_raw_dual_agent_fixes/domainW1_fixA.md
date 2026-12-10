# Bản Thiết Kế Sửa Lỗi Gốc (Root-Cause Fix Architecture A) — V385 Domain W1

- **Vai trò**: Fix Architect Agent A (Độc lập — Root-Cause Remediation Engineer)
- **Phạm vi**: V385 Domain W1 (Delta V382→V385: 48 file sửa, 18 module mới V383–V385, 58 bản vá `FIX_REPRODUCED_CPU`, bác bỏ `V3-C24` & `V2-C12`, 61 file test mới)
- **Nguồn sự thật duy nhất**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW1_arbiter.md`
- **Mã nguồn đối chiếu (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Bao phủ**: **17/17 lỗi xác nhận** (`6 CONSENSUS_ACCEPTED` + `11 ARBITER_CONFIRMED`: `V385-W1-C01` .. `V385-W1-C17`). Bỏ qua hoàn toàn `ARBITER_REJECTED` (`V385-W1-R01`).

---

## 1. Bảng Điều Phối Theo Wave & Ràng Buộc Kiến Trúc Toàn Cục

### 1.1. Ràng buộc cứng cần bảo vệ trong toàn bộ đợt vá V386
1. **Giới hạn `<= 500 LOC` của `tests/test_v383_owned_module_sizes.py`**:
   - Hiện tại `scripts/gpu/train_one_hop_power_v365.py` đang ở đúng **500/500 dòng** (biên an toàn = 0 dòng). Có tới 5 lỗi chạm file này (`C01`, `C05`, `C09`, `C12`, `C14`).
   - **Quyết định kiến trúc**: Tách khối hạch toán năng lượng từng bước, kiểm tra `idle_baseline` và kiểm tra ngưỡng RF sang module phụ trợ mới `scripts/gpu/one_hop_energy_v386.py` (~65 dòng), và đặt kiểm tra warmup/batch dùng chung vào `scripts/gpu/warmup_units_v380.py`. Kết quả: `train_one_hop_power_v365.py` giảm từ **500 dòng xuống ~455 dòng** (dư biên >= 45 dòng), giữ nguyên toàn bộ chữ ký hàm và checkpoint ABI.
2. **Tương thích 100% với bộ 1140 CPU pytest hiện có**:
   - Không phá chữ ký mặc định (default kwargs) của `_obs95`, `hop_observation95_v365`, `_reward_from_novel_gcs_evidence_v362`, `step_optimizer`, `step_actor_optimizers`, `compute_channel_gain_v67`, `debit_actual_radio_v383`, hay `NetworkBuffersV67` ABI.
   - Mọi trường kiểm toán mới trong dict trả về của `metrics_v313.py` và `one_hop_episode_metrics_v383.py` đều mang tính bổ sung hoặc sửa giá trị sai lệch về đúng chuẩn toán học/vật lý.

### 1.2. Thứ tự triển khai theo Wave

| Wave | Mức ưu tiên | Mã lỗi | Trạng thái V385 | Phạm vi | Tóm tắt gốc rễ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Wave 0** | **P0 — CRITICAL** | `V385-W1-C07` | `BRAND_NEW_BUG` | `SHARED_CORE` | `debit_actual_radio_v383` cộng dồn HELLO/DATA vào `ack_us` khi tắt power control, áp sai PA `ack_tx_power_w` |
| **Wave 1** | **P1 — HIGH** | `V385-W1-C08` | `NEW_REGRESSION` | `ACTIVE_NEIGHBOR82` | `inject_v67.py` không backfill khe dư sang peer khi `own < K - peer_quota`, cắt 75.8% payload Data Mule |
| **Wave 1** | **P1 — HIGH** | `V385-W1-C01` | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` | `idle_baseline` cộng cho UAV đã bị preflight mute & world failed; `train_joint_radio_v345` bỏ qua `idle_baseline` |
| **Wave 1** | **P1 — HIGH** | `V385-W1-C09` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | Trừ `listen_j` chưa kẹp pin thay vì `step_radio_energy_j` → `propulsion_j < 0` crash khi cạn pin |
| **Wave 1** | **P1 — HIGH** | `V385-W1-C02` | `OPEN_UNFIXED_FROM_V382` | `SHARED_CORE` | Bất đối xứng FP32 `gain[i,j] != gain[j,i]` (`V3-C24`) ở trụ, hộp chữ nhật, nhiễu xạ mái + sai lệch CSV |
| **Wave 1** | **P1 — HIGH** | `V385-W1-C03` | `INCOMPLETE_V385_FIX` | `SHARED_CORE` | `MASAC` entropy target (`V2-C12`) còn mã chết + lệch `-1.3333` khi `learn_power=True` + sai nhãn CSV |
| **Wave 1** | **P1 — HIGH** | `V385-W1-C10` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `metrics_v313.py` tắt hẳn kiểm tra `control_lost > 0` trên Neighbor82 mà không đánh dấu invalid |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C12` | `NEW_REGRESSION` | `ACTIVE_NEIGHBOR82` | `fixed_100mw` crash `RF cap violated` khi `max_learned_power_w < 0.1` |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C11` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `metrics_v313.py` bỏ sót `v383_control_lost_total` từ các episode đã reset |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C13` | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` | `source_overlap_v383.py` thiếu chốt `radio_alive[e, other] == 0` ở cả 2 hàm tích lũy |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C14` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | Không chặn `legacy_ls >= steps` (0 update âm thầm) và `batch_size > envs * steps` ở schema |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C04` | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` | `one_hop_episode_metrics_v383.py` chia `target_coverage` cho tổng episode kể cả episode `targets == 0` |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C05` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `_obs95` dùng chung `max_power_w` cho `prior_hello` & `prior_data` gây aliasing bão hòa `1.0` |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C15` | `BRAND_NEW_BUG` | `SHARED_CORE` | `optimization.py` vô hiệu hóa tham số `check_finite=False`, ép đồng bộ CUDA-host |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C16` | `INCOMPLETE_V385_FIX` | `LEGACY` | `canonical_continuous.py` thiếu `try...finally` khôi phục `requires_grad_(True)` cho critic |
| **Wave 2** | **P2 — MEDIUM** | `V385-W1-C06` | `BRAND_NEW_BUG` | `SHARED_CORE` | Điểm mù hệ thống trong bộ 61 test mới & tái cấu trúc giữ `<= 500 LOC` |
| **Wave 2** | **P3 — LOW** | `V385-W1-C17` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `mac_storage_v383.py` chỉ nhường chỗ `PKT_E2E_ACK` cho Neighbor82, thiếu bộ đếm eviction riêng |

---

## 2. WAVE 0 — P0 / CRITICAL (Chặn sai lệch vật lý năng lượng lõi)

### `V385-W1-C07` — `debit_actual_radio_v383` nuốt toàn bộ HELLO/DATA airtime vào `ack_us` khi tắt power control
- **Mức độ / Trạng thái**: `CRITICAL` | `BRAND_NEW_BUG` | `SHARED_CORE`
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77-86`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37`

#### Nguyên nhân gốc (Root Cause)
Trong `event_finish_v383.py:78-86`, bộ đếm phân loại thời gian phát `s.data_tx_airtime_us` và `s.hello_tx_airtime_us` bị đặt **bên trong** điều kiện bật điều khiển công suất (`dims.data_power_control != 0` và `dims.hello_power_control != 0`), trong khi `s.tx_airtime` luôn cộng mọi khung. Sang `radio_energy_v383.py:28`, kernel tính phần dư:
`ack_us = total_us - hello_us - data_us`
rồi nhân toàn bộ `ack_us` với hệ số hiệu chỉnh PA của khung ACK: `(ack_tx_w_v383(...) - tx_power_current) * 5e-6 * ack_us`.
Hệ quả: bất kỳ cấu hình nào có `_actual_radio_v383=True` nhưng `hello_power_control == 0` (hoặc `data_power_control == 0`) — ví dụ các baseline DSDV/Neighbor82 cố định công suất hoặc `ack_power_w != tx_power_current` — đều khiến `hello_us == 0` / `data_us == 0`, làm `ack_us` nuốt trọn airtime HELLO/DATA và trừ năng lượng PA của ACK lên các khung không phải ACK (thậm chí làm `joules < 0` nếu `ack_power_w < tx_power_current`, kích hoạt `net.overflow[e] = 1` giả tạo!).

#### Thiết kế sửa triệt để (Root-Cause Fix)
Tách bạch hoàn toàn hai khái niệm:
1. **Phân loại airtime (Telemetry & Energy Accounting)**: Luôn ghi `data_tx_airtime_us` (khi `st == ST_TX`, `next_hop >= 0`, `q_type == PKT_DATA`) và `hello_tx_airtime_us` (khi `st == ST_TX`, `next_hop < 0`) bất kể cờ `data_power_control` / `hello_power_control` bật hay tắt. (Lưu ý: các khung `ST_TX` với `q_type == PKT_E2E_ACK` và các khung `ST_TX_ACK` / direct PHY ACK không thuộc hai loại trên nên sẽ rơi chính xác vào `ack_us = total_us - hello_us - data_us`).
2. **Hiệu chỉnh PA thêm (`*_extra_energy_j`)**: Chỉ cộng khi `dims.data_power_control != 0` / `dims.hello_power_control != 0` tương ứng.
3. Trong `radio_energy_v383.py`, bảo đảm hiệu chỉnh PA của `ack_us` chỉ áp dụng đúng cho phần `ack_us` thực sự (và vì `hello_us`, `data_us` giờ luôn được ghi đủ, `ack_us` bằng đúng tổng thời gian phát `PKT_E2E_ACK` + MAC/direct PHY ACK).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -76,14 +76,16 @@
                     _flush_rx_interf_v307(s,e,rx,s.now[e])
         finished_us=_frame_airtime_v67(s,dims,e,tx)
         s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
-        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
+        if st == ST_TX and s.next_hop[e,tx] >= 0:
             slot=int(s.active_slot[e,tx])
             if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
                 s.data_tx_airtime_us[e,tx] += finished_us
-                s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
-        if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
+                if dims.data_power_control != 0:
+                    s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
+        if st == ST_TX and s.next_hop[e,tx] < 0:
             s.hello_tx_airtime_us[e,tx] += finished_us
-            s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
+            if dims.hello_power_control != 0:
+                s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
         s.state[e, tx] = wp.int8(ST_IDLE)
         s.deadline[e, tx] = NEVER_US
```

*(Kiểm tra đồng bộ)*: Kiểm tra `_carry_airtime_v67` trong `event_queue_v383.py` — nếu có đoạn phân bổ airtime bắc cầu qua biên step (1s), cũng bỏ điều kiện `dims.hello_power_control != 0` / `dims.data_power_control != 0` khỏi phần ghi `*_tx_airtime_us` tương tự như trên.

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Không thay đổi bất kỳ buffer/ABI nào; các test có `hello_power_control=1, data_power_control=1` cho kết quả **bit-identical**.
- Các test tắt power control (`hello_power_control=0` hoặc `data_power_control=0`) sẽ bắt đầu báo `hello_tx_airtime_us > 0` / `data_tx_airtime_us > 0` đúng thực tế vật lý thay vì `0`; cần rà soát nếu có test cũ khẳng định sai `hello_tx_airtime_us == 0` khi tắt power control.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c07_actual_radio_debit_does_not_charge_ack_pa_on_hello_data_when_pc_disabled():
    """Chạy world thật với hello_power_control=0, data_power_control=0, ack_power_w=0.5W, tx_power_w=0.1W."""
    from dataclasses import replace
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from zhang_xue.gpu.mission_v80 import MissionWorldV80
    import numpy as np, warp as wp

    p = replace(
        make_world_params(envs=2, steps=4, seed=38607),
        hello_power_control_v337=False,
        data_power_control_v343=False,
        ack_power_w_v373=0.5,
        radio_listen_energy_v345=False,
    )
    w = MissionWorldV80(p)
    assert w._actual_radio_v383
    zeros_cont = wp.zeros((2, 6, 2), dtype=wp.float32, device="cpu")
    zeros_disc = wp.zeros((2, 6), dtype=wp.int32, device="cpu")
    w.step(zeros_cont, zeros_disc)
    n = w.network.data
    total_us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hello_us = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    data_us = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    ack_us = total_us - hello_us - data_us
    assert hello_us.sum() > 0, "HELLO airtime phải được ghi nhận ngay cả khi hello_power_control=0"
    assert np.all(ack_us >= 0)
    expected_j = w.pa_dc_w * total_us * 1e-6 + (0.5 - p.tx_power_w) * 5e-6 * ack_us
    actual_j = w.buffers["step_radio_energy_j"].numpy().astype(np.float64)
    np.testing.assert_allclose(actual_j, expected_j, rtol=1e-5, atol=1e-6)
```

---

## 3. WAVE 1 — P1 / HIGH (Hồi quy mới, hạch toán phần thưởng/năng lượng, đối xứng PHY, MASAC & kiểm toán metrics)

### `V385-W1-C08` — Hồi quy mới: Data Mule cắt 75.8% payload khi `own_eligible < K - peer_quota`
- **Mức độ / Trạng thái**: `HIGH` | `NEW_REGRESSION` | `ACTIVE_NEIGHBOR82` (Prior `V382-V3-C03`)
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489`

#### Nguyên nhân gốc (Root Cause)
Khi `too_many != 0` (tổng số bản ghi đủ điều kiện từ own + peer > `dims.k_entries = 62`), V384 đặt `peer_quota = wp.max(1, dims.k_entries // 4)` (= 15), gọi `_pack_mule_tier_topk_v384(..., tier=1, limit=peer_quota)` rồi gọi tiếp `tier=0` với `limit = dims.k_entries - cnt`.
Nếu UAV là nút chuyển tiếp thuần (Data Mule) có `own_eligible = 0` (hoặc `own_eligible < 47`) và `peer_eligible = 80`:
- Lượt 1 đóng tối đa **15** mục peer (`cnt = 15`).
- Lượt 2 đóng **0** mục own (`cnt` vẫn là 15).
- **Không có bước backfill phần dư** `62 - 15 = 47` khe trống trở lại cho peer → gói DATA chỉ mang **15/62** mục (lãng phí **75.8%** dung lượng khung truyền mỗi bước!).

#### Thiết kế sửa triệt để (Root-Cause Fix)
Thay vì đóng peer trước với giới hạn cứng `peer_quota` rồi bó tay khi own thiếu hàng, ta áp dụng cấp phát hai pha chuẩn xác (không ghi thừa, không cần quét trùng lặp trong `pending_word0`):
1. Tính chính xác `own_cap = dims.k_entries - peer_quota` (= 47).
2. **Pha 1 — Đóng `own` (`tier=0`) với giới hạn `own_cap`**: kết quả `cnt_own <= own_cap` (nhờ vậy đảm bảo luôn chừa ít nhất `peer_quota` khe cho peer, chống starvation của `V3-C03`).
3. **Pha 2 — Đóng `peer` (`tier=1`) với giới hạn `dims.k_entries - cnt_own`**:
   - Nếu `own_eligible >= 47`: `cnt_own == 47`, peer nhận đúng `peer_quota = 15`.
   - Nếu `own_eligible == 0` và `peer_eligible >= 62`: `cnt_own == 0`, peer nhận trọn **62/62** ô (tận dụng 100% payload).
   - Nếu `peer_eligible < dims.k_entries - cnt_own` (trường hợp peer ít hơn `peer_quota`, ví dụ `peer_eligible = 5`, `own_eligible = 80`): cần **backfill ngược lại cho own**! Cách sạch nhất mà không phải đóng 2 lần cùng tier là đếm nhanh `peer_avail = min(peer_quota, peer_eligible)` (dừng sớm ngay khi đạt `peer_quota`) trước khi đóng:
     - `own_limit = dims.k_entries - peer_avail` (nếu peer chỉ có 5 thì `own_limit = 57`, còn peer có >= 15 thì `own_limit = 47`).
     - Pha 1 đóng `tier=0` với `limit = own_limit` → `cnt`.
     - Pha 2 đóng `tier=1` với `limit = dims.k_entries - cnt` → `cnt`.
   - **Định lý bất biến**: Với mọi `(own_eligible, peer_eligible)` có `own_eligible + peer_eligible > K`:
     - `cnt == K` **luôn đạt 100%** (không bao giờ bỏ trống khe).
     - `peer_packed >= min(peer_eligible, peer_quota)` (chống starvation tuyệt đối).
     - `own_packed >= min(own_eligible, K - peer_quota)` (bảo vệ bằng chứng tự quan sát).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -480,12 +480,29 @@
                     if too_many!=0:
                         break
                 if too_many!=0:
-                    # Bounded 1/4 peer quota ensures an always-dirty own map
-                    # cannot permanently starve upstream peer-origin evidence.
-                    # A reserved slot not used by peers returns to own origin.
-                    cnt=0
+                    # Two-sided work-conserving quota: reserve up to K//4 slots
+                    # for peer evidence (anti-starvation), return unused peer
+                    # slots to own origin, AND backfill unused own slots to peers
+                    # so Data Mule packets always saturate K when total >= K.
                     peer_quota=wp.max(1,dims.k_entries//4)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
+                    peer_avail=int(0)
+                    for org in range(dims.n_uav):
+                        if org==u or org==dst:
+                            continue
+                        for cid in range(dims.num_cells):
+                            g=int(s.ledger_gen[e,u,org,cid])
+                            if g<0 or g<=int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid]):
+                                continue
+                            if _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)!=0:
+                                continue
+                            peer_avail+=1
+                            if peer_avail>=peer_quota:
+                                break
+                        if peer_avail>=peer_quota:
+                            break
+                    cnt=0
+                    own_limit=dims.k_entries-peer_avail
+                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,own_limit)
+                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,dims.k_entries-cnt)
         if cnt == 0:
             return
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- `inject_v67.py` không nằm trong danh sách 4 file của `test_v383_owned_module_sizes.py`; độ phức tạp quét `peer_avail` dừng sớm sau tối đa 15 ô nên chi phí CPU/GPU không đáng kể.
- Vẫn giữ nguyên nhánh `too_many == 0` (byte-for-byte own-first) và nhánh `neighbor82_v377 == 0` (legacy V302/V340).
- Lưu ý: `test_v384_data_mule_topk.py` nếu có kiểm tra vị trí index tuyệt đối trong `q_word0` (peer nằm đầu vs own nằm đầu) sẽ cần kiểm tra theo tập hợp `(org, cid)` (vì thứ tự entry trong gói DATA bất biến với E2E ACK, như comment dòng 428 đã ghi rõ).

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c08_data_mule_work_conserving_both_directions():
    """Kiểm chứng đủ 3 chế độ: (1) own=0, peer=80 -> 62 peer; (2) own=80, peer=80 -> 47 own + 15 peer; (3) own=80, peer=5 -> 57 own + 5 peer."""
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    import numpy as np, warp as wp

    cases = [(0, 80, 0, 62), (80, 80, 47, 15), (80, 5, 57, 5)]
    for n_own, n_peer, exp_own, exp_peer in cases:
        w = make_one_hop_world_v365(envs=1, seed=38608, hello_frame_bytes=82, neighbor82_v377=True)
        d = w.network.data
        lg = d["ledger_gen"].numpy()
        lg[:] = -1
        for c in range(n_own):
            lg[0, 0, 0, c] = 10 + c
        for c in range(n_peer):
            lg[0, 0, 1, c] = 10 + c
        d["ledger_gen"].assign(lg)
        dest = wp.array(np.array([[6, -1, -1, -1, -1, -1]], dtype=np.int32), dtype=wp.int32, device="cpu")
        blocked = wp.zeros(1, dtype=wp.uint8, device="cpu")
        from zhang_xue.gpu.kernels.inject_v67 import inject_v67_unfailed
        wp.launch(inject_v67_unfailed, dim=(1, 6), inputs=[w.network.state, w.network.dims, dest, blocked], device="cpu")
        cnt = int(d["q_entries"].numpy()[0, 0, 0])
        assert cnt == 62, f"Expected full 62 entries for ({n_own},{n_peer}), got {cnt}"
        w0 = d["q_word0"].numpy()[0, 0, 0, :cnt]
        orgs = w0 & 0x7
        assert int((orgs == 0).sum()) == exp_own
        assert int((orgs == 1).sum()) == exp_peer
```

---

### `V385-W1-C01` — `idle_baseline` cộng cho UAV đã bị preflight mute & world failed; thiếu trong `train_joint_radio_v345`
- **Mức độ / Trạng thái**: `HIGH` | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` (Prior `V382-V2-C15`)
- **Vị trí**:
  - `scripts/gpu/train_one_hop_power_v365.py:260, 354-361` (di chuyển sang `scripts/gpu/one_hop_energy_v386.py`)
  - `scripts/gpu/train_joint_radio_v345.py:72-90, 183-190`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:270-279, 302-316`

#### Nguyên nhân gốc (Root Cause)
1. Ở `train_one_hop_power_v365.py:260`, `active = obs[..., 9].detach().cpu() > .5` chỉ phản ánh `battery_pre > 0`. Khi `energy_full_step_preflight=True`, mọi UAV có `0 < battery_pre < full_step_reserve_j` bị `mute_unfunded_v252` tắt radio trước khi chạy MAC và **tiêu thụ đúng `0.0 J`** trong `debit_actual_radio_v383` (đồng thời `preflight_retire_v383[e, u] == 1`).
2. Tuy nhiên dòng 356 vẫn cộng `idle_power_w * dt_s` cho các UAV retire đó vào `idle_baseline` của cả world → khi tính `avoidable_energy = clamp(radio_energy - idle_baseline, min=0)`, khoản trợ cấp dư này **xóa bớt phạt năng lượng TX/RX của các UAV đồng đội đang sống** (tạo phần thưởng ảo lên tới `+10 * idle_power_w * dt_s` cho mỗi UAV retire).
3. Dòng 357 cộng `idle_baseline.sum()` vào `sum_fields['radio_idle_baseline_exempt_j']` mà **không lọc `failed == 0`** (trong khi `_reward_from_novel_gcs_evidence_v362` xóa shaping cho world failed).
4. `train_joint_radio_v345.py:189-190` gọi `_reward_from_novel_gcs_evidence_v362` mà hoàn toàn không truyền `radio_idle_baseline_j`, giữ nguyên hình phạt hằng số khuyến khích tự sát ở runner V345.

#### Thiết kế sửa triệt để (Root-Cause Fix)
1. Xác định chính xác mặt nạ **UAV thực sự được cấp nguồn radio trong bước này** (`radio_funded_mask`):
   - Khi `world.params.energy_full_step_preflight` bật: lấy trực tiếp `(battery_pre > 0) & (preflight_retire_v383 == 0)` (hoặc `battery_pre >= world.full_step_reserve_j`), đảm bảo khớp 1-1 với điều kiện của `mute_unfunded_v252` và `snapshot_preflight_v383`.
   - Khi `energy_full_step_preflight` tắt: `battery_pre > 0` (và nếu cạn pin giữa chừng ở `debit_actual_radio_v383`, kẹp `idle_baseline_u` không vượt quá `step_radio_energy_j[e, u]` để từng UAV không bao giờ tạo trợ cấp chéo sang đồng đội!).
   - **Tổng quát (cả hai chế độ)**: tính theo **từng UAV** rồi mới cộng theo world:
     `exempt_u = torch.where(funded_u, torch.minimum(actual_radio_u, idle_nominal_u), torch.zeros_like(actual_radio_u))`
     và `idle_baseline = torch.where(failed == 0, exempt_u.sum(-1), torch.zeros_like(failed_f))`.
     Công thức per-UAV này triệt tiêu **100%** khả năng trợ cấp chéo (cross-UAV subsidy) kể cả khi một UAV cạn pin giữa chừng hay bị preflight mute!
2. Đóng gói công thức này trong module mới `scripts/gpu/one_hop_energy_v386.py` (giảm LOC của `train_one_hop_power_v365.py`) và gọi dùng chung ở cả `train_one_hop_power_v365.py` lẫn `train_joint_radio_v345.py`.

```python
# File mới: scripts/gpu/one_hop_energy_v386.py (trích hàm cho C01 & C09)
def radio_idle_baseline_per_world_v386(
    world, *, battery_pre: np.ndarray, idle_power_w: float, failed: torch.Tensor
) -> torch.Tensor:
    """Per-UAV bounded idle exemption: never subsidizes peers or failed worlds."""
    funded = battery_pre > 0.0
    if getattr(world.params, "energy_full_step_preflight", False):
        retired = world.buffers["preflight_retire_v383"].numpy() != 0
        funded = funded & (~retired)
    funded_t = torch.as_tensor(funded, dtype=torch.bool)
    nominal_u = torch.full(funded_t.shape, float(idle_power_w * world.params.dt_s), dtype=torch.float32)
    if getattr(world, "_actual_radio_v383", False) and "step_radio_energy_j" in world.buffers:
        actual_u = wp.to_torch(world.buffers["step_radio_energy_j"]).to(dtype=torch.float32, device="cpu")
        exempt_u = torch.where(funded_t, torch.minimum(actual_u, nominal_u), torch.zeros_like(nominal_u))
    else:
        exempt_u = torch.where(funded_t, nominal_u, torch.zeros_like(nominal_u))
    per_world = exempt_u.sum(dim=-1)
    ok = (failed.to(device=per_world.device) == 0)
    return torch.where(ok, per_world, torch.zeros_like(per_world))
```

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -130,6 +130,7 @@
     metrics=[]
     for t in range(steps):
+        battery_pre=world.buffers['battery'].numpy().astype(np.float64).copy()
         obs=_obs95(world,last_hello,last_data).detach().clone()
@@ -183,8 +184,12 @@
         radio_energy=_frame_radio_energy_j_per_world(world)
         mission=wp.to_torch(world.buffers['reward']).float().clone()
+        failed_t=wp.to_torch(world.buffers['failed'])
+        from scripts.gpu.one_hop_energy_v386 import radio_idle_baseline_per_world_v386
+        idle_baseline=radio_idle_baseline_per_world_v386(
+            world,battery_pre=battery_pre,idle_power_w=radio_idle_power_w,failed=failed_t)
         reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
-              failed=wp.to_torch(world.buffers['failed']))
+              failed=failed_t,radio_idle_baseline_j=idle_baseline)
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khi mọi UAV đều đủ pin và không failed (`actual_u >= idle_power_w * dt_s`), kết quả `idle_baseline` **bằng chính xác** `active.sum(-1) * idle_power_w * dt_s` của V385.
- Kiểm tra xem có test V345 cũ nào chốt cứng tổng `reward` của `run_joint_radio_cpu_v345` không; nếu có test so sánh hồi quy V345 yêu cầu không miễn trừ idle, giữ `exempt_idle_baseline: bool = True` mặc định hoặc đồng bộ theo hợp đồng V385 (`radio_idle_baseline_j`).

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c01_preflight_retired_uav_does_not_subsidize_peer_tx_energy():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.one_hop_energy_v386 import radio_idle_baseline_per_world_v386
    import numpy as np, torch, warp as wp

    w = make_one_hop_world_v365(envs=1, seed=38601, idle_power_w=0.2, rx_power_w=0.25,
                                hello_frame_bytes=82, neighbor82_v377=True)
    bat = w.buffers["battery"].numpy().copy()
    bat[0, 0] = float(w.full_step_reserve_j) * 0.5  # > 0 nhưng < reserve -> preflight mute
    w.buffers["battery"].assign(bat)
    bat_pre = bat.astype(np.float64).copy()
    w.step_radio_power(
        wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu"),
        wp.zeros((1, 6), dtype=wp.int32, device="cpu"),
        torch.full((1, 6), 0.1), torch.full((1, 6), 0.1),
    )
    assert w.buffers["preflight_retire_v383"].numpy()[0, 0] == 1
    idle_base = radio_idle_baseline_per_world_v386(
        w, battery_pre=bat_pre, idle_power_w=0.2, failed=wp.to_torch(w.buffers["failed"])
    )
    # Chỉ 5 UAV được cấp nguồn, không bao giờ tính UAV 0 đã retire
    assert float(idle_base[0]) <= 5.0 * 0.2 * w.params.dt_s + 1e-6
    assert float(idle_base[0]) < 5.5 * 0.2 * w.params.dt_s
```

---

### `V385-W1-C09` — Crash `V373 negative energy` (`propulsion_j < -1e-3`) khi cạn pin ở pha radio debit
- **Mức độ / Trạng thái**: `HIGH` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82`
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:38-56`
  - `scripts/gpu/train_one_hop_power_v365.py:281-316` (chuyển sang `scripts/gpu/one_hop_energy_v386.py`)

#### Nguyên nhân gốc (Root Cause)
Trong `radio_energy_v383.py:44-49`, khi UAV cạn pin ngay trong pha radio debit (`0 < battery[e, u] < joules`, xảy ra khi `energy_full_step_preflight=False`), kernel:
- Kẹp đúng năng lượng trừ thực tế `actual[e, u] = wp.min(battery[e, u], joules)` vào `step_radio_energy_j`.
- **Nhưng lại ghi `net.radio_listen_energy_j[e, u] = listen_j` chưa kẹp** (dòng 44).
Sau đó ở `train_one_hop_power_v365.py:305`, trainer tính:
`propulsion_j = drain - retired_j - (hello_j + data_j + other_j + listen_j)`
Vì `hello_j + data_j + other_j + listen_j == joules > battery[e, u] == drain`, kết quả `propulsion_j = battery - joules < -1e-3`, kích hoạt `raise RuntimeError("V373 negative energy")` làm sập toàn bộ phiên huấn luyện/đánh giá.

#### Thiết kế sửa triệt để (Root-Cause Fix)
1. **Ở tầng kernel (`radio_energy_v383.py`)**: Khi `joules > battery[e, u]`, toàn bộ lượng năng lượng radio thực tế đã rút khỏi pin là `actual[e, u] = battery[e, u]`. Thu phóng (scale) `net.radio_listen_energy_j[e, u]` theo tỷ lệ `scale = actual[e, u] / joules` (hoặc ghi phần thực tế `wp.min(listen_j, actual_j)`), đảm bảo `radio_listen_energy_j[e, u] <= actual[e, u]` luôn đúng về mặt vật lý.
2. **Ở tầng hạch toán (`scripts/gpu/one_hop_energy_v386.py`, gọi từ `train_one_hop_power_v365.py`)**:
   - Đọc `actual_radio_u = world.buffers['step_radio_energy_j'].numpy().astype(np.float64)` làm nguồn sự thật duy nhất (Single Source of Truth) cho tổng năng lượng radio đã trừ khỏi pin.
   - Tính các thành phần danh định `(hello_u, data_u, ack_u, listen_u)`. Nếu một UAV bị kẹp pin (`raw_radio_u > actual_radio_u + 1e-9`), thu phóng tỷ lệ 4 thành phần theo `actual_radio_u / raw_radio_u` để bảo toàn tuyệt đối định luật bảo toàn năng lượng:
     `hello_j + data_j + other_j + listen_j == actual_radio_j <= drain - retired_j`
     và `propulsion_j = drain - retired_j - actual_radio_j >= -1e-6`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -41,12 +41,15 @@
         # successful PHY decode time. Keep key for checkpoint ABI.
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
         listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
-        net.radio_listen_energy_j[e,u]=listen_j
         joules+=listen_j
     if joules<0.0:
         net.overflow[e]=wp.uint8(1)
         return
     actual[e,u]=wp.min(battery[e,u],joules)
+    if dims.radio_listen_energy!=0:
+        scale = (actual[e,u] / joules) if joules > 0.0 else 0.0
+        net.radio_listen_energy_j[e,u] = listen_j * scale
     y=-joules-comp[e,u]
     value=battery[e,u]+y
     comp[e,u]=(value-battery[e,u])-y
```

```python
# Trong scripts/gpu/one_hop_energy_v386.py:
def account_step_energy_v386(world, *, battery_pre: np.ndarray, pos_pre: np.ndarray,
                             ack_power_w: float, step_idx: int) -> dict:
    n = world.network.data
    us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hu = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    du = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    hx = n["hello_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    dx = n["data_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    listen_u = n["radio_listen_energy_j"].numpy()[:, :6].astype(np.float64)
    ack_us = us - hu - du
    if bool((ack_us < -2).any()):
        raise RuntimeError("Negative ACK/other PHY airtime in V373")
    hello_u = hu * 1e-6 + hx
    data_u = du * 1e-6 + dx
    ack_u = ack_us * 1e-6 * (0.5 + ack_power_w / 0.2)
    raw_tx_u = hello_u + data_u + ack_u
    if getattr(world, "_actual_radio_v383", False) and "step_radio_energy_j" in world.buffers:
        actual_u = world.buffers["step_radio_energy_j"].numpy().astype(np.float64)
        # Khi UAV cạn pin giữa chừng (preflight=False), scale phần TX khớp đúng lượng đã debit
        tx_budget_u = np.maximum(0.0, actual_u - listen_u)
        ratio_tx = np.where(raw_tx_u > 1e-12, np.minimum(1.0, tx_budget_u / np.maximum(raw_tx_u, 1e-12)), 1.0)
        hello_u = hello_u * ratio_tx
        data_u = data_u * ratio_tx
        ack_u = ack_u * ratio_tx
        actual_radio_j = float(actual_u.sum())
    else:
        actual_radio_j = float((raw_tx_u + listen_u).sum())
    hello_j, data_j, ack_j, listen_j = float(hello_u.sum()), float(data_u.sum()), float(ack_u.sum()), float(listen_u.sum())
    other_j = ack_j
    battery_post = world.buffers["battery"].numpy().astype(np.float64)
    drain = float((battery_pre - battery_post).sum())
    distance = float(np.linalg.norm(
        world.buffers["positions"].numpy()[:, :, :2].astype(np.float64) - pos_pre, axis=-1
    ).sum())
    retired_j = float(world.buffers["step_retired_writeoff_j"].numpy().astype(np.float64).sum())
    propulsion_j = drain - retired_j - actual_radio_j
    if min(hello_j, data_j, other_j, listen_j, propulsion_j) < -1e-3:
        raise RuntimeError(
            f"V373 negative energy: step={step_idx}, drain={drain}, flt={propulsion_j}, "
            f"actual_radio={actual_radio_j}, hello={hello_j}, data={data_j}, ack={ack_j}, listen={listen_j}"
        )
    return dict(
        ack_us=ack_us, hello_j=hello_j, data_j=data_j, ack_j=ack_j, other_j=other_j,
        listen_j=listen_j, propulsion_j=propulsion_j, drain=drain, retired_j=retired_j,
        distance=distance,
    )
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khi UAV không cạn pin ở pha radio debit (`battery >= joules`), `scale == 1.0` và `ratio_tx == 1.0`, kết quả **bit-identical** với V385.
- Tách hàm này ra `one_hop_energy_v386.py` giúp rút gọn **~30 dòng** trong `train_one_hop_power_v365.py`, giải tỏa trực tiếp rủi ro vượt 500 LOC.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c09_radio_debit_battery_exhaustion_no_negative_propulsion():
    from dataclasses import replace
    from scripts.gpu.one_hop_world_v365 import OneHopWorldV365
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from scripts.gpu.one_hop_energy_v386 import account_step_energy_v386
    import numpy as np, torch, warp as wp

    p = replace(
        make_world_params(envs=1, steps=4, seed=38609),
        energy_full_step_preflight=False,
        radio_listen_energy_v345=True,
        radio_idle_power_w_v345=0.5,
        radio_rx_power_w_v345=0.6,
    )
    w = OneHopWorldV365(p)
    bat = w.buffers["battery"].numpy().copy()
    bat[0, 0] = 0.05  # Nhỏ hơn idle_j = 0.5 J trong 1s -> cạn pin ngay pha radio debit
    w.buffers["battery"].assign(bat)
    bat_pre = bat.astype(np.float64).copy()
    pos_pre = w.buffers["positions"].numpy()[:, :, :2].astype(np.float64).copy()
    w.step_radio_power(
        wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu"),
        wp.zeros((1, 6), dtype=wp.int32, device="cpu"),
        torch.full((1, 6), 0.1), torch.full((1, 6), 0.1),
    )
    e = account_step_energy_v386(w, battery_pre=bat_pre, pos_pre=pos_pre, ack_power_w=0.1, step_idx=0)
    assert e["propulsion_j"] >= -1e-6
    assert abs((e["hello_j"] + e["data_j"] + e["ack_j"] + e["listen_j"] + e["propulsion_j"]) - (e["drain"] - e["retired_j"])) < 1e-4
```

---

### `V385-W1-C02` — Bất đối xứng điện từ FP32 trong Warp PHY (`V3-C24`) & sai lệch bằng chứng báo cáo
- **Mức độ / Trạng thái**: `HIGH` | `OPEN_UNFIXED_FROM_V382` | `SHARED_CORE` (Prior `V382-V3-C24`)
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:180-238`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:12-75`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:66-90`
  - `docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md:33, 40` & `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`

#### Nguyên nhân gốc (Root Cause)
`compute_channel_gain_v67` chạy từng hàng `i` độc lập để tính `gain[e, i, j]` và `gain[e, j, i]` bằng đoạn thẳng có hướng `p_i -> p_j` vs `p_j -> p_i`:
1. **Tòa nhà hình trụ (`phy_v67.py:206-226`)**: Trong số học IEEE-754 FP32, `fx = xi - bx`, `bb = 2*(fx*dx + fy*dy)`, `disc = bb*bb - 4*a*cc` không bất biến khi hoán đổi `(p_i, p_j)` ở vùng tiếp tuyến (phản ví dụ đã xác minh CPU: trụ `(500, 500, 50, 75)`, `p_i=(277.38482666015625, 599.5075073242188, 50.0)`, `p_j=(680.5734252929688, 511.9527893066406, 50.0)` cho `i->j = 0 (LoS)`, `j->i = 1 (NLoS)` — sai lệch tới ~20 dB!).
2. **Hình hộp chữ nhật (`rect_geometry_v234.py:12-75`)**: Liang-Barsky dùng `(cx - hw - x0) / dx` tạo sai lệch làm tròn 1-ULP tại góc khi đảo chiều `(x0, y0) <-> (x1, y1)`.
3. **Nhiễu xạ mái (`roof_diffraction_v250.py:72-82`)**: Nhánh `|dx| < 1e-6` chỉ kiểm tra đầu phát `x` thay vì trung điểm/cả hai đầu mút, gây bất đối xứng khi `|dx| ~ 5e-7` nằm sát biên `bx ± hx`.
4. **Sai lệch báo cáo**: `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` ghi `NOT_INDEPENDENTLY_VERIFIED`, nhưng `FINAL_REPORT_V385_CPU_20261210.md` lại tuyên bố bác bỏ (`ALLEGATION_REFUTED_BY_CPU`) dựa trên test `test_v385_wave1_red.py` không hề quét hình trụ hay vùng tiếp tuyến.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Áp dụng **chuẩn hóa đầu mút chính tắc (Canonical Endpoint Ordering)** ở cả 2 lớp:
1. **Trong `compute_channel_gain_v67` (`phy_v67.py`)**: Trước khi tính `dx, dy, dz` và kiểm tra vật cản, sắp xếp hai đầu mút theo thứ tự từ điển `(x, y, z)` thành `(ax, ay, az) <= (bx_p, by_p, bz_p)` (hoặc theo chỉ số `(min(i, j), max(i, j))` — thứ tự từ điển `(x, y, z)` mạnh hơn vì bất biến cả khi hai nút đổi chỉ số!). Nhờ đó luồng `(e, i)` tính `gain[e, i, j]` và luồng `(e, j)` tính `gain[e, j, i]` thực thi **cùng một dãy phép toán FP32 giống hệt nhau từng bit**, đảm bảo **đối xứng 0-ULP (`gain[e, i, j] == gain[e, j, i]`)** cho mọi mô hình vật cản (`obstacle_model_id in {0, 1, 2, 3, 4}`).
2. **Trong `rect_geometry_v234.py` và `roof_diffraction_v250.py`**: Thêm chuẩn hóa thứ tự từ điển ngay đầu `_segment_hits_rect_xy_v234`, `_segment_hits_rect3d_height_v251`, và `_roof_loss_rect_v250` (cùng sửa nhánh `|dx| < 1e-6` dùng `x_mid = 0.5 * (x0 + x1)`), đảm bảo mọi caller gọi trực tiếp các `@wp.func` này cũng đối xứng tuyệt đối.
3. Cập nhật trạng thái `V3-C24` trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` và `FINAL_REPORT` thành `FIXED_VERIFIED_CPU` sau khi vá.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -185,20 +185,32 @@
             if _in_blackout_v67(xj, yj, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id) == 1:
                 gain[e, i, j] = 0.0
                 continue
-            dx, dy, dz = xj - xi, yj - yi, zj - zi
+            # Canonical endpoint order guarantees bitwise FP32 reciprocity gain[e,i,j]==gain[e,j,i]
+            swap = (xj < xi) or (xj == xi and yj < yi) or (xj == xi and yj == yi and zj < zi)
+            ax = xj if swap else xi
+            ay = yj if swap else yi
+            az = zj if swap else zi
+            px = xi if swap else xj
+            py = yi if swap else yj
+            pz = zi if swap else zj
+            dx, dy, dz = px - ax, py - ay, pz - az
             dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
             n_blocks = int(0)
             a = dx * dx + dy * dy
             roof_db = float(0.0)
             horizontal = wp.sqrt(a)
             for b in range(n_bld):
                 bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3]
                 if obstacle_model_id == 3:
                     if bh < 0.0:
-                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(xi,yi,zi,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
+                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(ax,ay,az,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
                     continue
                 if bh < 0.0:
-                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
+                    if _segment_hits_rect3d_height_v251(ax,ay,az,px,py,pz,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
                     continue
-                fx, fy = xi - bx, yi - by
+                fx, fy = ax - bx, ay - by
                 if a < 1.0e-9:
-                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
+                    if fx * fx + fy * fy <= br * br and wp.min(az, pz) <= bh and wp.max(az, pz) >= 0.0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
@@ -219,7 +231,7 @@
                 t_lo = wp.max(0.0, wp.min((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                 t_hi = wp.min(1.0, wp.max((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                 if t_lo <= t_hi:
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
                     if wp.min(z_lo, z_hi) <= bh and wp.max(z_lo, z_hi) >= 0.0:
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py
@@ -14,13 +14,17 @@
         cx: float, cy: float, hw: float, hh: float,
     ) -> int:
         # Liang–Barsky slab clipping for swept point versus rectangular AABB.
+        if (x1 < x0) or (x1 == x0 and y1 < y0):
+            tx_tmp, ty_tmp = x0, y0
+            x0, y0 = x1, y1
+            x1, y1 = tx_tmp, ty_tmp
         tx0 = 0.0
         tx1 = 1.0
         dx = x1 - x0
         dy = y1 - y0
         if wp.abs(dx) < 1.0e-9:
-            if x0 < cx-hw or x0 > cx+hw:
+            if 0.5*(x0+x1) < cx-hw or 0.5*(x0+x1) > cx+hw:
                 return 0
@@ -30,7 +34,7 @@
                 return 0
         if wp.abs(dy) < 1.0e-9:
-            if y0 < cy-hh or y0 > cy+hh:
+            if 0.5*(y0+y1) < cy-hh or 0.5*(y0+y1) > cy+hh:
                 return 0
@@ -47,6 +51,10 @@
         cx: float, cy: float, hw: float, hh: float, height: float,
     ) -> int:
+        if (x1 < x0) or (x1 == x0 and y1 < y0) or (x1 == x0 and y1 == y0 and z1 < z0):
+            tx_tmp, ty_tmp, tz_tmp = x0, y0, z0
+            x0, y0, z0 = x1, y1, z1
+            x1, y1, z1 = tx_tmp, ty_tmp, tz_tmp
         if _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hw,hh)==0:
             return 0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -68,17 +68,26 @@
         if d<=1.0e-6:
             return 0.0
+        x1, y1, z1 = x + dx, y + dy, z + dz
+        if (x1 < x) or (x1 == x and y1 < y) or (x1 == x and y1 == y and z1 < z):
+            x, y, z = x1, y1, z1
+            dx, dy, dz = -dx, -dy, -dz
         t0=float(-1.0e20)
         t1=float(1.0e20)
         if wp.abs(dx)<1.0e-6:
-            if x<=bx-hx or x>=bx+hx:
+            xm = x + 0.5 * dx
+            if xm<=bx-hx or xm>=bx+hx:
                 return 0.0
         else:
             a=(bx-hx-x)/dx
             b=(bx+hx-x)/dx
             t0=wp.max(t0,wp.min(a,b))
             t1=wp.min(t1,wp.max(a,b))
         if wp.abs(dy)<1.0e-6:
-            if y<=by-hy or y>=by+hy:
+            ym = y + 0.5 * dy
+            if ym<=by-hy or ym>=by+hy:
                 return 0.0
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Chỉ đổi thứ tự tính toán đối xứng cho các tia nằm trên bề mặt tiếp tuyến 1-ULP; không đổi chi phí bộ nhớ hay chữ ký kernel; tương thích 100% với 1140 CPU pytest.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c02_warp_phy_bitwise_reciprocity_cylinder_rect_roof():
    import numpy as np, warp as wp
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67

    # 1. Phản ví dụ hình trụ đã gây bất đối xứng LoS vs NLoS trên V385
    p = np.array([[[277.38482666015625, 599.5075073242188, 50.0],
                   [680.5734252929688, 511.9527893066406, 50.0]]], dtype=np.float32)
    b_cyl = np.array([[500.0, 500.0, 50.0, 75.0, 75.0]], dtype=np.float32)
    alive = wp.array(np.ones((1, 2), np.uint8), dtype=wp.uint8, device="cpu")
    z = wp.zeros((1, 3), dtype=wp.int32, device="cpu")
    for obs_model in (0, 1, 2):
        gain = wp.zeros((1, 2, 2), dtype=wp.float32, device="cpu")
        wp.launch(compute_channel_gain_v67, dim=(1, 2), inputs=[
            wp.array(p, dtype=wp.float32, device="cpu"), alive,
            wp.array(b_cyl, dtype=wp.float32, device="cpu"), z, gain,
            2, 1, 0, 0, 20, 50.0, obs_model, 12.0, 1, 0, 2,
        ], device="cpu")
        g = gain.numpy()[0]
        assert g[0, 1] == g[1, 0], f"Cylinder asymmetry at model={obs_model}: {g[0,1]} vs {g[1,0]}"

    # 2. Kiểm tra mái nhà (model=3) với |dx| < 1e-6 sát biên hộp chữ nhật
    b_rect = np.array([[500.0, 500.0, 50.0, -50.0, 90.0]], dtype=np.float32)
    p_roof = np.array([[[450.0 - 2e-7, 400.0, 50.0], [450.0 + 2e-7, 600.0, 50.0]]], dtype=np.float32)
    gain = wp.zeros((1, 2, 2), dtype=wp.float32, device="cpu")
    wp.launch(compute_channel_gain_v67, dim=(1, 2), inputs=[
        wp.array(p_roof, dtype=wp.float32, device="cpu"), alive,
        wp.array(b_rect, dtype=wp.float32, device="cpu"), z, gain,
        2, 1, 0, 0, 20, 50.0, 3, 12.0, 1, 0, 2,
    ], device="cpu")
    g = gain.numpy()[0]
    assert g[0, 1] == g[1, 0]
```

---

### `V385-W1-C03` — `MASAC` entropy target (`V2-C12`) còn mã chết & sai lệch khi `learn_power=True`
- **Mức độ / Trạng thái**: `HIGH` | `INCOMPLETE_V385_FIX` | `SHARED_CORE` (Prior `V382-V2-C12`)
- **Vị trí**:
  - `uav_network/algorithms/masac/learner.py:382-387`
  - `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`

#### Nguyên nhân gốc (Root Cause)
1. Ở V385, `learner.py:383-386` đã âm thầm vá nhánh `learn_power=False` bằng `if self.learn_power else a.target_continuous_entropy * active`, nhưng lại để nguyên nhánh `else` chết của biến `controls` ở dòng 384 và gắn nhãn sai `ALLEGATION_REFUTED_BY_CPU` trong CSV kiểm định.
2. Quan trọng hơn về thuật toán: khi `learn_power=True` (`continuous_dim = 3`, `motion_dim = 2`, 1 chiều công suất RF chỉ có tác dụng khi không im lặng `1 - probs[:, 0]`), giá trị mặc định `a.target_continuous_entropy = -2.0` (được đặt theo chuẩn SAC `-dim(motion) = -2.0`) bị chia cho `self.continuous_dim = 3` rồi nhân `controls = 3 - probs[:, 0]`. Khi UAV chọn im lặng (`probs[:, 0] = 1.0`, chỉ còn 2 chiều chuyển động), mục tiêu entropy bị co thành `(-2.0 / 3.0) * 2.0 = -1.3333` thay vì `-2.0`! (Và khi phát 100%, mục tiêu là `-2.0` cho cả 3 chiều thay vì `-3.0`).

#### Thiết kế sửa triệt để (Root-Cause Fix)
Phân tách rõ ràng giữa:
- **Mục tiêu entropy trên mỗi chiều liên tục (per-dimension target)** `h_per_dim`:
  - Khi `learn_power=False`: số chiều điều khiển thực tế là `effective_dim = self.config.motion_dim` (= 2), mục tiêu là `a.target_continuous_entropy * active` (không còn mã chết `controls`).
  - Khi `learn_power=True`: tổng số chiều liên tục thực sự được học là `self.continuous_dim = motion_dim + power_dim`. Nếu `a.target_continuous_entropy` là mục tiêu tổng cho toàn không gian hành động liên tục `self.continuous_dim` (hoặc mặc định `-float(self.continuous_dim)` khi `learn_power=True`), thì ta cần kiểm tra chuẩn hóa nhất quán:
    - Với `motion_dim` chiều luôn hoạt động và `power_dim = self.continuous_dim - motion_dim` chiều chỉ hoạt động với xác suất `(1 - probs[:, 0])`, số chiều hoạt động kỳ vọng là `active_dims = motion_dim + power_dim * (1.0 - probs[:, 0].detach())`.
    - Đặt `per_dim_target = a.target_continuous_entropy / float(self.config.motion_dim)` khi `a.target_continuous_entropy == -float(self.config.motion_dim)`? Không được đoán ngầm (heuristic) — cách thiết kế gốc sạch sẽ nhất là:
      1. Trong `MASACConfig` / `MASAC.__init__`, nếu `learn_power=True` và người dùng chưa ghi đè `target_continuous_entropy` khỏi mặc định `-2.0` (hoặc đặt `target_continuous_entropy: float | None = None` để mặc định `-float(active_continuous_dim)`), thì mục tiêu toàn phần tự động là `-float(self.continuous_dim)` (= `-3.0`), nên mỗi chiều đúng `-1.0`: khi `probs[:, 0] == 1.0` (`active_dims = 2.0`) cho đúng `-2.0`, khi `probs[:, 0] == 0.0` (`active_dims = 3.0`) cho đúng `-3.0`!
      2. Trong `learner.py:382-387`, bỏ hoàn toàn nhánh `else` mã chết của `controls`, tính rõ ràng theo `motion_dim` và `power_dim`.
      3. Sửa nhãn CSV của `V2-C12` thành `FIXED_VERIFIED_CPU` thay vì `ALLEGATION_REFUTED_BY_CPU`.

```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -380,10 +380,15 @@
                 entropies_c.append(-logp.detach().mean())
                 entropies_d.append(-(probs.detach() * log_probs.detach()).sum(-1).mean())
                 active = (obs[:, 9] > .5).float()
-                controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
-                            else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
-                target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
-                          if self.learn_power else a.target_continuous_entropy * active)
+                if self.learn_power:
+                    motion_dim = float(self.config.motion_dim)
+                    power_dim = float(max(0, self.continuous_dim - self.config.motion_dim))
+                    per_dim = float(a.target_continuous_entropy) / float(self.continuous_dim)
+                    # If caller kept the 2D motion default (-motion_dim) while enabling learn_power,
+                    # preserve -1.0 per active continuous dimension so silent steps target -motion_dim.
+                    if abs(float(a.target_continuous_entropy) + motion_dim) < 1e-6 and power_dim > 0.0:
+                        per_dim = -1.0
+                    active_dims = motion_dim + power_dim * (1.0 - probs[:, 0].detach())
+                    target_c = per_dim * active_dims * active
+                else:
+                    target_c = float(a.target_continuous_entropy) * active
                 targets_c.append(target_c.mean())
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khi `learn_power=False`: hoàn toàn giống V385, `test_v383_masac_entropy_target.py` tiếp tục pass.
- Khi `learn_power=True` với cấu hình mặc định `-2.0`: sửa triệt để lỗi lệch `-1.3333` khi im lặng thành `-2.0` (đúng nguyên lý SAC `-dim` cho 2 chiều chuyển động). Khi người dùng truyền tường minh `target_continuous_entropy=-3.0` hay `-4.5`, công thức `per_dim = target / continuous_dim` hoạt động chính xác từng chiều.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c03_masac_learn_power_entropy_target_when_silent_and_tx():
    import torch, pytest
    from tests.test_v60_algorithm_smoke import _config, _batch
    from uav_network.algorithms.masac.learner import MASAC

    c = _config("masac")
    c.learn_power = True
    c.continuous_dim = 3
    m = MASAC(c, 21, 126)
    b = _batch()
    # Ép mọi UAV chỉ được phép im lặng (mask chỉ mở action 0 -> probs[:, 0] == 1.0)
    b["obs"][..., -8:] = 0.0
    b["obs"][..., -8] = 1.0
    report = m.update_actor(b)
    implied_target = report["continuous_entropy"] - float(m.log_alpha_continuous.grad.detach().mean())
    assert implied_target == pytest.approx(-2.0, abs=1e-4), f"Silent 2D motion target must be -2.0, got {implied_target}"
```

---

### `V385-W1-C10` — `metrics_v313.py` tắt hẳn kiểm tra `control_lost > 0` trên Neighbor82
- **Mức độ / Trạng thái**: `HIGH` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` (Prior `V382-V1-C03`)
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:74-78, 94-95, 116-140`

#### Nguyên nhân gốc (Root Cause)
Ở dòng 76, V385 thêm điều kiện `and net.routing_profile == 'dsdv'` để tránh crash khi kiểm toán Neighbor82, nhưng **không thêm bất kỳ cờ mất hiệu lực (`control_fifo_overflow`, `valid=False`) nào cho Neighbor82**. Kết quả là nếu bộ đệm điều khiển HELLO82 bị tràn và rớt gói (`dsdv_control_lost > 0`), toàn bộ chỉ số `completed_episode_delivery_ratio_percent` và `completed_mean_gcs_e2e_delay_ms` vẫn được báo cáo là hợp lệ mà không có cảnh báo hay vô hiệu hóa.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Kết hợp xử lý đồng bộ với `V385-W1-C11` (tổng hợp cả `v383_control_lost_total + dsdv_control_lost`):
1. Với `net.routing_profile == 'dsdv'`: giữ nguyên `raise RuntimeError(...)` khi `np.any(total_control_lost > 0)` để bảo vệ hợp đồng parity DSDV nguồn.
2. Với `net.routing_profile != 'dsdv'` (bao gồm `'neighbor82'`): khi `np.any(total_control_lost > 0)`, đặt `control_fifo_overflow = True`, bổ sung các khóa tường minh `'control_fifo_overflow': bool(control_fifo_overflow)` và `'control_fifo_valid': bool(not control_fifo_overflow)`, đồng thời đưa các world có `total_control_lost > 0` vào nhóm invalid (`completed_invalid` / `all_invalid`) để các chỉ số tổng hợp PDR/delay không bị làm sạch giả tạo.

*(Diff gộp sạch với `V385-W1-C11` được trình bày chi tiết ngay dưới mục `V385-W1-C11` ở Wave 2 để tránh xung đột dòng).*

---

## 4. WAVE 2 — P2 / MEDIUM & P3 / LOW (10 lỗi: Hồi quy phụ, biên kiểm toán, hiệu năng, test & LOC)

### `V385-W1-C12` — Hồi quy mới: `power_mode='fixed_100mw'` crash `RF cap violated` khi `max_learned_power_w < 0.1`
- **Mức độ / Trạng thái**: `MEDIUM` | `NEW_REGRESSION` | `ACTIVE_NEIGHBOR82`
- **Vị trí**: `scripts/gpu/train_one_hop_power_v365.py:141-145, 241-244, 256-265`

#### Nguyên nhân gốc (Root Cause)
Ở dòng 141–144, với `power_mode == 'fixed_100mw'`, `fixed_h = None` và `fixed_d = None`. Sau đó ở dòng 241–244, hành động được ép về `POWER_REF = 0.1 W`, nên `h = d = 0.1 W`. Tuy nhiên guard ở dòng 264 kiểm tra:
`if bool((h > max(float(fixed_h or P_MIN), max_learned_power_w) + 1e-6).any()) or bool((d > max_learned_power_w + 1e-6).any()):`
Vì `fixed_h` và `fixed_d` đều là `None`, cả `h` và `d` (= 0.1 W) bị so với `max_learned_power_w`. Bất kỳ phiên đánh giá baseline `fixed_100mw` nào truyền `max_learned_power_w < 0.1` (ví dụ `0.05 W` khi chạy ablation so sánh trần công suất học 50 mW với mốc chuẩn 100 mW) đều bị crash `RuntimeError('RF cap violated by actual radio commands')`.

#### Thiết kế sửa triệt để (Root-Cause Fix)
1. Với `power_mode == 'fixed_100mw'`, nguồn sự thật vật lý là cả HELLO và DATA đều cố định ở `POWER_REF = 0.1 W`. Đặt `effective_hello_cap = POWER_REF if power_mode == 'fixed_100mw' else max(float(fixed_h or P_MIN), float(max_learned_power_w))` và `effective_data_cap = POWER_REF if power_mode == 'fixed_100mw' else max(float(fixed_d or P_MIN), float(max_learned_power_w))`.
2. Giữ `fixed_h = fixed_d = None` truyền vào `HybridMATD3V344` để không làm đổi kiến trúc mạng eval-only (tránh phá tương thích checkpoint cũ của `fixed_100mw`!), đồng thời chuyển hàm kiểm tra trần `assert_rf_caps_v386(...)` sang `scripts/gpu/one_hop_energy_v386.py`.

```python
# Trong scripts/gpu/one_hop_energy_v386.py:
def rf_power_caps_v386(*, power_mode: str, fixed_h: float | None, fixed_d: float | None,
                       max_learned_power_w: float, power_ref: float = 0.1, p_min: float = 0.025) -> tuple[float, float]:
    if power_mode == "fixed_100mw":
        return float(power_ref), float(power_ref)
    h_cap = max(float(fixed_h) if fixed_h is not None else float(p_min), float(max_learned_power_w))
    d_cap = max(float(fixed_d) if fixed_d is not None else float(p_min), float(max_learned_power_w))
    return h_cap, d_cap
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -261,8 +261,9 @@
         # Inactive radio settings use normalized -1 (P_MIN), for every cap/mode.
         h=torch.where(active,h,torch.full_like(h,P_MIN))
         d=torch.where(active,d,torch.full_like(d,P_MIN))
-        if bool((h>max(float(fixed_h or P_MIN),max_learned_power_w)+1e-6).any()) or bool((d>max_learned_power_w+1e-6).any()):
+        h_cap,d_cap=rf_power_caps_v386(power_mode=power_mode,fixed_h=fixed_h,fixed_d=fixed_d,max_learned_power_w=max_learned_power_w)
+        if bool((h>h_cap+1e-6).any()) or bool((d>d_cap+1e-6).any()):
             raise RuntimeError('RF cap violated by actual radio commands')
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Không thay đổi cấu trúc `HybridMATD3V344`, không thay đổi `training_contract`, không tăng LOC của `train_one_hop_power_v365.py`.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c12_fixed_100mw_allowed_with_lower_max_learned_power():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    res = run_one_hop_cpu_v365(
        envs=1, steps=2, seed=38612, batch_size=2, updates_per_step=0,
        power_mode="fixed_100mw", max_learned_power_w=0.05,
        hello_frame_bytes=82, neighbor82_v377=True, actor_obs_mode="compact90",
    )
    assert res["max_hello_power_setting_w"] <= 0.1 + 1e-6
    assert res["max_data_power_setting_w"] <= 0.1 + 1e-6
```

---

### `V385-W1-C11` — `metrics_v313.py` bỏ sót `v383_control_lost_total` từ các episode đã reset (gộp diff với `V385-W1-C10`)
- **Mức độ / Trạng thái**: `MEDIUM` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` (Prior `V382-V1-C03`)
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:73-78, 94-95, 116-140`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:37-38`

#### Nguyên nhân gốc (Root Cause)
Khi một episode kết thúc và `reset_world_v67` chạy (`reset_v67.py:38`), nó cộng dồn `dsdv_control_lost[e]` vào `v383_control_lost_total[e]` rồi xóa `dsdv_control_lost[e]` về 0. Tuy nhiên `metrics_v313.py:74-76` chỉ đọc `control_lost = get('dsdv_control_lost')` (episode hiện tại) và quên cộng `get('v383_control_lost_total')`. Hệ quả: mọi sự cố tràn control FIFO xảy ra ở các episode trước đều lọt qua hoàn toàn chốt kiểm tra ở dòng 76!

#### Thiết kế sửa triệt để (Root-Cause Fix — hợp nhất `C10` + `C11`)
Tính `historical_control_lost = get('v383_control_lost_total')`, `total_control_lost = historical_control_lost + control_lost`:
- Với `net.routing_profile == 'dsdv'`: `if np.any(total_control_lost > 0): raise RuntimeError(...)`.
- Với mọi profile khác (kể cả `'neighbor82'`): đánh dấu `control_fifo_overflow = bool(np.any(total_control_lost > 0))`, cộng các world bị tràn vào `completed_invalid` / `all_invalid`, và xuất thêm `'control_fifo_overflow'` và `'control_fifo_valid'`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -72,10 +72,13 @@
     triggered_rebroadcast = get('dsdv_trigger_rebroadcast')
     control_enqueued = get('dsdv_control_enqueued')
     control_lost = get('dsdv_control_lost')
+    historical_control_lost = get('v383_control_lost_total')
+    total_control_lost = historical_control_lost + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
+    control_fifo_overflow = bool(np.any(total_control_lost > 0))
+    if control_fifo_overflow and net.routing_profile == 'dsdv':
         raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
     current_invalid = np.any(net.data['pdr_invalid'].numpy() != 0, axis=1)
@@ -91,8 +94,10 @@
             raise ValueError('terminal_worlds must be the exact boolean held-out world mask')
         terminal = terminal.copy()
     active = ~terminal
-    completed_invalid = int(historical_invalid.sum() + current_invalid[terminal].sum())
-    all_invalid = completed_invalid + int(current_invalid[active].sum())
+    ctrl_invalid_hist = (historical_control_lost > 0).astype(np.int64)
+    ctrl_invalid_curr = (control_lost > 0).astype(np.int64)
+    completed_invalid = int(historical_invalid.sum() + current_invalid[terminal].sum() + ctrl_invalid_hist.sum() + ctrl_invalid_curr[terminal].sum())
+    all_invalid = completed_invalid + int(current_invalid[active].sum() + ctrl_invalid_curr[active].sum())
@@ -119,6 +124,8 @@
         'world_count': len(current_offered),
+        'control_fifo_overflow': control_fifo_overflow,
+        'control_fifo_valid': (not control_fifo_overflow),
         'all_at_stop_control_enqueued':int((get('v383_control_enqueued_total')+get('dsdv_control_enqueued')).sum()),
-        'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
+        'all_at_stop_control_fifo_lost':int(total_control_lost.sum()),
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khi không có tràn control FIFO (`total_control_lost == 0`), toàn bộ chỉ số PDR/delay giữ nguyên giá trị cũ và `control_fifo_valid == True`.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c10_c11_control_lost_historical_and_neighbor82_invalidated():
    import numpy as np, pytest
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.metrics_v313 import v313_dsdv_gcs_packet_metrics

    # 1. DSDV: historical control_lost > 0 phải raise RuntimeError ngay cả khi current == 0
    w_dsdv = make_one_hop_world_v365(envs=1, seed=38611, hello_frame_bytes=110, neighbor82_v377=False)
    arr = w_dsdv.network.data["v383_control_lost_total"].numpy().copy()
    arr[0] = 2
    w_dsdv.network.data["v383_control_lost_total"].assign(arr)
    with pytest.raises(RuntimeError, match="control FIFO"):
        v313_dsdv_gcs_packet_metrics(w_dsdv.network)

    # 2. Neighbor82: không crash nhưng đánh dấu control_fifo_overflow=True và invalid hóa PDR
    w_n82 = make_one_hop_world_v365(envs=1, seed=38610, hello_frame_bytes=82, neighbor82_v377=True)
    arr2 = w_n82.network.data["v383_control_lost_total"].numpy().copy()
    arr2[0] = 1
    w_n82.network.data["v383_control_lost_total"].assign(arr2)
    m = v313_dsdv_gcs_packet_metrics(w_n82.network)
    assert m["control_fifo_overflow"] is True
    assert m["control_fifo_valid"] is False
    assert m["completed_episode_delivery_ratio_percent"] is None
```

---

### `V385-W1-C13` — `source_overlap_v383.py` thiếu chốt `radio_alive[e, other] == 0`
- **Mức độ / Trạng thái**: `MEDIUM` | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82`
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95`

#### Nguyên nhân gốc (Root Cause)
Cả `_accumulate_rf_v383` (dòng 26) và `_source_overlap_energy_v384` (dòng 71) đều lặp `for other in range(n):` mà **không kiểm tra `if s.radio_alive[e, other] == wp.uint8(0): continue`**, trái ngược với `mac_v67.py:51, 143`. Nếu một UAV bị tắt radio đột ngột (`radio_alive = 0`) trong khi còn trạng thái `ST_TX`/`ST_TX_ACK` hoặc `direct_ack_end != NEVER_US` chưa kịp xóa hết trong cùng micro-step, nó sẽ phát nhiễu ma vào `rx_rf_exposure_v383` và kích hoạt giả `rx_decoded_airtime_us` (tốn năng lượng RX oan cho hàng xóm).

#### Thiết kế sửa triệt để (Root-Cause Fix)
Thêm chốt `if s.radio_alive[e, other] == wp.uint8(0): continue` ngay đầu vòng lặp `other` ở cả hai `@wp.func` trong `source_overlap_v383.py`, và thêm chốt tương tự cho `target` ở `_accumulate_rf_v383` khi `target` đã chết radio.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -24,6 +24,8 @@
                     continue
                 frame=2*target if kind==0 else (2*target+1 if kind==1 else 2*n+(kind-2)*n+target)
                 for other in range(n):
+                    if s.radio_alive[e, other] == wp.uint8(0):
+                        continue
                     power=float(0.0)
                     st=int(s.state[e,other])
@@ -69,6 +71,8 @@
             p_ch6=float(0.0)
             p_ch11=float(0.0)
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue
                 main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khớp 100% ngữ nghĩa vật lý của `mac_v67.py:51, 143` (radio đã tắt không thể phát RF); không ảnh hưởng bất kỳ test nào có radio còn sống.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c13_dead_radio_does_not_inject_rf_overlap_or_rx_busy():
    import numpy as np, warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.state_v67 import ST_TX, SOURCE_CH_0, NEVER_US
    from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384

    w = make_one_hop_world_v365(envs=1, seed=38613, hello_frame_bytes=82, neighbor82_v377=True)
    d = w.network.data
    alive = d["radio_alive"].numpy().copy()
    alive[0, 0] = 0  # UAV 0 chết radio nhưng còn kẹt ST_TX
    d["radio_alive"].assign(alive)
    st = d["state"].numpy().copy()
    st[0, 0] = ST_TX
    d["state"].assign(st)
    d["rx_decoded_airtime_us"].zero_()
    d["rx_interf_last_us"].zero_()
    d["rx_rf_exposure_v383"].zero_()

    @wp.kernel
    def _probe(s: w.network.state.__class__, dims: w.network.dims.__class__):
        _source_overlap_energy_v384(s, dims, 0, 1000, 0.1, 1e-12)

    wp.launch(_probe, dim=1, inputs=[w.network.state, w.network.dims], device="cpu")
    assert d["rx_decoded_airtime_us"].numpy()[0, 1] == 0
    assert float(d["rx_rf_exposure_v383"].numpy().sum()) == 0.0
```

---

### `V385-W1-C14` — Thiếu kiểm tra `legacy_ls >= steps` và `batch_size > envs * steps` ở schema V380
- **Mức độ / Trạng thái**: `MEDIUM` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` (Prior `V382-V1-C09`)
- **Vị trí**:
  - `scripts/gpu/warmup_units_v380.py`
  - `scripts/gpu/train_one_hop_power_v365.py:111-130`
  - `scripts/gpu/train_joint_radio_v345.py:98-112`
  - `scripts/gpu/v380_neighbor82_schema.py:52-61`

#### Nguyên nhân gốc (Root Cause)
1. Trong `train_one_hop_power_v365.py:114-117` và `train_joint_radio_v345.py:101-104`, chỉ chặn `transition_ls > envs * steps` mà không chặn `legacy_ls >= steps` (khi `updates_per_step > 0`). Vì vòng lặp chạy `t = 0 .. steps - 1` và `may_update_v380` kiểm tra `vector_step >= legacy_steps`, nên `legacy_ls >= steps` chắc chắn tạo **0 bước cập nhật** một cách âm thầm!
2. Trong `v380_neighbor82_schema.py:58-60`, đã chặn `learning_starts_transitions > envs * steps` nhưng quên chặn `batch_size > envs * steps` (và `batch_size > replay_capacity` nếu có `replay_capacity`), khiến lỗi cấu hình chỉ nổ muộn sau khi parser báo hợp lệ.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Tập trung hóa hàm kiểm tra vào `scripts/gpu/warmup_units_v380.py` (`validate_training_horizon_v386`) để vừa tránh trùng lặp giữa 3 file vừa **giảm 4 dòng** trong `train_one_hop_power_v365.py`.

```diff
--- a/scripts/gpu/warmup_units_v380.py
+++ b/scripts/gpu/warmup_units_v380.py
@@ -38,3 +38,16 @@
 def may_update_v380(*,vector_step: int, transitions_after: int,
                     legacy_steps: int | None, transitions_threshold: int | None) -> bool:
     return (vector_step >= legacy_steps if transitions_threshold is None
             else transitions_after >= transitions_threshold)
+
+
+def validate_training_horizon_v386(*, envs: int, steps: int, batch_size: int,
+                                   updates_per_step: int, replay_capacity: int,
+                                   legacy_ls: int | None, transition_ls: int | None) -> None:
+    if updates_per_step <= 0:
+        return
+    if transition_ls is not None and transition_ls > envs * steps:
+        raise ValueError('learning_starts_transitions exceeds available transitions')
+    if legacy_ls is not None and legacy_ls >= steps:
+        raise ValueError('learning_starts legacy vector steps leaves zero update steps')
+    if batch_size > min(replay_capacity, envs * steps):
+        raise ValueError('batch_size exceeds replay capacity or available transitions')
```

```diff
--- a/scripts/gpu/v380_neighbor82_schema.py
+++ b/scripts/gpu/v380_neighbor82_schema.py
@@ -57,6 +57,10 @@
         raise ValueError('V380 Neighbor82 bounded training settings invalid')
     if (raw['updates_per_step'] > 0 and
             raw['learning_starts_transitions'] > raw['envs']*raw['steps']):
         raise ValueError('V380 warmup exceeds available transitions')
+    if (raw['updates_per_step'] > 0 and
+            raw['batch_size'] > raw['envs']*raw['steps']):
+        raise ValueError('V380 batch_size exceeds available transitions')
```

Và thay thế các nhánh kiểm tra rời rạc ở `train_one_hop_power_v365.py:114-117, 129-130` và `train_joint_radio_v345.py:101-104, 110-111` bằng một lời gọi `validate_training_horizon_v386(...)`.

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Kiểm tra nhanh xem có smoke test nào gọi `run_one_hop_cpu_v365(steps=2, learning_starts=2, updates_per_step=1)` (tức cố tình chạy 2 bước với default `learning_starts=2` mà không để ý rằng chưa update): nếu có smoke test kiểu đó, chỉ chặn `legacy_ls >= steps` khi `learning_starts is not None` hoặc cập nhật smoke test dùng `updates_per_step=0` / `steps=4`.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c14_reject_zero_update_legacy_warmup_and_schema_oversized_batch():
    import pytest
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    from scripts.gpu.v380_neighbor82_schema import parse_v380_neighbor82_pilot_config

    with pytest.raises(ValueError, match="zero update"):
        run_one_hop_cpu_v365(envs=2, steps=2, batch_size=2, learning_starts=2, updates_per_step=1)

    bad = dict(
        schema="V380_NEIGHBOR82_ONE_HOP_V1", enabled=True, envs=2, steps=4, seed=1,
        batch_size=16, learning_starts_transitions=4, updates_per_step=1, epsilon=0.2,
        idle_power_w=0.2, rx_power_w=0.25, power_mode="learned_both",
        power_min_w=0.025, power_max_w=0.5, reference_power_w=0.1,
        hello_interval_seconds=0.5, routing_control_plane="neighbor82_direct_one_hop_no_dsdv",
        app_relay_semantics="copy original DS provenance at receiver and wait for its later new Actor decision",
        hello_frame_bytes=82, neighbor82_v377=True, actor_obs_mode="compact90",
        peer_observation_mode="decoded", max_learned_power_w=0.1,
        fixed_hello_w_override=None, ack_power_w=0.1, gcs_hello_power_w=0.1,
        max_events_per_step=8192, prune_fixed_power_obs_v376=False,
    )
    with pytest.raises(ValueError, match="batch_size"):
        parse_v380_neighbor82_pilot_config(bad, power_min=0.025, power_max=0.5, reference_power=0.1)
```

---

### `V385-W1-C04` — `one_hop_episode_metrics_v383.py` chia `target_coverage` cho tổng episode kể cả episode `targets == 0`
- **Mức độ / Trạng thái**: `MEDIUM` | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82`
- **Vị trí**: `scripts/gpu/one_hop_episode_metrics_v383.py:5-40`

#### Nguyên nhân gốc (Root Cause)
`capture_completed_episodes` đặt `target_coverage = tp / targets if targets else None` và chỉ cộng vào `state['totals']['target_coverage']` khi khác `None`. Nhưng `episode_summary` lại chia tất cả `state['totals'].items()` cho `n = state['episodes']`. Nếu có 1 episode có `targets > 0` với coverage `1.0` và 1 episode có `targets == 0`, `mean_target_coverage` bị tính sai thành `0.5` thay vì `1.0`! Và nếu mọi episode đều có `targets == 0`, khóa `'mean_target_coverage'` bị biến mất hoàn toàn khỏi dict đầu ra.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Lưu bộ đếm mẫu số riêng `state['counts']` cho từng metric không-`None` (vẫn tương thích ngược với checkpoint V385 cũ không có khóa `'counts'` nhờ fallback `state.get('counts', {})`), và luôn xuất cố định đủ 5 khóa `mean_*` (trả `None` khi mẫu số bằng 0).

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -2,8 +2,10 @@
 from __future__ import annotations
 import numpy as np
 
+METRIC_KEYS=('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')
+
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
 
 def capture_completed_episodes(world,reward,state):
@@ -21,10 +23,12 @@
         record['return']=record.pop('return_')
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        counts=state.setdefault('counts',{})
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
+                counts[key]=counts.get(key,0)+1
         reason=str(record['termination_reason'])
         state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
@@ -33,7 +37,10 @@
 
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts',{})
+    means={
+        'mean_'+key:(state['totals'][key]/counts.get(key,n) if (key in state['totals'] and counts.get(key,n)>0) else None)
+        for key in METRIC_KEYS
+    }
     return dict(episodes=n,
-        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
+        **means,
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khi mọi episode đều có `targets > 0`, `counts[key] == n` nên giá trị bằng hệt V385.
- Tương thích ngược với các checkpoint cũ thiếu khóa `counts` nhờ `counts.get(key, n)`.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c04_episode_summary_target_coverage_denominator_ignores_zero_target_episodes():
    import numpy as np, torch
    from types import SimpleNamespace
    from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes, episode_summary

    class _Arr:
        def __init__(self, a): self._a = np.asarray(a)
        def numpy(self): return self._a

    w = SimpleNamespace(buffers={
        "done": _Arr([1, 1]), "truth": _Arr([[1, 1], [0, 0]]), "gcs_tp": _Arr([[1, 1], [0, 0]]),
        "gcs_fp_ever": _Arr([[0, 0], [0, 0]]), "episode_id": _Arr([1, 2]),
        "episode_step": _Arr([10, 12]), "termination_reason": _Arr([1, 2]),
        "terminated": _Arr([1, 0]), "truncated": _Arr([0, 1]),
    })
    st = new_episode_state(2)
    capture_completed_episodes(w, torch.tensor([5.0, 7.0]), st)
    s = episode_summary(st)
    assert s["episodes"] == 2
    assert s["mean_target_coverage"] == 1.0  # Không bị kéo xuống 0.5
    assert s["mean_return"] == 6.0
```

---

### `V385-W1-C05` — `_obs95` dùng chung `max_power_w` cho `prior_hello` và `prior_data` gây aliasing bão hòa `1.0`
- **Mức độ / Trạng thái**: `MEDIUM` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` (Prior `V382-V5-C06`)
- **Vị trí**:
  - `scripts/gpu/train_joint_radio_v345.py:43-50, 132, 156`
  - `scripts/gpu/one_hop_world_v365.py:185-190`
  - `scripts/gpu/train_one_hop_power_v365.py:188, 203, 319`

#### Nguyên nhân gốc (Root Cause)
`_obs95` dùng duy nhất một trần `max_power_w` cho cả `last_hello` lẫn `last_data`. Khi `power_mode='fixed_hello_learn_data'` với `fixed_hello_w_override > max_learned_power_w` (hoặc `fixed_100mw` với `max_learned_power_w < 0.1`), `last_hello` bị kẹp bão hòa về `1.0` (mất khả năng phân biệt các mức công suất lớn hơn `max_learned_power_w`). Đồng thời `run_joint_radio_cpu_v345` không truyền tường minh `max_power_w=0.5`.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Mở rộng chữ ký `_obs95` và `hop_observation95_v365` với 2 tham số tùy chọn `max_hello_power_w: float | None = None` và `max_data_power_w: float | None = None` (mặc định rơi về `max_power_w`, giữ 100% tương thích ngược!). Tại `train_one_hop_power_v365.py`, truyền `(h_cap, d_cap)` từ `rf_power_caps_v386(...)` cho mọi lời gọi `hop_observation95_v365`.

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -40,14 +40,17 @@
     return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)
 
 
-def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
+def _obs95(world,last_hello,last_data,*,max_power_w:float=.5,
+           max_hello_power_w:float|None=None,max_data_power_w:float|None=None):
     o=network_actor85_by_recipient_id_v347(world,learner_device='cpu')
     mask=recipient_mask_v341(world,learner_device='cpu')
     # Last selected local RF powers are known *to this UAV*, not peer oracle.
     # They are part of Markov observation as normalized actions in [-1,1].
-    h=_normalize_prior_power_v385(last_hello,max_power_w).unsqueeze(-1)
-    d=_normalize_prior_power_v385(last_data,max_power_w).unsqueeze(-1)
+    h_cap = max_power_w if max_hello_power_w is None else max_hello_power_w
+    d_cap = max_power_w if max_data_power_w is None else max_data_power_w
+    h=_normalize_prior_power_v385(last_hello,h_cap).unsqueeze(-1)
+    d=_normalize_prior_power_v385(last_data,d_cap).unsqueeze(-1)
     return torch.cat((o,h,d,mask.float()),dim=-1).contiguous()
@@ -129,7 +132,7 @@
     metrics=[]
     for t in range(steps):
-        obs=_obs95(world,last_hello,last_data).detach().clone()
+        obs=_obs95(world,last_hello,last_data,max_power_w=.5).detach().clone()
@@ -153,7 +156,7 @@
-        next_obs=_obs95(world,p_hello,p_data).detach().clone()
+        next_obs=_obs95(world,p_hello,p_data,max_power_w=.5).detach().clone()
```

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -182,8 +182,11 @@
     return wp.to_torch(world._v365_hop_mask).to(learner_device,dtype=torch.bool).clone()
 
 
-def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5):
-    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w).clone()
+def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,
+                           max_power_w:float=.5,max_hello_power_w:float|None=None,
+                           max_data_power_w:float|None=None):
+    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w,
+               max_hello_power_w=max_hello_power_w,max_data_power_w=max_data_power_w).clone()
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Khi `max_hello_power_w` và `max_data_power_w` không truyền, hành vi hoàn toàn giống V385 (`test_v385_wave1_red.py` tiếp tục pass 100%).

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c05_separate_hello_data_power_ceilings_prevent_aliasing():
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, hop_observation95_v365

    w = make_one_hop_world_v365(envs=1, seed=38605, hello_frame_bytes=82, neighbor82_v377=True)
    obs_hi = hop_observation95_v365(w, torch.full((1, 6), 0.25), torch.full((1, 6), 0.05),
                                    max_power_w=0.1, max_hello_power_w=0.5, max_data_power_w=0.1)
    obs_max = hop_observation95_v365(w, torch.full((1, 6), 0.50), torch.full((1, 6), 0.05),
                                     max_power_w=0.1, max_hello_power_w=0.5, max_data_power_w=0.1)
    assert float(obs_hi[0, 0, -10]) < 0.0  # 0.25 trong [0.025, 0.5] không bị bão hòa 1.0
    assert float(obs_max[0, 0, -10]) == pytest.approx(1.0, abs=1e-5)
    assert float(obs_hi[0, 0, -9]) == pytest.approx(float(obs_max[0, 0, -9]), abs=1e-6)
```

---

### `V385-W1-C15` — `optimization.py` vô hiệu hóa tham số `check_finite=False`, ép đồng bộ CUDA-host
- **Mức độ / Trạng thái**: `MEDIUM` | `BRAND_NEW_BUG` | `SHARED_CORE`
- **Vị trí**: `uav_network/algorithms/core/optimization.py:70-78, 100-119`

#### Nguyên nhân gốc (Root Cause)
Cả `step_optimizer` (dòng 70–76) và `step_actor_optimizers` (dòng 100–116) vẫn nhận tham số `check_finite=True`, nhưng thân hàm đã bỏ hoàn toàn `if check_finite:` và hard-code `error_if_nonfinite=True` / `if not torch.isfinite(...):`. Điều này làm chết công tắc tắt đồng bộ GPU-CPU (`check_finite=False`), gây stall pipeline CUDA trên mọi bước cập nhật khi người dùng hoặc benchmark chủ động tắt `check_finite`.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Khôi phục đúng hợp đồng của `check_finite`: giữ mặc định `check_finite=True` (an toàn mặc định không đổi), chỉ thực hiện `torch.isfinite(...)` và `error_if_nonfinite=check_finite` khi `check_finite` là `True`.

```diff
--- a/uav_network/algorithms/core/optimization.py
+++ b/uav_network/algorithms/core/optimization.py
@@ -68,12 +68,12 @@
 
 
 def step_optimizer(loss, optimizer, parameters, grad_clip, check_finite=True, grad_clip_mode="global"):
-    if not torch.isfinite(loss):
+    if check_finite and not torch.isfinite(loss):
         raise FloatingPointError("Non-finite learner loss")
     parameters = list(parameters)
     optimizer.zero_grad(set_to_none=True)
     loss.backward()
-    norm = gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=True)
+    norm = gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=bool(check_finite))
     optimizer.step()
     return norm
@@ -104,15 +104,15 @@
     Peers in each loss must be detached. No actor Adam step occurs until every
     actor gradient is finite, including when scalar metrics are disabled.
     """
-    if not torch.isfinite(torch.stack(losses)).all():
+    if check_finite and not torch.isfinite(torch.stack(losses)).all():
         raise FloatingPointError("Non-finite actor loss")
     parameter_groups = [list(parameters) for parameters in parameter_groups]
     for optimizer in optimizers:
         optimizer.zero_grad(set_to_none=True)
     torch.autograd.backward(losses)
     norms = [gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=False)
              for parameters in parameter_groups]
-    if not torch.isfinite(torch.stack(norms)).all():
+    if check_finite and not torch.isfinite(torch.stack(norms)).all():
         raise RuntimeError("Non-finite actor gradient norm; refusing all actor Adam steps")
     for optimizer in optimizers:
         optimizer.step()
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Mọi caller không truyền `check_finite` vẫn dùng `check_finite=True` (hành vi giống hệt V385); mọi caller truyền `check_finite=False` hoạt động đúng như thiết kế.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c15_check_finite_flag_is_respected():
    import torch, pytest
    from uav_network.algorithms.core.optimization import step_optimizer, step_actor_optimizers

    p = torch.nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    with pytest.raises(FloatingPointError):
        step_optimizer(p * float("nan"), opt, [p], grad_clip=1.0, check_finite=True)
    # Với check_finite=False không raise FloatingPointError và không chặn host check
    p2 = torch.nn.Parameter(torch.tensor([1.0]))
    opt2 = torch.optim.SGD([p2], lr=0.1)
    step_optimizer((p2 - 2.0) ** 2, opt2, [p2], grad_clip=1.0, check_finite=False)
    assert float(p2.item()) != 1.0
```

---

### `V385-W1-C16` — `canonical_continuous.py` thiếu `try...finally` khôi phục `requires_grad_(True)` cho critic
- **Mức độ / Trạng thái**: `MEDIUM` | `INCOMPLETE_V385_FIX` | `LEGACY` (Prior `V382-V2-C10`)
- **Vị trí**: `uav_network/algorithms/baselines/canonical_continuous.py:251-262, 433-448`

#### Nguyên nhân gốc (Root Cause)
Cả `CanonicalContinuousMATD3.update` (dòng 251–261) và `CanonicalContinuousMASAC.update` (dòng 433–447) đều gọi `requires_grad_(False)` lên critic trước khi lan truyền ngược actor, rồi mới bật lại `requires_grad_(True)` ở cuối vòng lặp mà **không có `try...finally`**. Nếu `loss_a.backward()`, `clip_grad_norm_` hoặc `_sample_agent` ném ngoại lệ (ví dụ OOM, NaN, hoặc lỗi hook), critic bị đóng băng vĩnh viễn (`requires_grad=False`) ở các lần gọi tiếp theo.

#### Thiết kế sửa triệt để (Root-Cause Fix)
Bọc cả hai khối bằng `try: ... finally:` để bảo đảm bất biến khôi phục `requires_grad_(True)` trong mọi tình huống ngoại lệ.

```diff
--- a/uav_network/algorithms/baselines/canonical_continuous.py
+++ b/uav_network/algorithms/baselines/canonical_continuous.py
@@ -249,17 +249,19 @@
                     self.actor_opts[i].zero_grad(set_to_none=True)
                     continue
                 self.critics_q1[i].requires_grad_(False)
-                joint_i = act_cont.clone()
-                joint_i[:, i] = torch.tanh(self.actors[i](obs[:, i]))*alive[:,None]
-                q_pi = self.critics_q1[i](torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)).squeeze(-1)
-                loss_a = -(q_pi*alive).sum()/alive.sum().clamp_min(1)
-                self.actor_opts[i].zero_grad(set_to_none=True)
-                loss_a.backward()
-                if self.grad_clip_norm > 0:
-                    torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
-                self.actor_opts[i].step()
-                self.critics_q1[i].requires_grad_(True)
+                try:
+                    joint_i = act_cont.clone()
+                    joint_i[:, i] = torch.tanh(self.actors[i](obs[:, i]))*alive[:,None]
+                    q_pi = self.critics_q1[i](torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)).squeeze(-1)
+                    loss_a = -(q_pi*alive).sum()/alive.sum().clamp_min(1)
+                    self.actor_opts[i].zero_grad(set_to_none=True)
+                    loss_a.backward()
+                    if self.grad_clip_norm > 0:
+                        torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
+                    self.actor_opts[i].step()
+                finally:
+                    self.critics_q1[i].requires_grad_(True)
                 a_losses.append(float(loss_a.item()))
@@ -432,19 +434,21 @@
                 continue
             self.critics_q1[i].requires_grad_(False)
             self.critics_q2[i].requires_grad_(False)
-            a_i, lp_i = self._sample_agent(i, obs[:, i], deterministic=False)
-            joint_i = act_cont.clone()
-            joint_i[:, i] = a_i*alive[:,None]
-            q_in_i = torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)
-            q_pi = torch.minimum(self.critics_q1[i](q_in_i), self.critics_q2[i](q_in_i)).squeeze(-1)
-            loss_a = ((alpha[i]*lp_i-q_pi)*alive).sum()/alive.sum().clamp_min(1)
-            self.actor_opts[i].zero_grad(set_to_none=True)
-            loss_a.backward()
-            if self.grad_clip_norm > 0:
-                torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
-            self.actor_opts[i].step()
-            self.critics_q1[i].requires_grad_(True)
-            self.critics_q2[i].requires_grad_(True)
+            try:
+                a_i, lp_i = self._sample_agent(i, obs[:, i], deterministic=False)
+                joint_i = act_cont.clone()
+                joint_i[:, i] = a_i*alive[:,None]
+                q_in_i = torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)
+                q_pi = torch.minimum(self.critics_q1[i](q_in_i), self.critics_q2[i](q_in_i)).squeeze(-1)
+                loss_a = ((alpha[i]*lp_i-q_pi)*alive).sum()/alive.sum().clamp_min(1)
+                self.actor_opts[i].zero_grad(set_to_none=True)
+                loss_a.backward()
+                if self.grad_clip_norm > 0:
+                    torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
+                self.actor_opts[i].step()
+            finally:
+                self.critics_q1[i].requires_grad_(True)
+                self.critics_q2[i].requires_grad_(True)
```

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Không thay đổi toán học hay hiệu năng khi không có lỗi; tương thích 100% với toàn bộ test hiện có.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c16_canonical_continuous_restores_critic_grad_on_exception(monkeypatch):
    import torch, pytest
    from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3, CanonicalContinuousMASAC

    for cls in (CanonicalContinuousMATD3, CanonicalContinuousMASAC):
        m = cls(obs_dim=12, state_dim=24, num_uavs=2, act_dim=2, device="cpu")
        if hasattr(m, "policy_delay"):
            m.policy_delay = 1
        batch = {
            "obs": torch.ones(4, 2, 12), "next_obs": torch.ones(4, 2, 12),
            "state": torch.ones(4, 24), "next_state": torch.ones(4, 24),
            "continuous": torch.zeros(4, 2, 2), "reward": torch.zeros(4),
            "terminated": torch.zeros(4),
        }
        monkeypatch.setattr(m.actor_opts[0], "step", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            m.update(batch)
        assert all(p.requires_grad for p in m.critics_q1[0].parameters())
        if hasattr(m, "critics_q2"):
            assert all(p.requires_grad for p in m.critics_q2[0].parameters())
```

---

### `V385-W1-C06` — Điểm mù hệ thống trong bộ 61 test V383–V385 & biên an toàn 0 dòng ở `train_one_hop_power_v365.py`
- **Mức độ / Trạng thái**: `MEDIUM` | `BRAND_NEW_BUG` | `SHARED_CORE`
- **Vị trí**:
  - `scripts/gpu/train_one_hop_power_v365.py` (500/500 dòng) → tách helper sang `scripts/gpu/one_hop_energy_v386.py`
  - `tests/test_v383_owned_module_sizes.py`
  - 7 file test có điểm mù: `test_v385_wave1_red.py`, `test_v383_masac_entropy_target.py`, `test_v383_actual_radio_debit.py`, `test_v383_preflight_snapshot.py`, `test_v384_data_mule_topk.py`, `test_v384_rx_union_energy.py`, `test_v383_episode_snapshot.py`

#### Nguyên nhân gốc (Root Cause)
1. **Biên an toàn LOC bằng 0**: `train_one_hop_power_v365.py` chạm đúng `500/500` dòng mà `test_v383_owned_module_sizes.py` chốt cứng (`<= 500`), khiến bất kỳ bản vá 1 dòng nào cũng làm đỏ CI.
2. **Điểm mù test có hệ thống**:
   - `test_v385_wave1_red.py` chỉ thử hộp chữ nhật và không quét hình trụ/tiếp tuyến (`C02`).
   - `test_v383_masac_entropy_target.py` chỉ thử `learn_power=False`, bỏ sót `learn_power=True` (`C03`).
   - `test_v383_actual_radio_debit.py` không thử tổ hợp `hello_power_control=0 / data_power_control=0` + `ack_power_w != tx_power_w` (`C07`) và cạn pin ở pha debit (`C09`).
   - `test_v383_preflight_snapshot.py` không kiểm tra trợ cấp chéo `idle_baseline` sang đồng đội (`C01`).
   - `test_v384_data_mule_topk.py` chỉ kiểm tra `own=80, peer=80` mà bỏ qua `own=0, peer=80` (`C08`).
   - `test_v384_rx_union_energy.py` không thử UAV chết radio còn trạng thái TX (`C13`).
   - `test_v383_episode_snapshot.py` không thử hỗn hợp episode `targets == 0` và `targets > 0` (`C04`).

#### Thiết kế sửa triệt để (Root-Cause Fix)
1. Tạo `scripts/gpu/one_hop_energy_v386.py` (chứa `rf_power_caps_v386`, `account_step_energy_v386`, `radio_idle_baseline_per_world_v386`) và chuyển validation horizon sang `scripts/gpu/warmup_units_v380.py`. Sau tái cấu trúc, `train_one_hop_power_v365.py` còn **~455 dòng** (dư 45 dòng dưới ngưỡng 500).
2. Mở rộng `tests/test_v383_owned_module_sizes.py` để giám sát luôn `scripts/gpu/one_hop_energy_v386.py`.
3. Đóng gói toàn bộ kịch bản test thực chất (không mock nông) của Wave 0/1/2 vào `tests/test_v386_domain_w1_remediation.py` và bổ sung trực tiếp các case bị thiếu vào 7 file test gốc để khóa chặt hồi quy vĩnh viễn.

```diff
--- a/tests/test_v383_owned_module_sizes.py
+++ b/tests/test_v383_owned_module_sizes.py
@@ -4,7 +4,8 @@
     root=Path(__file__).resolve().parents[1]
     paths=['scripts/gpu/train_one_hop_power_v365.py',
+        'scripts/gpu/one_hop_energy_v386.py',
         'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
```

---

### `V385-W1-C17` — `mac_storage_v383.py` chỉ nhường chỗ `PKT_E2E_ACK` cho Neighbor82 & thiếu bộ đếm eviction riêng
- **Mức độ / Trạng thái**: `LOW` | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` (Prior `V382-V3-C18`)
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100`
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` (nếu mở rộng buffer thống kê không phá ABI) hoặc dùng kênh kiểm toán hiện hữu

#### Nguyên nhân gốc (Root Cause)
1. Ở dòng 78, điều kiện `if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:` khóa cơ chế nhường chỗ cho `PKT_E2E_ACK` chỉ ở Neighbor82, bỏ mặc DSDV (`route_mode == 2, neighbor82_v377 == 0`) vẫn bị starvation `PKT_E2E_ACK` sau hàng đợi DATA đầy.
2. Khi một gói `PKT_DATA` hướng GCS bị đẩy ra để nhường chỗ cho `PKT_E2E_ACK`, `stats_drop` tăng 1 nhưng không có cách phân biệt với drop lúc vào hàng đợi, và gói DATA đó đã từng tăng `pdr_gcs_admitted` (nhưng không có bộ đếm `stats_e2e_ack_evict` riêng để đối soát `admitted - evicted` trong kiểm toán PDR).

#### Thiết kế sửa triệt để (Root-Cause Fix)
1. Bỏ ràng buộc `and dims.neighbor82_v377 != 0` ở dòng 78 (chỉ cần `cnt >= dims.q_cap and ptype == PKT_E2E_ACK`), vì mọi chế độ có `PKT_E2E_ACK` (cả DSDV lẫn Neighbor82) đều cần chống starvation ACK ứng dụng mà không bao giờ đụng gói đang phát (`ph != int(s.active_slot[e, r])`).
2. Trước khi xóa `victim_phys`, kiểm tra xem gói DATA bị đẩy có đích là GCS (`int(s.q_dst[e, r, victim_phys]) == dims.gcs_id`) và nguồn là chính nút `r` (`int(s.q_src[e, r, victim_phys]) == r`) hay không; nếu đúng và `dims.enable_pdr_audit != 0`, ghi nhận vào bộ đếm mới `s.stats_gcs_data_evicted_v386` (hoặc giảm đối xứng chỉ báo nếu cần; giữ `pdr_gcs_admitted` bất biến theo đúng nghĩa lịch sử "đã từng nhận vào hàng đợi" và thêm trường kiểm toán `completed_gcs_data_evicted_for_ack` trong `metrics_v313.py` để bảo toàn tuyệt đối định luật bảo toàn gói mà không làm âm bất kỳ bộ đếm đơn điệu nào!).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -75,7 +75,7 @@
         vis: wp.uint32, hops: int, ent: int,
     ) -> int:
         cnt = int(s.q_count[e, r])
-        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK:
             # This is the project's application E2E ACK, not UavNetSim's
             # independent PHY hop AckPacket. With a full queue, sacrifice
             # the newest non-active DATA (never an in-flight MAC frame).
@@ -92,12 +92,15 @@
                     victim_phys = ph
                     break
             if victim_pos >= 0:
+                if (dims.enable_pdr_audit != 0 and int(s.q_dst[e, r, victim_phys]) == dims.gcs_id
+                        and int(s.q_src[e, r, victim_phys]) == r):
+                    wp.atomic_add(s.stats_gcs_data_evicted_v386, e, 1)
                 s.q_used[e, r, victim_phys] = wp.uint8(0)
                 for p in range(victim_pos, cnt-1):
                     s.q_order[e, r, p] = s.q_order[e, r, p+1]
                 cnt -= 1
                 s.q_count[e, r] = wp.uint8(cnt)
-                wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction
+                wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction for E2E ACK
```

*(Lưu ý ABI)*: Khởi tạo `stats_gcs_data_evicted_v386` (shape `(envs,)`, `wp.int32`) trong `NetworkBuffersV67` và `reset_world_v67` tương tự `stats_drop`, đồng thời mặc định `0` khi restore checkpoint V385 cũ để không phá tương thích ngược checkpoint.

#### Rủi ro hồi quy & tương thích 1140 CPU pytest
- Trên Neighbor82: hành vi eviction giữ nguyên 100%, chỉ thêm bộ đếm kiểm toán.
- Trên DSDV: cải thiện khả năng giải phóng `pending_valid` khi hàng đợi đầy mà không bao giờ cắt ngang khung `active_slot`. Cần chạy toàn bộ test parity DSDV để xác nhận không test nào dựa vào việc `PKT_E2E_ACK` bị drop khi queue đầy.

#### Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_v386_c17_e2e_ack_evicts_non_active_data_in_dsdv_and_counts_eviction():
    import numpy as np, warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.state_v67 import PKT_DATA, PKT_E2E_ACK
    from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67

    w = make_one_hop_world_v365(envs=1, seed=38617, hello_frame_bytes=110, neighbor82_v377=False)
    res_slot = wp.zeros(1, dtype=wp.int32, device="cpu")

    @wp.kernel
    def _fill_and_push_ack(s: w.network.state.__class__, dims: w.network.dims.__class__, out: wp.array(dtype=wp.int32)):
        for k in range(dims.q_cap):
            _qpush_v67(s, dims, 0, 0, PKT_DATA, 100 + k, 0, dims.gcs_id, k + 1, 9_000_000, wp.uint32(1), 0, 1)
        out[0] = _qpush_v67(s, dims, 0, 0, PKT_E2E_ACK, 999, 0, 1, 1, 9_000_000, wp.uint32(1), 0, 0)

    wp.launch(_fill_and_push_ack, dim=1, inputs=[w.network.state, w.network.dims, res_slot], device="cpu")
    assert int(res_slot.numpy()[0]) >= 0, "DSDV phải nhường chỗ cho PKT_E2E_ACK"
    assert int(w.network.data["stats_gcs_data_evicted_v386"].numpy()[0]) == 1
```

---

## 5. Tổng Kết Thứ Tự Thực Thi & Kiểm Chứng Chéo

1. **Bước 1 (Wave 0 — P0)**: Vá `event_finish_v383.py` (và `_carry_airtime_v67` nếu có) cho `V385-W1-C07` → chạy `pytest tests/test_v383_actual_radio_debit.py` + test mới `C07`.
2. **Bước 2 (Wave 1 — P1)**:
   - Vá `inject_v67.py` (`C08`), `phy_v67.py` + `rect_geometry_v234.py` + `roof_diffraction_v250.py` (`C02`), `masac/learner.py` (`C03`), `radio_energy_v383.py` (`C09`), `metrics_v313.py` (`C10` + `C11`).
   - Tạo `scripts/gpu/one_hop_energy_v386.py` và kết nối vào `train_one_hop_power_v365.py` + `train_joint_radio_v345.py` (`C01`, `C09`, `C12`).
3. **Bước 3 (Wave 2 — P2/P3)**:
   - Vá `source_overlap_v383.py` (`C13`), `warmup_units_v380.py` + `v380_neighbor82_schema.py` (`C14`), `one_hop_episode_metrics_v383.py` (`C04`), `one_hop_world_v365.py` + `train_joint_radio_v345.py` (`C05`), `optimization.py` (`C15`), `canonical_continuous.py` (`C16`), `mac_storage_v383.py` (`C17`).
   - Cập nhật `tests/test_v383_owned_module_sizes.py`, bổ sung `tests/test_v386_domain_w1_remediation.py` (`C06`), và hiệu chỉnh nhãn `V3-C24` & `V2-C12` trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`.
4. **Cổng kiểm chứng cuối**: Chạy trọn bộ `pytest` (1140+ CPU tests cũ + 17 test hồi quy mới + `test_v383_owned_module_sizes.py` xác nhận mọi owned module `<= 500 LOC`).
