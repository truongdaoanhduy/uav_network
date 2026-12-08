# V347 — SELF-REVIEW kiểm toán V338–V346, red/green sửa lỗi pipeline hybrid MATD3 + UavNetSim Warp

**Nhánh:** `experiment/v347-fullflow-audit-fixes-20261208`, base V346 SHA `5120f7ea99da5aa82aaf6f63cd261f58ed2f111e`. Không force-push hoặc cập nhật các nhánh đã phát hành V336–V346. Phạm vi SELF-REVIEW: liên kết observation/action/recipient/HELLO/data/DS, tối ưu hóa CTDE, riêng PHY/MAC frame TX và energy, no-shield Zhang Eq.(1), stress CPU. Không có NVIDIA CUDA driver nên CPU↔CUDA parity, 20K episodes và full SimPy parity **NOT VERIFIED**.

## Đính chính từ V348 (08/12/2026)

**V347 từng kết luận sai ở hai điểm; đây là đính chính dựa trên đọc code và runtime real-world:**

1. `dirty_dest` **không bị trễ ở trạng thái sau bước** trong luồng V80 thông thường. Sau sensing, `WarpParallelMissionV80.step()` gọi `self._observe()`, và `WarpParallelMissionV79._observe()` đã chạy `compute_dirty_dest_v67_unfailed` sau khi ledger cập nhật. Bài test F5 trong V347 chủ động xóa dirty cache trước khi gọi recipient mask chỉ chứng minh tính nhất quán sau hỏng cache nhân tạo, **không phải bằng chứng lỗi runtime**. V348 bỏ một lần quét 6×7×400 ledger thừa mỗi lần đọc recipient mask; test V347 được thay bằng test real end-of-step cache.
2. `duplicate_ring16` trong bài phản ví dụ V328 gọi trực tiếp `_dedup_seen_v67` legacy 16-slot. Với DSDV `route_mode==2`, current `_deliver_data_v67` dùng `_v329_exact_delivered` và bitmap 512×32 bit; **11/11 test V329 PASS**. Vì thế không thể coi phản ví dụ V328 legacy là bằng chứng DSDV hiện hành vẫn mất dedup sau 17 gói. DSDV bitmap có giới hạn 16.384 IDs nguồn/episode và fail-closed khi vượt, nên **không đồng nghĩa parity với bộ set vô hạn của Python**.

Các khẳng định V347 về F5 và dedup ở phần lịch sử dưới đây được thay thế bằng đính chính này. Đọc `docs/V348_SECOND_AUDIT/README_VI.md` để biết lỗi mới và phạm vi xác minh.

## Lỗi thực sự được chứng minh, nguyên nhân và cách sửa

| ID | Hạng mục | Nguyên nhân có thể tái hiện bằng bài test đỏ | Sửa đã qua test xanh |
|---|---|---|---|
| F1 | Actor peer→recipient | 5×7 peer HELLO110 ở `mission_v89_hello_peer` được xếp **theo khoảng cách**, còn DATA action8 lại là **ID cố định**. Slot quan sát thiếu ID; Actor không xác định thuộc tính của peer mà nó gửi. | `network_peer_observation_v347.py` tạo 35D tương ứng ID peer tăng dần và bỏ chính mình, chỉ từ receiver-local **successfully decoded HELLO cache**; không đọc tọa độ thật của người khác. V342/V344/V345 dùng adaptor mới; V339 historical adapter được giữ nguyên. |
| F2 | Critic/replay khác action môi trường thực thi | Warp `zhang_force_action` có `XY/max(1,||XY||)`, song Actor noise và replay cũ giữ `(1,1)` mà môi trường thực thi `(0.707,0.707)`. Critic nhận action chưa thực thi, làm sai Bellman/deterministic actor gradient. | Hybrid V342/V344 áp dụng chuẩn hóa disk trên `act`, `target_actions`, differentiable actor objective; `update` reject out-of-disk replay. Không chiếu `P_HELLO/P_DATA`, chỉ XY. |
| F3 | Warmup replay | Khi bắt đầu training, `cont=torch.rand()*2-1` độc lập từng trục nên có thể vượt disk và ghi action khác với thực thi. | Project các warm-up XY action trong runner V342/V344/V345 trước `step` và `replay.add`. |
| F4 | Validation không nguyên tử | `DataPowerWorldV343.step_radio_power` đã ghi data_power_setting rồi mới gọi HELLO power validator; khi HELLO không hợp lệ, trạng thái mạng vẫn bị thay đổi dù bước không chạy. | Validate cả power HELLO, DATA, finite/shapes/range/device trước khi ghi bất kỳ Warp buffer; hồi quy bảo đảm state unchanged khi reject. |
| F5 (ĐÍNH CHÍNH V348) | Bài kiểm thử F5 trước không chứng minh lỗi thật | Sau sensing, `_observe()` V79 đã refresh cache; test V347 chủ động xóa cache mới phát hiện refresh. | V348 **đã bỏ** refresh thừa và thay bằng test trên trạng thái simulator thật. Không còn khẳng định F5 là lỗi runtime. |

**Lưu ý ABI:** V347 thay **ngữ nghĩa peer slots 35D** của runner hybrid; checkpoint nếu được huấn luyện trước trên nearest-first peer slot sẽ không thể diễn giải đúng chỉ bằng `obs_dim=95`. Không resume policy cũ như thể schema giống nhau; cần versioned schema và train lại. V345 pilot cũ không có checkpoint sản xuất.

## Test nguồn lịch sử đã được cập nhật đúng chữ ký hiện tại

- `test_v119_motor_abi_gpu.py`: `_candidate_v80` tăng từ 6→8 tham số; test cũ gọi thiếu `disk_mode/accel_mode`; thêm `0,0` để bảo đảm logic legacy đối chứng không đổi.
- `test_v121_shield_tie_break.py`: truyền `b_stride` và `disk_mode/accel_mode` cho Warp API hiện tại; kiểm thử nominal/geometry vẫn PASSED.
- `test_v307_network_optins.py`: trường `rx_interf_energy` tăng từ ba phần tử lên `R+(1+SOURCE_PHY_ACK_CAP)*R²` vì independent PHY ACK sidecar slots V323; không bỏ giới hạn bộ nhớ, chỉ sửa kỳ vọng shape từ ABI cũ.

## Test đã chạy (CPU thực, ngày 08/12/2026)

- Red/green: `tests/test_v347_fullflow_audit.py`, 7 PASS (random force XY vượt disk trước fix, ID slot peer đảo trước fix, invalid HELLO power làm hỏng setting trước fix, stale dirty mask, HELLO cache private & TTL, replay invariant).
- 25-module critical networking/training/Zhang/motor test set: **168 passed, 14 skipped, 6 subtests passed**.
- Toàn bộ nhóm `tests/test_v3*.py` trừ **hai kiểm thử lịch sử được ghi rõ**: **423 passed, 64 skipped, 2 deselected**. Bài skip phần lớn CUDA, không có driver trên host.
- `100x-solo-audit` risk-based `train` (same-AI SELF-REVIEW): `git diff --check`, targeted regression, V345 joint smoke đều PASS (3 gates); đây không phải independent reviewer.
- Ruff `F821,F822,F823` trên các file sửa: PASS.

### Real-world network + học thử sau sửa

16 môi trường × 18 bước × mỗi seed, 15 hybrid MATD3 gradient updates/seed, `P_IDLE=.20 W`, `P_RX=.25 W` **chỉ là thông số mô phỏng minh họa**:

| seed | GCS DATA offered/received | peer delivered | HELLO generated | mean P_HELLO | mean P_DATA | total radio energy J | MAC overflow |
|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | 246/246 | 1,128 | 4,075 | 284.78 mW | 274.19 mW | 352.457 | 0 |
| 44 | 238/237 | 1,175 | 4,032 | 259.86 mW | 259.20 mW | 352.309 | 0 |
| 45 | 152/152 | 1,215 | 4,204 | 265.96 mW | 260.69 mW | 352.295 | 0 |

Loss hữu hạn, nhưng 15 gradient updates **không đủ** để khẳng định hội tụ/tốt hơn baseline. `PDR=received/offered` chỉ là *at cutoff*, không đủ 10 s TTL cohort maturity. 1024 env ×5 bước CPU (KHÔNG có gradient update): GCS **3504/3504**, peer **17538**, HELLO **71723**, retries **3660**, overflow **0**; RX/IDLE chính sách power minh họa.

## Kiểm thử toàn repo có bộ gate lịch sử, KHÔNG green toàn bộ

1. `test_v122_scenario_fixes_and_gates.py::test_v122_canonical_invariants_preserved`: yêu cầu **đúng 30 nguồn thuật toán** và SHA tháng 11, trong khi HEAD có thêm opt-in algorithms và một thay đổi checkpoint-format từ commit `2bd1dda` ngày 04/12. Không làm yếu hoặc sửa expected SHA để giả vượt frozen gate; giữ nguyên test và báo FAIL thuộc legacy freeze contract.
2. `test_v300_a2a_network_full_audit.py::test_no_production_kernel_diff_from_frozen_v299_git`: yêu cầu toàn bộ tree từ V299 tới HEAD **không đổi**. V300 là baseline lịch sử; các phiên bản V301–V347 là các thay đổi chủ đích. Không thể PASS trên một nhánh phát triển mới; deselect trong V3xx current-head regression, giữ nguyên kiểm thử historical freeze.
3. `test_v328_network_source_parity_counterexamples.py`: test cũ **đòi cả 7 sai khác V327 vẫn tồn tại**. HEAD hiện tái hiện 3/7, còn 4 ca (`mixed_fifo_priority`, `late_receive_expiry`, `exact_expiry_send`, `dsdv_max_metric`) không tái hiện trong HEAD (đây **chưa phải** bằng chứng trace parity đã được chứng minh). V328 báo 3 phản ví dụ legacy; **đính chính: `duplicate_ring16` chỉ chứng minh lỗi 16-ring của đường legacy, không phải dedup DSDV hiện hành đã có V329 bitmap**. Hai khác biệt thiết kế phải kiểm thử thêm gồm `a2a_snapshot` (1s cached PHY vs UavNetSim moving 100ms/1m), `pdr_offer_action_gate` (danh nghĩa offered chỉ khi policy chọn gửi và route cho phép). Những khác biệt này **CHƯA FIX** ở V347 vì cần quyết định semantics/thiết kế và đúng trace oracle, không thể đổi giả số liệu cho PASS.

## Các giới hạn đáng chú ý

- Chưa thực hiện CUDA parity của kernel V347 hoặc stress GPU 1024 env/20K episodes, throughput/timing memory; CUDA host thiếu driver.
- Không chứng minh whole UavNetSim SimPy packet-for-packet parity; HELLO110, belief DS DATA, learned P_HELLO/P_DATA và PHY per-frame là extensions của ứng dụng. UavNetSim `HELLO90` không phải 110B.
- Radio RX chỉ đếm airtime **decode thành công**, failed preambles và listening/CCA được tính IDLE, chưa hiệu chuẩn phần cứng; PA DC baseline cũng là mô hình, chưa có datasheet xác nhận.
- Không bảo đảm tránh va chạm vì Zhang no-shield là reward penalty, không có an toàn cứng; V346 chứng minh đường lực chéo Eq.(1) trên CPU nhưng không chứng minh an toàn mọi tuyến.
- V342/V344/V345 hybrid TD3 có nhánh categorical dùng straight-through Gumbel, **không đồng nhất vanilla MATD3** hoặc Zhang DCDDPG; cần ablation công bằng, nhiều seeds, multi-topology, kiểm định reward scaling/IoT energy.
- Một phần các bài kiểm thử toàn repo là frozen old-version gates nên không thể đánh đồng số PASS selected với không có bug; giới hạn khoa học và những 3 source gaps phía trên phải tiếp tục được kiểm chứng.

## Chạy lại

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v347_fullflow_audit.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v3*.py \
  -k 'not test_no_production_kernel_diff_from_frozen_v299_git and not test_audit_differential_counterexamples_are_real_and_logged'
```
