# V359 — G10: Actor observation 95D, cache HELLO riêng, destination mask và oracle leakage

- Nhánh: `experiment/v359-incremental-audit-g10-actor-obs-20261208` dựa trên V358 commit `e5ec3175da763355d576e292eef633e81c1bdc3f`.
- Máy: Sandbox người dùng, `/home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208` với Python `/home/aduy/miniconda3/bin/python`, Warp CPU.
- **Không sửa bất kỳ source code sản xuất nào.** Không tìm được lỗi mới có thể tái hiện trong các trường hợp G10 đã thử. Chỉ bổ sung 8 test độc lập, 18 test curate, 2 test khóa, SHA hồ sơ và 1 lần fresh-fullflow bắt buộc. Không tuyên bố bằng chứng hình thức rằng mọi tình huống không có oracle leakage.

## 1. ABI 95D thực tế, không dùng observation 553D/pooled DS

`run_joint_radio_cpu_v345` gọi `_obs95(world,last_hello,last_data)`; từ `network_actor85_by_recipient_id_v347` + last selected powers + `recipient_mask_v341`. Không tự lấy `truth`, toàn bộ bản đồ DS 20×20, GCS global truth, vị trí thật của UAV khác hay kết quả hành động tương lai làm input.

| Slices 0-based, Python cuối-exclusive | Số chiều | Ý nghĩa |
|---|---:|---|
| `0:14` | 14 | Telemetry cục bộ do `_observe_core_v79`: XY bản thân, vận tốc, SoC/active, queue, vị trí GCS tương đối, DSDV route, dirty fraction và ACK summaries. `obs[9]` dùng **alive**; khoảng cách GCS gốc được giữ tại `obs[16]` |
| `14:16` | 2 | Dempster–Shafer m(F), m(U) của **ô 50m hiện tại**, lấy từ ledger riêng của UAV (`local_ds_from_world_v280`), không pooling |
| `16` | 1 | Khoảng cách bản thân đến GCS, bị đổi vị trí khi `encoded[9]` thành alive |
| `17:47` | 30 | 10 tòa nhà × 3 đặc trưng (distance, relative x/y), chỉ tòa nhà giao FoV tròn; padded zeros |
| `47:82` | 35 | 5 UAV peer × 7: relative XY, relative velocity, decoded present, cache age/TTL, distance. **Theo ID người phát** chứ không xếp gần nhất. Chỉ đọc `hello_rx_at_us`, `hello_rx_pose` nhận thành công trên radio |
| `82:85` | 3 | Legacy compact network mask, giữ để so sánh và quan sát tình trạng route |
| `85:87` | 2 | P_HELLO/P_DATA bản thân đã chọn ở bước trước, chuẩn hóa từ [0.025,0.5] W về [-1,+1] |
| `87:95` | 8 | Quyền nhận app: 0=SILENT, 1–6=UAV0..5, 7=GCS. Phụ thuộc decoded HELLO còn hạn, radio alive, route DSDV, private dirty_dest, app mask |
| **Tổng** | **95** | Actor input. Centralized critics nhận joint local observation **6×95=570D**, joint action **6×(4+8)=72D**; không lấy full simulator state làm oracle |

Lưu ý: radio power ở 85/86 là **giá trị Actor vừa chọn ở tick trước**, không nhất thiết là PHY frame đã phát thật (SILENT/blackout/queue có thể không phát). Đó là ký ức hành động tại UAV, không phải đo RF từ peer. GCS position đã biết theo giả định kịch bản nên khoảng cách với GCS tính từ vị trí mình không phải ground-truth của UAV khác.

## 2. Các test nghi ngờ rò rỉ (CPU)

`tests/test_v359_g10_actor95_privacy.py` — **8 PASS**:

1. Kiểm ABI chính xác: source đầu vào 14D, alive override, GCS distance, native F/U, slot tòa nhà, hai watt history, mask 8 hành động; cấm gửi chính mình.
2. Poison dữ liệu **tọa độ/vận tốc thật UAV1**, ledger DS riêng của UAV1, `truth` của một ô, nhưng không có packet HELLO/DATA đến UAV0: **95D UAV0 giữ nguyên**.
3. HELLO cache có timestamp *tương lai* hoặc hết hạn đúng `ROUTE_TTL_US`: không được hiện peer, mask peer vẫn false.
4. Người gửi UAV1 ở 200m và UAV3 ở 10m: slot UAV1 vẫn có index0, UAV3 index2, không sắp xếp nearest rồi gửi nhầm id.
5. Thay riêng P_HELLO/P_DATA history mỗi UAV không làm đổi 85D cơ sở hoặc 8D mask; chuẩn hóa đúng cả endpoints.
6. Chạy Actor deterministic / epsilon=1 với observation thật: destination luôn thuộc mask, không tự gửi chính mình, lực XY được chuẩn hóa theo đĩa đơn vị.
7. Poison toàn bộ **500 giá trị raw pooled feature** với số lớn: Actor 95D giữ nguyên, chứng minh đường production chỉ dùng native F/U và local obstacle, không đưa cả pooled map 500D vào.
8. Chỉ tăng DS `m(F)` của ô UAV0 trong private receiver ledger: **chỉ 2 native F/U của UAV0 thay đổi**, các agent khác và env khác giữ nguyên.

## 3. Hồi quy nguồn cũ và thực thi G10

| Nhóm | Kết quả |
|---|---:|
| V339 HELLO110 decoded cache, privacy, TTL, không dùng truth pose | 6 PASS |
| V347 ID-indexed observation, lực thực/replay, TTL và observation cache | 7 PASS |
| V341 recipient mask 0–7, không gửi qua unseen HELLO hoặc self, ACK đến GCS | 6 PASS |
| V344 hybrid MATD3 action/replay, policy gradient 4D + 8 logits (subset) | 5 PASS |
| 8 test privacy/ABI G10 mới | 8 PASS |
| `tests/test_v359_g10_source_gate.py` gồm các ca đại diện không lặp startup/full suite | **18 PASS** |
| `scripts/audit/close_gate_v353.py --gate G10`: **NEW world reset → Actor → HELLO/DATA → PHY/MAC/DSDV → DS/reward/pin → selective reset → training seed43/44** | **3 PASS** |
| G10 SHA/attestation guard | 2 PASS |
| G01–G10 fail-closed gate-closure controls | 11 PASS |
| 100x solo self-review targeted unit/property/smoke/diff (không độc lập) | **4/4 PASS** |

Các nhóm có nhiều trường hợp lặp lại trong curated gate nên **không cộng tổng số PASS** thành một lượng test độc lập.

## 4. Khóa G10 đúng quy trình, không đụng các SHA trước

1. Kiểm tra V358 `git status` sạch, commit `e5ec3175da763355d576e292eef633e81c1bdc3f` và `verify_fullflow_attestations_v353.py` cho G01–G09 hợp lệ.
2. **Không sửa production** — do đó không cần mở lại G01–G09, không viết lại SHA cũ để giả test PASS. Chỉ đưa G10 từ `PENDING` sang `CANDIDATE_CPU`, SHA của **20 source+test files** đã kiểm và `closure_test=tests/test_v359_g10_source_gate.py`.
3. `close_gate_v353.py --gate G10` chạy test riêng **18 PASS** rồi trong process mới chạy full-flow mới **3 PASS**, sau đó mới chuyển G10 thành `LOCKED_CPU` và tạo `docs/V353_FULLFLOW_CLOSURE/evidence/G10.json` chứa timestamp + SHA + exit status.
4. Chạy `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py` toàn bộ G01–G10: **10/10 VALID**. Các gate G11–G12 vẫn `PENDING`.

## 5. Giới hạn và giả định mô hình cần trung thực

- **V332 obstacle recognition là lý tưởng:** kernel đọc bản đồ building thật để đánh giá tòa nhà nào *giao* FoV, rồi giả định sensor nhận dạng chính xác tâm của các tòa nhà nhìn thấy. Đó là **sensor abstraction trong vùng nhìn cục bộ**, không phải định vị tòa nhà ngoài FoV trong Actor; nhưng cũng **không phải vật lý camera/LiDAR/SAR có nhiễu/occlusion**. Không được quảng cáo là kiểm chứng cảm biến vật lý chống oracle toàn diện.
- HELLO110 được trang bị thêm 20B telemetry riêng ứng dụng, không phải HELLO90B nguyên bản UavNetSim. 8-way DATA recipient, learned P_HELLO/P_DATA, ST Gumbel categorical là phần mở rộng của dự án. HybridMATD3 không phải vanilla MATD3.
- **CPU only**, 6 UAV, 2 env trong kiểm thử riêng; full-flow ngắn 2env×3step + hai pilot 4env×10step. Không chạy 1024 env/GPU, không chứng minh policy hội tụ, khả năng học khám phá dài hạn, mọi topology, mọi seed hay 20.000 episodes.
- Không chứng minh mọi vấn đề khó hơn như perfect estimation of unobserved obstacles, multi-tick actor/critic distribution shift, hoặc phân bố power/HELLO của policy được huấn luyện đầy đủ.
- Nếu G11 hay G12 sửa `network_peer_observation_v347`, `dest_v341`, `train_joint_radio_v345`, actor hoặc bất kỳ file chung nào được seal: **mở lại gate phụ thuộc**, chạy local và **fresh full-flow trước từng lần đóng**, không âm thầm đổi SHA.

## 6. Tái hiện

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v359_g10_actor95_privacy.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v359_g10_source_gate.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v359_g10_gate_lock.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**G11 tiếp theo CHƯA LÀM:** replay, TD3 actor/critic, target action smoothing, recipient straight-through gradient, reward and training causality/finite diagnostics. G12 GPU/full-scale benchmarking vẫn `PENDING`.
