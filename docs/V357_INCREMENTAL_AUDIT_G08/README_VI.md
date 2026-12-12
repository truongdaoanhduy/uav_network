# V357 — G08: Zhang UAV force/FoV/no-shield, Eq.(27)/(28) thực sự đi vào reward Hybrid MATD3

**Nhánh:** `experiment/v357-incremental-audit-g08-zhang-mission-20261208`, kế thừa V356 commit `87fe636c583e0cbbc4132e1927a97e47e1a3df26`. Thực thi trong Sandbox tại `/home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208`, `/home/aduy/miniconda3/bin/python` + Warp CPU. **Không chạy NVIDIA CUDA**. Mọi code review là SELF-REVIEW do chính trợ lý thực hiện, không phải một reviewer độc lập.

## 1. Kịch bản THỰC TẾ được kiểm — khác V292

`make_radio_energy_world_v345()` → `scripts/gpu/hello_data_experiment_v338.py::make_world_params()` → frozen `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`. Không tự ý sửa hoặc thay thế frozen scene.

| Thuộc tính | V345 trên code hiện tại | V292 (kịch bản khác) |
|---|---|---|
| Độ cao UAV | **100 m** | 50 m |
| FoV nadir (nửa góc 45°) | **bán kính 100 m** | bán kính 50 m |
| Tốc độ UAV tối đa | **40 m/s** | 50 m/s |
| Gia tốc tối đa | **8 m/s²** | 10 m/s² |
| Cảm biến `Pd/Pf` | `0.90/0.10` | `0.90/0.10` |
| Số target/building/blackout | `15/10/3` | V292 `40/20/7` |
| Zhang no-shield | có | có |
| Actor V345 | 95D hybrid MATD3 + 8 recipient + P_HELLO/P_DATA | learner khác |

Các version là **thí nghiệm khác nhau**; G08 không đổi V345 thành V292. V345 dùng `obs_schema_v2=True`, DSDV, HELLO telemetry 110B và peer data mule — mở rộng mạng không có trong paper Zhang gốc.

## 2. Phát hiện BUG về reward (RED)

`RadioListenWorldV345` thừa kế `DataPowerWorldV343 → HelloRecipientWorldV341 → ... → WarpParallelMissionV80`, chứ không thừa kế `WarpParallelMissionV288`. Trước V357, `V80.step()` dùng `_reward_v79` nhưng frozen V336 đã đặt `w_loc_team=0.0` nên thành phần cognitive reward cũ bằng 0. Các kernel Eq.(27)/(28) ở V288 **đã tồn tại** nhưng không bao giờ được gọi trên đường thực `HybridMATD3 → step_radio_power() → HELLO/DATA → sense → reward → replay`.

`tests/test_v357_g08_zhang_reward_v345.py::test_joint_radio_step_uses_local_ds_information_gain_not_only_gcs_bonus` RED thực: UAV cảm biến nhiều cell mới, chưa gửi packet DATA tới GCS, nhưng `reward_components[0]=0`. Không có Eq.(27) trong reward thực mà Actor được cập nhật. Đó là một khác biệt MDP, không phải lỗi in báo cáo.

## 3. Sửa nhỏ nhất nhưng đúng chuỗi gọi thực (GREEN)

- Không đổi các kernel V288 hay nguồn giấy tờ. Tái sử dụng `_compute_zhang_reward_v288`, `_reduce_zhang_reward_v288`, `apply_zhang_reward_v288` và buffers per-cell `v288_prev_ignorance`, `v288_was_above`, `v288_u_delta`, `v288_crossed`, plus diagnostics.
- `scripts/gpu/radio_listen_world_v345.py` chỉ thêm adapter V288: sau `super().step_hello_power(...)`, gọi `apply_zhang_reward_v288(self)`. **Phải dùng entrypoint này** vì `HelloTelemetryWorldV339.step_hello_power()` gọi `super().step()` từ chính V339, bỏ qua override `V345.step`. Đường gọi trực tiếp `.step()` cũng cập nhật Eq.(27)/(28) **đúng một lần**.
- Reset riêng từng environment gọi kernel reset V288, giữ nguyên environment không reset. `super().__init__()` vẫn có thể reset lúc chưa cấp buffers V288; adapter có guard cho giai đoạn này.
- Không thay đồ thị force, MAC, DSDV, action, observation, RF power, PHY hay cấu hình scene. Điểm thưởng cognitive Eq.(27) = `30 × Σ_c (m_U[c,t−1] − m_U[c,t])`, Eq.(28) = `10 × số ô có m(F) vượt từ dưới ngưỡng lên ≥0.95`; thêm vào reward V80 gốc. Đây là **Zhang conceptual analog** trong kịch bản có mạng, không phải khẳng định tái tạo paper nguyên bản 100%.
- `scripts/gpu/train_joint_radio_v345.py` nay ghi `V357_JOINT_HYBRID_MATD3_ZHANG_EQ27_28_CPU_PILOT`, actual `zhang_cognitive_reward_total` và `zhang_discovery_reward_total`, kèm cấu hình chạy thực. Replay vẫn sử dụng `mission reward + 2×GCS delivered + .2×peer delivered − 10×radio energy − .02×retries`; phần bổ sung giao tiếp là **mở rộng dự án, không phải reward Zhang nguyên bản**.

**QUAN TRỌNG:** Trước V357 reward không có Eq.(27)/(28); sau V357 có. MDP/return đã thay đổi. **Không so sánh trực tiếp kết quả pilot hay tái sử dụng checkpoint V345 cũ như checkpoint cùng reward**. Nếu cần so sánh, phải huấn luyện lại trên cùng reward; V357 profile tách biệt đã được ghi.

## 4. Kiểm thử từng phần, không chạy cả repo cùng lúc

| Nhóm nhỏ | Thực nghiệm CPU |
|---|---:|
| TDD trước sửa: real V345 quan sát cell mới nhưng không có cognitive reward | **1 FAIL trước sửa** (chứng minh bug) |
| V357 2 entrypoints không reward 2 lần, Eq.(28) upcross 0.95, selective reset, FoV100 độc lập | **5 PASS** |
| 16 test curated G08 (V345 thực + V346 2D force + V284 no-shield + V288 Eq27/28 gốc + V287 NumPy geometry) | **16 PASS** |
| V345 radio listening + V347 hồi quy | **11 PASS** |
| V353 tăng điều kiện full-flow: cognitive>0, reward_components sum, selective reset, 2 training pilots seed43/44 | **3 PASS** |
| G08 SHA seal + 8 gate world dependency seal | **2 PASS** |
| Quy trình khóa fail-closed / không bỏ gate | **11 PASS** |
| 100x solo profile `train`, targeted/local/invariant/fullflow/diff | **4/4 selected PASS** |

Kết quả selected không thay cho comprehensive test-suite hay sự tương đương mọi trạng thái. Test cảm biến chỉ chứng minh giá trị tham số Pd/Pf trong world và hình học FoV; **không** chứng minh thống kê detection/false-alarm trên mọi seed, môi trường và thời gian.

## 5. Mở lại G01–G07 và khóa từng lần full-flow mới từ reset

Do full-flow của mọi gate G01–G07 dùng trực tiếp V345 world, mỗi gate đã được đánh dấu `REOPENED` trước khi sửa reward. SHA của **4 dependency mới** được thêm cho mỗi gate: `radio_listen_world_v345.py`, `train_joint_radio_v345.py`, `mission_v288.py`, frozen V336 scene YAML. Các SHA cũ giữ nguyên vì source khác không đổi. Sau đó đưa từng gate thành `CANDIDATE_CPU`, `close_gate_v353.py` chạy test riêng trong tiến trình mới và **3 test full-flow tạo world mới**. Cuối cùng mới chuyển gate sang `LOCKED_CPU`.

| Gate | Local | Full-flow mới | Sau khóa |
|---|---:|---:|---|
| G01 action ingress | 13 PASS | 3 PASS | `LOCKED_CPU` |
| G02 HELLO | 8 PASS | 3 PASS | `LOCKED_CPU` |
| G03 DATA recipient | 9 PASS | 3 PASS | `LOCKED_CPU` |
| G04 PHY/CCA/SINR | 10 PASS | 3 PASS | `LOCKED_CPU` |
| G05 MAC DCF/ACK | 4 PASS | 3 PASS | `LOCKED_CPU` |
| G06 DSDV | 17 PASS | 3 PASS | `LOCKED_CPU` |
| G07 DS/AoI/E2E ACK | 13 PASS | 3 PASS | `LOCKED_CPU` |
| **G08 Zhang mission** | **16 PASS** | **3 PASS** | **`LOCKED_CPU`** |

Các file bằng chứng độc lập `docs/V353_FULLFLOW_CLOSURE/evidence/G01.json` ... `G08.json` lưu lần chạy mới, source SHA và SHA của test fullflow được cập nhật theo chính các lệnh đã chạy. Sau kiểm: `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py` đều **8/8 VALID**. G09–G12 vẫn `PENDING`.

## 6. Giới hạn còn lại

- Chưa chạy **CUDA** (driver thiếu). Không chứng minh Warp CPU–GPU parity, 1024 môi trường, hay hiệu năng với 400-cell reward scan; thuộc G12.
- Chưa full 20.000 episodes/1.000 steps; chưa có kết quả hội tụ hoặc thành công SAR/MATD3 sau reward mới.
- No-shield theo Zhang phạt vi phạm tại endpoint; optional swept-trajectory penalty là ablation riêng, không được mặc nhận Eq.(29–32) đã phạt mọi va chạm xuyên frame.
- Kịch bản V345 cao100m/v40/a8 không phải V292 cao50m/v50/a10. Không tự động trộn/đổi cả hai.
- Original UavNetSim không có DS Cognitive Reward hoặc learned 8-recipient/HELLO+DATA power; kết quả này chỉ chứng minh hợp đồng tích hợp của dự án.

## 7. Lệnh kiểm lại

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v357_g08_zhang_reward_v345.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v357_g08_source_gate.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v357_g08_gate_lock.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**G09 tiếp theo (CHƯA làm):** battery Zeng propulsion/PA delta/RX+IDLE, retire-on-zero và conservation theo từng tick. Vẫn khóa từng nhóm nhỏ rồi chạy full-flow mới từ reset cho mỗi lần khóa.
