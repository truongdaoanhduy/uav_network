# Phụ lục review độc lập V399R1 — resume source cuối, legacy checkpoint và V292

Ngày 12/12/2026. Reviewer: `/root/review_s2_01`.

## Phạm vi và tư cách bằng chứng

Phụ lục này bổ sung, không sửa hoặc thay thế các báo cáo đã có:

- `/workspace/scratch/8217c5b4c312/audit_tools/INDEPENDENT_READ_ONLY_REVIEW_V399R1.md`.
- `/workspace/scratch/8217c5b4c312/audit_tools/OPEN_BEHAVIOR_ADJUDICATION_V399R1.md`.

**Reviewer chỉ đọc source, log, receipt và JSON report; không chạy import dự án, test, training hoặc GPU smoke, không sửa source/test.** Các kết quả thực nghiệm là do root chạy trên CPU Sandbox; reviewer đã đọc trực tiếp các evidence được nêu, không chỉ dựa trên tin nhắn báo kết quả. Phụ lục mới này là artifact được phép ghi.

Chỉ có ba nội dung: resume mới86–87; legacy-default checkpoint và telemetry test74–75; failure V292 sau sửa fixture82. V292 là mục bổ sung **ngoài16 identities** trong báo cáo phân xử behavior. Full inventory89 đang do root thực hiện; phụ lục này không dự đoán hay ký kết quả của inventory đó.

Remote evidence root dùng trong phụ lục: `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/`. Source local được đọc: `/workspace/scratch/8217c5b4c312/work_v399/`.

## 1. Resume trên source cuối: giới hạn của evidence59/71 đã được bổ sung đúng cách

### 1.1 Đã đọc một lượt chạy mới, không chỉ so lại checkpoint cũ

`86_FINAL_SOURCE_REAL_CPU_WORLD_RESUME_RECEIPT.json` ghi root chạy:

```bash
/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python -m audit.v399_revision.real_world_resume /home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/86_FINAL_SOURCE_REAL_CPU_WORLD_RESUME
```

Receipt ghi `COMPLETED`, exit0, không timeout. `87_FINAL_SOURCE_RESUME_BYTE_CHECK_RECEIPT.json` cũng ghi exit0, không timeout, và argv trỏ đúng hai checkpoint continuous/resumed **trong thư mục86**. Đây là khác biệt quan trọng với71 vốn kiểm lại checkpoint59.

Cả86 và87 có cùng `source_hash`:

`38934372f919cabf428ef255ab2dda61747749dfdf527f29a6325a9950dc8448`

Các hash file trong manifest receipt xác nhận source này bao gồm bản vá legacy checkpoint và test telemetry đã review:

| File trong source | SHA256 ở receipt86/87 |
| --- | --- |
| `baselines_clean/checkpoint_contract_fp32.py` | `b1adf750079b6b41c031bff305595196fc2284d0011033e775270115a8dd21af` |
| `baselines_clean/test_v399_antisat_and_fixes.py` | `495f0253939782806ed346f26a48976712ba5346507eb7436e6393d68b4134ab` |
| `tests/test_v399_revision_checkpoints.py` | `163f923eaf5b8c88432cd9a4e7d1689534de40247ab03f08ba99762dc7214f3a` |
| `audit/v399_revision/real_world_resume.py` | `9a9c478dd87570068c80f7cfaca0bf06b552348c42517e105f7969a49a00a74b` |
| `audit/v399_revision/verify_resume_state.py` | `70701d600dc5b9bfcd9b7ff30d4bf2ab6d8e68ccddd4585f18110fdd544d84bc` |

`source_hash` là định danh manifest của runner tại lượt đó, không phải lời bảo đảm rằng mọi file trong repository hoặc mọi môi trường đều đã được kiểm.

### 1.2 Cấu hình và phần state thật sự đã so

`86_FINAL_SOURCE_REAL_CPU_WORLD_RESUME/REPORT.json` ghi PASS với FastMATD3SimbaV2 stable, seed44, CPU World và CPU learner,2 environments, batch8, replay8 steps/env, boundary capacity32, horizon5, UTD1, outer warmup1, critic warmup override4, deterministic và full checkpoint. So14 outer steps liên tục với7 rồi resume tới14; continuous và resumed đều kết thúc ở11 learner updates. Chuỗi `mode=single_gpu` trong manifest là tên chế độ runner; device thực ở đây là **cpu**, không phải một lượt GPU.

Report86 so sáu field: `agent_state`, `obs`, `env_state`, `rng_states`, `step`, `total_updates`. Byte comparison87 bổ sung phạm vi sau:

| Nhóm | Phạm vi report87 ghi PASS |
| --- | --- |
| Session fields | Tám field: sáu field trên, thêm `last_eval` và `best_eval_return` |
| Replay metadata | `schema`, `dims`, `t_ptr`, `total_steps`; cùng tập tên tensor |
| Primary ring | Tất cả8 hàng đã ghi của obs, continuous/discrete action, reward, terminated, truncated, boundary ID |
| Boundary payload | Bốn hàng đã ghi của `boundary_next_obs` |
| Điều khiển/pending/statistics | Toàn tensor `pending_next`, `_boundary_ptr`, `_sink_slot`, `_neg_one_i32`, `_nonboundary_sink_slots`, `boundary_overflow_count`, `last_valid_sample_ratio` và ba `_stat_*` counters |
| Phần loại trừ | Payload chưa ghi và sink rows không mang transition có nghĩa |

Helper đã được review source: tensor/NumPy so bytes cùng dtype+shape; floats dùng bytes IEEE; containers được duyệt đệ quy. Không có sampling hoặc training trong87. Việc loại `torch.empty` unused capacity không loại con trỏ, pending state hoặc counters cần cho lần cập nhật sau.

Hai container checkpoint có hash khác nhau, đúng như phạm vi so đã công bố:

- Continuous86: `07fcf70b7ae8e061604a4b6360d13b15b9c1061ee939ad46066f970f1eab615c`,51.637.929 bytes.
- Resumed86: `86fe408db5d471b2ffd40241ebb0aa350938a720ed6cbc412dc4d400de22d656`,51.637.993 bytes.

Không được gọi toàn file `.pt` byte-identical. Kết quả là byte-equality của các state fields và vùng replay có nghĩa đã liệt kê.

**Phán quyết review, chưa tự chạy lại:** evidence mới đã đóng đúng khoảng trống trước đây “chưa chạy lại full-session resume sau các sửa cuối” cho source hash `38934372…448` và cấu hình CPU nhỏ này. Các giới hạn một seed, một cấu hình, phiên ngắn, không GPU, không convergence và legacy tensor-only actor snapshots vẫn còn. Không suy ra exact resume cho mọi algorithm/profile hoặc toàn repo PASS.

## 2. Legacy defaults và test400 bước: review được giữ, có log74/75 đọc trực tiếp

### 2.1 Hai default lịch sử được phục hồi hẹp, không lấy default destination

Source V398 `CanonicalMATD3FP32.load()` diễn giải missing `actor_feature_norm` làFalse và missing `pre_tanh_l2_weight` là0.0. Bản validator mới ban đầu làm mất tương thích đó; inventory73 phát hiện đúng testcase `test_old_checkpoint_without_optional_keys_keeps_baseline_compatibility`.

Source cuối `checkpoint_contract_fp32.py` khai báo:

```python
LEGACY_OPTIONAL_DEFAULTS = {
    'MATD3Config': {'actor_feature_norm': False, 'pre_tanh_l2_weight': 0.0},
}
```

Merge order là legacy meanings, V399-added meanings, rồi saved config. Vì vậy trường explicit trong checkpoint vẫn thắng; không điền giá trị mà destination đang yêu cầu. `_assert_equal()` vẫn chạy trước `load_state_dict()`.

**Đọc code, chưa chạy lại:** không thấy semantic bypass mới. Hai field chỉ được migrate cho MATD3. `actor_feature_norm` phải khớp ở cả resume và weights-only; `pre_tanh_l2_weight` chỉ bắt buộc khớp ở optimizer resume, đúng V398. Cho phép đổi loss weight khi chỉ nạp weights là hành vi tương thích có chủ đích, không phải bypass inference geometry. Regression mới với missing keys nhưng destination True hoặc0.1 yêu cầu reject và so tensors trước/sau để bảo đảm không mutation.

**Evidence root đã đọc:** `74_LEGACY_CHECKPOINT_OPTIONAL_KEYS_GREEN.log` ghi **66 passed in4.06s**. Argv gồm `tests/test_v396_matd3_feature_norm.py`, `tests/test_v399_revision_checkpoints.py`, `tests/test_v398_method_trials.py`. Kết quả này kiểm nhóm tương thích/contract nói trên, không toàn repository.

### 2.2 Chỉ200 bước có phép đo actor trong400 updates

Source cuối của test stress Fast trong `baselines_clean/test_v399_antisat_and_fixes.py`:

- Kiểm `actor_diagnostics_measured == (actor_diagnostics_count > 0)`.
- Chỉ kiểm gradient mean≥0.025 khi measured.
- Bước chưa đo kiểm count0 và gradient-placeholder0; không diễn giải đó là saturation.
- Yêu cầu `measured_steps == 200` với policy_delay2 và warmup0, nên không thể PASS rỗng khi tắt mọi phép đo.
- Giữ kiểm trực tiếp cuối vòng `max(abs(pre_tanh)) <= 2.501` và checkpoint round-trip phía sau.

Assertion `actor_sat99 == 0` ở cả400 iterations còn kiểm giá trị placeholder ở critic-only steps. **Chỉ200 measured steps là bằng chứng saturation**; không ghi “400 lần đo actor độc lập”. Bản sửa cập nhật oracle cho telemetry có count/measured, không sửa algorithm hoặc nới bound.

**Evidence root đã đọc:** `75_ANTISAT_MEASUREMENT_ORACLE_GREEN.log` ghi **27 passed in7.59s**. Argv gồm `baselines_clean/test_v399_antisat_and_fixes.py` và `tests/test_v399_revision_antisaturation.py`. Reviewer không chạy lại và không cộng66+27 thành số test duy nhất toàn repo.

## 3. V292 sau fixture82: conflict oracle với finite padding, không chứng minh retirement do biên

Identity: `tests.test_v292_zhang_amax10::test_first_fifty_steps_east_2400m_and_battery_positive[cpu]`. Đây thuộc nhóm legacy configuration mà root xử lý sau73, **không nằm trong16 behavior identities** của báo cáo trước.

### 3.1 Hai failure khác nhau ở73 và82

Run73 fail ngay khi tạo `WarpParallelMissionV288` do fixture chưa đặt `r_tp=0.0`; chưa đi tới rollout. Root sửa fixture explicit reward contract. Run82 đi qua khởi tạo, chạy50 bước thật và fail tại assertion displacement2400m. Log82 ghi12/12 elements mismatch, greatest absolute difference1333.4080810546875m; các assertions battery-positive và `pos[...,0] >1000` nằm sau và chưa được thực thi.

Receipt82 exit1 và log kết thúc3 failed,5 passed trong nhóm8 identities. Một trong5 PASS là `test_force_vmax50_reached_5_steps_and_braking_five_steps[cpu]`: tăng tốc10m/s², cap50m/s,150m trong5 bước và100m khi phanh5 bước vẫn được kiểm. Không dùng failure50 bước để kết luận acceleration mới sai khi oracle chuyển động ngắn này đã qua.

### 3.2 Contract source hiện hành là biên padding1200m, không phải biên1000m

**Đọc code, chưa tự thực nghiệm:** `GPUWorldV80Params` trong `gpu/mission_v80.py` đặt `zhang_padding_margin_m=200.0`, validate finite và không âm. Nhánh `zhang_reward_no_shield` truyền margin này vào `_move_nominal_force_v284` hoặc `_move_nominal_force_accel_v393`.

Cả hai kernel trong `gpu/zhang_no_shield_v284.py` dùng:

```python
lo = -padding_margin_m
hi = 1000.0 + padding_margin_m
nx = wp.clamp(x_raw, lo, hi)
ny = wp.clamp(y_raw, lo, hi)
```

Khi một trục bị clamp, kernel đặt velocity và actual velocity của trục đó về0. Với default, miền chuyển động là **[-200,1200] mỗi trục**, còn active AoI là[0,1000]. Ra ngoài AoI bị penalty; không đồng nghĩa lập tức clamp tại1000.

**Không thấy nhánh nào trong clamp tự retirement UAV vì chạm biên.** Các nhánh battery≤0 mới zero các velocity và radio_alive; retirement/preflight năng lượng là đường riêng. Log82 không ghi pin/retirement state vì fail trước assertions đó. Vì thế mô tả chính xác là finite-padding clamp; không báo “retired tại biên” nếu chưa có telemetry chứng minh.

Về toán,2400m là tổng150m trong5 bước đầu cộng45×50m của một vật chuyển động không bị giới hạn vị trí. Với initial x nằm trong map và x tối đa1200, displacement2400m không thể thỏa default finite-padding contract. **Assertion riêng x>1000 không mâu thuẫn**, vì đoạn(1000,1200] vẫn được phép. Chính displacement2400m là xung đột đã thấy.

### 3.3 Có regression hiện hành hỗ trợ finite padding

Đã đọc source và trạng thái run73 của:

- `test_v394_domain1_fixes::test_d1_05_no_shield_bounded_padding_area_and_outside_penalty`: đặt x=-300, step thực, yêu cầu x=-200 và outside violation1 — PASS.
- `test_d1_19_zhang_collision_and_border_weights_are_configurable`: đặt x1001 và kiểm outside penalty theo omega4 — PASS.
- `test_d1_16_velocity_zeros_on_final_battery_exhaustion`: kiểm battery exhaustion zero velocity — PASS; đây là nguyên nhân khác với clamp.

Test `test_outside_map_produces_out_of_training_range_policy_telemetry[cpu]` cũng PASS nhưng chỉ set vị trí rồi gọi `_observe()`, không step. Nó không phủ định movement clamp và không chứng minh rollout được phép đi vô hạn ngoài padding.

### 3.4 Phán quyết và việc còn mở

**Phán quyết RO:** failure82 phù hợp **oracle lịch sử unbounded displacement xung đột với finite-padding contract hiện hành D1-05**. Không có bằng chứng từ traceback này cho lỗi production acceleration, battery retirement hoặc CUDA. Không bỏ clamp, tăng padding default hoặc thay ràng buộc domain1 chỉ để lấy2400m.

Nếu mục đích là test world hiện hành, cần một oracle rõ cho chuyển động tới padding, axis velocity sau clamp, outside penalty và battery ledger; root phải chạy RED→GREEN sau khi thay oracle. Nếu mục đích là tái tạo chuyển động historical unbounded, cần source/profile historical tách biệt hoặc một ablation explicit được ghi config, không gắn kết quả đó cho default production.

Reviewer không sửa test hoặc chạy một trong hai phương án. **Identity V292 này vẫn OPEN/FAIL theo evidence82** cho tới khi có quyết định contract và rerun phù hợp. Giữ failed log và original scenario; không coi classification là fix.

## 4. Định danh evidence và giới hạn kết luận cuối

| Lượt | Kết quả đọc được | Source hash | Log SHA256 |
| --- | --- | --- | --- |
| 74 |66 passed, exit0 | `62b5ee0c59a89eff03b131c03a0784d2e26c709f4b00482a1ef61f0d99905057` | `d83e9839fb36ea00bcbccfd5438f851afb2b56b89e67ddecb8ab428c7bc84a0d` |
| 75 |27 passed, exit0 | `7f5164f938da6ece258aa70068b6d5d1e27ca45bcf9c528b41415af438733b40` | `0d4195ae04b1886bbd735e839998331c2234c60f1ec60afa62da9e536926e5ed` |
| 82 |3 failed/5 passed, exit1; V292 fail displacement | `6fc5ec9cca337a5594beeb02cff887f65b15a9efa55c1e9f274cf438ae5daa71` | `a99462c35b065ba405b5d74c20477550d69c3d48407900f93464caa21d371ca5` |
| 86 |Report PASS sáu session fields, exit0 | `38934372f919cabf428ef255ab2dda61747749dfdf527f29a6325a9950dc8448` | `0fb5937175268e1782f7ed545526e256eb4522b11fa892118ec37f61e3d2a33a` |
| 87 |Byte comparison PASS tám session fields và replay có nghĩa, exit0 | `38934372f919cabf428ef255ab2dda61747749dfdf527f29a6325a9950dc8448` | `f5c0378c64c343ce864c9b23016fa91ed802e0690c2b51b2214af05bc797826d` |

Source motion hiện được đọc khớp receipt86/87: `mission_v80.py` SHA `151c2d57e8e3f71d564f357be9d329dcdbbaa6a58fb7464b7e4ff9acdc0416a6`; `zhang_no_shield_v284.py` SHA `e7889a4be78d9b1f6cf37b2cbe187b845d003757ccbb2fb461e2eb785627855f`.

Hoàn tất review ba mục được giao. Không có thử nghiệm mới do reviewer, không có source/test mutation, không sửa báo cáo cũ, không mở thêm vấn đề. Không ký toàn repo PASS, hai verifier thực nghiệm độc lập, full CUDA World hoặc policy convergence. Kết quả full inventory89 phải được root đối chiếu riêng khi hoàn tất.
