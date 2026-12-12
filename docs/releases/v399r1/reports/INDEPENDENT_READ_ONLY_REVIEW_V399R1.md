# Independent read-only review — V399R1

Ngày: 12/12/2026. Reviewer: tác tử `/root/review_s2_01`.

## 1. Kết luận và tư cách của báo cáo

Trong các đường thực thi cuối được giao kiểm tra, tôi không còn thấy một lỗi code cụ thể có đủ bằng chứng để chặn các bản vá head-cap contract, sentinel FOV hoặc phép đối chiếu replay đã lưu. Hai đường nạp weights có metadata được bổ sung kiểm tra head cap trước khi copy tensor; strict validator nhận đúng sentinel mà World đang phát; phép đối chiếu replay bao phủ dữ liệu đã ghi và các trạng thái điều khiển cần thiết của checkpoint được kiểm tra.

**Đây là review chỉ đọc; reviewer không chạy lại test, import dự án, training, smoke World hoặc benchmark.** Kết quả thực nghiệm trong báo cáo là kết quả do root chạy trên CPU Sandbox. Tôi đã đọc log, receipt và báo cáo JSON tương ứng; phần phân tích code là đánh giá độc lập từ source. Tôi chỉ tạo file báo cáo này, không chỉnh source hoặc test.

**Báo cáo không ký toàn repo PASS, không xác nhận “hai verifier độc lập đã chạy và ký PASS”, không chứng minh CUDA World hoạt động, và không chứng minh policy hội tụ hay tăng chất lượng nhiệm vụ UAV.** Việc không tìm thấy blocker mới trong phạm vi đọc mã có ý nghĩa hẹp hơn những kết luận đó.

Ký hiệu dùng bên dưới:

- **RO:** đọc source/test/schema; chưa chạy lại.
- **E:** log/receipt của root đã được reviewer đọc; chưa tự thực nghiệm lại.
- **H:** nhận xét từ các lượt review trước trong cùng tác vụ; không phải một lượt thực nghiệm mới và không được cộng thành số test mới.

## 2. Source và phạm vi

Các đường code dưới đây tính từ `/workspace/scratch/8217c5b4c312/work_v399/`. Cây đối chiếu là `baseline_v398/` và `incoming_v399/` cùng cấp. Source lịch sử và evidence được giữ riêng.

| Đầu vào | SHA256 |
| --- | --- |
| ZIP full source V398 được bàn giao | `2a26e1317cf23917736912a0357e1ddfdac1a62ba47a34890c6235122fb3bf05` |
| ZIP V399 đính kèm | `c03b1ad300057516ffc624ebee4551282faf3cf013230a5e3de29302e23d17e0` |

Các hash đầu vào trên là định danh bàn giao đã có trong tác vụ, không phải hash của toàn bộ cây V399R1 hiện tại. Mỗi receipt thực nghiệm còn có `source_hash` và danh sách `source_files` riêng. Không trộn các source hash của nhiều thời điểm thành một lượt kiểm chứng.

Phạm vi cuối: `checkpoint_contract_fp32.py`; các call site native/actor-snapshot trong bốn learner và unified full checkpoint; `actor_adapter.py` cùng kernel producer FOV; regression checkpoint/FOV; `real_world_resume.py`; `verify_resume_state.py`; schema/write path của `gpu_ring_replay_1m_fp32.py`.

Các phần checkpoint, preset/CLI, device bridge, diagnostics và V398 audit adapter đã được tôi đọc ở các lượt trước. Mục 7 ghi phạm vi kết luận có thể giữ lại; không thay thế full inventory của root.

### Hash các file cuối đã đọc

Đây là hash file local được tính bằng công cụ đọc/hash, không import hoặc chạy dự án. Với các file xuất hiện trong receipt liên quan, hash đã được đối chiếu với `source_files` của receipt.

| File | SHA256 |
| --- | --- |
| `baselines_clean/checkpoint_contract_fp32.py` | `38e6e5d259671906377cd641a655d8ad9eb1cf84c04b719f501d1a9ae4115fd9` |
| `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py` | `dd7ac1e37347bbcd92910d37e3548119d708640c63679ac786d6aa528716bca2` |
| `tests/test_v336_alt100_dynamic_fov_cpu.py` | `92bd1a73503c52e28efcbc6a5fe1473276bd3bf540c9ff7cfb48a2a914e97dbc` |
| `tests/test_v399_revision_peer_sentinel.py` | `65b3e75af1482bf7605f2b0dd91d24017cbce2dbcfc9e88188b6bd28eda8ab66` |
| `tests/test_v399_revision_checkpoints.py` | `79fbb780a7495005ca2a85c7ecf1be589d7b261ec8d46de2230f3fe2c7eb10cd` |
| `audit/v399_revision/real_world_resume.py` | `9a9c478dd87570068c80f7cfaca0bf06b552348c42517e105f7969a49a00a74b` |
| `audit/v399_revision/verify_resume_state.py` | `70701d600dc5b9bfcd9b7ff30d4bf2ab6d8e68ccddd4585f18110fdd544d84bc` |

## 3. Head-cap contract: hai bypass đã được đóng trong đường có metadata

**Nguyên nhân đã xác định — RO, chưa chạy lại:** trước bản vá cuối, `actor_head_bound_max` không nằm trong tập field dùng để kiểm actor snapshot và native load với `load_optimizers=False`. Vì cùng kích thước tensor, một actor uncapped có thể thay head đã được constructor của destination chiếu về cap. Load không tự project lại; vì thế giá trị cap trong config đích không bảo vệ được head vừa nạp.

**Cách sửa hiện tại — RO, chưa chạy lại:** `baselines_clean/checkpoint_contract_fp32.py`, các khai báo `ACTOR_FIELDS` và `MODEL_FIELDS` ở đầu file, đã đưa `actor_head_bound_max` vào actor contract. `MODEL_FIELDS` kế thừa `ACTOR_FIELDS`, nên native weight-only cũng kiểm cùng trường này. `validate_actor_snapshot()` và `validate_native_checkpoint()` đều gọi `_assert_equal()` trên resolved config.

Call path cụ thể của Fast:

- `actor_state_dict_cpu()` phát `_actor_contract`, actor tensors và obs normalizer.
- `load_actor_state_dict()` gọi `validate_actor_snapshot()` trước `self.actor.load_state_dict()`.
- `load()` gọi `validate_native_checkpoint()` trước resize dynamic buffers và `self.load_state_dict()`.

Như vậy mismatch được **reject trước mutation của model tensor**, không âm thầm thay đổi weights bằng phép chiếu. Regression mới `test_uncapped_weights_cannot_silently_bypass_requested_head_cap` tạo actor uncapped với bias lớn, xác nhận bound vượt 2.5, nạp sang destination cap 2.5 bằng cả `native_weights` và `actor_snapshot`, yêu cầu `ValueError` chứa tên trường cap và so toàn bộ state tensor trước/sau.

**Bằng chứng root — E, reviewer chưa chạy lại:** log 64 có hai test thất bại vì không raise `ValueError`; log 65 có 41 test đạt. Chi tiết hash/receipt ở mục 6.

**Giới hạn giữ nguyên — RO:** actor snapshot lịch sử không có `_actor_contract` vẫn đi đường tương thích tensor-only. Code phát warning và đặt `_last_actor_snapshot_contract_verified=False`. Do thiếu metadata, không thể khẳng định các file đó đã được kiểm semantic head cap, geometry hoặc feature normalization. Đây là đường tương thích công khai còn tồn tại; không được mô tả bản vá này là bảo đảm semantic contract cho mọi file actor cũ. Native checkpoint có config và snapshot mới có contract là phạm vi đã kiểm chứng của hai regression.

## 4. FOV: lỗi validator production và lỗi fixture là hai nguyên nhân riêng

### 4.1 Validator từ chối dữ liệu hợp lệ do World phát — đã sửa trong scope

**Bằng chứng source — RO, chưa chạy lại:** kernel `_peer_fov_v333` trong `gpu/zhang_peer_fov_v333.py` phát `(distance/map, rx/map, ry/map)` khi peer và self còn pin, peer nằm trong bán kính. Ở nhánh còn lại, kernel ghi **đúng ba số 1.0**. V336 dùng producer cùng nghĩa với bán kính động từ World. Đây là bằng chứng từ nhánh code thực thi, không chỉ từ chú thích hoặc claim trong report.

Strict validator cũ tại `learners/actor_adapter.py`, nhánh `mode == 'zhang_obstacle_peer65'`, áp dụng giới hạn bán kính cho mọi triple nên từ chối `(1,1,1)` khi bán kính nhỏ hơn map. Log 62 cho thấy đường held-out V336 nhận sentinel đó rồi raise `ValueError`. Đây là lỗi code hiện hành của consumer, không phải test nên xóa vì “obsolete”.

**Bản vá — RO, chưa chạy lại:** cả NumPy và Torch strict path reshape thành 5×3, yêu cầu finite, rồi nhận một trong hai dạng:

1. triple **exactly** `(1,1,1)`;
2. triple quan sát được theo range hiện hành: khoảng cách không âm và không vượt `radius_norm`, hai tọa độ tương đối có trị tuyệt đối không vượt `radius_norm`.

Bản vá không mở toàn bộ các triple chứa một số 1, không đổi bán kính và không thêm thông tin peer ngoài FOV. Test mới bao phủ hai backend, giữ nguyên sentinel qua actor encoding, và từ chối partial sentinel, khoảng cách/offset vượt biên, giá trị không hữu hạn, khoảng cách âm.

**Giới hạn — RO:** điều kiện `strict_host_checks=False` của Torch vẫn bỏ qua numeric host checks theo đường thiết kế sẵn. CPU regression không chứng minh kiểm tra giá trị hoặc zero-sync trên CUDA vật lý. Validator hiện tại kiểm các range đã định nghĩa, không phải một phép chứng minh mọi quan hệ hình học của một triple tùy ý.

### 4.2 Fixture thiếu `counter_rng` — đã sửa fixture, không đổi sensing kernel

**RO, chưa chạy lại:** `tests/test_v336_alt100_dynamic_fov_cpu.py` gọi `_sense_visible_radius_v267` thiếu đối số cuối. Signature hiện hành của kernel có `counter_rng: int`; log 62 ghi passed 18 nhưng required 19. Test nay truyền `int(w.params.scene_v240)` ở vị trí cuối như contract hiện hành.

Phân loại đúng là sửa fixture kernel invocation. Không được dùng lỗi arity này để kết luận production sensing kernel sai. Cập nhật oracle padding sang sentinel 1 phù hợp producer; oracle bán kính 100m so với 50m cũ vẫn được giữ.

**Bằng chứng root — E, chưa chạy lại:** log 62 tổng cộng 2 failed, 37 passed, 1 skipped; log 63 sau hai sửa đúng phạm vi và thêm sentinel regressions đạt 55 passed, 1 skipped. Một skip vẫn là skip; không chuyển thành PASS hoặc bằng chứng phần cứng.

## 5. Real CPU World resume và replay byte comparison

### 5.1 Lỗi harness 58 được giữ đúng nghĩa

**E:** log 58 kết thúc ở `FileNotFoundError` với tên `fast_matd3_simbav2_seed44_full_session.pt`. File thực tế có phần `E2_T8_cpu` trong tên. Vì chưa mở được checkpoint dự kiến, đây là lỗi harness của phép kiểm, không phải một bằng chứng production resume sai. Receipt 58 có exit 1 và được giữ lại.

`real_world_resume.py` hiện dùng tên `fast_matd3_simbav2_seed44_E2_T8_cpu_full_session.pt`. Bản sửa tên file là cần thiết để phép kiểm đi tới đường resume thật; không được loại log thất bại cũ khỏi evidence.

### 5.2 Lượt 59 so sáu field, không tự động bao phủ replay

**RO + E, reviewer chưa chạy lại:** harness chạy Fast stable trên CPU World và CPU learner, 2 môi trường, seed 44, replay 8 steps/env, boundary capacity 32, batch 8, horizon 5, UTD 1, critic warmup override 4. So 14 bước liên tục với 7 bước rồi resume tới 14. Cả hai kết thúc ở 11 learner updates, đã đi qua critic warmup.

Report 59 ghi PASS cho đúng sáu field: `agent_state`, `obs`, `env_state`, `rng_states`, `step`, `total_updates`. Hàm so ở harness này dùng equality tensor/array và đệ quy. Không được nâng nội dung report 59 một mình thành “toàn bộ checkpoint byte-identical”, hoặc nói rằng report 59 đã so mọi replay buffer.

### 5.3 Lượt 71 bổ sung so byte trên trạng thái có nghĩa của cùng checkpoint

**RO + E, chưa chạy lại:** `verify_resume_state.py` chỉ mở hai file đã có, không sampling và không training. `identical()` kiểm cùng kiểu, dtype và shape; tensor/array so byte; Python float so byte IEEE qua `struct.pack`; dict/list/tuple được đi đệ quy. So sánh này mạnh hơn chỉ so giá trị tensor trong harness ban đầu.

Phạm vi được report 71 ghi rõ:

| Nhóm | Phần đã so trong fixture này |
| --- | --- |
| Session state | Tám field: sáu field ở 59, thêm `last_eval` và `best_eval_return` |
| Replay metadata | `schema`, `dims`, `t_ptr`, `total_steps`, cùng tập tên tensor |
| Primary ring | Toàn bộ 8 hàng đã ghi của `obs`, action liên tục/rời rạc, reward, terminated, truncated, boundary ID; privileged nếu schema có |
| Boundary payload | 4 hàng đã ghi của next obs; next privileged nếu schema có |
| Phần còn lại | So toàn tensor: pending next, con trỏ/counter, sink index constants, statistics counters và các tensor không thuộc payload loại trừ |
| Không so | Dung lượng payload chưa ghi và các sink row không mang transition có nghĩa |

Cách chọn vùng so phù hợp schema hiện tại: primary buffer có trục đầu là bước ring và cần `min(total_steps,T)`; boundary payload dùng `min(boundary_ptr,F)`; các ô sink nằm ngoài capacity dữ liệu. `torch.empty` của vùng chưa ghi không phải state có nghĩa để kết luận resume lệch. Ngược lại, con trỏ, pending next và counters có thể ảnh hưởng lần cập nhật sau đã được so, không bị bỏ cùng unused payload.

Report 71 ghi PASS cho các vùng nêu trên. Hai container `.pt` có SHA256 khác nhau:

- Continuous: `d6033ed130fdd73207566ea8b116f59b3cc00b7a1e52c44ad5c5c4076a7306df`.
- Resumed: `be8079c66cbe7dfe6bb9c48d6641d4a6f05132d9f3298d203088db15be072c77`.

Không có mâu thuẫn: kiểm so byte của **trạng thái có nghĩa được liệt kê**, không phải byte của toàn container serialization và vùng trống. Đây cũng không phải một phép kiểm mọi trạng thái tương lai, mọi seed hoặc mọi hardware.

### 5.4 Source của phép resume và source của post-check phải tách

Receipt 59 dùng source hash `b204...d9aa`, trước sửa cuối ở head-cap contract và FOV validator. Receipt 71 dùng helper so byte mới nhưng **đọc lại checkpoint sinh bởi lượt 59**, không huấn luyện lại bằng source mới. Các bản vá cuối có regression riêng ở 63 và 65. Vì vậy kết luận trung thực là: phiên CPU cụ thể của source tại lượt 59 resume đúng trên các trường được 59/71 so; source cuối được review và kiểm regression riêng. Không gắn nhãn “đã chạy lại full-session resume trên source cuối” khi chưa có receipt tương ứng.

## 6. Evidence đã đọc trực tiếp

Evidence trên CPU Sandbox ở `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/`. Python thực thi do root dùng là `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python`; cwd source là thư mục `source/` cùng workspace Sandbox. Mỗi stem trong bảng có log và `_RECEIPT.json`; 59/71 còn có report JSON được chỉ rõ.

| Stem | Kết quả được log/report ghi | Receipt exit | Phạm vi được phép kết luận |
| --- | --- | --- | --- |
| `58_REAL_CPU_WORLD_FULL_RESUME` | FileNotFoundError, tên checkpoint sai | 1 | Harness failed; chưa chứng minh lỗi resume |
| `59_REAL_CPU_WORLD_FULL_RESUME` | Report PASS sáu field; 14 so với 7 + resume | 0 | Phiên CPU nhỏ cụ thể; không tự bao gồm replay |
| `62_FOV_CONTRACT_REGRESSION` | 2 failed, 37 passed, 1 skipped | 1 | Validator sentinel và fixture arity tái hiện lỗi |
| `63_FOV_VALIDATOR_GREEN` | 55 passed, 1 skipped | 0 | Sentinel/fixture và nhóm regression FOV trong argv |
| `64_WEIGHT_ONLY_CAP_CONTRACT_RED` | 2 failed, 26 deselected | 1 | Hai đường cap mismatch không reject trước sửa |
| `65_WEIGHT_ONLY_CAP_CONTRACT_GREEN` | 41 passed | 0 | Checkpoint + antisaturation regression trong argv |
| `71_REAL_RESUME_REPLAY_BYTE_VERIFICATION` | `71_REAL_RESUME_REPLAY_BYTE_REPORT.json`: PASS tám field và replay có nghĩa | 0 | So checkpoint đã có, không chạy thêm training |

Tất cả receipt được liệt kê đều ghi COMPLETED và không timeout. “COMPLETED” chỉ nói runner kết thúc; các exit 1 vẫn là thất bại. Các kết quả này không được cộng thành số testcase duy nhất toàn repo vì có nhóm chồng lặp.

### Định danh receipt

| Lượt | `source_hash` | `log_sha256` |
| --- | --- | --- |
| 58 | `adbf35ba5b3074867c9841364de2b224259486a0f1d9d2f52c62325977971aec` | `5148b4a45af665666212d7e3fb30815187de8a25869ddbdd71c8ff655b289067` |
| 59 | `b204022abd075414dedd241eef1663c35ffafa715aa06e887c61145e60f3d9aa` | `59cd49dc045bbc484511841018c9678a91ea32955564bd5a754d6bff683ddb57` |
| 62 | `7a37d06427cb7b880fad29d2f86baa4f068559ad9bf263f8a7ec676ae592a4dd` | `df01a5b3ee4f27c439c8ff4425ce8b1e956017f90235d73f8b6684fc04381e1c` |
| 63 | `22f51c48c230d975b1af035e6284152fc4b0f27ffd6089d9cc3d71f9d3bb6d2b` | `83f343855ff7f58006037f0065be2f63ba21fc8a7f8c57b39770d48527d561dc` |
| 64 | `1dee1bf0b3ff8bbb5596b0b9a6b6a8e5c8456d56aae76685ebdf32c791c6a0f4` | `89e1bf86291808df4f9411c0918df35c3349caa160a6d862bd6fd4e6d41b633c` |
| 65 | `fe314a2694c236f3ed3e1aea702d7b693a905a0835d8a5aba65de880ffc36001` | `724eb7bbc8f7d1cdf497e1c3a217b45e02ca2a0efd1d53124e25d5dbaf2d4717` |
| 71 | `444873492b61c86c25c59e24199bad873cb613a756878d99a6420a93731366a8` | `fbeba71796d5646bc1e12b1589bba1d4193ec64ca322f6df05edec805ad98fc7` |

### Lệnh tái lập theo receipt, reviewer không thực thi

Đặt working directory là root source, dùng Python isolated CPU nói trên. Đây là bản rút gọn của argv lưu đầy đủ trong receipt; khi chạy lại phải chọn output mới để giữ evidence cũ.

```bash
python -m pytest -q tests/test_v399_revision_checkpoints.py -k uncapped
python -m pytest -q tests/test_v399_revision_checkpoints.py tests/test_v399_revision_antisaturation.py
python -m pytest -q tests/test_v399_revision_peer_sentinel.py tests/test_v285_zhang_building_fov.py tests/test_v333_zhang_peer65_vmax40_amax5_cpu.py tests/test_v336_alt100_dynamic_fov_cpu.py tests/test_v394_domain5_fixes_p1p2.py
python -m audit.v399_revision.real_world_resume NEW_OUTPUT_DIRECTORY
python -m audit.v399_revision.verify_resume_state CONTINUOUS_CHECKPOINT RESUMED_CHECKPOINT NEW_REPORT_JSON
```

Lệnh đầu trên source đã sửa phải GREEN; tái hiện RED cần đúng source/hash trước bản vá ở receipt 64, không chỉ chạy lại source cuối. Tương tự với RED FOV 62. Không ghi đè báo cáo 71: helper mở report bằng mode `x`.

## 7. Những finding khác đã được review trong scope liên quan

Mục này ghi lại đánh giá RO/H trong các lượt trước; **reviewer không chạy lại** và không cấp thêm một chữ ký thực nghiệm độc lập cho các kết quả root đã báo.

| Phần | Finding/điều kiện đã được xử lý trong code được đọc | Giới hạn |
| --- | --- | --- |
| Native checkpoint bốn learner | Native load kiểm resolved config trước mutation; full resume kiểm các field ảnh hưởng tiếp tục training, weights-only kiểm model/inference fields. V398 migration dùng các nghĩa cũ đóng băng thay vì suy ra từ preset mới. | Không suy rộng sang file thiếu/hỏng metadata tùy ý; native learner checkpoint không chứa toàn bộ World/replay/RNG. |
| Actor snapshot | Metadata mô tả learner class, architecture, normalization và action semantics; normalizer state bắt buộc khi dùng obs normalization. Head cap được bổ sung ở sửa cuối mục 3. | Legacy tensor-only path có warning và chưa được semantic-verified. |
| SAC alpha state | `BranchlessMaskedAdamFP32` là submodule; các trạng thái alpha/optimizer của nó nằm trong model state theo thiết kế. | Không báo lỗi “thiếu alpha optimizer” chỉ vì không có một key optimizer cấp ngoài riêng. |
| `num_envs` khi native load | Cho phép resize các buffer per-env phù hợp theo đường hỗ trợ sẵn; `num_envs` là ngoại lệ có chủ đích của native contract. | Không đồng nghĩa full-session checkpoint chấp nhận tùy ý thay layout World/replay. |
| Preset/CLI/manifest | `None` biểu diễn chưa chỉ định, explicit 0/False được giữ làm override; kiểm preset hợp lệ theo algo; manifest ghi config đã resolve và input yêu cầu. | So benchmark preset phải xem toàn bộ field đã resolve; tên preset không cô lập một can thiệp duy nhất. |
| CPU World/device bridge | Bridge chuyển đầy đủ tuple reset/step, info và terminal obs; việc nhận diện Warp World được giữ cho nhánh metric thực. | Chưa có xác minh CPU World + CUDA learner hay CUDA World vật lý bởi reviewer. |
| V398 trial adapter | Normalization native tôn trọng cfg, tránh normalize thêm khi trial đã xử lý; telemetry dùng actor protocol; manual warmup xử lý pending critic mask. | Trial tiếp tục bị chặn khỏi production checkpoint; không coi trial state là checkpoint native được hỗ trợ. |
| Flash independent critics | Clip twin critic theo từng agent với thứ tự ensemble Q1 agents rồi Q2 agents, không một norm chung kéo chéo các agent độc lập. | Đánh giá code cùng vấn đề đã được giao; không có job test mới của reviewer. |
| Antisaturation diagnostics | Có cờ count/measured cho giai đoạn chưa đo; mask kênh RF cố định; tên component-tanh proxy làm rõ phạm vi derivative. | Không đại diện Jacobian đầy đủ của radial action transform, mọi sample policy hoặc chất lượng nhiệm vụ. |

Các lỗi network/fixture lịch sử đã được review ở các lượt khác không được ký lại qua báo cáo này. Bản đọc 51 behavior identities riêng nằm tại `/workspace/scratch/8217c5b4c312/audit_tools/REVIEW_51_BEHAVIOR_FAILURES_V399R1.md`; nó ghi phân biệt supersession có bằng chứng, fixture lỗi và bug candidate. Không dùng số lượng trong báo cáo đó để thay trạng thái của full suite cuối.

## 8. Điều còn mở và giới hạn phát biểu

1. **Không có blocker code mới đủ bằng chứng trong ba sửa cuối được review.** Đây là kết luận RO trong scope, không phải bảo đảm absence of bugs toàn repository. Các regression hiện có có oracle phù hợp với nguyên nhân đã nêu; không thấy việc bỏ oracle để lấy PASS ở những file cuối được giao.
2. **Legacy actor snapshot chưa có semantic contract vẫn còn là giới hạn thực.** Chỉ tensor compatibility được kiểm và warning được phát. Bất cứ kết luận “mọi actor load đều bảo đảm cap/geometry” đều vượt quá code hiện tại.
3. **Phép resume thật hiện được đọc có một cấu hình CPU, một seed, phiên ngắn và source tại lượt 59.** Post-check 71 mở rộng phạm vi state được đối chiếu, không biến nó thành multi-seed, CUDA determinism hoặc resume mới trên source cuối.
4. **Full CUDA World chưa được chứng minh bằng báo cáo này.** CPU unit tests, learner CPU, device bridge đọc đúng và cờ deterministic không thay cho smoke trên GPU vật lý. Nguyên nhân cùng-seed GPU online lịch sử không được kết luận dứt điểm chỉ từ các phép CPU này.
5. **Stress saturation phải giữ đúng dataset và lịch update.** Lượt stress được root thực hiện dùng replay V398 hash `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`, không phải dataset V399 mới trong claim gốc. Warmup/policy delay khiến cùng 300 critic updates có số actor updates khác nhau giữa preset. Hai repeat cùng seed và hash learner state không chứng minh mọi World trajectory hoặc mission convergence. Không làm tròn một sat99 khác 0 thành 0.
6. **Full inventory và các failure lịch sử là một bằng chứng riêng.** Không thể suy ra toàn bộ 264 failure elements/259 identities cũ đều là obsolete hoặc đã sửa từ các nhóm selected tests ở mục 6. Kết luận cuối phải dựa log full inventory và từng phân loại của root.

## 9. Ghi nhận hoàn tất review

Đã hoàn tất đọc mã và đối chiếu evidence trong phạm vi được giao. Các finding cuối về cap mismatch, FOV sentinel và thiếu phạm vi replay comparison đã có cách xử lý phù hợp cùng bằng chứng root được ghi rõ bên trên. Không có test/training nào do reviewer thực thi trong lượt review này. Không có source/test nào do reviewer sửa. Không cấp nhãn toàn repo PASS hoặc nhãn hai verifier chạy độc lập.
