# Báo cáo kiểm chứng và sửa tiếp V399R1 — CPU Sandbox

Ngày lập: 12-12-2026. Phạm vi thực thi: máy Sandbox của người dùng, CPU; các lệnh thử chạy tuần tự. Bản này là báo cáo mới sau kiểm chứng, không phải chữ ký thay thế cho các báo cáo V399 gốc.

## 1. Kết luận và danh tính source

**V399 có những sửa đổi đúng, nhưng kết luận “chỉ còn hai lỗi code, tất cả đã sạch” không được bằng chứng mới xác nhận.** Đã tái hiện và sửa thêm các lỗi ở phân biệt one-hop/DSDV, clipping critic độc lập, cấu hình preset/CLI, checkpoint, tương thích trial, HELLO, AoI và validator FoV. Các ca chỉ sai fixture/oracle được ghi riêng; không tính việc sửa test là cải thiện thuật toán UAV.

**Gate toàn repository cuối, lượt 89: vẫn FAIL.** Dòng tổng kết pytest ghi **179 failed, 3.821 passed, 255 skipped, 8 warnings và 266 subtests passed**. Phân tích JUnit tách được **174 testcase identities còn lỗi, chứa 179 failure elements**. JUnit có 4.247 testcase elements: 3.818 PASS, 255 SKIP và 174 FAIL. Số PASS của CLI và JUnit khác cách biểu diễn subtests; không cộng hoặc hoán đổi hai hệ đếm này.

So với 259 testcase từng lỗi ở V397, **86 hiện PASS, 173 còn FAIL**. So với 264 testcase lỗi ở lượt toàn repo đầu tiên của lần kiểm chứng này (lượt 20), **91 hiện PASS, 173 còn FAIL**. Lượt cuối phát sinh thêm một identity lỗi attestation: test full-flow đã thay đổi nên chứng nhận hash cũ không còn khớp. Không chỉnh hash attestation để che sai khác này.

Receipt và log quyết định: `evidence/89_FINAL_FULL_REPOSITORY_CPU_INVENTORY_RECEIPT.json`, `evidence/89_FINAL_FULL_REPOSITORY_CPU_INVENTORY.log`; bảng phân tích ở `evidence/89_INVENTORY_ANALYSIS/` và matrix cuối ở `evidence/FINAL_FAILURE_MATRIX_V2/`. Lượt 89 kết thúc exit code 1, không timeout. Source hash trong phạm vi runner v3: `38934372f919cabf428ef255ab2dda61747749dfdf527f29a6325a9950dc8448`; SHA256 log: `3e1286208a26bb57209c31a3bdf7d6125c536bc8cfd3dba06dba3ea6446d6118`.

Kết quả CPU hỗ trợ các sửa cụ thể dưới đây. **Chưa có full CUDA World smoke, chưa xác định chắc nguyên nhân lệch online cùng seed trên GPU, chưa chứng minh cải thiện chất lượng nhiệm vụ UAV hoặc hội tụ.**

Các đầu vào bất biến:

| Đầu vào | SHA-256 | Vai trò |
|---|---|---|
| V398_NEW_CHAT_FULL_CODE_AND_LOGS_20261212.zip | ced6d512f6eb1c1fe3dcf62fce836281a5febe600badff24092de3b65976f188 | Gói bàn giao ngoài; đã đọc prompt, runbook, state, start-here và các báo cáo được yêu cầu. |
| V398_MATD3_METHOD_TRIALS_FULL_SOURCE_20261212.zip | 2a26e1317cf23917736912a0357e1ddfdac1a62ba47a34890c6235122fb3bf05 | Full source nằm trong gói ngoài; hash khớp đúng giá trị người dùng cung cấp. |
| V399_MATD3_ANTISAT_Q1_BASELINES_AND_ALL_FIXES_20261212.zip | c03b1ad300057516ffc624ebee4551282faf3cf013230a5e3de29302e23d17e0 | Patch 22 tệp, gồm 11 báo cáo; tự nó không phải full source. |
| REAL_REPLAY_512_V398.npz | 7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d | Replay thực đã lưu của V398 dùng cho phép thử độc lập mới. |

Cây làm việc mới: `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/source`. ZIP gốc, `baseline_v398` và evidence lịch sử được giữ. Source trong ZIP kết quả là cây đầy đủ đã ghép V399 và sửa tiếp, không yêu cầu giải nén đè lên cây lịch sử. `RELEASE_METADATA.json` gốc vẫn mô tả V398; metadata sửa tiếp được đặt ở `REVISION_METADATA_V399R1.json` tại gốc gói kết quả.

36 lượt learner V397 và 47 lượt V398 là bằng chứng lịch sử, không được đổi nhãn thành lượt chạy mới. P2 probe/launcher của release V398 vẫn là việc đã đóng trong phạm vi CPU unit test; không đồng nhất với CUDA World smoke. Trial V398 vẫn không được phép ghi/đọc production checkpoint thông thường.

## 2. Cách làm và môi trường

Mỗi vấn đề đi theo thứ tự đọc code/spec → tái hiện → sửa có phạm vi → chạy lại regression. Các lượt training và test không chạy đồng thời. Reviewer phụ chỉ đọc source/evidence của cùng vấn đề; reviewer không chạy một bộ thử độc lập. Vì vậy báo cáo này không tuyên bố có hai verifier thực thi cùng ký PASS toàn repository.

Môi trường riêng: Python 3.12.3, Torch 2.7.1+cpu, Warp 1.18.0+cu12, NumPy 2.2.6, pytest 9.2.0; 8 CPU logic, không có CUDA device. Torch là bản CPU; hậu tố cu12 của wheel Warp không có nghĩa World đã chạy GPU. Đã cài profile `requirements/cpu.txt`, các extras đã pin và bổ sung `requirements/cpu-audit-extras.txt` cho dependency kiểm toán toàn bộ suite. `pip check` cuối đạt; exact freeze nằm trong evidence 72.

Môi trường cũ tại `/home/aduy/Documents/NCKH/uav_network/.venv` và môi trường global không bị sửa. Conflict trong `validation/CURRENT_CPU_PIP_CHECK.log` của bàn giao cũ vẫn là dữ kiện lịch sử; môi trường mới sạch không đồng nghĩa conflict cũ đã được khắc phục.

Mỗi lượt có log, argv, thời gian, mã thoát, seed/environment overrides, manifest các source được runner theo dõi và hash. Runner v1/v2/v3 đều giữ lại. `source_hash` của mỗi receipt có phạm vi đúng như `source_manifest_patterns`, không phải hash toàn ZIP. Manifest toàn gói và toàn code được tạo riêng lúc bàn giao. Các tên lượt có chữ GREEN nhưng thực tế exit code khác 0 vẫn được ghi là thất bại; tên file không phải kết luận.

## 3. Kiểm từng cách sửa S2 của V399

| Mục | Phát hiện và nguyên nhân | Sửa tiếp / giữ lại | Bằng chứng chạy |
|---|---|---|---|
| S2-01 one-hop | V398 thật sự relay ngoài ý muốn. V399 dùng suy luận từ visited mask; một vòng DSDV hợp lệ có thể tạo cùng mask và bị nhận nhầm one-hop. | Thêm cờ packet bit31 rõ nghĩa; producer V365 đặt cờ, receiver đọc cờ. Không thêm field vào SimDimsV67; giữ DSDV mode2. | 03: RED;04: cách V399 qua ca cũ;05: phản ví dụ DSDV FAIL;06: 29 PASS gồm TTL/custody/PID và one-hop. |
| S2-02 frozen backoff | Nhánh legacy route_mode khác2 mất trạng thái owner đã frozen. | Giữ cách sửa của V399; nhánh DSDV mode2 không đổi. | 07:2 FAIL,4 PASS;08:6 PASS,4 deselected. |
| S2-03 critic độc lập | Denominator theo agent của V399 đúng, nhưng Flash vẫn clip norm chung trên cả ensemble 2N. Gradient của agent này làm thay scale agent khác. | Ghép Q1/Q2 cùng agent thành một ngân sách norm, clip riêng từng agent; shared critic giữ đường cũ. | 09:4 FAIL V398;10:7 PASS,1 FAIL V399;11:8 PASS. Oracle kiểm raw gradients và cả clipping bật/tắt, không chỉ loss cuối. |
| S2-04 delayed target mask | Cần nhớ activity của critic qua nhiều step trước policy_delay; chỉ nhìn batch hiện tại có thể bỏ EMA hợp lệ. | Giữ `_pending_critic_mask` của V399; kiểm trạng thái active trước đó rồi inactive ở bước delayed. | 12:4 FAIL V398;13:13 PASS trong learner suite. |
| S2-05 đọc observation CPU | Có thể bỏ lần đọc reset obs khi chưa env nào done. | Giữ logic V399, thêm kiểm CPU World thật: no-done đọc1 lần; done đọc2 và trả reset obs mới. | 14:1 FAIL V398;15:1 PASS V399. Không lấy tỷ lệ bỏ `_read_obs` làm speedup end-to-end hay bằng chứng zero-sync CUDA. |
| S2-06 pytest/import | `pythonpath` trong pytest không truyền nguyên trạng sang subprocess chạy script trực tiếp. Toàn suite còn thiếu dependency. | Bootstrap repo root cho fast entrypoint; profile extras CPU riêng, bổ sung psutil. | 16:collection có10 errors;19/72:pip check PASS;35:2 PASS với PYTHONPATH bị gỡ. |

Các lỗi đã tái hiện mới đủ để bác bỏ khẳng định rằng toàn bộ 261 failure elements còn lại chỉ là test cũ hoặc phần cứng. Nhãn phân loại trong V397 là quan sát ban đầu, không phải bằng chứng đã đóng lỗi.

## 4. Các lỗi code và interface sửa thêm

### 4.1. HELLO Neighbor82 dùng sai mốc thời gian

Cache trước sửa ghi TX-start dù contract D4-11 yêu cầu thời điểm nhận thành công. Với TX80, RX100, cache có thể hết hạn sớm20 đơn vị, trong khi route tương ứng vẫn sống. Sửa `routing_v312.py` dùng `s.now[e]` tại successful receive; không đổi pose lấy từ HELLO và không refresh gói bị từ chối/duplicate. Regression kiểm cửa sổ giữa hai deadline, boundary hết hạn và không hồi sinh direct cache từ route nhiều hop. Evidence21 RED;22 còn vướng Git prerequisite;31 đạt21 PASS,2 deselected sau phục hồi upstream thật.

### 4.2. CPU reference AoI không khớp contract confirmation của Warp

Freshest cell generation/RX pair và cặp packet làm cập nhật novelty là hai trạng thái khác nhau. CPU trước sửa dùng freshest pair để tính first-confirmation reward, còn Warp D2-12 dùng novel trigger pair. Thêm `gcs_trigger_gen_s`, reset đúng lifecycle và dùng trigger-generation với last-novel-RX trong `environment/transition.py`. Freshest pair vẫn được giữ để tính mapwide AoI; không thay ABI Warp. Evidence51:4 FAIL;54:51 PASS,11 deselected sau khi tách thêm một oracle route-fraction cũ.

Giới hạn: “trigger” trong implementation hiện hành là novel entry cuối cùng trước bước tính reward. Tình huống nhiều novel packet cùng cửa sổ có thể khác cách diễn giải “packet đầu tiên vượt threshold”; chưa tuyên bố giải quyết mọi cách diễn giải khoa học của C3.

### 4.3. Validator FoV từ chối output hợp lệ của sensor

Sensor D5-05 dùng `(1,1,1)` cho peer ngoài FoV; strict actor validator vẫn ép mọi triple nằm trong radius_norm. Do đó held-out V336 crash ngay khi có peer invisible. Sửa `actor_adapter.py`: chấp nhận exact sentinel hoặc triple hữu hạn trong FoV, với NumPy và Torch; vẫn từ chối sentinel thiếu thành phần, NaN/Inf và tọa độ vượt FoV. Evidence62:2 FAIL (một validator, một fixture ABI);63:55 PASS,1 SKIP gồm held-out thật và16 ca sentinel/invalid.

### 4.4. Preset / CLI không phân biệt bỏ trống với explicit0/False

Cách chữa build_agent trong V399 tránh default0 ghi đè preset, nhưng lại làm người dùng không tắt được một số stabilizer bằng explicit0. Fast config còn tự thay giá trị explicit vì xem nó như default. Sửa các lựa chọn cần phân biệt thành Optional/None; preset chỉ điền khi không có giá trị; BooleanOptionalAction hỗ trợ `--no-use-layer-norm`. Truyền nguyên ý nghĩa qua train, eval worker, dual-seed launcher và lưu requested/resolved config trong manifest.

Chỉ cho phép các tổ hợp có nghĩa: MATD3/MASAC với vanilla hoặc q1_layernorm; Fast với vanilla hoặc v399_stable; Flash với vanilla. Alias Fast q1_layernorm bị từ chối có hướng dẫn chuyển sang vanilla + explicit head bound, không âm thầm đổi sang stable và thêm warmup/small-init. Evidence42:15 FAIL;43:60 PASS, gồm31 runner tests và14 test V399 gốc.

### 4.5. Lệnh CPU World + CUDA learner của V399 chưa có interface tương ứng

Lệnh trong README dùng `--world-device` và `--learner-device`, nhưng parser/code V399 chưa thực hiện đúng sự tách này. Thêm alias learner-device và `WorldDeviceBridge`; World được tạo trên world device, action/observation/reward/terminal info được chuyển rõ ràng qua bridge. Checkpoint xác nhận đúng hai thiết bị; metric nhận diện World thật qua wrapper.

Evidence44:3 FAIL;45:4 PASS gồm CLI CPU thật, terminal observation, full checkpoint và manifest. Chỉ đường CPU→CPU đã chạy. CPU↔CUDA sẽ có truyền dữ liệu và đồng bộ; không gọi mixed-device bridge là zero-sync. Chưa đo throughput trên Clore/T4 và chưa xác nhận full CUDA World.

### 4.6. Checkpoint cần kiểm cả ngữ nghĩa, không chỉ shape

Thêm module `checkpoint_contract_fp32.py`: snapshot actor mang class/resolved inference config và bắt buộc observation-normalizer state khi dùng norm. Native/full checkpoint kiểm resolved config trước khi nạp model/optimizer. Migration bù các field V399 theo đúng nghĩa V398 và giữ hai optional key MATD3 mà loader cũ đã quy định: actor_feature_norm=False, pre_tanh_l2_weight=0. Không lấy default của preset mới để diễn giải checkpoint cũ. Trial audit bị chặn ghi/đọc production full session. Alpha optimizer moment/state vốn đã nằm trong model buffers; không báo sai rằng đã sửa một lỗi mất alpha không tồn tại.

Evidence37:12 FAIL,8 PASS sau khi sửa lỗi harness RNG ở36;38:20 PASS;39 tạo checkpoint native thực từ V398 bất biến;40 cả 4 tải đúng inference;41:30 PASS. Kiểm này không khẳng định trajectory huấn luyện xuyên version bằng nhau.

Review tiếp phát hiện native weight-only và actor-snapshot có thể nạp weights không cap vào actor đang bật cap. Evidence64 tái hiện2 FAIL. Đưa `actor_head_bound_max` vào inference/model contract để từ chối trước mutation;65 đạt41 PASS cùng anti-saturation suite. Legacy actor-only snapshot không có semantic metadata vẫn là đường tương thích tensor có cảnh báo, không có chứng nhận semantic contract. Full inventory73 còn bắt một regression do validator mới quên hai optional default MATD3 đã tồn tại trong loader V398. Đã phục hồi đúng nghĩa False/0, vẫn reject mismatch trước mutation;74:66 PASS gồm V396, checkpoint và trial suites.

Full-session resume trên CPU World thật:14 bước liền so với7 bước + khôi phục tới 14, seed 44,2 env,horizon5,replay8,batch8,UTD1,warmup critic4; có 11 critic updates và actor updates sau warmup. Evidence59 so exact-value state PASS;71 kiểm byte-level thêm replay đã ghi PASS. So model/optimizer/normalizer, obs, toàn env_state, RNG, counters, eval state, tất cả8 primary ring rows,4 boundary rows đã ghi, pending-next và telemetry. Không so payload chưa ghi/sink rows không có nghĩa. Đã chạy lại cùng protocol trên source cuối ở86, rồi kiểm byte-level ở87, cả hai PASS; source_hash theo phạm vi runner là 38934372f919cabf428ef255ab2dda61747749dfdf527f29a6325a9950dc8448. Đây là kiểm bounded resume một cấu hình CPU; không phải bằng chứng convergence hay tất định GPU.

### 4.7. Trial adapter V398 bị production code mới phá vỡ

Production V399 giả định actor có `.mlp` hoặc `.cont_head_bound_norm`; wrapper trial cũ không có các thuộc tính này. Normalization còn có đường áp dụng lặp. Sửa protocol adapter, tôn trọng cờ native norm và tiêu thụ/clear pending critic activity khi warmup kết thúc. Evidence32:6 FAIL,13 PASS;33:20 PASS gồm so trajectory native/trial. Trial vẫn không trở thành production checkpoint format.

### 4.8. Telemetry có thể báo 0 dù actor chưa được cập nhật

Thêm `actor_diagnostics_count` và `actor_diagnostics_measured`; count0 nghĩa chưa đo, không phải policy không bão hòa. Loại agent chết/transition invalid và fixed RF axes khỏi mẫu đo. `actor_component_tanh_grad_mean` gọi rõ đạo hàm tanh từng thành phần; không đại diện toàn Jacobian thực thi sau radial XY projection. Evidence47:4 FAIL,9 PASS;48:37 PASS. Bản probe đầu46 có thêm một lỗi truy cập field trong harness; đã giữ bản cũ và log. Inventory73 bắt test 400 bước cũ áp dụng gradient oracle cả ở bước critic-only. Sửa test dùng measured/count, yêu cầu đúng 200 actor measurements với policy_delay2 và vẫn kiểm trực tiếp max|z| cuối;75:27 PASS. Không đếm placeholder0 thành bằng chứng không bão hòa.

## 5. Các sửa fixture/oracle, không đổi production semantics

| Nhóm | Nguyên nhân thực | Sửa kiểm thử và evidence |
|---|---|---|
| CCA V323/V324 | Fixture không gán q_dst; channel selector bỏ packet không hợp lệ và về channel1. Không phải bằng chứng tx_power=0. | Gán destination hợp lệ, giữ oracle upstream và128 ca randomized.23 RED;24:10 PASS. |
| Late RX V329 | Gọi FINISH trên frame chưa có tích phân desired-signal exposure theo V384. | Helper mới dựng exposure/airtime; giữ probe V328 lịch sử làm negative control.25 RED;26:11 PASS. |
| Custody V72 | Vector 32 gán vào q_expiry row 96 có sidecars. Assertion custody chưa chạy. | Chỉ điền expiry slice, giữ retry/custody/drop oracle.27 RED;28:5 PASS. |
| DATA power V343 | So toàn obs của 0.1 W và 0.5 W; cả battery và HELLO age được phép khác do MAC timing. | Probe55 ánh xạ feature; cùng-power control exact parity; battery/HELLO age có oracle riêng, energy ledger dùng Kahan widening trước trừ.56:8 PASS. |
| AST ScopedStream V162 | Test chỉ nhận Assign(Call), trong khi constructor nằm trong IfExp đúng ScopedStream. | Kiểm cả hai constructor bên trong with scope.57:3 PASS. Không phải CUDA stream smoke. |
| Lifecycle V246 | Test đóng băng cả telemetry và scratch dù D1-11/D2-10 yêu cầu xóa. | Chỉ cho phép penalty về0/dest về-1 có tên; các trạng thái vật lý khác vẫn exact.60:47 PASS,11 SKIP. |
| Energy reserve | Expected 804.638 bỏ 8 ACK streams×3W và margin1.00001. | Oracle `(804.638+24)*1.00001=828.64628638`; giữ bảo toàn năng lượng, debit thật và endurance checks.61:43 PASS. Không quy sai cho acceleration. |
| FoV | Expected dấu building ngược Eq26; invisible peer còn expected 0. | Observer−object và sentinel1 theo D5-05; giữ boundary/randomized/no-oracle checks.63 đã qua. |
| Route telemetry | Tỷ lệ route tính trên số destination khác chính nó. | Với 4 radio, denominator3; giữ liveness/positive-hop/no-pruning.54 đã qua. |
| Route-priority V85/V86 | Full obs zeros khiến active flag=0 nhưng fixture đòi truyền. | Đặt alive riêng với route validity; thêm dead→SILENT cho NumPy/Torch.66:11 PASS;1 FAIL còn lại là file >500 dòng đã có từ trước. |
| Reward GCS C3 | SILENT local sensing bị expected có cognitive reward ngay. | Yêu cầu0 khi chưa giao về GCS, rồi có reward sau delivery.68:8 PASS. |
| Queue capacity | Expected 128 bị reject dù public contract hiện1..200. | Kiểm1/128/200 hợp lệ,0/201 bị reject; giữ các guard khác.69:1 PASS. |
| Kernel ABI trực tiếp | Fixture disk thiếu battery, sensing thiếu counter_rng, chunk thiếu clear/budget. | Giữ nguyên oracle; truyền đủ input theo active semantics.79:4 PASS,6 SKIP;80:15 PASS;81:2 PASS. Không đổi kernel production. |
| Zhang fixtures V290–V308 | Wrapper V288 cấm legacy r_tp khác0 để không cộng trùng reward; fixture cũ bỏ sót setting. |82 sau explicit r_tp=0:5 PASS,3 FAIL lộ oracle sau guard.83:11 PASS sau bổ sung safety margin reserve;84:7 PASS khi tách Eq28 local bằng legacy switches như V288, giữ C3 production mặc định. Ca V292 đòi displacement2400m vẫn OPEN vì current no-shield branch clamp tại padding hữu hạn[-200,1200], không phải retire ở biên1km. |
| Factory parity | Hai factory default khác once-per-cell có chủ ý. | Kiểm đúng một khác biệt default, rồi so cùng explicit settings và layout.70:6 PASS. |

Git prerequisite của UavNetSim được phục hồi bằng commit thật `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, không tạo metadata giả. Đã so 161 non-pyc blobs:136 đã khớp,25 tệp thiếu được khôi phục. Các bytecode khác/thiếu không được thay làm bằng chứng source. Evidence29 lưu fetch, byte comparison và restoration; một vòng so đầu tiên dừng trước mutation vì gặp pyc mismatch. Các báo cáo cũ ghi33 upstream-metadata failures không được gọi là33 SKIP thực tế. Inventory73 cho thấy18 mục còn fail thực ra do ModuleNotFoundError scripts trong entrypoint generate_v311_uavnetsim_source.py khi không có PYTHONPATH. Thêm repo-root bootstrap riêng cho direct execution, giữ nguyên pin/blob validation và generated constants;78:22 PASS với PYTHONPATH bị gỡ, gồm các World/held-out cases bị chặn trước đó.

## 6. Anti-saturation: kết quả độc lập và giới hạn nhân quả

V399 chỉ gửi patch và báo cáo, không kèm script/dataset/log thô của benchmark mới được nêu. Hai mô tả trong tài liệu còn khác mean/range replay và Warp version. Vì vậy phép thử dưới đây dùng raw replay V398 có hash cố định; không tuyên bố tái lập từng số của bảng V399.

Protocol mới:512 joint transitions=64 bước×8 env,6 UAV,obs90D; CPU strict FP32;300 critic updates,batch128;seed 44;minibatch schedule dùng generator riêng seed100044; algorithm RNG seed3044; mỗi cấu hình lặp 2 lần từ cùng seed. Fit observation stats một lần theo alive mask và return/reward stats theo thứ tự dữ liệu, rồi đóng băng cho offline stress. Native hidden architecture256; không dùng mô hình tiny của unit test. Cấu hình, schedule, traces và native checkpoint hashes đều lưu ở evidence49/50.

| Cấu hình | sat95 (%) | sat99 (%) | max abs(z) | Mean đạo hàm tanh thành phần | Actor updates |
|---|---:|---:|---:|---:|---:|
| Canonical MATD3 — vanilla | 81.624344 | 68.725586 | 8.844617 | 0.079108 | 150 |
| Canonical MATD3 — q1_layernorm | 16.764324 | 0.065104 | 2.694767 | 0.424237 | 100 |
| Fast MATD3 — vanilla | 0.000000 | 0.000000 | 1.220007 | 0.651823 | 150 |
| Fast MATD3 — v399_stable | 0.000000 | 0.000000 | 0.562892 | 0.885299 | 100 |
| Fast MATD3 — stable, cap tắt | 0.000000 | 0.000000 | 0.562892 | 0.885299 | 100 |
| Canonical MASAC — q1_layernorm | 0.000000 | 0.000000 | 0.148128 | 0.998585 | 200 |
| Flash MASAC — deterministic C51 | 0.000000 | 0.000000 | 0.319893 | 0.993526 | 300 |

Nguồn số liệu: `evidence/49_REAL_REPLAY_CPU_300/SUMMARY_CORRECTED.json`; hậu kiểm checkpoint ở lượt 50. Hai lượt cùng seed của từng case đều có learner-state hash giống nhau. Bảng hiển thị một endpoint cho mỗi case; số liệu thô giữ đầy đủ độ chính xác.

Tất cả 7 cấu hình có final learner-state hash giống nhau giữa hai lượt cùng seed; kiểm tra checkpoint50 không phát hiện NaN/Inf trong các floating tensors của model/optimizer/normalizer. Hash này không bao gồm toàn World hay mọi RNG/trajectory của online run.

Các kết luận có thể rút ra:

1. Vanilla MATD3 bão hòa mạnh trên dữ liệu thực đã lưu. Preset Q1 làm giảm mạnh sat99, nhưng không có bảo đảm sat99=0: endpoint mới còn8/12288 thành phần bão hòa. Đây là phản ví dụ cho kết luận phổ quát, không bác bỏ mọi kết quả trên dataset khác.
2. Fast stable có gradient tanh tốt ở phép thử này. Tuy nhiên stable có/không cap cho cùng final learner-state hash, và activation_count=0. Trong300 cập nhật, cap chưa có tác dụng quan sát được; không được gán toàn bộ lợi ích cho cap. Ca adversarial riêng buộc head vượt cận đã xác minh projection thực sự được gọi, bảo vệ dead agent và giữ discrete head trong thao tác projection.
3. Q1/stable warmup khác vanilla: MATD3 vanilla và Fast vanilla có 150 actor updates; Q1 MATD3/Fast stable100; MASAC Q1 có 200; Flash300. Bảng này không phải ablation LayerNorm đơn lẻ hoặc so sánh công bằng theo số actor updates.
4. Với SAC, endpoint dùng Gaussian mean và component tanh proxy; policy có sampling/radial XY thực thi khác. Không xem proxy là full action Jacobian hoặc hiệu quả nhiệm vụ.
5. Không có đánh giá mission return/PDR/coverage held-out đa seed đủ dài để kết luận policy tốt hơn, hội tụ, hay cận head nên trở thành lựa chọn mặc định cho mọi bài toán.

**Đính chính measurement:** run49 gọi một API trả mean head bound nhưng đặt tên field max. Bản harness cũ được giữ; `CHECKPOINT_VERIFICATION.json` và `SUMMARY_CORRECTED.json` tính lại max từ checkpoint. Sat metrics/state hashes không đổi. Harness hiện tại ghi đúng cả mean và max. Kiểm tiếp phát hiện helper hậu kiểm49 chỉ đúng với schema cũ: đọc summary mới sẽ nhầm max thành mean.76:1 FAIL,1 PASS bằng ma trận head có cận4 và6; sửa helper tính cả hai từ checkpoint;77:2 PASS. Khi đọc kết quả49 cuối, dùng bản corrected; không sửa ngược log gốc.

### Cơ chế bão hòa được hỗ trợ đến mức nào?

Objective deterministic không có entropy term kiểu SAC; critic gradient và Adam có thể làm logit tăng khi weights không bị ràng buộc. Counterexample frozen random critic trong lịch sử cho thấy không cần critic hội tụ tốt mới xảy ra bão hòa. Nó không chứng minh “alpha0 + Adam” là điều kiện cần và đủ cho mọi kiến trúc, reward, seed. LayerNorm có affine gain và head vẫn có thể tăng nên cũng không tạo cận logit tự thân.

Với feature `||h||≤1` và `||w_k||₂+|b_k|≤2.5`, Cauchy–Schwarz cho `|z_k|≤2.5`; suy ra `|tanh(z_k)|≤0.9866143` và đạo hàm tanh tại đó ít nhất 0.0265922. Cận này giải thích việc sat99 của deterministic component tanh được loại nếu các giả thiết đúng. Nó không tạo cận cho gradient hướng tâm của radial XY projection, không hạn chế mọi noise exploration, và không chứng minh reward hay tìm kiếm UAV tăng.

Giữ đúng bằng chứng lịch sử V398: case audit `fast_head_bound25` đã giữ sat99=0 tại các mốc stress được đo. V399R1 có flag production và regression riêng; không đổi nhãn lịch sử thành smoke CUDA production mới.

## 7. Tất định CUDA và hiệu năng World: vẫn còn mở

PyTorch2.7 liệt kê CUDA `scatter_add_` trong nhóm có implementation deterministic khi bật `torch.use_deterministic_algorithms(True)`. Vì vậy khẳng định toán tử luôn không tất định hoặc luôn ném lỗi dưới cờ này là không đúng với version đã pin. Source PyTorchv2.7.1 và docs đã được đối chiếu qua GitHub/Context7/web. Điều đó cũng không chứng minh nó đã chạy deterministic trong V398 cũ, hay loại trừ các nguồn sai khác khác.

C51 one-hot+bmm đã được đối chiếu oracle vận chuyển xác suất, mass conservation và clipping endpoints trên CPU. Chi phí tạm của nó là O(chunk×atoms²), có thể tốn bộ nhớ/băng thông hơn scatter. Chưa có benchmark CUDA để chọn nó làm phương án tối ưu. Chưa định vị chắc nguồn chênh online return cùng seed của V398; CPU repeatability và CPU resume không đóng vấn đề đó.

Full CUDA World vẫn chưa có smoke thành công. Evidence lịch sử về PTX57.65MB, struct185 trường và JIT timeout600s hỗ trợ giả thuyết kernel compilation quá lớn trong cấu hình đã thử, không phải định lý “mọi GPU/Warp version đều không chạy được”. Chưa thuê máy, chưa chạy Clore, chưa cài môi trường GPU. S2-05 CPU obs optimization không giải quyết compile bottleneck này.

Bước GPU sau cần làm trên Clore theo yêu cầu người dùng: xác nhận máy/driver và profile;1 env World CPU+learner CUDA trước; kiểm repeatability/peak VRAM/transfer; sau đó isolate module World CUDA và smoke1 env trước khi tăng số env. Chỉ dùng1024 env/replay1M/batch2048 sau khi đo tài nguyên thật; estimator2.187GiB của replay không phải tổng VRAM của learner+World+temporary C51.

## 8. Lỗi còn mở và giới hạn của full-suite gate

Matrix cuối lưu từng identity, failure message, nhóm phân loại lịch sử và ghi chú điều tra ở `evidence/FINAL_FAILURE_MATRIX_V2/OPEN_FAILURE_IDENTITIES.csv` cùng bản JSON. Bảng dưới dùng nhãn triage để tra cứu; nhãn “historical” không tự động có nghĩa test sai hoặc được phép bỏ.

| Nhóm triage hiện tại | Testcase identities | Failure elements | Trạng thái và việc còn cần làm |
|---|---:|---:|---|
| Hợp đồng layout/size lịch sử | 13 | 13 | Chưa chuyển hết oracle sang version hiện hành; phải giữ kiểm ABI/layout có ý nghĩa. |
| Assertion dựa trên text source | 13 | 13 | Cần phân xử từng ý nghĩa và thay bằng kiểm hành vi khi phù hợp; chưa xóa hàng loạt. |
| Hash/pin assertion | 33 | 33 | Cần đúng baseline hoặc quy trình chứng thực lại; không đổi expected hash chỉ để PASS. |
| Frozen source guard lịch sử | 50 | 50 | Cây có sửa chủ đích khác canonical source bị đóng băng; cần xác định version/gate tương ứng. |
| Behavior hoặc vấn đề cần phân xử tiếp | 16 | 16 | Đã có báo cáo đọc code từng identity; chưa coi là toàn bộ obsolete hoặc đã sửa. |
| Đòi CUDA trong môi trường CPU | 39 | 39 | Đây là FAIL thực tế, không phải SKIP. Cần kiểm trên Clore; GPU learner và CUDA World là hai gate riêng. |
| Thiếu evidence ngoài gói | 4 | 9 | Chưa tìm được causal/val100 records mà test đòi; không tạo dữ liệu thay thế. |
| Legacy configuration — V292 | 1 | 1 | Fixture đã qua guard; assertion displacement 2.400 m xung đột finite-padding clamp hiện hành. Cần chốt contract trước khi sửa oracle/physics. |
| Thiếu Git object lịch sử | 3 | 3 | Object cần cho V361 không có ở các cây đã kiểm; cần repository/object nguồn đúng. |
| Mới: full-flow attestation | 1 | 1 | Test thay đổi làm chứng nhận cũ không còn hợp lệ; phải tái chứng thực. |
| Policy/inventory | 1 | 1 | Manifest hiện hành đã sửa; policy còn 87 tệp vi phạm trên 4.805 tệp được kiểm. |
| **Tổng** | **174** | **179** | **Chưa đóng toàn repository.** |

**255 SKIP thực tế** là số riêng trong kết quả pytest/JUnit, không cộng các 39 CUDA failures vào số SKIP. Với 16 behavior identities, đọc `reports/OPEN_BEHAVIOR_ADJUDICATION_V399R1.md`; đây là phân xử chỉ đọc, không phải một lượt test độc lập. Phụ lục `reports/INDEPENDENT_REVIEW_ADDENDUM_V399R1.md` xác nhận đã đọc evidence resume mới 86–87 và bổ sung nguyên nhân V292.

Policy report có nội dung thực là `evidence/92_CURRENT_PROJECT_POLICY_REPORT.json`. Lượt 91 dùng sai vị trí output JSON nên exit 2 trước khi có report; lượt 92 dùng CLI đúng và vẫn exit 2 vì 87 tệp vi phạm. Hai thất bại khác nhau được giữ nguyên log. Matrix V2 là bản kết luận cuối; matrix trước đó vẫn giữ để bảo toàn lịch sử nhưng không dùng làm số cuối.

Inventory checksum của source hiện hành đã được làm mới bằng script maintenance ở85:4.803 entries ở root,247 entries trong scenario; bản cũ được giữ trong evidence. Việc này khác sửa các pin/attestation lịch sử. Không cập nhật hàng loạt SHA để biến frozen gates thành PASS. Những gate yêu cầu canonical source lịch sử bất biến không thể đồng thời chứng minh cây hiện hành có intentional fixes vẫn byte-identical. Cần map từng gate với đúng baseline/version hoặc mở lại quy trình chứng thực, không gọi mọi mismatch là obsolete mà không có bằng chứng.

Sáu failures do ABI trực tiếp đã được port và kiểm ở79–81. Các probe lịch sử/memory/layout còn lại có traceback trực tiếp trong matrix và phân xử từng identity ở OPEN_BEHAVIOR_ADJUDICATION_V399R1.md. Smoke/contract mới cung cấp bằng chứng về đường hiện hành ở những mục đã nêu; chưa biến tất cả harness lịch sử thành suite theo version. Probe V163 còn hỏng ở queue shape, khác RNG LCG/SplitMix64 và so cả source hash lịch sử: sửa shape riêng chưa đủ tạo phép đo ngang bằng. Case V292 có nguyên nhân đã đối chiếu source: map1km cộng padding200m, clamp tại[-200,1200] và xóa vận tốc theo trục; không có bằng chứng nghỉ hưu hay hết pin chỉ từ failure displacement. Policy gate còn 87 tệp vi phạm, gồm giới hạn500 dòng và heavy artifacts lịch sử; báo cáo đủ nằm ở evidence 92. Lượt91 sai output directory nên CLI từ chối, không được coi là lượt kiểm policy thành công. Các file lớn hơn500 dòng đã tồn tại trong code bàn giao tiếp tục làm fail policy gates; không lách bằng bỏ test hoặc đổi ngưỡng. Những việc này còn mở trong danh sách, không được quảng cáo repo sạch.

Đã kiểm read-only cây lịch sử Sandbox: HEAD `5ac7855d0ea54c669b00ffde9e2da625785af3ed`, không có object `107d965fbdcde836d2a01365b3fffb8a93d85659` cần cho các test V361. Tìm trong hai vùng dự án/Downloads người dùng cung cấp không thấy các V218/V223 causal/val100 files được đòi ở ngoài source root. Evidence `HISTORICAL_PREREQUISITE_AVAILABILITY.json` ghi scope và kết quả. Không tạo lại số liệu GPU cũ để thay cho file thiếu.

## 9. Tài liệu tham khảo và cách sử dụng kết quả

Đã dùng PDF người dùng gửi, source UavNetSim đã pin, BenchMARL, FastTD3, FlashSAC, tài liệu PyTorch2.7 và NVIDIA Warp skill phù hợp. Không thay mô hình reward/vật lý chỉ vì một paper có venue tốt. `q1_layernorm` là tên preset của dự án; BenchMARL cho cấu hình normalization và mặc định norm_class=None, không có một chuẩn học thuật chung buộc mọi baseline dùng LayerNorm.

- PyTorch deterministic algorithms2.7: https://docs.pytorch.org/docs/2.7/generated/torch.use_deterministic_algorithms.html
- PyTorch reproducibility2.7: https://docs.pytorch.org/docs/2.7/notes/randomness.html
- BenchMARL: https://github.com/facebookresearch/BenchMARL
- UavNetSim: https://github.com/Zihao-Felix-Zhou/UavNetSim
- FastTD3: https://github.com/younggyoseo/FastTD3
- FlashSAC: https://github.com/Holiday-Robot/FlashSAC
- SimbaV2, ICML2025: https://proceedings.mlr.press/v267/lee25u.html
- RLPD, ICML2023: https://proceedings.mlr.press/v202/ball23a.html
- FlashSAC, RSS2026: https://roboticsproceedings.org/rss22/p099.html

PDF Zhang, Eq26 hỗ trợ dấu relative position/padding; Eq40 không phải quy tắc min-twin TD3. PDF Xue là nguồn cho thiết kế belief/blackout/reward được đối chiếu; nó không kiểm chứng rằng MATD3 trong dự án này hội tụ. Các blob SHA upstream và ghi chú đọc paper được lưu trong `reports/UPSTREAM_PROVENANCE_V399R1.json` và `reports/RESEARCH_NOTES_V399R1.md`.

## 10. Nội dung bàn giao và lệnh tái lập

Xem `START_HERE_V399R1_VI.md` ở gốc ZIP cho lệnh đầy đủ. `source/` có full code, các báo cáo/evidence V397/V398 và 11 báo cáo V399 gốc. `evidence/` chứa toàn bộ log, XML, receipt, config, schedule và các báo cáo mới; `tools/` giữ runner và cả các probe sai đã được thay thế để không mất lịch sử.

Gói portable chứa **4.941 tệp full source**, các ZIP đầu vào nguyên bản (ZIP nguồn V398 vẫn nằm bên trong ZIP bàn giao V398), hai PDF, replay NPZ, toàn bộ báo cáo/evidence lịch sử có trong source, 11 báo cáo V399 gốc, các log/XML/receipt/config/seed/schedule mới và helper tái lập. Các bản probe hoặc log sai được giữ kèm bản sửa; không xóa thất bại để làm đẹp kết quả.

**23 checkpoint binary mới, tổng 1.016.661.796 byte (khoảng 0,947 GiB), không nằm trong ZIP portable.** Chúng được giữ nguyên trên Sandbox trong `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/`. `reports/PORTABLE_EVIDENCE_EXPORT_MANIFEST.json` liệt kê từng đường dẫn, kích thước và SHA256 của phần giữ tại Sandbox, cùng danh sách các file đã xuất. Log, config, kết quả kiểm checkpoint và lệnh tái tạo các checkpoint này vẫn có trong ZIP. Vì vậy “full code và log” không đồng nghĩa mọi weight binary đều được nhúng vào gói.

Không đóng gói venv, cache hoặc thư mục `.git`. Portable source giữ đủ code vendored; 25 tệp upstream không phải code (23 asset và hai `.gitignore`) cùng Git metadata được khôi phục bằng `tools/restore_upstream_checkout.py` khi cần chạy source-provenance tests ở máy khác. Cây Sandbox đã có prerequisite này. Helper đã qua lượt 90 từ một bản vendored mới với mirror Git thật; nhánh lấy trực tiếp qua Internet không được coi là một smoke mạng mới ở lượt 90.

`reports/SOURCE_TREE_SHA256_V399R1.json` kiểm toàn bộ source portable; `PACKAGE_CONTENTS_SHA256.json` kiểm mọi thành viên khác của ZIP và tự loại chính nó khỏi phép hash đệ quy. SHA256 toàn ZIP được cung cấp ở file `.sha256` bên ngoài sau khi đóng gói. Không dùng hash có phạm vi của runner thay cho hash đầy đủ của archive.

Các mốc hỗ trợ tra nhanh:

| Cần làm tiếp | File/class chính | Gate cần kiểm |
|---|---|---|
| Canonical anti-saturation | CanonicalMATD3FP32/MATD3Config, CanonicalMASACFP32/MASACConfig | explicit preset overrides, loss/mask, diagnostics count, same-budget/multi-seed held-out. |
| Fast head cap | FastMATD3SimbaV2FP32, project_active_cont_head_, checkpoint_contract_fp32 | true pre-tanh z, joint weight+bias, dead-agent zero-drift, discrete head, cap mismatch load. |
| Flash independent critics | FlashMASACDistFP32, clip_grad_norm_twin_ensemble_ | per-agent raw gradients under asymmetric masks and clipping, SAC alpha state. |
| CPU/GPU wiring | unified_e2e_train_eval_2xt4.py, WorldDeviceBridge, WarpOneHopZeroSyncAdapter | real terminal/reset obs, resolved manifest, full-session resume, measured transfers/VRAM trên Clore. |
| Packet forwarding / HELLO | event_finish_v383.py, packet_flags_v399.py, routing_v312.py | explicit one-hop bit, DSDV revisit, TTL/custody, RX deadline/duplicate. |
| AoI / reward | communication/delivery.py, lifecycle.py, environment/transition.py | freshest-pair monotonicity, novel-trigger reward, reset và nhiều packet cùng bước. |
| Full CUDA World | mission_v79_reset_obs.py::step_v67_masked, NetworkBuffersV67 và các module phụ thuộc | isolate compile, cache/source/config hashes, CUDA1-env smoke; không suy từ learner CUDA. |

Kết quả nào chưa có phép thử tương ứng được giữ là chưa kiểm chứng. Không có kết luận policy hội tụ, tăng chất lượng nhiệm vụ UAV hay toàn repository PASS trong bản bàn giao này.
