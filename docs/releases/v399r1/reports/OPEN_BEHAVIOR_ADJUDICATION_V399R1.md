# Phân xử 16 behavior failures còn mở sau inventory 73 — V399R1

Ngày 12/12/2026. Reviewer `/root/review_s2_01`.

## 1. Phạm vi và kết luận

**Review chỉ đọc, chưa chạy lại test.** Tôi đọc remote `73_INVENTORY_ANALYSIS/FAILURES.json`, `V397_CROSSWALK.json`, `ALL_TESTCASES.json`, `SUMMARY.json`, receipt 73, báo cáo 51 mục trước và source hiện tại. Không import dự án, không chạy test/training, không sửa source/test. File báo cáo này là phần ghi mới duy nhất.

Danh sách được chọn bằng **category lịch sử** `behavior_or_other_needs_adjudication` và `current_status == FAIL` trong crosswalk, rồi nối theo `identity` vào traceback hiện tại. Có đúng **16 identities, mỗi identity một failure element**. Đây là 16 trong 54 elements lịch sử của nhóm; 38 elements còn lại được crosswalk 73 ghi PASS. Nếu xét riêng báo cáo 51 sau khi loại ba elements S2-01/S2-02 thì còn 16 FAIL và 35 PASS. Category lịch sử không phải kết luận nguyên nhân hiện tại.

**Không thể gọi chung 16 mục là obsolete.** Một live probe hiện không chạy được vì schema/RNG đã đổi; ba mục là blocker về frozen provenance, trong đó launcher vẫn fail-closed thật. Các mục còn lại chủ yếu có assertion của contract cũ; nhiều chức năng tương ứng có regression mới đã đạt ngay trong run 73. Mỗi kết luận bên dưới chỉ áp dụng cho assertion và đường thực thi được nêu, không ký toàn repo PASS.

**Ưu tiên có thể hành động:** sửa/phiên bản hóa adapter của probe V163 sau khi giữ nguyên evidence lịch sử; sau đó thay các oracle test cụ thể về queue, bộ nhớ, MASAC và inventory bằng contract hiện hành. Không sửa production để tái tạo một giới hạn queue/bộ nhớ đã bị thay thế có chủ đích. Không cập nhật hash frozen sang hash mới để làm xanh một chứng nhận lịch sử.

## 2. Evidence và source

Remote evidence root: `/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/`.

Run 73:

- Receipt: `73_FINAL_FULL_REPOSITORY_CPU_INVENTORY_RECEIPT.json`.
- Argv: `env -u PYTHONPATH /home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python -m pytest -q --junitxml=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/evidence/73_FINAL_FULL_REPOSITORY_CPU_INVENTORY.xml`.
- Runner status `COMPLETED`, exit **1**, không timeout; elapsed khoảng 574.81 s.
- `source_hash`: `444873492b61c86c25c59e24199bad873cb613a756878d99a6420a93731366a8`.
- `log_sha256`: `ab89c17a7a962d82aabac3062ad8293f87c838860b4dbc84e3290578032fd1c2`.
- Analysis ghi 4.243 testcase elements: 3.780 PASS, 255 SKIP, 208 FAIL; 213 failure elements. Các số tests/subtest của JUnit suite không được đồng nhất với số testcase identities.

Đây là kết quả **root thực hiện**, reviewer đọc lại evidence. Không có lượt thực nghiệm độc lập mới của reviewer. Bản sửa upstream direct entrypoint thuộc nhóm 78 root đang xử lý riêng; không dùng kết quả nhóm đó để đóng 16 identities trong báo cáo này.

Source paths dưới đây tính từ `/workspace/scratch/8217c5b4c312/work_v399/`. Đối chiếu lịch sử: `/workspace/scratch/8217c5b4c312/baseline_v398/`. Báo cáo trước: `/workspace/scratch/8217c5b4c312/audit_tools/REVIEW_51_BEHAVIOR_FAILURES_V399R1.md`.

Đã đọc/hash/diff bằng công cụ file, không chạy code dự án: toàn bộ `work_v399/uav_network/algorithms/` vẫn byte-identical với cây cùng tên của baseline V398. Vì vậy các mismatch hash và hai grep failure trong nhánh này đã có trước sửa V399R1, không phải thay đổi mới của root trong phiên này.

## 3. Bảng từng identity và trạng thái còn mở

**Tất cả 16 hàng dưới đây vẫn là FAIL theo run 73.** “Có regression khác PASS” chỉ cung cấp bằng chứng phân xử, không biến identity FAIL thành PASS. Reviewer chưa sửa hay chạy lại bất kỳ hàng nào.

| # | Identity nguyên văn | Nguyên nhân còn lại, bằng chứng và hành động cần làm |
| --- | --- | --- |
| 1 | `tests.test_v158_scenario_e2e_hardening::test_v158_reproducible_historical_evidence_inside_git_source` | Ba artifact evidence đầu qua kiểm hash, nhưng 15/33 frozen source hashes không còn khớp current tree. **Provenance chưa được phân giải**, không phải thiếu file hay lỗi mô phỏng. Giữ manifest V136; lập lineage tới source hiện tại hoặc kiểm historical checkout đúng hash. Chi tiết §4.1. |
| 2 | `tests.test_v165_capture_packet_event_semantics::test_old_original_v163_probe_live_runs_on_capture_modified_kernel_with_flag_implicitly_off` | Live subprocess fail trước oracle: `q_expiry` fixture `(1,3,64)` khác backing `(1,3,192)`. Probe còn dùng LCG cũ và test so nguyên JSON có source hash cũ. **Lỗi công cụ kiểm chứng hiện hành có thể sửa**, nhưng sửa shape đơn lẻ chưa đủ. Chi tiết §4.2. |
| 3 | `tests.test_v173_canonical_baseline_launch::test_v173_preserves_six_frozen_pins` | Chỉ canonical learner trong sáu pin không khớp: expected `b2aa899…`, current `09ce2ea…`. `preflight()` vẫn raise vì mismatch; đây còn là **blocker launcher legacy thực**, không chỉ một test quá chặt. Cần source lineage/phiên bản launcher; không đổi pin giả frozen. §4.1. |
| 4 | `tests.test_v182_kaggle_pip_cwd::test_notebook_tracks_fixed_source_without_touching_frozen_files` | Cùng lỗi pin canonical như #3, fail trước nội dung sau. Các test pip cwd/setup riêng đạt run 73. Chưa có bằng chứng pip-cwd hỏng; vẫn phải giải quyết provenance của launcher notebook dùng. §4.1. |
| 5 | `tests.test_v297_current_upstream_warp_parity::test_queue_capacity_200_is_not_supported_in_current_warp_layout` | Test đòi q=200 raise với ceiling127; layout hiện ceiling200 và `active_slot=int16`. V309 q200/201 và actual ACK ở slot199 PASS run73. **Oracle giới hạn cũ đã có replacement thực nghiệm**; giữ kiểm q201 reject và high-slot semantics, cập nhật test này rồi chạy. §4.3. |
| 6 | `tests.test_v359_g10_gate_lock::test_g10_fingerprint_is_not_accidental_g09_replacement` | Fail ở assertion mọi gate sau G10 đều PENDING; manifest hiện G11 LOCKED_CPU, G12 PENDING. Identity này không kiểm fingerprint. **Expected gate-status cũ**, không phải bằng chứng G10 bị thay bằng G09. Cần test theo gate ID và kiểm dependency/attestation riêng. §4.4. |
| 7 | `tests.test_v367_cpu_world_cuda_learner::test_full_cuda_world_radio_still_rejected_without_parity` | Test chỉ gọi params.validate và đòi blanket CPU-only rejection; validator hiện chỉ chặn moving-PHY CUDA thiếu opt-in, không blanket chặn radio controls. **Contract config cần điều chỉnh/phân định**, không có CUDA execution ở identity này. Không được diễn giải DID NOT RAISE thành CUDA World PASS. §4.5. |
| 8 | `tests.test_v60_scenario_boundary::test_single_canonical_seven_radio_scenario` | Ban root YAML qua; fail vì root configs có JSON profile V365–V380 ngoài ba thư mục cũ. V380 có strict-schema và real CLI CPU tests PASS. **Inventory policy cần allowlist theo profile**, không xóa configs đang được dùng. Assertions scenario phía sau chưa được identity này đi qua. §4.6. |
| 9 | `tests.test_v60_scenario_boundary::test_release_source_has_no_old_config_or_notebooks` | Fail ngay predicate root configs, cùng #8. Các assertions notebook/third_party sau chưa được đi tới. **Inventory/history policy chưa được cập nhật đủ**, không tự kết luận mọi artifact được phép. §4.6. |
| 10 | `tests.test_v65_regressions.TestV65AlgorithmStaticGuards::test_factorized_candidate_supports_compact3_and_2d_motion` | Fail vì không còn hai chuỗi `if c > 2:`; code hiện không zero chiều cuối ở bất kỳ c nào. V389 có direct-critic oracle cho factorized shared/individual và V64 có compact3/2D CPU learning PASS. **Grep oracle không còn mô tả semantic yêu cầu**; cần numerical test 2D và compact3 trực tiếp cho factorized path, không thêm lại zeroing. §4.7. |
| 11 | `tests.test_v65_regressions.TestV65AlgorithmStaticGuards::test_masac_learner_never_unconditionally_zeroes_last_continuous_dim` | Fail vì không còn bốn chuỗi `if self.continuous_dim > self.config.motion_dim:`. Các Q paths hiện copy nguyên continuous action; six-path V389 oracle PASS. **Grep oracle cũ**; kiểm preservation/gradient của XY và RF bằng hành vi. Không tái đưa phép zero RF làm lệch Q với execution. §4.7. |
| 12 | `tests.test_v69_unified_regressions.TestV69WarpModulesAndParity::test_v67_warp_memory_and_executable_methods` | First assertion cố định482943, thực tế881930 B/env. API callable, active-layout ID và budget assertions phía sau chưa được chạy trong identity. **Exact byte contract cũ**, V326 đã có schema+allocation tests PASS; vẫn cần giữ/mở lại các checks phía sau. §4.8. |
| 13 | `tests.test_v70_memory_report::test_budget_matrix_reports_per_configuration_and_distinguishes_vram` | Fail `<1 GiB`: report hiện1.682 GiB cho2048×6UAV×20grid. Code report gắn `measured_cuda_peak=False` và loại overhead/replay rõ. **Budget threshold lịch sử**, không phải byte-report gian lận hoặc chứng minh thiếu VRAM thật. Cập nhật tính tổng từ schema, giữ limitations và size scaling. §4.8. |
| 14 | `tests.test_v72_warp_execution::test_raw_count_mode_is_explicitly_unsupported_by_generation_only_ack_layout` | `aoi_ewma=False` hiện được hỗ trợ; test vẫn đòi NotImplementedError. V394 delivery/monotonic-count/real-ACK tests PASS run73. **Capability ban cũ có replacement**; dùng oracle raw-count/ACK/watermark hiện hành, không cấm lại profile production. §4.9. |
| 15 | `tests.test_v75_audit_fixes.TestV75AuditFixes::test_v75_3_dynamic_q_cap_and_int8_ceiling_guard` | Fail first byte equality: q32 actual881930 khác482373; sau đó còn literals q64/delta và q128-reject cũ. Ceiling thực200/int16. **Hai contract cũ trong cùng test**; cập nhật accounting và valid-boundary, giữ allocation preflight/queue comparability. §4.8 và §4.3. |
| 16 | `tests.test_v76_scenario_audit::test_audit_all_critical_domains_and_noise_delta` | First exact byte equality actual1001322 so598629. Các finding IDs và noise delta phía sau chưa tới. **Oracle accounting cũ**, chưa chứng minh các oracle audit khác sau đó đạt. Cập nhật chỉ byte accounting dựa schema, rồi chạy trọn identity và giữ PHY/domain findings. §4.8. |

## 4. Phân tích nguyên nhân, phép thử đã có và lý do chưa đóng

### 4.1 Provenance: #1, #3, #4

**Đọc code/hash, chưa chạy lại.** `test_v158...` đã qua ba file existence/hash trước khi fail `all(...)` của `frozen33_hashes`. Manifest `reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json` ghi phạm vi lịch sử V136; nó không phải chứng nhận rằng source V399 vẫn byte-identical V136. Hash file trực tiếp cho thấy 15 đường khác expected:

`baselines/canonical_continuous.py`, `baselines/vanilla.py`, `baselines/vanilla_masac.py`, `configuration/schema.py`, `core/action_utils.py`, `core/checkpoints.py`, `core/factorized_candidate.py`, `core/hybrid_replay.py`, `core/models.py`, `core/optimization.py`, `core/parallel_critics.py`, `core/precision.py`, `masac/learner.py`, `matd3/learner.py`, `vanilla_baselines/__init__.py` — tất cả dưới `uav_network/algorithms/`.

`scripts/gpu/v157_launch.py` đặt `EXPECTED_CANONICAL=b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`. `v173_canonical_baseline_launch.py::frozen_pin_checks()` kế thừa pin đó. File hiện có hash `09ce2ea7cae0456223f14bbfbda35a80e24143113c1e23ef8e587e5f6aa97cbb`, bằng file V398 baseline. `preflight()` vẫn raise `V173 canonical frozen SHA mismatch` trước chạy thật. Do đó #3/#4 có tác động tới khả năng chạy launcher lịch sử; không nên đóng là “test obsolete, không ảnh hưởng”.

Có tài liệu V383–V386 về thay đổi/finding tại canonical và source hiện có alive mask/critic freeze. Tài liệu đó hỗ trợ rằng source đã phát triển, nhưng chưa thay cho mapping đầy đủ từ pin cũ tới mọi thay đổi hoặc một snapshot historical đúng hash. Việc đi tìm lineage không được phép kết thúc bằng đổi expected hash cũ thành current hash rồi giữ nhãn frozen.

**Đã thử:** cả ba FAIL trong full run73. `test_v182_pip_run_sets_cwd_root`, `test_editable_paths_exist_only_when_root_is_cwd`, `test_notebook_has_pins_and_user_safety`, `test_notebook_setup_pip_failure_is_reported` PASS trong cùng inventory. Chúng tách được lỗi provenance khỏi lỗi setup/pip.

**Vì sao chưa sửa/đóng:** cần chọn đúng mục đích: chạy historical source có pin cũ, hoặc cung cấp launcher version mới với provenance mới và giữ original launcher/evidence. Tự rollback learner current có thể mất fix đã có; tự sửa pin làm sai chứng nhận lịch sử. Chưa có patch + replay/launcher validation mới cho quyết định này. Đây là blocker provenance có thật, không phải “không thể sửa”.

### 4.2 Live probe V163: #2 — ưu tiên công cụ hiện hành bị hỏng

**Traceback thực nghiệm root run73:** `scripts/gpu/v163_warp_gpu_packet_event_probe.py::put` raise do array shape. Probe tự tạo `qexp=np.zeros((1,radios,64))`, còn `layout_v67.py` khai báo `(r_n,3*q_cap)` với ba vùng có nghĩa: `[0:Q]` expiry, `[Q:2Q]` waiting tag, `[2Q:3Q]` source channel.

**Đọc code cho thấy ba tầng riêng; chưa thử sửa:**

1. Phần fixture không khớp backing. Cách sửa hẹp khả thi là lấy buffer reset hiện hành rồi ghi chỉ vùng expiry cần setup, giữ vùng tag/channel theo schema; không mở `put()` thành một copier im lặng cho mọi shape mismatch.
2. `rng_preimage()` của V163 vẫn emulates LCG32, trong khi `mac_rng_v251.py` thực hiện counter increment và SplitMix64. Cùng số nguyên seed V163 không bảo đảm first/second backoff mong đợi trên kernel mới. V297 có hàm preimage đúng V251 để tham khảo, nhưng probe V297 cũng cần kiểm layout trước dùng; không khẳng định chỉ đổi tên probe là sẽ chạy.
3. Test sau subprocess đòi `current == expected` toàn JSON. Frozen fixture mang `source_sha256=0dd1bbbcdb95da92e30a01da143a1f9a727865d95ce116639a179c9ce3017608`; events source hiện `15e88eedd5286bfc819b5fa7f6e3b2717e13542514f2626015a07cacd6db8187`. So toàn JSON sẽ fail ngay cả khi hành vi event khớp, vì provenance đúng của source mới phải khác.

**Đã thử:** live run73 thất bại ở tầng1; chưa tới tầng2/3 hoặc oracle capture. Các test khác trong `test_v165_capture_packet_event_semantics.py` đọc fixtures cũ và PASS, gồm OFF/ON/SWAP/equal power/ACK loss. Chúng không phải live trace mới và không chứng minh source hiện tại còn có chính xác timeline V163. Test propagation capture knob tới World cũng PASS, nhưng không thay live packet trace.

**Phương án cần root thử tuần tự:** giữ nguyên historical fixture/script hoặc phiên bản hóa script; tạo current adapter dùng layout+RNG hiện hành với intervention ghi rõ; tái hiện collision với capture mặc định OFF; so các oracle hành vi (`timeline`, TX/ACK events, stats) đã được phân xử và kiểm riêng provenance của source hiện tại. Nếu mục tiêu là equality nguyên JSON V163, phải dùng historical source đúng hash. Không thay các time/counter oracle chỉ vì actual khác; mismatch sau adapter phải được điều tra tiếp.

**Vì sao chưa đóng:** sửa shape chưa đủ, chưa có run GREEN sau cả ba phân biệt. Đây là lỗi công cụ kiểm chứng thực, còn production capture bug chưa được chứng minh bởi failure hiện tại.

### 4.3 Queue capacity: #5 và phần còn lại của #15

**RO, chưa chạy lại.** `layout_v67.py` có `Q_V67_MAX=200`, comment V309 nêu `active_slot=int16`, q_count/order uint8. `backing_bytes_per_environment_v67()` kiểm range `[1,200]`. Việc q200 không raise chính là contract hiện hành.

**Bằng chứng run73:** `test_v309_uavnetsim_borrowed_contract::test_upstream_queue_200_is_supported_and_201_rejected` PASS; test runtime cấp q200, kiểm int16 và reject201. `test_queue_full_200_and_highest_slot_199_ack_not_overflow[cpu]` PASS, có queue đầy và ACK ở slot199; mạnh hơn chỉ kiểm constructor.

**Việc còn lại:** cập nhật test cũ giữ reject ngoài bound, high-slot/queue-full và memory scaling; bỏ giả định q128 hoặc q200 luôn invalid. Chưa có patch/rerun cho chính #5/#15 sau run73 nên vẫn FAIL. Không có cơ sở sửa production trở lại int8 ceiling127.

### 4.4 Gate-status: #6

**RO, chưa chạy lại.** Traceback nằm ở `all(g['status']=='PENDING' for g in manifest['gates'][10:])`. Manifest hiện ghi G01–G11 LOCKED_CPU và G12 PENDING. Test name có “fingerprint” nhưng identity này không hash một file nào; không được quy lỗi này thành fingerprint drift.

**Đã có:** 14 identity trong `tests/test_v360_g11_source_gate.py` PASS run73, bao gồm Bellman, policy delay/Polyak, no-Adam-drift và actual-network pilot. Điều này hỗ trợ rằng G11 có nội dung kiểm thật; nó **không** tự chứng nhận các locked hashes/attestations hiện đều hợp lệ. Full inventory còn có các source-lock/attestation failures riêng ngoài16; không xóa chúng bằng cách sửa status expectation này.

**Việc còn lại:** test theo `id`, giữ G10 riêng và G12 chưa hoàn tất; dùng kiểm fingerprint/attestation hiện hành riêng cho claim tương ứng. Chưa có patch+rereun exact identity. Không nên sửa manifest G11 về PENDING chỉ để phục hồi ảnh chụp trạng thái V359, cũng không tăng G12 thành LOCKED.

### 4.5 CUDA config validation: #7

**RO + trace73; chưa chạy GPU.** `test_v367...` chỉ tạo params `device='cuda:0'` rồi gọi `validate()`, không khởi tạo World, không compile kernel. Nó mong `ValueError` chứa CPU cho mọi HELLO/DATA/radio-listen control. Validator `GPUWorldV80Params.validate()` hiện không có blanket guard đó. Nó còn guard cụ thể: moving PHY (`source_dynamic_phy_v330`) trên device khác cpu phải có `allow_unverified_cuda_v330=True`.

**Đã có run73:** `test_t1_d1_03_v330_explicit_cuda_optin_is_required_no_gpu_execution` PASS, kiểm default reject rồi explicit opt-in config acceptance; `test_t1_d5_01_gpu_without_driver_rejected_before_world_creation` PASS, kiểm launch với CUDA thiếu driver bị chặn trước World. Hai test này có phạm vi khác old blanket assertion.

**Chưa đủ proof để nói:** CUDA World smoke/PHY parity, hoặc mọi radio-control CUDA mode đã được thiết kế/kiểm chứng đầy đủ. Việc guard đổi không tự chứng minh tại sao mọi profile nên được bật. Do đó phân loại là contract config cần tách khỏi execution readiness; không khôi phục blanket CPU guard hoặc gán GPU PASS chỉ dựa vào identity này.

**Việc còn lại:** xác nhận contract của profile static-radio được phép request CUDA, giữ riêng unverified-dynamic-PHY opt-in và no-driver launch rejection, rồi cập nhật test theo phạm vi đó. GPU smoke vẫn là blocker riêng cần phần cứng và source/hash tương ứng. Reviewer chưa chạy thử hoặc thay validator.

### 4.6 Root config/inventory: #8 và #9

**RO, chưa chạy lại.** Root hiện có14 JSON profile V365–V380. Chúng không phải root scenario YAML mà assertion đầu tiên cấm; run73 đã đi qua assertion YAML đó. Một số profile được parser và real CLI tests hiện hành sử dụng trực tiếp. Ví dụ `configs/v380_neighbor82_learned_actor90.json` có schema `V380_NEIGHBOR82_ONE_HOP_V1`, routing Neighbor82, frame82 và giới hạn power rõ.

**Đã có run73:** ba strict schema tests,13 malformed-config rejections, ba JSON-only CLI CPU executions với actor dimensions90/89/88, và hai compatibility/standalone tests trong `test_v380_step04_neighbor82_json.py` đều PASS. Đây là bằng chứng các file root JSON là API input đang được dùng; xóa hoặc di chuyển mà không đổi consumer sẽ gây regression thật.

Scope note của `docs/PROJECT_ENGINEERING_CONTRACT_20261125.md` từ05/12/2026 nói contract ban đầu không mô tả đầy đủ cây hiện tại; lịch sử được giữ với inventory. AGENTS yêu cầu giữ bằng chứng lịch sử có inventory. Những nguồn này cho phép phân biệt active config với evidence lịch sử, không phải giấy phép cho mọi file root.

**Việc còn lại:** allowlist có schema/consumer cho từng active JSON; inventory rõ các file historical. Giữ ban root scenario YAML cũ, kiểm không leak artifacts, và kiểm notebook/third_party theo policy hiện hành riêng. #9 fail trước hai assertions sau, nên chưa kết luận chúng đúng/sai từ trace này. Không được sửa thành blanket `allow all configs/*`.

**Vì sao chưa đóng:** chưa có patch/rerun inventory mới và mapping đầy đủ14 JSON cùng artifacts phía sau; không phải lỗi scientific setting đã được chứng minh.

### 4.7 Hai grep guards MASAC/factorized: #10 và #11

**RO, chưa chạy lại.** `factorized_candidate.py::masac_shared_q/masac_individual_q` suy số route k từ joint width, giữ `k>=2`, copy nguyên `continuous` vào từng candidate; không có assignment zero last coordinate. Các `_expected_q_full`, `_expected_q_all_full`, `_expected_q_shared_all_full`, `_expected_q_shared_valid_routes` trong MASAC tương tự. Vì không còn zeroing, absence của guard chống zeroing không chứng minh y bị zero.

**Proof về contract mới:** `tests/test_v389_masac_silent_rf.py` yêu cầu same learned RF coordinate tới execution/Q/entropy. Sáu đường Q (`one`, `all`, `shared`, `sparse`, `factor_one`, `factor_shared`) so với direct critic trên cùng continuous action và route; tất cả PASS run73. Khôi phục zero RF chỉ vì route SILENT để có lại chuỗi guard sẽ làm sai oracle mới này.

**Proof về 2D/compact3:** run73 PASS `test_v64_integration_regressions::test_clean_learners_have_two_motors_and_three_comm_actions`, real CPU learning updates cho cả MATD3/MASAC và `test_motor_y_not_zeroed_by_fixed_power_legacy_canonicalizer`. Những test này hỗ trợ property 2D ở API/learning paths; chưa phải coverage đầy đủ của mọi factorized 2D gradient path.

**Việc còn lại:** thay count-string bằng numerical preservation oracle với c2 và c3, compact3 và per-peer, direct/factorized Q paths; giữ expected gradient/value do independent direct critic tạo. Không thay thuật toán để phục hồi syntax. Có thể sửa test hẹp, nhưng chưa có patch/rerun exact #10/#11 sau73, nên không đóng PASS.

### 4.8 Memory/layout accounting: #12, #13, #15, #16

**RO + trace73, chưa chạy lại.** Byte estimator hiện cộng `product(shape)*dtype.itemsize` từ `make_shapes_v67()`, không hardcode số cũ. Source đã có per-frame overlap, nhiều ACK sidecar, extended queue metadata và retry registry; footprint tăng không tự là leak.

Các số quan sát trong failure:

- Mặc định/q32,6UAV,grid20: **881.930 B/env**, thay482.943 hoặc482.373 tùy test cũ.
- q64 cùng N/grid: **1.001.322 B/env**, thay598.629 ở audit V76.
- 2048 môi trường theo default schema: **1.682 GiB** network SoA, nên assertion `<1 GiB` không còn đúng.

`scripts/maintenance/network_memory_report.py` vẫn ghi `measured_cuda_peak=False`, công thức schema bytes, loại allocator overhead/input buffers/kernel caches/learner/optimizer/replay/full rollout, và hai T4 không gộp address space. `assert_network_allocation_fits()` nói rõ necessary network-only check, không đủ chứng minh full training fit.

**Đã có run73:** ba cấu hình `test_v326_network_source_layout_accounting::test_source_phy_ack_and_overlap_memory_are_accounted_exactly[2-8-1|3-64-16|6-200-62]` đều PASS; test so array shapes/cấp phát thực và tổng schema. `test_gpu_source_layout_preflight_fails_closed_without_guessing_memory` PASS. Đây là coverage hiện hành thay cho assumption byte totals cũ, nhưng không bao phủ mọi assertion bị chặn phía sau trong bốn identity cũ.

**Việc còn lại từng identity:**

- #12: giữ checks API callable, active layout ID và budget, tách khỏi first literal; không đánh dấu chúng PASS khi chưa được đi tới.
- #13: dùng quan hệ `bytes_per_env*envs`, monotonic size và explicit limit labels; không thay1 bằng một số vừa đủ lớn chỉ để xanh.
- #15: kiểm tổng schema/delta q32→q64 và preflight, sửa ceiling/int16 theo §4.3; giữ queue comparability từ scenario.
- #16: thay riêng exact byte oracle bằng independent schema accounting, rồi thực thi tiếp các finding IDs và noise delta. Hiện first assert fail chưa cho biết toàn audit logic phía sau đúng.

**Vì sao chưa đóng:** chưa có patch+rereun bốn exact identities; chưa có căn cứ sửa estimator production vì current independent accounting đã qua. Vấn đề capacity thực trên GPU vẫn phải đo riêng, không giải bằng đổi test threshold.

### 4.9 Raw-count capability: #14

**RO, chưa chạy lại.** `WarpCompressedRadioNetworkV67` nhận `aoi_ewma` và đặt `dims.aoi_ewma`; delivery path hiện phân nhánh EWMA versus raw count. `mac_delivery_v383.py` dùng unit256 cho UQ8.8, unit1 cho raw, và guard monotonic evidence. Đây không còn generation-only-EWMA layout mà test V72 mô tả.

**Đã có run73:** `test_d2_05_raw_count_network_accepts_new_gen_with_monotonic_counts` PASS; test new generation nhưng cùng count không tạo fake rejuvenation. `test_d2_05_raw_counts_initialize_network_monotonic_mac`, `test_d2_06_max_high_watermark_and_packet_timestamp_separation` và `test_d2_05_neighbor82_real_phy_mac_ack_e2e_cpu_18_steps` PASS. Vì thế khả năng raw count có functional coverage thực, không chỉ constructor đã mất exception.

**Việc còn lại:** thay no-support assertion bằng oracle mode/ledger/ACK watermark, giữ malformed mode combinations reject. Chưa sửa test này sau73 nên FAIL vẫn được giữ. Không đưa lại NotImplementedError vì sẽ loại profile raw-count hiện hành.

## 5. Thứ tự xử lý và điều không nên làm

1. **P1 — live probe tooling:** #2 có lỗi thực trước phép đo; sửa adapter theo schema, RNG và provenance tách biệt, rồi chạy lại collision. Nếu trace khác, giữ log FAIL và điều tra behavior; không overwrite fixture lịch sử.
2. **P1 — historical launch/provenance:** #1/#3/#4 cần đúng source historical hoặc một launcher version mới. Đây là việc có thể làm nhưng chưa có lineage/validation đầy đủ; không giải bằng sửa digest đơn lẻ.
3. **P2 — regression oracle nhỏ có proof thay thế:** #5/#10/#11/#12/#13/#14/#15/#16 có source+test hiện hành hỗ trợ rõ; cập nhật từng nhóm oracle, chạy trọn identities để phát hiện failures bị first assertion che. Không bỏ test hoặc thay expected bằng actual vô điều kiện.
4. **P2 — status/inventory/config policy:** #6/#7/#8/#9 cần phạm vi contract ghi rõ: gate IDs, current config versus hardware readiness, profile allowlist versus retained history. Sửa assertion rồi chạy riêng; giữ các source-lock/GPU/history blockers còn thật.

“Chưa sửa” trong báo cáo nghĩa là chưa có patch và rerun xác minh cho **chính identity** sau kết quả73 trong phạm vi review này. Nó không có nghĩa lỗi đó không thể giải quyết. Những PASS được viện dẫn là oracle khác đã tồn tại trong cùng inventory, không phải cách chuyển nhãn của16 FAIL.

## 6. Trạng thái bàn giao của review

Đã gửi root các phát hiện ưu tiên: probe V163 hỏng có ba tầng; canonical frozen pin chặn launcher thật; hai V65 grep guards có replacement semantic V389; queue/raw-count/memory có regression hiện hành đạt. Báo cáo trước về51 được giữ nguyên, không ghi đè lịch sử.

**Không có production physics/learner bug mới nào được chứng minh chỉ từ16 traceback này.** Có lỗi công cụ và blockers provenance thực nêu trên; còn các assertion cũ cần sửa với oracle đúng và chạy lại. Không ký PASS cho16 identities, toàn repository, CUDA World hoặc policy quality. Reviewer chỉ đọc evidence root chạy và tạo báo cáo này.
