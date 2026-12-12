# Review độc lập 51 failure elements về behavior còn lại — V399R1

Ngày review: 2026-12-12.

**Trạng thái toàn bộ báo cáo: read-only; chưa chạy lại test.** Reviewer chỉ đọc source, test, traceback đã lưu và tài liệu. Không chạy training, không chạy pytest, không thay source/test, không sử dụng kết quả full CPU inventory đang chạy để suy diễn PASS. File báo cáo này là file duy nhất reviewer được phép tạo.

## 1. Phạm vi và kết luận

Root baseline: `/workspace/scratch/8217c5b4c312/baseline_v398`.

Root code được đọc: `/workspace/scratch/8217c5b4c312/work_v399`.

Báo cáo V399 gốc được đối chiếu: `/workspace/scratch/8217c5b4c312/incoming_v399/audit_reports/pair2_code_A.md` và `pair2_code_B.md`.

Danh sách gốc: `baseline_v398/audit/v397_followup/REMAINING_CPU_FAILURES_V397.json`, nhóm `behavior_or_other_needs_adjudication` có 54 failure elements. Loại khỏi review này đúng ba elements thuộc S2-01 và S2-02 mà root đã xử lý: one-hop in-flight relay và hai tham số frozen-backoff V93. Bảng cuối báo cáo có đúng 51 identities còn lại; không thay đổi evidence gốc.

**Kết luận read-only; chưa chạy lại:** câu trong pair2_A rằng toàn bộ 51 elements là hợp đồng cũ đã bị thay thế có chủ đích là quá rộng. Trong nhóm này có cả:

- Hợp đồng cũ đã được thay thế, có plan/source/regression mới để đối chiếu.
- Fixture không dựng đủ state hoặc dùng sai kích thước mới, khiến oracle hành vi còn giá trị chưa được thực thi.
- Test AST kiểm cách viết thay vì phạm vi thực thi.
- Prerequisite về pin/source provenance chưa đáp ứng.
- Test tự mâu thuẫn hoặc gộp nhiều assertions, báo cáo gốc quy sai nguyên nhân.
- Một mâu thuẫn spec/source ở nhánh HELLO Neighbor82 cần root tái hiện riêng sau inventory.

Không có kết quả chạy mới trong báo cáo này. Không coi việc đọc thấy lý do có thể giải thích assertion là đã sửa lỗi hay đã chứng minh production đúng. Hai ca V65 liên quan learner chỉ được lập danh mục, không mở rộng sang review learner theo phạm vi giao việc.

## 2. Những claim trong báo cáo V399 cần sửa

| Claim gốc | Bằng chứng đọc được | Kết luận của review |
|---|---|---|
| Pair2_A: 51/54 behavior elements đều là contract obsolete | CCA, late RX, custody queue, AST stream và generator pin fail trước/ngoài oracle cần kiểm | Read-only; chưa chạy lại: phải tách loại, chưa đủ chứng cứ cho blanket closure. |
| V246 first physical disk penalty fail vì UAV chết bị loại | Traceback là `assert_unchanged`: giá trị đã nhận ở bước đầu 1.2426407 đổi về0 ở bước terminal sau; `test_v246_lifecycle.py` đã đi qua assertion `penalty > 0` | Read-only; chưa chạy lại: nguyên nhân là D1-11 clear telemetry cũ ở blocked step, không phải thiếu penalty bước đầu. |
| V246 bad reset fail vì reset khởi tạo dest=-1 | `runtime_v67.py:295` vẫn cấp `_dest_buf` bằng zeros; `inject_v67.py::resolve_compact3_v67_unfailed` ghi -1 trước guard failed | Read-only; chưa chạy lại: reset còn0; lần resolve blocked đầu tiên chủ động xóa scratch. D2-10 có regression rõ cho hành vi này. |
| Reserve804.638→828.64628638 do acceleration-aware V393 | `mission_v80.py:204–227` thêm ACK sidecar reserve và nhân1.00001; nhánh acceleration chỉ hoạt động nếu opt-in | Read-only; chưa chạy lại: `(804.638 + 8*3)*1.00001 = 828.64628638`. Số fail khớp ACK sidecar reserve+safety margin, không chứng minh accel được bật. |
| `test_v383_hello_cache_freshness.py` chứng minh timestamp RX | Test đặt TX80/RX100 và yêu cầu accepted cache=80. `routing_v312.py:293` Neighbor82 vẫn lấy TX | Read-only; chưa chạy lại: citation sai. Greedy/DSDV đổi sang RX có sourceproof nhưng Neighbor82 chưa theo D4-11; cần reproducer boundary riêng. |
| Pair2_B: các fixture CCA bị frame_tx_power=0 | `reset_v67.py:211` gán `frame_tx_power=base_tx`; fixture V323 còn gọi overlap integration | Read-only; chưa chạy lại: không đủ chứng cứ quy CCA cho power0. Lỗi fixture chắc chắn thấy được là `q_dst=-1`, nên channel selector bỏ queued packet. |
| V343 chỉ là battery tolerance cũ | Test so .1W với .5W, comment thừa nhận obs phải khác, nhưng assert allclose toàn obs; mismatches chưa được ánh xạ feature trong evidence | Read-only; chưa chạy lại: không tăng tolerance toàn tensor. Phải xác minh feature nào được phép đổi và energy ledger. |
| V311 generator tampering là obsolete | Generator vẫn bắt pin c270… và source bytes theo Git. Failure xảy ra ở `generator.main([])==0` trước bước sửa artifact | Read-only; chưa chạy lại: prerequisite/provenance blocker; chưa kiểm được tampering behavior. |
| V359 fingerprint test fail do hash drift | Function này không hash; assertion thứ hai yêu cầu G11,G12 đều PENDING, nhưng gates.json đã ghi G11 LOCKED_CPU | Read-only; chưa chạy lại: stale gate-status expectation, không phải fingerprint mismatch trong identity này. |
| V79 zhang_max “no longer raises” | `mission_v79_parameters.py` vẫn có `required_exact['ds_fusion_mode']='sum'` rồi raise nếu khác. Test kế tiếp còn đòi queue128 raise, trong khi range hiện hành1..200 | Read-only; chưa chạy lại: JSON không có dòng assertion; không thể quy failure cho zhang_max. Queue128 là assertion đã stale thấy trực tiếp trong source. |

Các con số failure ở trên lấy từ evidence V397, không phải phép đo V399R1 mới.

## 3. Nhóm phải sửa fixture/test rồi mới phán quyết code

### P01 — CCA V323/V324: 5 elements

**Read-only; chưa chạy lại.**

`tests/test_v323_original_channel_cca_sinr.py::exercise_source_multichannel` và `tests/test_v324_randomized_source_channel_cca.py::_channel_cca_probe_128` dựng q_count/q_used/q_order, expiry, route_hop và queued channel nhưng không gán `q_dst` cho packet. Reset để destination=-1.

`gpu/kernels/mac_storage_v383.py::_selected_cca_channel_v384`, dòng72 trở đi, bỏ qua packet khi destination ngoài `[0,n_radio)`. Nếu không có owner hợp lệ, channel mặc định là1. Vì vậy phép so sánh với upstream đang hỏi channel6 hoặc11 nhưng fixture Warp có thể vẫn hỏi channel1.

Cách kiểm tiếp: tạo queued packet hợp lệ, tốt nhất dùng queue helper hoặc điền đầy đủ destination/route/lifetime/type. Giữ nguyên oracle `Channel.is_busy_for` và `_evaluate`; chạy lại cả ma trận1/6/11 và128 cases sau một thay đổi fixture tuần tự. Không đổi expected_busy để hợp thức hóa channel fallback. Failure sau khi sửa fixture, nếu có, mới là bằng chứng cần tiếp tục lần theo PHY/MAC.

### P02 — Late RX V329: 2 elements

**Read-only; chưa chạy lại.**

`scripts/gpu/audit_v328_cases/late_receive_expiry.py::warp_late_finish` queue packet rồi đặt `ST_TX`, now/deadline và gọi `_finish_tx_v67` trực tiếp. Helper không dựng toàn bộ desired-signal exposure của cơ chế overlap V384. `_source_frame_sinr_v319` trong `gpu/kernels/source_overlap_v383.py` đọc `rx_rf_exposure_v383`; một state giả thiếu exposure không đại diện cho frame đã truyền hợp lệ.

Hợp đồng “frame được gửi trước deadline vẫn có thể đến sau deadline theo upstream, và PDR numerator phải tính frame đó” chưa bị sourceproof nào trong review này bác bỏ. Sửa harness hiện hành để chạy start/integrate/finish thật hoặc dựng đầy đủ tích phân cần thiết, giữ expected delivery/PDR. V328 helper còn là negative-control lịch sử; nên giữ nguyên bản lịch sử và tạo helper regression mới thay vì ghi đè bằng chứng trước sửa.

### P03 — V72 custody khi relay queue đầy

**Read-only; chưa chạy lại.**

`tests/test_v72_warp_execution.py:242–249` gán một vector32 vào cả hàng q_expiry hiện dài96. `layout_v67.py:177` mô tả rõ `[0:Q]` expiry, `[Q:2Q]` waiting tag, `[2Q:3Q]` source channel. Assertion custody chưa chạy tới.

Sửa fixture để chỉ điền expiry slice `[0:q_cap]`, giữ đúng các sidecar khác. Giữ nguyên việc kiểm `received_ptr`, stats_drop, retry sau khi giải phóng slot và không nhân đôi packet. AGENTS yêu cầu bảo toàn packet custody/ACK; đây không phải contract có thể xóa chỉ vì layout thay đổi.

### P04 — V162 ScopedStream AST

**Read-only; chưa chạy lại.**

`scripts/gpu/episode_metrics_v87.py:325–327` thực sự dựng World trong `with wp.ScopedStream(_init_stream)`. RHS hiện là `WarpParallelMissionV288(params) if ... else WarpParallelMissionV80(params)`. AST test đòi `Assign.value` là `ast.Call`, trong khi expression hiện là `ast.IfExp`.

Hợp đồng dùng active Torch CUDA stream vẫn còn. Sửa kiểm tra AST để xét constructor calls bên trong RHS/with scope, đồng thời không nhầm nhánh CPU fallback bên ngoài `with` là CUDA violation. Một test AST CPU không chứng minh stream behavior CUDA; giữ phân biệt này trong kết quả.

### P05 — V343 DATA power/obs

**Read-only; chưa chạy lại.**

`tests/test_v343_data_power_frame.py::test_real_warp_data_power_battery_kahan_and_100mw_baseline_parity` dùng DATA .1W và .5W, kiểm positions/reward bằng nhau, rồi kiểm toàn bộ obs gần bằng trong2e-7. Comment ngay trước assertion nói obs có pin và phải đổi theo công suất. Kết luận “battery obs tolerance” của report chưa có feature-index receipt; difference20/6588 không đủ để biết tất cả đều là feature năng lượng được phép đổi.

Kiểm tiếp: log index/value của differences; đối chiếu schema obs; giữ strict equality cho feature không được phép đổi; tính expected battery/energy từ airtime/PA thật. Trước phép so Kahan, cast battery và compensation riêng sang float64 rồi mới trừ; biểu thức hiện tại trừ FP32 xong mới cast không phục hồi phần sub-ULP đã mất. Nếu cần kiểm .1W baseline parity, phải so hai cấu hình cùng .1W; so .1W với .5W là kiểm tác động công suất.

### P06 — V165 live historical probe

**Read-only; chưa chạy lại.**

Failure trước mắt là q_expiry shape192 so với64 trong probe cũ. Behavioral assertion sau đó yêu cầu toàn bộ JSON live bằng fixture V163. Một fixture layout đã hỏng không chứng minh parity trace còn đúng; ngược lại cũng chưa chứng minh capture path lỗi.

Giữ fixture/probe lịch sử bất biến. Có thể dựng probe hiện hành dùng layout mới và oracle được scope rõ, rồi chạy lại default capture/off, order, TTL, ACK. Sau khi vượt lỗi shape, phải adjudicate từng difference còn lại; không thay mọi expected output bằng output mới.

### P07 — V85/V86 fixture full observation

**Read-only; chưa chạy lại; chưa review learner implementation trong nhiệm vụ này.**

Hai test tạo obs518D toàn0 rồi chỉ gán mask và route flag. Pair2_A quy failure cho alive/obs gating mới. Đọc test xác nhận fixture có các trường còn0, nhưng reviewer không đọc sâu learner do phạm vi được giao. Root cần chỉ rõ field alive/radio theo schema và regression đặt alive true/false độc lập trước khi sửa test. Không gọi hai ca này là đã chứng minh obsolete chỉ dựa vào report.

## 4. Supersession có sourceproof, cùng giới hạn

### P08 — Lifecycle V246: thay riêng telemetry/scratch

**Read-only; chưa chạy lại.**

Disk penalty: `tests/test_v394_domain1_fixes.py::test_d1_11_disk_excess_respects_blocked_world` đặt penalty9.5 và blocked1 rồi bắt về0. `disk_penalty_v388.py::_v215_post_reward_disk_excess_open` triển khai đúng clear này. V246 fail ở snapshot toàn trạng thái sau terminal, không phải penalty bước đầu. Nên giữ freeze physical state/reward hợp lệ, nhưng kiểm explicit telemetry penalty0 ở blocked step theo D1-11.

Destination: `tests/test_v394_domain2_fixes.py:253–265`, `test_d2_10_legacy_resolver_drops_stale_destination_on_failed_or_blackout`, đặt dest6, failed=[1,0], maskzero và yêu cầu toàn bộ dest=-1. `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md:117–118` ghi rõ xóa stale dest. Đây là chứng cứ contract mới cho phép, và yêu cầu, scratch destination đổi khi resolver xử lý failed lane. AGENTS và `docs/PROJECT_ENGINEERING_CONTRACT_20261125.md` không có cam kết bytewise-freeze mọi scratch.

**Kết luận riêng dest: read-only; chưa chạy lại, nhưng không coi0→-1 là bug hiện hành.** Test cũ cần ngoại lệ có tên cho scratch dest và assertion explicit=-1; không bỏ toàn bộ check lane isolation. Không gọi reset initializes=-1 vì allocation vẫnzeros.

### P09 — Energy reserve: 6 elements

**Read-only; chưa chạy lại.**

`mission_v80.py:204–227` tính radio bound từ TX/RX cộng ACK sidecar capacity, rồi steady hoặc acceleration theo flag, và margin1.00001. `SOURCE_PHY_ACK_CAP=8` cùng PA max3W giải thích chính xác24J phần cộng trong số lịch sử. `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md` D1-02 và `audit/domain5/D5_ORIGINAL_FIX_PLAN.md` D5-17 ghi lý do conservative bound. `tests/test_v394_domain3_energy.py::test_d3_18_radio_reserve_covers_concurrent_ack_and_rx` kiểm reserve bao phủ ACK/RX.

Các equality với steady804.638 đã stale so với model reserve hiện hành. Tuy nhiên budget bảo thủ không phải phép đo energy tiêu hao thực, và D5-17 có giới hạn formal proof lịch sử. Giữ energy conservation, phân biệt actual consumption, retirement reserve và acceleration opt-in; không làm xanh bằng cách thay expected thành một số đọc từ chính implementation.

### P10 — FOV: 7 elements

**Read-only; chưa chạy lại.**

`audit/domain5/D5_ORIGINAL_FIX_PLAN.md` D5-05, dòng714 trở đi, yêu cầu invisible/dead peer padding(1,1,1), tách khỏi collision ở0, và building offset `(x-bx)/map_m`. Source `zhang_peer_fov_v333.py`, `zhang_peer_fov_v336.py`, `zhang_building_fov_v285.py` thực hiện semantics đó; `tests/test_v394_domain5_fixes_p1p2.py` có sentinel/dead-observer cases.

V333/V336 zero-slot expectations và V285 opposite sign có supersession được ghi. Khi cập nhật test giữ oracle visibility, FOV boundary, altitude scaling và no-oracle; chỉ thay thành phần đã được đặc tả. Test mang tên “historical frozen” không được âm thầm đổi ý nghĩa frozen: nếu vẫn muốn tái lập historical behavior, chạy với source historical tương ứng.

### P11 — C3 / once-per-cell: 2 elements

**Read-only; chưa chạy lại.**

V353 cố tình SILENT bước0 nhưng bắt cognitive>0. Contract D2-03/D2-07 chuyển production reward sang GCS scope và once-per-cell/truth gating, có `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md` và tests D2. Vì vậy local-only knowledge ở bước SILENT không đủ để được cognitive reward theo C3.

V366 so `asdict` của hai factories với defaults khác nhau; report lịch sử ghi once_per_cell true/false. D2-07 mô tả giữ legacy ablation có chủ ý và production once-per-cell. Test cần cùng explicit scientific settings cho so-parity, hoặc kiểm default khác theo contract, thay vì bắt hai defaults bất biến giống nhau. Các phần packet/layout parity còn giá trị và phải giữ.

### P12 — HELLO RX timestamp: supersession có thật nhưng còn candidate bug

**Read-only; chưa chạy lại.**

`audit/domain4/D4_ORIGINAL_FIX_PLAN.md:500–507` D4-11 yêu cầu timestamp successful RX-end cho Greedy, DSDV, Neighbor82 và CPU. Route expiry tính từ RX-end, nên TX-start cache timestamp khiến cache hết hạn trước route.

`mac_delivery_v383.py:56,65` và `routing_v312.py:222` dùng now. Hai failure V312/V331 kỳ vọng TX timestamp có lý do thay thế rõ.

**Candidate hiện hành cần tái hiện:** `routing_v312.py:293` trong `_v377_receive_neighbor_only` vẫn gán `hello_active_at_us` (TX). `mission_v89_hello_peer.py:73–77` loại cache khi `now - hello_rx_at_us >= ROUTE_TTL_US`; route của cùng peer ở dòng288 là RX+TTL. D4 report dòng25 lại ghi CPU_PASS/RX cache successful decode. `audit/v397_followup/ISSUES_142_V397.csv` ghi D4-11 có0 named tests và không được re-prove riêng.

Reproducer đề nghị: Neighbor82 accepted HELLO, TX80, RX100, rồi query tại `80+ROUTE_TTL_US+1`, trước `100+ROUTE_TTL_US`. Assert route live và peer observation/mask vẫn live cho đến RX deadline; thêm duplicate/rejected-sequence không refresh, hai-hop route không hồi sinh direct cache, boundary RX+TTL phải expire. `tests/test_v383_hello_cache_freshness.py` hiện giữ expected80; nó không phải proof RX timestamp và cần được adjudicate cùng reproducer.

Đây là mâu thuẫn source/spec trực tiếp, chưa là kết quả RED thực thi mới. Không đóng D4-11 chỉ từ report cũ.

### P13 — V248 AoI confirmation

**Read-only; chưa chạy lại.**

Plan D2-12 ở `audit/domain2/D2_ORIGINAL_FIX_PLAN.md:722–774` phân biệt freshest cell pair cho mapwide AoI với packet-trigger pair cho first confirmation. `mission_v79_kernels.py:411–416` đã dùng trigger pair. Assertion reward theo freshest pair của V248 đã bị đặc tả mới thay thế; các assertions về freshest pair monotonic trong cùng test vẫn còn giá trị.

Giới hạn còn mở:

- `environment/transition.py:173–180` CPU reference vẫn tính confirmation reward từ freshest pair, với comment “Match Warp”. `tests/test_v72_environment_regressions.py::test_first_confirmation_uses_paired_freshest_reception_even_with_older_support` còn bắt reward6 và latency0. Đây là mismatch hai implementation được thấy bằng đọc source; chưa đo reproduction mới.
- Test hiện hành `test_v394_domain2_delivery.py` xác minh trigger buffers và gcs_latest, chưa trực tiếp chạy reward stale-confirmation như test tên `test_d2_12_stale_confirming_upload_and_non_ewma_sync` được mô tả trong plan. Không tìm thấy test mang tên đó trong source tests đã rà.
- Cần kiểm thêm một tick có nhiều novel packets: field trigger hiện bị ghi mỗi accepted novel entry, nên phải xác định “trigger” là last novel trước reward evaluation hay packet đầu tiên làm vượt threshold. Chưa suy diễn scientific contract nếu chưa có định nghĩa.

Khuyến nghị root dùng test V248 làm actual World reward reproducer với oracle mới có giải thích, rồi quyết định scope CPU reference. Không khẳng định CPU/Warp parity từ việc chỉ cập nhật expected reward.

### P14 — Queue/layout/mode support

**Read-only; chưa chạy lại.**

`layout_v67.py:22` ghi `Q_V67_MAX=200`, active_slot int16, q_count/order uint8; dòng272–273 kiểm1..200. V297 reject200 và V75 reject128 không còn khớp representation. V79 params cũng cho queue_capacity1..200. Nhưng V79 YAML vẫn requires fusion sum; không nên gộp mọi failed assertRaises thành zhang_max support.

Network raw-count mode được sử dụng trực tiếp ở các tests D2 hiện hành, gồm `test_v394_domain2_delivery.py::raw_net` với `aoi_ewma=False`. Assertion V72 đòi constructor reject mode này đã stale. Test raw-count đúng cần kiểm dedup/novelty/ACK thật thay cho chỉ no-raise.

Memory V69/V70/V75/V76 hardcode tổng bytes/budget của layout cũ. Expanded q_expiry, ACK sidecars, timestamp buffers là thay đổi source nhìn thấy. Memory budget tăng không tự đồng nghĩa bug; nhưng một mục tiêu “<1GiB” thực sự không đạt thì phải báo budget mới, không gọi hardware-fit đã được đo. Giữ kiểm inventory bytes từ dtype/shape độc lập, capacity limits và actual allocation preflight.

### P15 — CUDA validator

**Read-only; chưa chạy lại.**

V367 bắt mọi radio CUDA params raise. Source hiện không có blanket guard đó; moving PHY vẫn yêu cầu `allow_unverified_cuda_v330=True` ở `mission_v80.py:124–126`. Tài liệu D5-01 và V397/V398 ghi mục đích mở probe CUDA có kiểm soát. Đây chỉ là supersession validator, không phải CUDA World smoke PASS. Không dùng CPU unit test này để thay evidence hardware.

### P16 — Route fraction V72

**Read-only; chưa chạy lại.**

`environment/observations.py:92–114` lấy active routes và chuẩn hóa bằng actor_n, là số destination khác self trong mạng actor_n+GCS. Với3 UAV, một route là1/3; test cũ đòi1/4. Lý do toán học hợp lý vì self không phải destination có route. Tuy nhiên review chưa tìm được regression mới hay spec supersession cụ thể cho field13 ngoài implementation.

Giữ mục này cần oracle semantic rõ: route cardinality có loại self, chỉ positive-hop/nonexpired, denominator n_radio-1; phải test full reachable fraction1, expiry boundary và observation không prune state. Không chỉ sửa .25 thành1/3 mà bỏ invariants.

## 5. Provenance/inventory và những phần chưa đủ proof

### P17 — Frozen pins, generator và history

**Read-only; chưa chạy lại.**

V158 kiểm ba historical evidence files rồi 33 frozen source hashes. Failure `assert all` cho biết hash set không còn match; không cho biết mọi digest difference đã được authorized/lineage mapped. V173 và V182 gọi cùng `frozen_pin_checks` gồm6pins. Việc code tiếp tục phát triển giải thích khả năng mismatch nhưng chưa đủ để ký all clear. Giữ old manifests; map current change sang release/patch receipt, hoặc chạy historical tests trên source đúng version. Không rewrite evidence hashes để giả như source cũ còn nguyên.

V311 tampering: `generate_v311_uavnetsim_source.py::build_snapshot` đọc `UPSTREAM_COMMIT` từ `v309_uavnetsim_borrowed_contract.py:18`, vẫn c2703f24eb58cdb557a5f67ded5c7b0368a964ed; kiểm HEAD và từng Git object. Return2 ở khâu tạo temporary output không cho biết tamper detection hỏng. Restore prerequisite checkout/provenance đúng hoặc thiết kế verification portable có receipt, rồi chạy test. Đây thuộc dependency/provenance blocker, không thuộc scientific contract obsolete.

### P18 — Inventory/G10 statuses

**Read-only; chưa chạy lại.**

V60 forbids configs ngoài data/learners/actions, notebooks và third_party. `docs/PROJECT_ENGINEERING_CONTRACT_20261125.md` có scope note nói tree hiện giữ historical reports/scripts; AGENTS yêu cầu legacy-debt inventory, không cho xóa history tùy tiện. Tuy vậy từng root config mới có thuộc active entrypoint hợp lệ hay chưa vẫn cần inventory receipt. Không blanket xóa tests/no-op chỉ vì source có thêm file.

V359 function `test_g10_fingerprint_is_not_accidental_g09_replacement` bắt first10 LOCKED_CPU và tất cả sau đó PENDING. `docs/V349_INCREMENTAL_AUDIT/gates.json` đã ghi G11 LOCKED_CPU, G12 PENDING. Đây là stale progress-state expectation; không sửa digest nào để giải quyết identity này. Trạng thái LOCKED_CPU lịch sử cũng không tự áp dụng cho current changed source.

V65 hai grep-based learner guards nằm ngoài phạm vi reviewer này. Regex không tìm thấy chuỗi không chứng minh semantic property biến mất; cũng chưa chứng minh semantic property còn đúng. Giữ pending và chuyển cho root khi đến vấn đề learner liên quan, không dán obsolete từ tên file cũ.

## 6. Bảng 51 identities và phán quyết chỉ đọc

Mỗi dòng dưới đây đều có trạng thái **read-only; chưa chạy lại**. “Spec đã đổi” chỉ nói có bằng chứng supersession cho phần assertion cụ thể, không nói cả testcase hiện pass hoặc production không còn lỗi.

| # | Test identity đúng theo JSON V397 | Phán quyết và proof | Trạng thái |
|---|---|---|---|
| 1 | `tests.test_v158_scenario_e2e_hardening::test_v158_reproducible_historical_evidence_inside_git_source` | P17: historical hash provenance chưa đủ lineage proof; giữ manifests, không tự cập nhật digest. | Read-only; chưa chạy lại. |
| 2 | `tests.test_v162_heldout_init_stream_and_upstream_airtime::test_heldout_warp_initialization_borrows_active_torch_cuda_stream` | P04: AST test không nhận IfExp; stream contract vẫn còn. | Read-only; chưa chạy lại. |
| 3 | `tests.test_v165_capture_packet_event_semantics::test_old_original_v163_probe_live_runs_on_capture_modified_kernel_with_flag_implicitly_off` | P06: fixture layout blocker; parity trace phía sau chưa adjudicate. | Read-only; chưa chạy lại. |
| 4 | `tests.test_v173_canonical_baseline_launch::test_v173_preserves_six_frozen_pins` | P17: provenance6pins; cần source-version mapping. | Read-only; chưa chạy lại. |
| 5 | `tests.test_v182_kaggle_pip_cwd::test_notebook_tracks_fixed_source_without_touching_frozen_files` | P17: cùng6pins; lỗi không chứng minh pip-cwd hay notebook sai. | Read-only; chưa chạy lại. |
| 6 | `tests.test_v246_lifecycle::test_first_physical_disk_penalty_applies_once[cpu]` | P08: D1-11 chủ động clear blocked-step telemetry; giữ first-step penalty và physical freeze. | Read-only; chưa chạy lại. |
| 7 | `tests.test_v246_lifecycle::test_bad_selected_reset_has_no_warmup[cpu-False]` | P08: D2-10 yêu cầu clear scratch dest=-1 ở failed lane; không phải reset initializes=-1. | Read-only; chưa chạy lại. |
| 8 | `tests.test_v248_network_aoi_phy::test_gcs_freshest_generation_and_rx_timestamp_stay_paired[cpu-90]` | P13: D2-12 đổi confirmation reward; giữ freshest-pair invariant, mở CPU-reference mismatch. | Read-only; chưa chạy lại. |
| 9 | `tests.test_v285_zhang_building_fov::test_v285_only_locally_detected_buildings_and_footprint_intersection[cpu]` | P10: D5-05 đổi dấu building offset; giữ visibility/footprint oracle. | Read-only; chưa chạy lại. |
| 10 | `tests.test_v297_current_upstream_warp_parity::test_queue_capacity_200_is_not_supported_in_current_warp_layout` | P14: queue200 hiện support bằng representation int16/uint8. | Read-only; chưa chạy lại. |
| 11 | `tests.test_v311_uavnetsim_single_source::test_generated_source_tampering_fails_closed` | P17: upstream/provenance prerequisite fail trước tamper phase. | Read-only; chưa chạy lại. |
| 12 | `tests.test_v312_uavnetsim_route_port::test_greedy_best_neighbor_original_uavnetsim[cpu]` | P12: Greedy RX timestamp theo D4-11; Neighbor82 claim liên quan còn mâu thuẫn. | Read-only; chưa chạy lại. |
| 13 | `tests.test_v323_original_channel_cca_sinr::test_original_source_multichannel_cca_sinr[6-6-cpu]` | P01: q_dst fixture thiếu; giữ upstream CCA/SINR oracle. | Read-only; chưa chạy lại. |
| 14 | `tests.test_v323_original_channel_cca_sinr::test_original_source_multichannel_cca_sinr[6-11-cpu]` | P01: q_dst fixture thiếu; giữ upstream CCA/SINR oracle. | Read-only; chưa chạy lại. |
| 15 | `tests.test_v323_original_channel_cca_sinr::test_original_source_multichannel_cca_sinr[11-6-cpu]` | P01: q_dst fixture thiếu; giữ upstream CCA/SINR oracle. | Read-only; chưa chạy lại. |
| 16 | `tests.test_v323_original_channel_cca_sinr::test_original_source_multichannel_cca_sinr[11-11-cpu]` | P01: q_dst fixture thiếu; giữ upstream CCA/SINR oracle. | Read-only; chưa chạy lại. |
| 17 | `tests.test_v324_randomized_source_channel_cca::test_128_random_original_channel_busy_vs_warp[cpu]` | P01: cùng fixture q_dst/channel; chạy lại đủ128 probes. | Read-only; chưa chạy lại. |
| 18 | `tests.test_v329_network_source_parity_fixes::test_data_late_rx_matches_source_delivery` | P02: synthetic finish thiếu overlap state; không bỏ late-RX contract. | Read-only; chưa chạy lại. |
| 19 | `tests.test_v329_network_source_parity_fixes::test_late_source_data_included_in_pdr_numerator` | P02: cùng helper, cần frame hợp lệ và PDR oracle. | Read-only; chưa chạy lại. |
| 20 | `tests.test_v331_hello90_actor60_cpu::test_hello90_and_110_both_update_real_dsdv_neighbor_route` | P12: DSDV RX timestamp theo D4-11; report cite nhầm Neighbor82 test. | Read-only; chưa chạy lại. |
| 21 | `tests.test_v333_zhang_peer65_vmax40_amax5_cpu::test_peer_sensor_fov_boundary_slots_and_no_oracle` | P10: sentinel1 theo D5-05; giữ boundary/no-oracle. | Read-only; chưa chạy lại. |
| 22 | `tests.test_v333_zhang_peer65_vmax40_amax5_cpu::test_peer_fov_randomized_numpy_oracle_per_agent_and_world` | P10: cập nhật sentinel trong independent oracle, giữ randomized visibility. | Read-only; chưa chạy lại. |
| 23 | `tests.test_v336_alt100_dynamic_fov_cpu::test_peer_fov_scales_with_just_altitude[50.0-50.0-50.0]` | P10: sentinel đã đổi; altitude/FOV relation vẫn phải kiểm. | Read-only; chưa chạy lại. |
| 24 | `tests.test_v336_alt100_dynamic_fov_cpu::test_peer_fov_scales_with_just_altitude[75.0-75.0-75.0]` | P10: sentinel đã đổi; altitude/FOV relation vẫn phải kiểm. | Read-only; chưa chạy lại. |
| 25 | `tests.test_v336_alt100_dynamic_fov_cpu::test_peer_fov_scales_with_just_altitude[100.0-100.0-100.0]` | P10: sentinel đã đổi; altitude/FOV relation vẫn phải kiểm. | Read-only; chưa chạy lại. |
| 26 | `tests.test_v336_alt100_dynamic_fov_cpu::test_historical_v334_peer200_remains_frozen_and_distinct_from_v336_100m` | P10: helper shared đã đổi sentinel; frozen-history claim cần source lịch sử đúng. | Read-only; chưa chạy lại. |
| 27 | `tests.test_v343_data_power_frame::test_real_warp_data_power_battery_kahan_and_100mw_baseline_parity` | P05: oracle obs tự mâu thuẫn; chưa chứng minh mọi difference hợp lệ. | Read-only; chưa chạy lại. |
| 28 | `tests.test_v353_full_flow_gate::test_full_flow_stage_trace_and_selective_reset_from_fresh_world` | P11: C3 không trả local-only cognitive ở SILENT t0; giữ integration assertions. | Read-only; chưa chạy lại. |
| 29 | `tests.test_v358_g09_energy_conservation::test_rx_below_max_tx_does_not_change_conservative_reserve[False-0.0-0.0]` | P09: ACK reserve+safety margin, không mặc nhiên acceleration. | Read-only; chưa chạy lại. |
| 30 | `tests.test_v358_g09_energy_conservation::test_rx_below_max_tx_does_not_change_conservative_reserve[True-0.0-0.0]` | P09: ACK reserve+safety margin, không mặc nhiên acceleration. | Read-only; chưa chạy lại. |
| 31 | `tests.test_v358_g09_energy_conservation::test_rx_below_max_tx_does_not_change_conservative_reserve[True-0.2-0.25]` | P09: ACK reserve+safety margin, không mặc nhiên acceleration. | Read-only; chưa chạy lại. |
| 32 | `tests.test_v358_g09_energy_conservation::test_rx_below_max_tx_does_not_change_conservative_reserve[True-1.0-3.0]` | P09: ACK reserve+safety margin, không mặc nhiên acceleration. | Read-only; chưa chạy lại. |
| 33 | `tests.test_v358_g09_source_gate::test_low_radio_profiles_preserve_exact_original_reserve` | P09: obsolete exact-bound equality; cần independent current-bound oracle. | Read-only; chưa chạy lại. |
| 34 | `tests.test_v359_g10_gate_lock::test_g10_fingerprint_is_not_accidental_g09_replacement` | P18: G11 đã LOCKED_CPU, không còn PENDING; không phải hash assertion. | Read-only; chưa chạy lại. |
| 35 | `tests.test_v366_v365_integration_audit::test_v365_matches_all_v364_scenario_configuration_and_network_layout` | P11: defaults once-per-cell khác; so parity cần explicit same config. | Read-only; chưa chạy lại. |
| 36 | `tests.test_v367_cpu_world_cuda_learner::test_full_cuda_world_radio_still_rejected_without_parity` | P15: blanket CPU-only validator đã đổi; CUDA World vẫn cần smoke thật. | Read-only; chưa chạy lại. |
| 37 | `tests.test_v371_fair100mw_endurance::test_real_110byte_hover_100vs500mw_last_nonzero_and_no_reserve` | P09: reserve equality stale; endurance/conservation phía sau chưa được chứng minh. | Read-only; chưa chạy lại. |
| 38 | `tests.test_v60_scenario_boundary::test_single_canonical_seven_radio_scenario` | P18: old root inventory; cần map current artifacts, không blanket bỏ guard. | Read-only; chưa chạy lại. |
| 39 | `tests.test_v60_scenario_boundary::test_release_source_has_no_old_config_or_notebooks` | P18: history/inventory policy thay đổi một phần; cần receipt từng loại retained files. | Read-only; chưa chạy lại. |
| 40 | `tests.test_v65_regressions.TestV65AlgorithmStaticGuards::test_factorized_candidate_supports_compact3_and_2d_motion` | P18: learner grep ngoài phạm vi; chưa adjudicate semantic property. | Read-only; chưa chạy lại. |
| 41 | `tests.test_v65_regressions.TestV65AlgorithmStaticGuards::test_masac_learner_never_unconditionally_zeroes_last_continuous_dim` | P18: learner grep ngoài phạm vi; chưa adjudicate semantic property. | Read-only; chưa chạy lại. |
| 42 | `tests.test_v69_unified_regressions.TestV69WarpModulesAndParity::test_v67_warp_memory_and_executable_methods` | P14: old byte total/layout/budget; giữ executable API checks. | Read-only; chưa chạy lại. |
| 43 | `tests.test_v70_memory_report::test_budget_matrix_reports_per_configuration_and_distinguishes_vram` | P14: <1GiB expectation không còn đạt; báo current budget, không suy hardware-fit. | Read-only; chưa chạy lại. |
| 44 | `tests.test_v72_environment_regressions::test_route_telemetry_counts_only_live_positive_hop_routes_without_pruning` | P16: denominator n_radio-1 hợp lý nhưng chưa có supersession proof riêng; cần semantic oracle. | Read-only; chưa chạy lại. |
| 45 | `tests.test_v72_warp_execution::test_full_relay_queue_does_not_record_custody_before_admission` | P03: expiry32→96 fixture mismatch; custody oracle vẫn cần chạy. | Read-only; chưa chạy lại. |
| 46 | `tests.test_v72_warp_execution::test_raw_count_mode_is_explicitly_unsupported_by_generation_only_ack_layout` | P14: mode raw-count đã support/test ở D2; kiểm semantics mới thay no-raise. | Read-only; chưa chạy lại. |
| 47 | `tests.test_v75_audit_fixes.TestV75AuditFixes::test_v75_3_dynamic_q_cap_and_int8_ceiling_guard` | P14: byte totals và int8-ceiling giả định cũ; active_slot hiệnint16. | Read-only; chưa chạy lại. |
| 48 | `tests.test_v76_scenario_audit::test_audit_all_critical_domains_and_noise_delta` | P14: bytes_per_env cũ; không mặc định mọi finding khác đã đúng sau sửa số. | Read-only; chưa chạy lại. |
| 49 | `tests.test_v79_audit_and_parity_contracts.TestV79AuditAndParityContracts::test_v79_params_zhang_max_disables_aoi_eta_and_fails_closed` | P14: nhiều assertRaises; queue128 stale, YAML zhang_max vẫn bị reject; cần traceback cụ thể. | Read-only; chưa chạy lại. |
| 50 | `tests.test_v85_canonical_baseline_and_scenario_audit.TestV85CanonicalBaselineAndScenarioAudit::test_v85_event_driven_comm_priority_zero_oracle` | P07: full-obs fixture zeros; chưa review learner gate, giữ pending. | Read-only; chưa chạy lại. |
| 51 | `tests.test_v86_canonical_numerical_contracts::test_gcs_route_priority_uses_observed_route_validity` | P07: cùng fixture alive/schema cần xác minh; giữ priority contract. | Read-only; chưa chạy lại. |

## 7. Thứ tự root có thể xử lý sau CPU inventory

**Read-only; chưa chạy lại.** Đây là thứ tự đề nghị, không phải các job đã được reviewer khởi động:

1. Hoàn tất inventory hiện tại, giữ receipt và source hash trước mọi sửa.
2. Tái hiện candidate D4-11 Neighbor82 timestamp boundary riêng; xác định spec đúng rồi RED→GREEN→regression, giữ rejected/duplicate sequence behavior.
3. Sửa CCA fixture, chạy lại oracle upstream, xử lý mọi mismatch còn lại trước khi sang late RX.
4. Sửa late-RX harness hiện hành, giữ negative-control V328 lịch sử; kiểm delivery và PDR.
5. Sửa custody queue fixture và chạy queue full→free-slot retry oracle.
6. Xử lý V343 bằng feature-index/energy evidence, không tăng toàn tensor tolerance.
7. Cập nhật lifecycle test đúng D1-11/D2-10; kiểm explicit telemetry/scratch và toàn bộ physical sibling isolation.
8. Xử lý AoI reward/CPU-reference scope; giữ cả freshest pair và trigger pair contracts có tên rõ.
9. Chạy từng nhóm spec migration và static/inventory/provenance sau khi prerequisite phù hợp. Không gom mọi failure vào một blanket skip.

Không có căn cứ trong review này để nói toàn repo PASS, 177 failures đều vô hại, hay hai code bugs là toàn bộ bug còn tồn tại. Các thử nghiệm mới và full CPU inventory của root cần được ghi thành evidence riêng, không ghi đè kết quả V397/V398.
