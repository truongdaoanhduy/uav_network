# V384 — tiếp tục thực thi kiểm toán V382/V383, vòng sửa CPU có bằng chứng (2026-12-10)

## Nguồn và phạm vi
- Cơ sở bất biến: V382 SHA `10403e81e139f701a79aff172b344faed553edb3`; V383 SHA `a2b804ac563cccde7ddac66fec94ab354f71e75d`.
- Bảng gốc có **116 mục báo cáo**; V383: 49 FIX_REPRODUCED_CPU, 29 PARTIAL_OR_CONTESTED, 37 NOT_INDEPENDENTLY_VERIFIED, 1 ALLEGATION_REFUTED_BY_CPU.
- V384 đọc phương án thực trong `V382_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip/04_synthesized_root_cause_fixes/domainV*.md` và thử trên source thật. Không coi phương án đề xuất là bằng chứng chạy được.
- Chỉ CPU: Warp CPU thực, không CUDA, không tuyên bố convergence MATD3 hay parity packet trace đầy đủ với UavNetSim.

## Root cause, các phương án sửa và bằng chứng

### V382-V3-C23 / V382-V4-C04 — Moving PHY 100 lát xóa tích lũy radio và nhân ngân sách sự kiện 100 lần
- RED: `step_v67_unfailed` reset 7 biến năng lượng/airtime ở đầu *mỗi* 10ms slice; `max_events` được cấp lại cho mỗi slice. Một timestep 1s (100 slices) có thể tràn ngân sách mà không bị bắt.
- Phương án của báo cáo V382: `clear_accum` chỉ clear ở slice đầu. Áp dụng vào `events_v67.py`, `runtime_v67.py`, `mission_v80.py` V383. Sửa thêm gốc của lỗi `max_events`: snapshot `event_count` một lần đầu bước, trừ sự kiện đã tiêu ở mọi slice còn lại, đánh dấu overflow khi vượt.
- GREEN: `test_v384_remaining_wave1.py` so sánh unsliced vs 100 slices về airtime/time/events và test `max_events=30` phải overflow. Lưu ý: phép thử constant geometry này **không chứng minh** dynamic 3D scene tương đương UavNetSim.
- V382 plan nói reset `hello_tx_airtime_us[e, r+n]` nhưng V383 mảng chỉ dài `n_radio`: KHÔNG áp dụng thay đổi truy cập vượt biên.

### V382-V3-C08 — PDR bị ô nhiễm cohort do `_qpush_v67` bị từ chối
- RED: `inject_v67.py` gọi `pdr_offer_v251` (tăng offered **và đăng ký cohort**) trước khi MAC quyết định nhận. Với queue đầy, offer vẫn bị ghi như một cohort có thể đến và có thể gây alias `pdr_invalid`.
- Báo cáo V382 đề xuất chuyển toàn bộ offer xuống sau queue và ép `offered==admitted`. **Không áp dụng nguyên xi**, vì đây là định nghĩa MAC-admitted PDR khác với application-offered E2E PDR; bỏ queue-full ra mẫu số làm PDR cao giả tạo.
- V384 thay thế: vẫn tăng `pdr_gcs_offered` cho gói ứng dụng xuống mạng, chỉ đăng ký cohort/ `pdr_gcs_admitted` sau `_qpush >=0`. Tách `pdr_register_admitted_v384`; giữ `pdr_offer_v251` cho benchmark gọi trực tiếp (offer bảo đảm admitted).
- GREEN: `test_v384_pdr_queue_full.py` kiểm queue-full nhiều lần, `pdr_gcs_offered=5`, `admitted=1`, không phantom ring/cohort, không invalid; kiểm source accepted vẫn được receiver credit, cả legacy bucket và V308 ring. Định nghĩa PDR cần ghi rõ trong bài báo và report; nếu so MAC-only PDR thì dùng admitted/received riêng.

### V382-V5-C05 — radio shaping không mask môi trường bị failed
- RED: shaping cộng bonus evidence, energy penalty, retry cho world đã failed, dù mission reward đã bị chặn.
- V384: thêm `failed` tùy chọn cho `_reward_from_novel_gcs_evidence_v362`, mask đúng shaping, giữ nguyên mission term; hai training callers đều truyền world `failed` tại bước đó.
- GREEN: `test_v384_remaining_wave1.py` kiểm reward của một world failed đúng mission reward dù counters thay đổi.

### V382-V5-C21 — NaN DS ở biên `m_F=1` / `m_E=1`
- RED: `0 * (-inf)` trong Warp DS evidence khi một mẫu hoàn toàn chắc chắn.
- GREEN: phân loại certainty trước phép nhân, xử lý absolute conflict bằng vacuous `(0,0,1)`, các trường hợp biên / tổng mass bằng 1 và hữu hạn.

### V382-V3-C14 / V382-V4-C20 — RX tiêu thụ điện nhưng gói lỗi/overhearing bị coi IDLE
- RED: `test_v384_rx_union_energy.py` với một và hai nguồn chồng lấn cho `rx_decoded_airtime_us=0` trước khi có decode event; trong thực tế radio còn RX tín hiệu.
- Lưu ý: đường V383 thực hiện `_source_overlap_energy_v319` trong `kernels/source_overlap_v383.py`, **không** còn ở `mac_v67.py` như diff V382; phải sửa đúng vị trí để không thêm lỗi parity.
- Đã xác nhận hướng kiểm thử: union theo thời gian, không sum gói; ưu tiên tín hiệu kênh nhận trên ngưỡng CCA, và không RX khi radio tự TX/ACK. Phần này cần test GREEN và hồi quy trước khi đóng.

## Một bất đồng test gốc không do V384
- `tests/test_v251_packet_pdr.py::test_ring_reuse_after_ttl_and_live_bucket_alias_invalidation` thất bại **ngay tại source V383 chưa sửa**: assert `pdr_invalid=[[1,0]]`, nhưng implementation để `[[0,0]]` khi slot cũ đã nhận (`seq` âm). Đã chạy baseline độc lập ở worktree V383, log `CPU_EVIDENCE/003_baseline_v383_v251_fixture.log`. Không đổi SHA test lịch sử để che đậy.
- 20 test khóa SHA/ancestor V349–V361 được loại minh bạch bằng chính danh sách V383; không đổi test để “pass” giả.

## Những lỗi chưa hoàn thành vẫn phải mở
- V4-C06: no-shield swept crossing hiện **opt-in** và giữ nguyên để không đổi baseline Zhang. V4-C08 vẫn partial vì vấn đề đối tượng cạn pin từ bước trước, không chỉ cuối bước, là lựa chọn model. V4-C09 test đã đóng phần sensing AoI/end-step; chưa có GPU parity.
- V3-C03: data mule Neighbor82 đã chọn Top-K newest với peer quota 1/4 và xoay tie bằng thời gian; **legacy V302/V340 không bị đổi**. Quota 1/4 là giả thiết model mới, cần ablation. Các mục chưa xong: V3-C09 event ordering/radio ID bias; V3-C10 half-duplex vs source ACK sidecar; V3-C18 ACK priority queue; V3-C24 gain symmetry.
- V5-C01/C02/C03 reward farming, fusion double count; V2-C15 chết sớm do năng lượng IDLE; V5-C06 active power normalization; legacy/optional mode & CUDA parity; 20k episodes + held-out multi-seed.
- **Không được gắn nhãn FIXED chỉ vì suite hồi quy vượt qua**; thiếu case cụ thể thì phải giữ `NOT_INDEPENDENTLY_VERIFIED`.

### V382-V3-C03 — data mule chọn `cid` thấp và làm đói bằng chứng peer
- RED: test thật Warp `test_v384_data_mule_topk.py` tạo dirty own 0..69 + cid300 gen700, dirty peer 0..69 + cid350 gen800; V383 chỉ đóng gói `cid=0..61`, không có peer.
- Phương án V382 chỉ chọn Top-K cho own-origin, nên vẫn làm peer đói khi own-origin luôn đầy. V384 chọn 2 tầng newest gen + quota peer 1/4 (nếu peer thiếu thì trả slot về own), tie generation quay vòng theo số giây mô phỏng thay vì cố định `cid` thấp.
- Để không phá benchmark frozen, áp dụng Top-K **chỉ với Neighbor82 (`dims.neighbor82_v377 != 0`)**. Legacy `test_v302_packet_capacity_profiles.py` buộc giữ old own-first semantics và giờ PASS; cả tests V340 peer dissemination vẫn PASS.
- GREEN: cid300/cid350 xuất hiện, peer có slot; `time=0` vs `62 s` với gen bằng nhau chọn những cid khác nhau; 17 tests focused V302/V340/V384 đều PASS. **Quota = modeling choice**, cần ablation và đo runtime ở 1024 env.

### V382-V4-C08 / V382-V4-C09 — final-step penalty, AoI sensor
- RED: `test_v384_no_shield_final_step.py`, một UAV tiêu pin ở cuối bước không bị phạt va chạm đã thực hiện (nếu *preflight disabled*); một UAV ở x=1005 m vẫn cập nhật DS cid 19,39 ở vùng AoI.
- Bản vá: `WarpParallelMissionV80` snapshot pin sau radio, trước propulsion của riêng No-Shield; dùng snapshot cho penalty, swept penalty (nếu optin) và cảm biến tick cuối. Chặn cảm biến ngoài `[0,1000]^2` ngay trong `_sense_visible_lane_v249`, không can thiệp động lực học hay policy.
- GREEN: 3/3 test mới, 10 test No-Shield/V284/V306 cũ. **Thận trọng:** world Neighbor82 active `energy_full_step_preflight=True` sẽ retire trước khi bay nếu pin không đủ, không được suy ra bug C08 xảy ra với config này. C08 còn partial do chưa quyết định collision với UAV đã cạn pin từ trước.

### V384 V3xx regression & ABI repairs
- Lần chạy sau RX patch trước ABI compatibility ghi 31 FAIL do thay chữ ký hàm Warp `_source_overlap_energy_v319` từ 5 thành 6 tham số. Đây là regression thật ở giao diện internal được 31 source parity tests sử dụng. Đã khôi phục wrapper V319 5 tham số và tách `_source_overlap_energy_v384` (6 tham số ngưỡng CCA), test source 23 PASS/10 CUDA skipped. Không giả mạo test.
- Lần sau Top-K, 1123 PASS/1 FAIL (20 deselected,68 skipped). Test `test_v302_packet_capacity_profiles.py` **cố ý khóa legacy own-first**; giữ nguyên legacy V302 khi `neighbor82_v377=0`, Top-K chỉ có ở active Neighbor82. Sau đó 17/17 tests targeted PASS.
- Hồi quy cuối cùng chạy lại toàn bộ `tests/test_v3*.py` + `tests/test_v384*.py` ngoại trừ 20 SHA-lock lịch sử (không xóa và không chỉnh); bản log và command ở `CPU_EVIDENCE/007_final_filtered_v3xx.log` & `007_final_regression_command.json`.
