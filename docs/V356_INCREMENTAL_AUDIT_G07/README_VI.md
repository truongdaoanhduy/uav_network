# V356 — Kiểm toán từng phần G07: DS/peer mule, GCS, E2E ACK và AoI

**Nhánh:** `experiment/v356-incremental-audit-g07-ds-e2e-20261208` từ commit V355 `8176f3930e9473eafe0cd8a65e717e03a0ffc7d9`. Thực thi trên Sandbox `/home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208`, bằng `/home/aduy/miniconda3/bin/python`; Warp CPU, không chạy CUDA. Kết quả do **cùng một trợ lý tự kiểm toán**, không phải code review độc lập.

## Phạm vi đã đối chiếu

1. Chuyển bằng chứng DS thực sự qua mạng UAV→peer, rồi một UAV khác mang evidence của UAV0 về GCS mà UAV0 không tự gửi app DATA trực tiếp lên GCS (V340 controlled peer+mule); giữ `origin/cell/generation` và chống cộng trùng các mẫu EWMA.
2. GCS tiếp nhận DATA packed 8-byte/entry, lưu ledger của nguồn ban đầu. Nhận bản sao DATA sau mất ACK không được làm tăng `stats_gcs` hoặc bằng chứng lặp một cách giả tạo.
3. E2E ACK **ở tầng ứng dụng của dự án**, khác với `AckPacket` MAC theo hop của UavNetSim. Chỉ ACK từ đúng destination + đúng sequence + đúng snapshot đang chờ **còn hạn** mới được tính thành công và tăng `ack_origin_gen` cho đúng origin/cell/generation.
4. W1/W2/W4 có nhiều snapshot đang chờ, ACK ngược thứ tự không ghi nhầm, không rollback watermark. Invalid/stray/duplicate ACK và ACK sau tái sử dụng slot bị từ chối.
5. AoI ở GCS: với cấu hình EWMA **được runtime hỗ trợ**, cặp `gcs_latest[cell]`/`gcs_last_rx_us[cell]` phải giữ nguyên khi nhận bằng chứng thế hệ cũ đến sau, tăng khi có thế hệ mới hơn. Cùng thế hệ/không có thông tin mới không được làm giả thời điểm fresh. Chế độ non-EWMA của `WarpCompressedRadioNetworkV67` hiện từ chối bằng `NotImplementedError`; kiểm thử đã tôn trọng hợp đồng này thay vì nới hỗ trợ trái ý.

## Lỗi G07: ACK sau hết hạn pending vẫn được công nhận

**RED trước sửa:** `tests/test_v356_g07_ack_expiry.py`: 3 trạng thái ở `pending_expiry-1`, `pending_expiry`, `pending_expiry+1`. Kết quả **1 PASS/2 FAIL**: tại đúng hoặc quá hạn, `_deliver_e2e_ack_v67` vẫn tính `stats_e2e += 1`, đẩy `ack_origin_gen` và xóa pending do chỉ xét `pending_valid`, `seq`, `dst`; không hề kiểm tra expiry. Điều đó không nhất quán với chính selector/inflight/dirty cache đã coi pending hết hiệu lực khi `pending_expiry <= now`.

**Fix một điều kiện trong `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py`**: thêm `s.pending_expiry[e, rx, p] > s.now[e]` vào điều kiện xác thực ACK. Không đổi DSDV routing, PHY/SINR, CCA, ACK hop source hay gói DATA. ACK hợp lệ trước hạn vẫn được nhận; ACK tại/quá hạn không tăng success/watermark hoặc xóa pending; slot hết hạn sẽ được tái sử dụng ở injection tiếp theo. Đây là **hợp đồng timeout E2E của dự án**, không phải khả năng UavNetSim nguồn có sẵn.

**GREEN sau sửa:** 3/3 boundary PASS. 6/6 W1/W2/W4 cũ, 7/7 `test_v305_gpu_ack_e2e.py -k cpu` và test ACK giả/duplicate đều PASS; source peer/mule 3/3 PASS.

## Lịch kiểm thử chia nhỏ, không chạy toàn repo

| Hạng mục | Kết quả |
|---|---:|
| V340 peer DS/mule/anti-oracle | 3 PASS |
| GCS real packed DATA, delayed/duplicate E2E ACK | 7 PASS, 7 trường hợp CUDA không chọn |
| Pending W1/W2/W4 từ V305 | 6 PASS, 14 trường hợp khác không chọn |
| E2E ACK giả, duplicate / blackout, live pending mask | 3 PASS riêng |
| GCS AoI tests cũ | 9 PASS, 9 SKIP theo bộ chọn |
| PDR/dedup/AoI source thêm | 3 PASS |
| G07 TTL boundary mới | **3 PASS (2 RED trước sửa)** |
| G07 pair generation/AoI mới, EWMA-only | 1 PASS |
| Curated G07 closure gate (peer mule, GCS, ACK, W1/W2/W4, TTL, AoI) | **13 PASS** |
| G07 bắt buộc fresh full-flow reset→Actor→MAC/network→ledger/reward/battery→replay→reset | **3 PASS** |
| SHA/attestation guard G07 | 1 PASS |
| Cơ chế khóa liên tiếp/fail-closed | 11 PASS |

Không cộng các số trên làm một tổng số test độc lập vì nhiều hạng mục cố ý lặp các case đã dùng trong curated gate.

## Mở lại/khóa lại toàn bộ phần phụ thuộc, rồi khóa G07

Vì `mac_v67.py` thuộc SHA của G02–G06, **đã đánh dấu `REOPENED` trước khi chỉnh sửa**. G01 không có source thay đổi. Sau fix và test đỏ/xanh, mỗi gate được cập nhật SHA **chỉ cho file MAC đã được review**, tất cả các file SHA còn lại phải khớp cũ. G02→G06 được chuyển thành `CANDIDATE_CPU` theo thứ tự rồi gọi `close_gate_v353.py` **mỗi gate một lần**, buộc chạy test địa phương và một full-flow mới hoàn toàn.

| Gate | Local | Full-flow mới từ reset | Trạng thái |
|---|---:|---:|---|
| G01 | Không sửa source; SHA cũ VERIFIED | Bằng chứng full-flow V354 vẫn hợp lệ | `LOCKED_CPU` |
| G02 | 8 PASS | 3 PASS | `LOCKED_CPU` |
| G03 | 9 PASS | 3 PASS | `LOCKED_CPU` |
| G04 | 10 PASS | 3 PASS | `LOCKED_CPU` |
| G05 | 4 PASS | 3 PASS | `LOCKED_CPU` |
| G06 | 17 PASS | 3 PASS | `LOCKED_CPU` |
| **G07** | **13 PASS** | **3 PASS** | **`LOCKED_CPU`** |

Bản kê SHA và last attestation ở `docs/V349_INCREMENTAL_AUDIT/gates.json`. Bằng chứng mỗi lần chạy tại `docs/V353_FULLFLOW_CLOSURE/evidence/G02.json`...`G07.json`; G01 vẫn là file từ V354. `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py` đã xác minh **G01–G07 hợp lệ**.

100x solo **SELF-REVIEW** profile critical chạy bằng đúng Python của dự án, gồm diff, 13 G07 tests, 3 TTL invariant cases và 3 full-flow tests: **4/4 selected gates PASS**. Lần gọi ban đầu dùng venv thiếu Warp nên FAIL do interpreter, lần sau không khai báo property gate nên BLOCKED theo chính sách; kết quả cuối sau khi khai báo test invariant thực tế mới PASS. Báo cáo `/tmp/v356_100x_solo_audit.json` ở Sandbox, không phải report độc lập.

## Giới hạn nghiên cứu chưa được đóng

- **Không chạy CUDA** (thiếu NVIDIA driver trong Sandbox), chưa chứng minh CPU/GPU parity hay throughput 1.024 env. G08–G12 vẫn `PENDING`.
- G07 không chứng minh tính tối ưu DS uncertainty, chất lượng AOI theo thời gian dài, tất cả gói trễ/relay, channel fading, blackout động hoặc huấn luyện 20.000 episodes.
- E2E ACK của dự án **không phải UavNetSim nguyên bản**; các test nguồn UavNetSim về ACK hop vẫn là phạm vi G05. V340 peer+mule là cấu hình ứng dụng 3 lựa chọn, không chứng minh Actor recipient8 V345 đã học được hành vi mule tối ưu.
- PDR cohort V305 W2/W4 trên traffic nhiều offer/giây có giới hạn nguồn metric, không dùng như PDR có ý nghĩa nếu chưa sửa. Việc khóa G07 không khắc phục giới hạn này.

## Chạy lại đúng phạm vi

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v356_g07_ack_expiry.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v356_g07_gcs_aoi.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v356_g07_source_gate.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Tiếp theo G08 (CHƯA làm)**: Zhang movement, sensing FoV, no-shield reward/penalties và hệ quả trên mission. Sau mỗi lần khóa mới phải chạy lại full-flow từ reset.
