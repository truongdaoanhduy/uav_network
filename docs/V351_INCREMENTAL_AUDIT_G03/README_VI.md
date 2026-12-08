# V351 — G03: DATA recipient 8 nhãn, DSDV mask, nhận đúng đích qua mạng

**Nhánh:** `experiment/v351-incremental-audit-g03-recipient-20261208`, kế thừa V350. **Chỉ kiểm G03**, giữ G01/G02 đúng các SHA đã khóa, không chạy full repository.

## Contract và kiểm chứng

Action DATA rời rạc: `0=SILENT`, `1=UAV0` ... `6=UAV5`, `7=GCS`. Mỗi UAV bị mask **cấm gửi cho chính mình**. Peer phải có HELLO giải mã thành công còn TTL, có route DSDV chưa hết hạn và `dirty_dest`, local application mask cho phép, radio alive. Đây là mask cho **đích ứng dụng**, DSDV tự quyết next-hop. Lúc không có đích hợp lệ, vẫn có SILENT.

Kiểm thử `tests/test_v351_g03_recipient.py` dùng world thật, **1 env × 6 UAV**, seed44, 1 step khởi tạo HELLO/DS, sau đó UAV0 là UAV duy nhất phát DATA và các UAV khác SILENT. Source ledger `ledger_gen[receiver,origin,cell]` tại receiver cuối phải chứng minh gói của UAV0 chỉ tới **đúng** peer được chọn, không phải provider metadata hay oracle:

- Code2 → UAV1: evidence nguồn UAV0 chỉ xuất hiện tại UAV1.
- Code4 → UAV3: evidence nguồn UAV0 chỉ xuất hiện tại UAV3.
- Code6 → UAV5: evidence nguồn UAV0 chỉ xuất hiện tại UAV5.
- Code1 từ UAV0 (tự gửi): mask0, không có DATA đến peer hoặc GCS.
- Cache HELLO UAV1 bị hủy: code2 bị chặn ở injector dù DSDV route có thể vẫn còn.
- Route bị xóa, route hết hạn hoặc application mask tắt: code2 đều bị chặn **trước injection**, ngay cả khi HELLO còn hợp lệ.
- Code7 → GCS: nhận DATA tại GCS mà không giao nhầm peer.

**RED lỗi runtime mới:** không có trong phạm vi test này; 9/9 test G03 PASS ngay lần chạy đầu sau bổ sung các trường hợp biên. Không chỉnh sửa code `dest_v341.py`, `recipient_world_v341.py`, `inject_v67.py` vì không có bằng chứng bug cần sửa. Test V341 liên quan (6/6) PASS. Tổng 15 PASS trong hai nhóm kiểm thử nhỏ, không gộp toàn hệ thống.

## Khóa G03

`docs/V349_INCREMENTAL_AUDIT/gates.json` đánh dấu `G03=LOCKED_CPU`; SHA256 gắn với mã nguồn mask/resolver, ngõ inject và test G03. `tests/test_v351_g03_gate_lock.py` cố tình đưa SHA sai và khẳng định tool báo `LOCK_VIOLATION` (thay vì ghi lại SHA để né test). Các file shared `inject_v67.py` và module peer evidence thuộc nhiều gate; nếu G06/G07 cần sửa, phải **REOPEN G03** và chạy lại bài test G03 trước khi đóng.

**G01/G02 vẫn `LOCKED_CPU`**, chưa sửa file được khóa của chúng. G04–G12 đều `PENDING`.

Giới hạn: chỉ CPU, direct-neighbor test ở topology gần nhau với 100mW fixed HELLO/DATA; chưa chứng minh toàn bộ MAC ACK/retry, multi-hop DSDV, DS dedup hoặc full 20K training. Lưu lượng mạng thật đã được sử dụng nhưng bài test này **không** thay thế parity source SimPy.

Chạy lại đúng một phần:

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py --gate G03
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v351_g03_recipient.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v351_g03_gate_lock.py
```

**G04 tiếp theo (CHƯA làm):** PHY công suất frame DATA và HELLO, desired/interference/CCA/SINR theo frame snapshot và replay/snapshot energy riêng.
