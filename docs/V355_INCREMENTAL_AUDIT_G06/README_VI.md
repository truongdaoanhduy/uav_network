# V355 — G06 DSDV sequence / routing expiry / dedup / multi-hop forwarding

Nhánh: `experiment/v355-incremental-audit-g06-dsdv-20261208`, từ V354 commit `44a72a7de2e22bce6434026c69f29fb3a16d9e3d`. Thực hiện trên Sandbox máy người dùng tại `/home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208`.

## Phạm vi nghiên cứu và đối chiếu nguồn

- Nguồn UavNetSim nguyên bản: `third_party/UavNetSim/routing/dsdv/dsdv.py` và `dsdv_routing_table.py`. Kernel mô phỏng tương ứng: `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py`, `events_v67.py`, `mac_v67.py`, `inject_v67.py`.
- HELLO định kỳ: self sequence number +2; DSDV purge chu kỳ 0,5 giây độc lập; route TTL 2 giây, hỏng khi `expiry < now` (không phải `<=`); phát triggered HELLO và rebroadcast đúng ID, loại trùng; waiting-list đi lại vào tail theo poll; nhiều hop có ACK từng hop và DATA forwarding.
- So trực tiếp UavNetSim SimPy, **không** dùng công thức tự viết thay cho mã nguồn ngoài. Mục tiêu kiểm toán một phần, không tuyên bố parity tổng quát toàn hệ thống hoặc 100% tất cả trạng thái.

## Các bước kiểm tra chia nhỏ và kết quả

| Phạm vi | Kiểm thử | Kết quả CPU |
|---|---|---:|
| Bảng định tuyến gốc: sequence mới/cũ/bằng nhau, metric tốt/xấu, poison vô hạn; hạn tuyến ở đúng 2.000.000 µs và +1µs | `tests/test_v355_g06_dsdv_oracle.py` | **8 PASS** |
| Source DSDV timed HELLO, route purge, triggered HELLO, rebroadcast/dedup, retry không làm mất route | `tests/test_v315_dsdv_event_parity.py` | **10 PASS** |
| Source waiting list FIFO, stored route metric, bitmap dedup, route request | `tests/test_v329_network_source_parity_fixes.py` lọc các test liên quan | **6 PASS** |
| Packet trace nguồn UavNetSim truyền DATA 1–6 hop, thêm nhiều seed và payload | `tests/test_v316_source_multi_hop_packet_traces.py` lọc hai nhóm | **42 PASS** |
| Local gate bắt buộc: các ca DSDV và source packet trace đại diện | `tests/test_v355_g06_source_gate.py` | **17 PASS** |
| Full-flow từ reset hoàn toàn mới | `tests/test_v353_full_flow_gate.py`, qua `close_gate_v353.py --gate G06` | **3 PASS** |
| SHA & full-flow attestation guard | `tests/test_v355_g06_gate_lock.py` | **1 PASS** |
| Quy trình khóa từng phần và fail-closed | `tests/test_v353_closure_protocol.py` | **11 PASS** |

**Kết luận:** Không phát hiện bug G06 mới trong những ca đã kiểm chứng; **không chỉnh sửa kernel DSDV, MAC, PHY**, chỉ bổ sung test kiểm toán, manifest SHA và bằng chứng full-flow. Không tự tạo lỗi hoặc mở lại khóa cũ khi không có thay đổi phụ thuộc.

## Khóa G06 và full-flow

Đã đánh dấu `G06=CANDIDATE_CPU` với SHA256 của 14 file source/test đã review, sau đó chạy `scripts/audit/close_gate_v353.py --gate G06`. Công cụ thực hiện trong **hai tiến trình mới**: G06 tests 17 PASS rồi full-flow gồm 3 tests PASS. Chỉ sau khi cả hai đạt mới cập nhật `G06=LOCKED_CPU` và tạo `docs/V353_FULLFLOW_CLOSURE/evidence/G06.json`.

Sau đó đã kiểm toàn bộ SHA (`verify_gate_locks_v349.py`) và chứng nhận (`verify_fullflow_attestations_v353.py`): **G01–G06 đều hợp lệ**. G01–G05 là bằng chứng lần gần nhất từ V354; do V355 không sửa source đã khóa nên không cần chạy lại riêng từng gate cũ, nhưng **vẫn chạy full-flow hoàn toàn mới khi khóa G06** đúng thỏa thuận.

Nếu một gate sau sửa `routing_v312.py`, `events_v67.py`, `mac_v67.py`, `inject_v67.py` hay source shared đã khóa, phải mở lại G06 và các phần bị ảnh hưởng, kiểm thử riêng rồi chạy full-flow mới cho từng lần đóng. Không được sửa SHA tùy tiện.

## Hạn chế đã ghi nhận

- Môi trường chưa có NVIDIA CUDA driver; không chứng minh CPU/GPU parity, hiệu năng GPU hay tính đúng cho 1.024 env.
- Bản gốc UavNetSim có hàng đợi HELLO/ACK kiểu Python có thể không giới hạn như các buffer Warp: GPU đang giới hạn `DSDV_CTRL_CAP=200`, `DSDV_SEEN_CAP=1024`, `SOURCE_PHY_ACK_CAP=8`, báo overflow khi đầy. Các bài kiểm này không chứng minh tương đương với nguồn trong giới hạn vượt capacity.
- Các packet trace 1–6 hop được xác minh cho những topology/seed/payload có trong tests, không đủ kết luận routing động trên mọi topology, blackout, mobility hoặc 20.000 episodes đã đúng.
- Full-flow chỉ là hồi quy CPU ngắn; đào tạo MATD3 dài hạn thuộc G12.

## Tái hiện và tiếp tục

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v355_g06_source_gate.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v355_g06_gate_lock.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Tiếp theo: G07 — DS evidence, origin/sequence dedup, giao GCS và end-to-end ACK/AoI.** G07–G12 vẫn `PENDING`, chưa chạy hoặc khóa.
