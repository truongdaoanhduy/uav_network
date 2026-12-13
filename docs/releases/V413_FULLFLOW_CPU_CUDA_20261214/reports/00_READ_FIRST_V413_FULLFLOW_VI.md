# V413 — Full-flow verification CPU và GPU

Mã nguồn không thay đổi, lấy từ bản phát hành V413 P3 verified partial, CUDA Vast RTX 3060 12 GiB.

## Chuỗi xử lý đã kiểm tra
Khởi tạo scene -> reset -> actor observations 91D/92D -> điều khiển chuyển động XY + HELLO/DATA/ACK learned powers + next-hop -> PHY/MAC/CCA/CSMA-CA, queue, ACK -> sensing/DS, GCS fusion, blackout -> reward & energy -> GPU replay -> MATD3/MASAC updates -> checkpoint & exact resume -> eval & auto-reset.

## Bằng chứng
- Kiểm tra SHA source: 4.076 + 267 mục PASS.
- CPU regression: 443 passed, 2 skipped, 57 deselected.
- CPU P2/P3/checkpoint/fullflow bổ sung: 47 passed, 6 deselected.
- CUDA E2E/numeric: 11 passed, 13 deselected.
- CPU harness 30 ticks x 4 env: PASS.
- GPU dài: 1000 ticks x 2 env, 3 episode boundaries, overflow 0, GCS received 917 (counters at cutoff, reset per episode).
- GPU quy mô: 1024 env x 36 tick, reward/observation finite, overflow 0.
- 16-env long trial incomplete after >=250 ticks because measured throughput was slow; exact performance bottleneck not profiled; see rejected_trials; NOT PASS.

## Huấn luyện thật trên môi trường Warp Neighbor82
| Algorithm | Device | Obs | Worlds | Outer steps | Network updates | Resume |
|---|---|---:|---:|---:|---:|---|
| MATD3 | cpu | 91 | 8 | 12 | 10 | PASS, step 8->12 |
| MATD3 | cuda | 91 | 64 | 12 | 10 | PASS, step 8->12 |
| MASAC | cpu | 92 | 8 | 12 | 10 | PASS, step 8->12 |
| MASAC | cuda | 92 | 64 | 12 | 10 | PASS, step 8->12 |

## Phạm vi/giới hạn
Đây là bài chạy full-flow integration. Không chứng minh hội tụ RL 20.000 episode, chất lượng tối ưu hay chính xác source UavNetSim ở mức trace. Kịch bản Neighbor82 học next-hop, không phải DSDV đầy đủ của UavNetSim.
Các P3 chưa sửa: D2-05 (Kahan zombie nếu bỏ preflight), D4-11 (legacy rx_lock/capture), D5-05 (module >500LOC). D1-08/D2-08/D5-08 mới một phần. Các P2 chưa đóng từ V412 vẫn chưa được coi là xong.
Bản kiểm chứng này dùng RTX 3060, chưa kiểm tra GPU T4x2 hoặc CUDA sanitizer.

## Nội dung gói
File mã nguồn V413 gốc, báo cáo JSON/Markdown, scripts tái hiện, CPU/CUDA logs và manifest checkpoint. Full-session checkpoints lưu trên Vast theo paths trong JSON vì mỗi file GPU trên 100MB; không tự nhận đã đính kèm full weights.
