## J. Full-horizon 1.024 môi trường × 1.000 bước (seed 44)

Đã chạy toàn bộ 1.000 bước (GCS-first và GCS-only) trên 1.024 bản đồ V298 random; không dùng trained Actor, không auto-reset. Kết quả trong mission_e1024_s1000_seed44.json. Tất cả 1.024 worlds có cờ done cuối horizon, nhưng **done không đồng nghĩa đã xác nhận đầy đủ 15 targets**.

| Tổng theo 1.024 môi trường | GCS-first, fallback peer | Chỉ GCS |
|---|---:|---:|
| GCS application requests | 2.243.710 | 2.283.885 |
| Peer application requests | 1.531.124 | 0 |
| GCS DATA delivered | **2.213.214** | **2.256.867** |
| Peer DATA delivered | **1.499.580** | 0 |
| MAC ACK | 10.900.108 | 7.902.472 |
| E2E application ACK | 3.705.510 | 2.253.533 |
| Retry events | 5.555.043 | 3.591.718 |
| Drop events | 68.649 | 30.156 |
| TTL drops | 2.807 | 1.112 |
| Route-loop drops | 468 | 443 |
| Confirmed-true targets at GCS | 2.334 | 2.200 |
| False-positive confirmations ever | 642 | 595 |
| Unique DS cells ever received at GCS / world | 91,66 | 87,53 |
| MAC overflow worlds | **0** | **0** |
| PDR invariant-invalid worlds | **0** | **0** |
| Worlds marked done at horizon | 1.024 | 1.024 |

**Nút thắt hiệu quả:** sau bước 90 đến bước 1.000, GCS DATA trong mode GCS-first tăng từ 202.986 lên 2.213.214, nhưng số ô DS GCS từng nhận và số target true positive tích lũy vẫn lần lượt 91,66/world và 2.334. Kết quả không chứng minh từng packet vô ích (packet có thể cập nhật evidence counts và chất lượng belief) nhưng đặt ra vấn đề đáng đo: số bit mạng sử dụng trên mỗi lượng thông tin mới. Cần ablation theo information gain, dirty-ledger backlog và mạng under contention.

Median current AoI của ô đã được GCS biết ở bước 1.000 khoảng **987s**, trong khi median delay evidence từ generation tới lần GCS nhận gần nhất khoảng **6,28 ms**. Hai đại lượng không giống nhau; tuổi lớn cho thấy nhiều ô không được quay lại cập nhật.

Tỷ số received/offered tại t=1.000: 98,64% GCS-first và 98,82% GCS-only; **không được coi là TTL-matured unique packet delivery rate**. Final queue depth chỉ là snapshot; kết thúc episode có thể do timeout/termination, không phải nhiệm vụ thành công. Không có multi-seed full-horizon policy-trained test hay full UavNetSim SimPy mission parity. Không sửa production A2A/MATD3.

## K. Reproduce full-horizon network audit

Dùng cùng môi trường có NVIDIA CUDA/Warp và PYTHONPATH đã cấu hình, tại repo root:

```bash
python scripts/gpu/v300_a2a_mission_network_probe.py \
  --envs 1024 --steps 1000 --seed 44 --motion scripted_spread \
  --modes gcs_first gcs_only --output /tmp/v300_network_1024_s1000.json
```

Full scoped regression after full horizon: **111 PASS, 1 DESELECTED**, see NETWORK_REGRESSION_FINAL.log.
