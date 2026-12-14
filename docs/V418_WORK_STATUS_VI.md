# V418 — kiểm chứng cuối đã hoàn tất

Nguồn gốc: V417 commit dfffa17a57f3b3587d0c31ae5e9f80a3285892c4.
Nhánh: fix/v418-verified-audit-defects-20261214. Tag: scenario/v418-verified-20261214.
Commit sửa mã: a9118e8a3588c031e8d70c9df92e25cb81abfbe5; commit đóng gói metadata/docs ở sau nó.
V417 và khóa cha được giữ nguyên. Chưa push/merge GitHub.

Quyết định đã thực hiện:
- Reward Zhang/C3 thuần; radio vẫn trừ pin và ghi KPI.
- ACK/DATA cùng radio có thể chồng theo UavNetSim; bỏ CCA own-ACK bất đối xứng.
- Policy đánh giá đủ horizon, dừng ở cutoff và báo số packet chưa đủ TTL; không có silent tail.
- Desired signal dùng công suất frame đã chụp nhân gain lúc giải mã; nhiễu tích lũy và blackout sticky vẫn giữ.
- Giữ MAX (Eq16 paper IEEE T-IV đính kèm), 91D, 5+8 actions, 3 RF learned max0.1W, eta0, frozenPHY1s, seed44, no-shield.

Kết quả cuối, không ghép các lượt thất bại thành PASS:

| Kiểm tra | Kết quả |
|---|---|
| Toàn repository CPU | 4520 node/801 file/43 nhóm chạy đủ; JUnit4827 gồm subtests:4459PASS/368SKIP/0failure/0error |
| Baseline CPU | 750PASS/174SKIP/0failure/0error |
| Baseline RTX3060 | 922PASS/2SKIP dành cho CPU/0failure/0error |
| Compute Sanitizer cuối | 15CUDA case PASS,0 lỗi bộ nhớ;15CPU param bị deselect có chủ đích |
| MATD3 và MASAC full flow | Mỗi thuật toán:8world,1000 bước,8000 transition,1986 update; đánh giá2world đủ1000 bước,không drain,overflow0 |
| Full-session resume | Mỗi thuật toán:1000→1008 bước,8064 transition,2002 update tổng |
| Quy mô lớn | Mỗi thuật toán:1024world,replay yêu cầu1triệu(thực1000448 slot),batch2048,24 bước,24576 transition,40 update |

Bằng chứng RED/GREEN và lượt thử ban đầu được giữ trong ZIP; kết luận cuối dựa vào final_current_cpu,final_supported_cpu,final_supported_gpu,FINAL_MEMCHECK và TRAINING_MATRIX.json.

Có thể chốt phiên bản kịch bản để làm thuật toán. Đây là kết quả trong miền/toolchain đã kiểm chứng, không phải bảo đảm mọi GPU/mọi đầu vào đều không thể có lỗi. Policy chưa được chứng minh hội tụ. Nhánh cũ, sai số FP32 sát ngưỡng và nợ hiệu năng/hygiene được phân loại riêng, không gọi là đã sửa hết.

Toàn bộ80 dòng kiểm toán (78 mục master cộng2 dòng rejected/partial) và lý do áp dụng/bác bỏ nằm ở docs/V418_AUDIT_RESOLUTION_VI.md. Hợp đồng và lệnh kiểm tra drift ở docs/V418_SCENARIO_FREEZE_VI.md.
