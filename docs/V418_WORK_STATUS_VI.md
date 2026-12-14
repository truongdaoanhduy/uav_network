# V418 đang kiểm chứng — chưa khóa bản cuối

Nguồn gốc: V417 commit dfffa17a57f3b3587d0c31ae5e9f80a3285892c4.
Nhánh: fix/v418-verified-audit-defects-20261214.
V417 được giữ nguyên trong Git; không sửa lại SCENARIO_LOCK_V417.json.

Quyết định của chủ dự án trong lượt này:
- Reward Zhang/C3 thuần: bỏ shaping radio/retry, vẫn trừ pin và ghi KPI.
- ACK bám UavNetSim: cho phép self DATA/direct PHY ACK chồng nhau; CCA loại self ACK.
- Evaluation: policy chạy đủ horizon; dừng tại cutoff, báo gói chưa đủ TTL; không ép SILENT tail.
- Giữ các lựa chọn trước: 91D, 5+8 actions, frozen PHY 1s, MAX, eta=0, seed44, no-shield.

Đã tái hiện và có kiểm tra RED/GREEN:
- D1-01 reset selection bị done alias xóa trước khi đồng bộ lock.
- D6-01 prior RF chép action bị từ chối thay vì net controls đã commit.
- D6-07 categorical sentinel -1e9 có thể thắng valid logits; sửa MATD3 targets, ST Gumbel và MASAC entropy an toàn gradient.
- D6-08 dead-agent XY/route làm hỏng cả world khi input không hữu hạn hoặc ngoài miền.
- D6-06 route features stale trên dead UAV (không đổi mask của UAV sống trong blackout).
- D6-09 external Warp stream đọc tensor cũ; GPU event ordering hai chiều, không chờ host.
- D4-06 grace ACK 500ms sau DATA drop/eviction bị blackout gia hạn lại.
- D3-06/D4-01 CCA self-ACK bất đối xứng, theo lựa chọn source parity.
- D1-12 boundary-start swept rectangle xuyên nội thất; giữ clean exit/tangent.
- D1-03 pin roof 110m trong effective contract.
- D1-09 typed scalar loader nhận NaN/Inf.
- D3-07 billing RX bỏ sót tín hiệu đủ giải mã nhưng dưới CCA; không đổi ngưỡng CCA.
- D4-02 feed admission 10us bị tính vào DIFS.
- D4-04 coalesce ACK trùng identity ở canonical Neighbor82, không gộp sequence khác.
- D5-01 reward thuần, D5-08 horizon guard trước reset.
- D4-03/D5-02/D5-07 evaluation theo cutoff protocol đã chọn, thêm số packet chưa ngã ngũ.

Bằng chứng ở outputs/v418/evidence và /root/v418_evidence trên Vast.
Đợt VERIFIED_DEFECTS_GREEN_CUDA: 111 passed, 0 failed, 392.50 giây.
Đợt này CHƯA bao gồm eval cutoff mới, scalar guard, ACK dedup và feed-admission cuối.
Bộ full repository CPU đang chạy. Chưa chạy full-flow học/resume cuối trên V418.
Không coi WIP này là bản đã hết lỗi/đã khóa.

Kiểm tra bác hoặc thu hẹp báo cáo:
- Zhang đính kèm là IEEE T-IV 2024, DOI 10.1109/TIV.2024.3352581, không phải Drones.
- Eq16 thực sự là MAX; SUM là đổi mô hình, không tự áp dụng.
- I.i.d. sensor draws không tự gây temporal autocorrelation; false alarms là kết quả có thể có của Pf.
- D3-14: reset đã xóa toàn bộ cả rx_interf_energy lẫn rx_rf_exposure.
- D5-11: post-step alive không zombie sau full-step retirement; GCS-action KPI là pre-step intent.
- D6-05: nhận định mọi sm75/sm86 chỉ có 4KB kernel params sai với CUDA12.1+/Volta+; NVIDIA công bố 32764B. Phải phân biệt ABI limit và performance debt.
- Bản đề xuất đổi sticky TP sang active snapshot đã được chạy thử trên test anti-farming hiện có và PASS; chưa tự áp dụng vì credit-once là hợp đồng baseline. Không được ghi rằng thử nghiệm đó FAIL.
