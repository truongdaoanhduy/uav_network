# Baseline đã chốt ngày 18/12/2026

Chủ dự án chọn pre-Tanh=0 cho cả MATD3 và MASAC. Penalty tắt, vì vậy
ghi nhận agent_mean làm lựa chọn reduction, nhưng hệ số0 khiến penalty
không đóng góp loss/gradient. Đây không phải bật penalty cho MASAC; đường
production MASAC hiện chưa hỗ trợ hệ số dương. Không sửa kiến trúc Tanh.

Nguồn cấu hình: configs/baselines/selected_v421.yaml. CLI duy nhất khuyến nghị:
scripts/run_selected_baseline.py. YAML được kiểm bằng dataclass; giá trị khác
bản chốt, khóa lạ hoặc thiếu khóa đều bị từ chối. Không nhận cờ bật study.

| Thành phần | Đã chọn |
| --- | --- |
| Thuật toán | MATD3 hoặc MASAC, shared parameters, FP32, seed44 |
| Kịch bản | V421 closed contact, phạt cả tiếp xúc mép |
| Mạng MAC | V421; V422 no-route chỉ thử riêng |
| Pre-Tanh penalty | Hệ số0 cho cả hai; chọn agent_mean nhưng penalty tắt |
| Hidden norm | none |
| Chuẩn hóa obs/reward | Tắt |
| Reward | auto hiện tại, debit/refund không bật |
| Train | E1024/B2048/replay yêu cầu1M, boundary đầy đủ, UTD4/tau0.01 |
| Horizon | 1000 tick |
| Actor snapshots | Mỗi150 vector step; không phải150 episode Eval |
| Eval | 4000env/GPU,40checkpoint×100episode; wave cuối khóa slot đệm |
| Test | Một checkpoint chọn bằng Val,1000env/1000episode đồng thời |
| Suy luận Actor CUDA | Canonical pool40×100; hàng đệm không tạo episode |
| Seed Eval/Test | Independent episode seeds, bank tách train/Val/Test |

Ngân sách train --outer-steps vẫn do người chạy nhập rõ ràng; không tự chọn
số bước mới. CLI này gọi lại entrypoint production hiện có, không đổi loss,
optimizer, physics, reward hay kernel. Các entrypoint cũ giữ để tái lập lịch sử.
Đánh giá thật từ chối bank khác thuật toán/seed/contact/pre-Tanh trước dispatch;
evaluator gốc tiếp tục kiểm source digest và checkpoint. --dry-run chỉ lập kế
hoạch, không xác minh bank hoặc chứng minh GPU chạy được.

Ví dụ (2000 chỉ là ngân sách minh họa, không phải quyết định train hội tụ):

```bash
python scripts/run_selected_baseline.py train --algo matd3 --outer-steps 2000 --checkpoint-dir /path/new_matd3 --dry-run
python scripts/run_selected_baseline.py train --algo masac --outer-steps 2000 --checkpoint-dir /path/new_masac --dry-run
python scripts/run_selected_baseline.py evaluate --algo matd3 --bank-dir /path/new_matd3/actor_bank --output-dir /path/new_eval --dry-run
```

Bỏ --dry-run khi thực sự muốn chạy trên máy CUDA đã cài root requirements.txt.
Tracking chỉ bật tường minh bằng --compress-logs/--wandb-online. Dữ liệu và
checkpoint nằm ngoài Git. Không có job training/GPU mới trong lượt chốt này.

## Giới hạn bằng chứng

Study reduction MATD3 hệ số0.001, E32/1000vector step/seed44/Val100: agent_mean
tìm3.97/15mục tiêu so với3.27/15 của team_mean. Team_mean có return ít âm hơn
và ít collision-risk events hơn; cả hai vẫn có vi phạm an toàn và OOB trong
100%episode. Không kết luận một cách tốt hơn toàn diện hoặc suy sang MASAC
và hệ số0. Xem docs/V421_PRE_TANH_REDUCTION_VI.md.

Paper Zhang 2024, DOI10.1109/TIV.2024.3352581: Eq34/40 và Algorithm1 tại
trang3834–3835 (PDF8–9) trình bày gradient từng agent, lấy trung bình theo
minibatch. Paper không định nghĩa penalty pre-Tanh agent_mean/team_mean
đang so sánh ở repo; không gán một trong hai reduction này cho paper.

Chốt cấu hình không phải tuyên bố policy hội tụ, an toàn hoặc hết mọi bug.

## Việc còn tồn tại / chưa xác minh (18/12/2026)

- Policy: các study ngắn trước đây còn collision-risk/OOB ở100%episode. Đây
  là quan sát trên cấu hình study, không phải phép đo mới của baseline hệ số0.
- V421 còn ca D3-05 poll20microsecond khi route hết ở cuối backoff. Bản sửa
  V422 đã có nhưng giữ riêng theo quyết định chủ dự án; chưa chứng minh cải
  thiện học. Không tự nhập bản sửa vào luồng V421 đã khóa.
- Phép chiếu XY cứng có thể làm mất gradient theo hướng bán kính khi vượt
  biên. Chưa xác định đó là nguyên nhân duy nhất của hành vi policy.
- Chưa khép xác minh độc lập toàn bộ104finding; không coi mọi mục là bug
  thật hoặc đã sửa chỉ vì bộ kiểm thử hiện tại đạt.
- HF: fixture3bản ghi đã upload bằng browser và restore bằng SDK; chưa có
  bằng chứng đủ cho upload nền SDK trên Vast. W&B đã có bằng chứng online.
- Khả năng tái lập: native1000/canonical40×100 có sai khác nhiệm vụ đã tái
  hiện. Giữ canonical, không gộp số liệu lịch sử. Chưa chứng minh mọi GPU
  tương đương hoặc chạy thực tế nhiều GPU đồng thời.

Ưu tiên tiếp theo là đo lại chất lượng/safety của đúng baseline đã chốt và
đóng từng finding bằng ca tái hiện. Chưa có job GPU hay benchmark mới ở lượt
chỉ ghi nhận lựa chọn agent_mean này.
