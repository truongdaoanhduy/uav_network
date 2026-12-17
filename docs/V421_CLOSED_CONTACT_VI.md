# V421: tính cả tiếp xúc mép vật cản

Chủ dự án chọn ngày 17/12/2026. Giao thức `V421_CLOSED_CONTACT_1` chỉ thay
hai trường hợp của swept-obstacle penalty: bắt đầu trên mép hình chữ nhật
hoặc đường tròn sẽ tính tiếp xúc, kể cả đi tiếp tuyến hoặc đi ra ngoài.
Đi từ ngoài lướt mép vốn đã bị phạt, nay hai nhánh nhất quán.

Giữ nguyên kiểm tra điểm cuối, quy tắc tránh cộng trùng với penalty điểm cuối,
thoát từ bên trong đã bị tính ở bước trước, va chạm UAV-UAV, vật lý, RF,
DS và tạo XY. Không biến quy tắc đã chọn thành một bộ tránh va chạm.

Với hệ số kiểm thử `omega_3=10` (không đổi hệ số cấu hình thực tế),
V420 tái hiện: đoạn (-2,1)->(2,1) tiếp xúc hình vuông [-1,1]^2 nhận -10;
đoạn (0,1)->(2,1) bắt đầu trên mép nhận 0. V421 nhận -10 cho cả hai.
Kiểm thử riêng cả hình chữ nhật và hình tròn, đi ra ngoài từ mép, đi xuyên,
đường đi không chạm và thoát từ bên trong.

Chạy tường minh:

```bash
python scripts/experiments/v421_hidden_norm_trials.py --output /path/new_run \
  --device cuda:0 --norms none --num-envs 32 --batch-size 256 \
  --replay-capacity 65536 --outer-steps 1000 --horizon 1000 \
  --contact-config configs/experiments/v421_closed_contact.yaml
```

CLI `--contact-rule v421_closed` tương đương; không dùng đồng thời hai cờ.
Các so sánh norm đã khởi chạy dùng V420, nên không đổi physics giữa chừng.
Baseline V420 vẫn tái lập được bằng giá trị mặc định `--contact-rule v420`.

Full-world checkpoint mang contract và buffer đánh dấu riêng; nạp sang
V420 hoặc contract khác bị từ chối. Learner của thử nghiệm gắn
`experiment_version=V421_HIDDEN_NORM_CLOSED_CONTACT_1`, tách optimizer
checkpoint khỏi thử nghiệm cũ. Luồng chính V421 đã mang contact rule xuyên full checkpoint, actor bank,
seed-bank cache, Val và Test. Cache/payload khác quy tắc bị từ chối.
Entrypoint chính: `scripts/v421_train_only_utd4.py`; xem `START_V421_POOL4000_VI.md`.

Khóa V421 liên kết SHA256 tới V420 và khóa kernel/config/wrapper/CLI/verifier.
Không chỉnh hoặc re-seal V417–V420. Kiểm tra:
`python scripts/maintenance/verify_scenario_lock_v421.py --check`.
