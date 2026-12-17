# Thử nghiệm hidden normalization V421

Được chủ dự án chọn ngày 17/12/2026: hai lớp ẩn dùng
`Linear -> Norm -> ReLU`; so sánh `none`, `batchnorm`, `layernorm`, `rmsnorm`.
Thử nghiệm này dùng MATD3 shared actor/critic, FP32, 256x256, seed 44,
UTD4, tau 0.01 và pre-tanh regularization 0.001. Mạng V420 vẫn là mặc định.

XY giữ nguyên cách thực thi hiện tại: Tanh riêng Fx/Fy, sau đó adapter chiếu
lên đĩa đơn vị và giới hạn vật lý của world. Không đổi sang radial-tanh.
Hình 3 của Zhang 2024 (trang PDF 8, trang tạp chí 3834) dùng hai đầu Tanh
Fx/Fy; Eq. (1) (trang PDF 3) giới hạn độ lớn vận tốc. Không được suy ra từ
hai chi tiết đó rằng mọi giới hạn lực bổ sung trong code đều có trong paper.

Norm bên trong MLP không thể làm mất đạo hàm bằng 0 do phép chiếu cứng ở
adapter. Cần đo mức bão hòa logits, tần suất chạm biên, gradient và kết quả
nhiệm vụ; giảm bão hòa không tự chứng minh policy tốt hơn.

BatchNorm tính thống kê trên các mẫu replay hợp lệ. Với ít hơn hai mẫu hợp
lệ, dùng running statistics. Actor khi rollout, target networks và critic
trong actor loss dùng running statistics đóng băng. Running statistics được
copy sang target tại bước cập nhật target trễ. Kiểm thử đối chiếu công thức
BatchNorm chuẩn, suy luận độc lập batch, dữ liệu không hợp lệ và exact resume.

Chạy thử chẩn đoán trên world thật (cấu hình giảm; không phải baseline E1024):

```bash
python scripts/experiments/v421_hidden_norm_trials.py --output /path/out/norm_trials \
  --device cuda:0 --num-envs 32 --batch-size 256 --replay-capacity 65536 \
  --outer-steps 1000 --horizon 1000
```

Có thể truyền `--num-envs 1024 --batch-size 2048 --replay-capacity 1000000`
khi bộ nhớ cho phép. `--eval-episodes 100` đánh giá các policy cuối trên cùng
bank validation; script không dùng Test1000 để chọn norm. Output chứa protocol,
hash quan sát/Linear ban đầu, cửa sổ chẩn đoán, checkpoint learner và kết quả.
Checkpoint ghi norm/version; nạp optimizer với norm hoặc cấu hình khác bị từ chối.

Chế độ independent actor/critic với hidden norm chưa được triển khai và bị chặn.
Các kiểm thử nhỏ chỉ chứng minh các hành vi được kiểm tra; chưa chứng minh hội tụ.

Có thể thử riêng `--obs-normalization --reward-normalization`; cả hai mặc định
đều tắt. Replay giữ obs/reward thô. Thống kê được cập nhật một lần mỗi bước
rollout, còn mini-batch được biến đổi khi lấy ra học; alive và route mask giữ
nguyên. Checkpoint learner chứa cả thống kê/return accumulator. Các checkpoint
thử nghiệm này chưa dùng ABI actor-only V419; không trộn vào bank cũ.
