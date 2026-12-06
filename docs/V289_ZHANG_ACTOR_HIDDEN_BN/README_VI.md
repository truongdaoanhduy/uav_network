# V289 — MATD3 learned communication với 2 hidden BatchNorm theo yêu cầu

## Kiến trúc Actor, đúng thứ tự

```
Input 95D -> Linear(95,256) -> BatchNorm1d(256) -> ReLU
          -> Linear(256,256) -> BatchNorm1d(256) -> ReLU
          -> Linear(256,5)
              [0:2] XY force raw logits -> tanh -> [-1,1]
              [2:5] SILENT / GCS / PEER logits -> masked discrete policy
```

- 6 Actors độc lập, MLP hidden `[256,256]`. **Critic vẫn 2 MLP ReLU riêng**, không BatchNorm, không LayerNorm, không RMSNorm, không residual, không BatchNorm cuối hoặc scale `1/sqrt(width)`.
- V288 95D sensor/reward, V287 building-footprint FOV, V284 collision/edge penalties, MAC/PHY, blackout, GCS, FP32, Safety Shield OFF **không thay đổi**. V288 giữ nguyên làm no-BN đối chứng.
- BN training stats **chỉ cập nhật khi có delayed actor gradient** (MATD3 policy delay). Inference/action collection/held-out và target Actor luôn `.eval()` dùng `running_mean/running_var`. Những diagnostic forward trong `torch.no_grad()` không làm trôi running stats. Running mean, var và `num_batches_tracked` của Actor được copy sang Target Actor mỗi delayed policy update (param vẫn Polyak τ như cũ). Batch size actor update tối thiểu là 2.
- Checkpoint định dạng mới `v289_zhang_eq26_reward_actor_linear_bn_relu_x2_fp32`, không tải nhầm V288. Runner ghi `zhang_actor_hidden_bn_v289=true`, architecture và `algorithm_variant` rõ ràng.

## Lệnh GPU

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v289_zhang_actor_hidden_bn \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 1024 --steps 1000 --horizon 1000 \
  --batch-size 2048 --learning-starts 4096 \
  --replay-capacity 500000 --updates-per-step 4 \
  --seed 44 --eval-episodes 32 --eval-seed 55 \
  --log-interval 100 --output /workspace/v289_bn_e1024_s1000.json
```

*Lệnh là cú pháp, chỉ được mô tả 'đã chạy' khi có output GPU thật.*

## Diễn giải kết quả đúng mức

- Mục đích ablation: kiểm tra liệu đưa BatchNorm vào hidden Actor có cải thiện tanh saturation, return, tỷ lệ hoàn thành target và hành vi ngoài AoI so với **V288 No-BN** cùng seed/cấu hình hay không.
- BN có thể giảm bão hòa activation ở hidden nhưng không trực tiếp ràng buộc logit đầu ra XY. Chưa có đảm bảo saturation=0, an toàn hoặc policy thành công.
- Reward Zhang-inspired chưa phải Zhang DCDDPG exact; `first_visit` đã thay bằng delta-U ở V288 nhưng mạng GCS, DS fusion `sum`, và building shape khác Zhang. Giữ riêng source V288 để không gộp thay đổi MDP vào thí nghiệm BN.
- Để so sánh khoa học nên sử dụng cùng envs/steps/batch/seed/heldout và quan sát learning curves. Một seed không cung cấp độ tin cậy thống kê.
