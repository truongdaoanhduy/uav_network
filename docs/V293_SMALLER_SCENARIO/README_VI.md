# V293 — 15 target / 10 building / 3 no-network zones

## Thay đổi được yêu cầu

Tạo từ V292; đúng ba thay đổi trong scene:

- `num_targets: 40 → 15` (target tĩnh, không được spawn bên trong building, và cách GCS ≥201m)
- `num_buildings: 20 → 10` (building chữ nhật, kích thước vẫn random, chiều cao 110m)
- `num_blackouts: 7 → 3` (network-only circular regions, bán kính vẫn 100–140m; **không phải building hoặc vùng cấm bay**)

**Giữ nguyên** 6 UAV, AoI 1.000×1.000m, GCS=(0,0), UAV altitude 50m, v_max=50m/s, a_max=10m/s², dt=1s, pin220kJ, FOV radius50m, DS mf=me=.8, Pd=.9/Pf=.1, m(F)≥.95, lưới20×20, horizon1000, FP32, MATD3 Actor 95D BatchNorm, action XY + SILENT/GCS/PEER, Zhang-inspired reward, Safety Shield OFF. Launcher PEER/data mule được bật override giống V292 dù YAML ghi OFF.

Do các lớp cấu hình trước đây fail-closed với số lượng khác, V293 mở chính xác bộ `(10 buildings, 15 targets, 3 blackouts)` trong validator của EnvConfig, GPUWorldParams và from_scenario, **không mở tùy ý mọi bộ đếm**. Actor giữ 20 slots building (40D), 10 slot trống = (1,1), không thay weight shape; checkpoint và `algorithm_variant` V293 tách biệt với V292 để tránh dùng checkpoint sai MDP. Metric `full15_success` thay vì `full40_success` tự động dùng `num_targets`.

## Ý nghĩa nghiên cứu và giới hạn

- **Ít building hơn không đồng nghĩa hết va chạm.** V292 no-shield dùng phạt khi UAV nằm **bên trong footprint tại cuối step**, không chặn đường bay và không kiểm tra giao cắt cả đoạn từ vị trí cũ sang mới; ở 50m/s và dt1s có thể đi xuyên hình chữ nhật mà logger không ghi `building_entry` (tunneling). Cần phân biệt "số UAV-step nằm trong building" với "lần đâm/touch vật lý".
- **Phanh và FOV:** ở 50m/s, a_max10m/s², cần 5 step phanh; quãng đường Euler 100m (liên tục 125m) trong khi chỉ FOV 50m. MDP không cho biết khoảng cách an toàn để tránh building trước lúc phanh, dù đã giảm số building.
- **Ngoài AoI** là x<0/x>1000/y<0/y>1000, **không liên quan blackout**. Spawn gần góc GCS có thể bị văng ra biên rất sớm. Reward -20/UAV-step OOB, no terminal/shield, nên vẫn có thể collapse dù giảm target/building/blackout.
- Do biến số kịch bản thay đổi **đồng thời ba số lượng**, kết quả chỉ đánh giá tổ hợp 15/10/3, **không chứng minh yếu tố nào đơn lẻ làm policy khá lên**. Muốn causal ablation cần thử mỗi lần một yếu tố và chạy nhiều seeds.
- Return thô của V292 (40 target) và V293 (15 target) không so trực tiếp: khác số target và reward opportunities. So các chỉ số theo UAV-step (`building_entry / (E×6×S)`; `out_AoI / (E×6×S)`), tỷ lệ coverage/công nhận/delivery theo Ntarget, cùng số episode/updates/seed.
- Một run 100 vector-step × 1024 env kết thúc **0 training episode** vì horizon 1000, chỉ đo tình trạng ban đầu; không kết luận train nhiều hội tụ hay không.

## Lệnh MATD3 GPU

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v293_smaller_scenario \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:0 \
  --envs 1024 --steps 1000 --horizon 1000 \
  --batch-size 2048 --learning-starts 4096 \
  --replay-capacity 500000 --updates-per-step 4 \
  --seed 44 --eval-episodes 32 --eval-seed 55 \
  --log-interval 100 --output /workspace/v293_t15b10bo3_gpu_e1024s1000.json
```

Chỉ gọi là đã chạy khi có JSON GPU thực tế; V292 branch, YAML và số liệu gốc không bị ghi đè.
