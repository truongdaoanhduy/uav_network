# V253 – 20 công trình, giữ nguyên V252

V253 là biến thể có `num_buildings: 20` thay cho `15` trên V252. Hai YAML chuyên biệt:

- `research/zhang_xue/configs/scenario_v253_energy220k_h1200_h100_b20_legacy12.yaml`
- `research/zhang_xue/configs/scenario_v253_energy220k_h1200_h100_b20_rooftop.yaml`

Các tham số còn lại giữ nguyên: 6 UAV, 30 target, 7 vùng mất radio hình tròn bán kính 100–140m, bản đồ 1000×1000m, cao độ 100m, mái 110m, Pd=.90, Pf=.10, 1200 tick, battery 220kJ, 549D obs. Hai nhóm công trình–blackout **được phép giao nhau**; công trình–công trình không được trùng footprint (giữ cách nhau tối thiểu 20m theo trục khi gần nhau), blackout–blackout không chồng nhau. Một số công trình có thể nằm hoàn toàn ngoài blackout và vẫn có suy hao mạng do NLoS. Target không nằm trong footprint công trình, nhưng được phép nằm trong blackout.

**Không được so sánh cặp 15 vs 20 như cùng bản đồ hoàn toàn:** tăng số công trình thay đổi việc lấy mẫu RNG và tập vị trí target hợp lệ. Cặp `legacy12/rooftop` cùng phiên bản 20 công trình có map fingerprint khớp.

Chạy:

```bash
PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests/test_v253_20_buildings.py
PYTHONPATH=.:src:research/zhang_xue/src python -m scripts.experiments.v253_compare_rf --device cuda:0 --envs 512 --seeds 11224 --output-dir /workspace/v253_b20_check --forward-only-o1
```

V252 và các YAML cũ giữ nguyên byte; thay đổi duy nhất trong logic chung là cho phép `15` hoặc `20` công trình khi thuộc `scene_v240` family (cả cấu hình CPU lẫn Warp GPU). Kích cỡ, khoảng cách, collision/sensor/MAC/PHY không đổi. Công cụ benchmark V253 xác thực profile có đúng 20 công trình trước khi thực thi.
