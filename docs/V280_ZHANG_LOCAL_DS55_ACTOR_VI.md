# V280 — Actor nhận F/U tại ô hiện tại theo Zhang, bản đồ DS gốc không đổi

**2026-12-06.** Branch `experiment/v280-zhang-local-ds55-20261206`, tiếp nối V279 commit `fa50fcc`.

## Bằng chứng phương pháp

Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV 2024, DOI: https://doi.org/10.1109/TIV.2024.3352581, Section IV-B, Eq. (26): observation Agent i chứa **2 giá trị `m_(x,y)(U)` và `m_(x,y)(F)` của ô UAV đang đứng**, cùng với vị trí, vận tốc, vị trí tương đối UAV, vùng cấm được phát hiện. Zhang duy trì F/E/U map **toàn lưới** để cập nhật evidence và reward (Eq. 27–28); Figure 6 là visualization 10×10, không phải CNN/pooling Actor.

**V280 dùng đúng lựa chọn DS cục bộ này, nhưng không tuyên bố tái hiện hoàn toàn Zhang**: vẫn giữ 6 UAV, GCS, MAC/PHY/HELLO, queue/ACK, 40 target, 20 buildings, blackout, safety shield, và 2 actions XY như kịch bản riêng.

## Chính xác 55 chiều/UAV

- 14 telemetry (đã có X/Y), không thay đổi.
- **2 giá trị `[m(F), m(U)]` tại ô gốc 20×20 hiện tại**; không dùng pooled map 10×10.
- 35 HELLO peer features, không thay đổi.
- 1 giá trị GCS distance được bảo toàn, không thay đổi.
- 3 route mask bits, không thay đổi.

**14 + 2 + 35 + 1 + 3 = 55D/UAV**. 6 UAV => joint Critic observation 330D và thêm 12 action XY = 342D joint critic input. V279 353D là một baseline biểu diễn không gian khác, **không được cập nhật trọng số tự động qua V280**.

Dữ liệu riêng tư: Kernel `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py` lấy native cell index `(floor(x/50),floor(y/50))`, đọc `world.network.state.ledger_pos/neg/gen` ở **receiver = UAV hiện tại** thông qua hàm fusion `_fuse_uq88_v79` cũng được mô phỏng dùng. **Không** lấy ground truth, không lấy DS GCS, không lấy bằng chứng của ô lân cận và không tổng hợp 2×2. Bộ đệm 2D này chỉ dùng cho Actor/critic/replay. Native DS 20×20 / GCS confirmation / physics / network / reward không đổi. Raw world 549D và pooled map 10×10 vẫn được tạo vì giữ tương thích backward; tối ưu kernel để bỏ tính các map này chưa được triển khai.

## FP32 compact replay theo dung lượng đã chọn

Căn cứ `scripts/gpu/v196_cuda_compact_replay.py::compact_bytes`, E=1024, N=6, terminal capacity=65536:

| Replay capacity | V278 full553 | V279 ds_lean353 | V280 local55 |
|---|---:|---:|---:|
| 524.288 | 7,3603 GiB | 4,7190 GiB | **0,7835 GiB** |
| 1.024.000 | 13,5915 GiB | 8,7163 GiB | **1,4523 GiB** |

Chỉ tính *replay allocated bytes*, không phải tổng VRAM. Trên Kaggle T4×2 không cần chuyển replay sang CPU chỉ vì D55; GPU1 có thể chứa FP32 compact replay và learner, song **chưa đo peak GPU ở V280**. CUDA safety preflight trong backend còn yêu cầu 4 GiB headroom tại thời điểm allocation.

## Chạy V280, không ảnh hưởng lịch sử V279

```bash
# Từ repository root, xem lệnh trước
python scripts/gpu/run_v280_zhang_local_ds55.py --dry-run --algorithm matd3 --output /tmp/check55.json

# CPU smoke
PYTHONPATH=.:src:research/zhang_xue/src python scripts/gpu/run_v280_zhang_local_ds55.py \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cpu --learner-device cpu \
  --envs 2 --steps 3 --horizon 5 --batch-size 2 \
  --learning-starts 2 --replay-capacity 16 \
  --updates-per-step 1 --eval-episodes 1 --eval-seed 55 \
  --output /tmp/v280_matd3_cpu_smoke.json

# Đề xuất GPU E1024/R524288 FP32; CHƯA GPU-verify
PYTHONPATH=.:src:research/zhang_xue/src python scripts/gpu/run_v280_zhang_local_ds55.py \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:1 \
  --envs 1024 --batch-size 2048 --learning-starts 4096 \
  --replay-backend cuda_compact_fp32 --replay-capacity 524288 \
  --updates-per-step 4 --target-episodes 20000 --steps 100000 \
  --output /tmp/v280_matd3_local55_gpu.json
```

MASAC: đổi `--algorithm masac` và output khác. Launcher khóa mode + scenario + learner YAML, từ chối resume checkpoint không tương thích. Training/eval đều encode local55. 20K training và CUDA E1024 **chưa thực hiện**; các smoke CPU không chứng minh sample efficiency/convergence.

## Kiểm thử

- Unit: 55D, field order, torch/NumPy parity, fail-closed với input sai.
- Native Warp-CPU: F/U khớp tham chiếu DS CPU khi đặt 2 positive +1 negative; evidence ô lân cận trong cùng block pooling **không** ảnh hưởng; evidence trong GCS ledger **không** rò rỉ.
- MATD3/MASAC: world CPU, train 3 vector steps + gradient updates + heldout evaluation.
- Các bài hồi quy V277/V279 đảm bảo các mode cũ không bị đổi.
