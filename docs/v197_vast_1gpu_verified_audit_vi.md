# V197 — Kiểm toán thật trên Vast RTX 3060 12 GiB (01/12/2026)

## Xuất xứ và giới hạn

- Dự án: `truongdaoanhduy/uav_network`, bắt đầu từ V196 SHA `ce77b6908ae3df02b6f5204bcbef3a8a8608a432`.
- Nhánh V197 riêng: `experiment/v197-v196-vast-1gpu-fixes-20261201`; bản V196 gốc không bị ghi đè.
- RTX 3060 12 GiB, một GPU (`cuda:0`), Python 3.10.22, PyTorch 2.7.1+cu118, NVIDIA Warp 1.18.0+cu12, NumPy 2.2.6, pytest 9.2.0.
- Môi trường đã **thực sự cài trên Vast**: `/workspace/v196-audit/.venv`; lệnh tái lập: `uv python install 3.10 && uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt`.
- Chỉ số test đều dựa vào chạy trên GPU thật; không phải tuyên bố về full training, best Test1000 hay cải thiện chính sách.

## Các thay đổi thực hiện và lý do

1. **Phát hiện cấu hình GPU thay vì khóa cứng `cuda:1`**: `--gpu-mode dual` (mặc định V196), `single` và `auto` (opt-in). Mọi preflight, learner, replay, lệnh con nhận thiết bị tương ứng. Bản gốc 2 GPU vẫn hoạt động về mặt hợp đồng.
2. **Replay capacity thực tế Vast**: V196 `1_024_000` chứa ~**6.8515 GiB** riêng replay, cần thêm ít nhất 5.5 GiB cho world/learner single GPU. Vast 12 GiB *không đủ* nên preflight từ chối. Flag `--v197-vast-1gpu` dành cho RTX3060 12GB đổi xuống `524_288` transitions (~**3.7087 GiB**, E1024/B2048/U4 giữ nguyên). Không thể công bố so sánh accuracy V196 vs V197 vì thay đổi replay; cần benchmark/ablation độc lập.
3. **GradScaler**: scaler cho critic + actor dùng một `.update()` cuối mỗi learner update, không update ở giữa các optimizer. Test đếm step và CUDA FP16 đi qua đúng lệnh.
4. **Zero-sync replay**: `scripts/gpu/v197_cuda_zero_sync_replay.py` thử nghiệm riêng, GPU free-list + fail-closed + sink; CPU/CUDA parity, wrap, sparse overflow đã test. Không bật mặc định vì trên RTX3060 **chậm hơn V196**. Không được dùng `torch.where`/gather ba nguồn rồi coi đây là cải thiện đã chứng minh.
5. **Reproducible tests**: `requirements.txt` bổ sung `wandb-workspaces==0.4.13` và `nbformat==5.10.4` cho test W&B/Kaggle (bản gốc thiếu); không chứa secrets.
6. **Kịch bản đóng băng**: không chỉnh frozen scenario `scenario_v157_ds_only_1km_step1000.yaml`, 6 UAV, 15 target, H1000, action XY 2D, PHY/MAC/reward, learner YAML, thuật toán cơ sở.

## Lệnh thử một GPU Vast — không làm training nhiều giờ

Chạy Warp->replay->learner với 2 thuật toán trên scenario V157 thật:

```bash
cd /workspace/v196-audit
.venv/bin/python scripts/gpu/v197_vast_full_pipeline_smoke.py \
  --algorithm both --steps 5 \
  --output reports/v197_real_vast_1gpu_full_pipeline_smoke.json
```

Smoke đầu cuối thật: MATD3 5 bước mô phỏng + 4 SGD, MASAC 5 bước + 4 SGD; cả hai `loss finite`, Warp kiểm tra overflow 5/5 bước, fused optimizer MATD3 7/MASAC 8. Tuy nhiên E8/B16/R256 chỉ là smoke, không phải training production.

V197 Vast **có thể chạy với E1024, B2048, R524288**. Lệnh launcher chỉ tạo kế hoạch (không tốn GPU cho training):

```bash
.venv/bin/python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 --parameter-sharing \
  --v196-fast-t4-profile --v197-vast-1gpu --gpu-mode auto \
  --v196-batched-critics --v196-fused-adam \
  --replay-backend cuda_compact_fp16 --offline-ok
```

AMP FP16 **không bật** ở lệnh trên, có chủ đích. Chỉ thêm `--execute` khi đã cấu hình W&B/HF secrets, dung lượng đĩa và muốn thực sự chạy nguyên lịch Train11k/Val100/checkpoint/Test1000. Chế độ 1GPU là V197 ablation, không phải kết quả V196 2 GPU.

## V197 BF16 opt-in đã thử trên Vast RTX 3060 (bổ sung sau phát hiện FP16 overflow)

- Cờ mới `--v197-amp-bf16` ở launcher (truyền qua `--amp-bf16` đến runner): **chỉ bật khi yêu cầu**, yêu cầu `--v196-batched-critics` + shared actor + GPU hỗ trợ BF16. Mặc định và nhánh V196 gốc không bị đổi.
- GEMM critic dùng CUDA autocast BF16, Bellman MSE / log probability / alpha giữ FP32; **không dùng GradScaler** vì BF16 có dải số mũ lớn hơn FP16. Bật đồng thời FP16 và BF16 bị từ chối cả ở CLI lẫn learner.
- Đã chạy runner thực cho **cả MATD3 và MASAC** với E1024/B2048/R524288/U4, scenario V157 nguyên gốc, 132 vector steps = 135.168 transitions, **20 lần learner update mỗi thuật toán**; kiểm tra gradient forensics không gặp lỗi nonfinite.
- Cả hai JSON cuối vẫn báo **`status: FAIL` vì dừng trước khi hoàn thành 11.000 episodes**, không được coi là full training PASS, không thể kết luận tăng throughput/return hay khắc phục NaN sau hàng nghìn cập nhật.
- Bằng chứng: `reports/v197_gpu_training_smoke/*_bf16.json`, `*.optimizer.jsonl` và `audits/v197_vast_1gpu/10_*.log`, `11_*.log`, `12_*.log`; test BF16 riêng ở `tests/test_v197_bf16_optin.py`.

Nếu chủ động thử BF16 trên RTX3060, thêm `--v196-batched-critics --v197-amp-bf16` vào lệnh launch V197 1GPU phía trên. Không dùng `--v196-amp-fp16` cùng BF16.

## Full E1024 training probe (135.168 transitions) — có chứng cứ lỗi

Khi chạy runner trực tiếp theo V157, E1024, R524288, B2048, U4, steps=132 (trước khi đủ H1000):

| Alg | AMP | Đạt bước | SGD updates | Lý do kết thúc |
|---|---|---:|---:|---|
| MATD3 | **ON** | 128 | 4 | **FAIL** `FloatingPointError: nonfinite optimizer gradient norm` trong forensic gradient, không được tính PASS |
| MATD3 | OFF | 132 | 20 | Update chạy không NaN; **FAIL expected**: 0/11000 completed episodes vì chủ động dừng trước horizon |
| MASAC | OFF | 132 | 20 | Update chạy không NaN; **FAIL expected** tương tự 0/11000 completed episodes |

Đây là **3 lượt chạy training thực**; `status=FAIL` trong JSON không được sửa thành PASS. AMP FP16 có rủi ro với critic quy mô thật (đường optimizer-forensics phát hiện nonfinite); phải A/B kiểm định và khắc phục riêng trước khi dùng trong production. Không được chỉ tắt forensic để che vấn đề.

Nguồn: `reports/v197_gpu_training_smoke/*.json`, `audits/v197_vast_1gpu/03..05*.log`.

## Benchmark replay đúng trên Vast, **không có speedup**

- Device RTX3060, E1024, R131072, B2048; 100 minibatches và 80 lần add sau warmup, đồng bộ CUDA quanh vùng đo.
- V196 replay: median 3 lần đo sample **1.0810 ms** / minibatch, add **0.6263 ms** / vector batch.
- V197 zero-sync prototype: median 3 lần đo sample **1.1167 ms**, add **1.1391 ms**. Số liệu máy ghi tại `reports/v197_replay_microbench_gpu3060.json`; script `scripts/gpu/v197_replay_microbench.py`.
- Bản zero-sync **chậm ~3.3% sample và ~82% add** trong thử nghiệm này; nên giữ V196 mặc định. Nhiễu phép đo và kiến trúc GPU khác có thể thay đổi số liệu; không khái quát ra mọi thiết bị.

## Kết quả test và phạm vi chưa được chứng minh

- Bộ V196 gốc trên Vast: **41 passed / 2 skipped** (các test đòi GPU thứ hai).
- Các kernel Warp CUDA thực, bao gồm test mạng: **32 passed**.
- GPU mini shared critic/FusedAdam/AMP/MATD3/MASAC: PASS, nhưng chỉ E8.
- CUDA/CPU zero-sync replay parity/wrap/sparse: **4 passed**.
- Toàn repo được chạy kiểm định lại sau khi cập nhật deps và manifest; xem `audits/v197_vast_1gpu/07_full_regression_except_manifest.log` (1241 PASS, 8 SKIP, 2 deselected) và log full suite mới nhất trong `audits/v197_vast_1gpu/13_full_regression_with_bf16.log`: **1.249 PASS, 8 SKIP, 0 FAIL**, 125 subtests PASS; sau đóng gói chạy riêng test manifest trên đúng bản được lưu.

**Chưa đo**: training 11k completed episodes, Val100 *toàn bộ* checkpoint, best Test1000, chính sách nhanh hơn 30–100 lần, return tốt hơn 2–5 lần, Q1/Q2 improvements, Kaggle 2GPU end-to-end. Các tuyên bố này **không có số liệu thực nghiệm** từ lần kiểm toán này.

## Cách xác minh độc lập và truy vết

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/maintenance/verify_source_manifests.py --check
.venv/bin/python scripts/maintenance/check_project_policy.py --scope full
```

Toàn bộ source trong ZIP gồm `.py`, YAML, docs, tests, notebook được Git theo dõi, manifest SHA256 và chứng cứ JSON/log (không gồm `.git`, `.venv`, cache, secrets, training model nặng). ZIP kiểm tra lại trên bản giải nén không có git bằng hai lệnh policy/manifest ở trên.
