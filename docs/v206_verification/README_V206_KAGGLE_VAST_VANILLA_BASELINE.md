# V206 — baseline vanilla U4 / FP32 / Val100 / 2 file Kaggle UI

**Bản V206 được tạo mới từ commit V204 `b23863dc633d77e06f2cdb22d3689ae17cf5819a` và giữ nguyên nguyên văn thuật toán cùng kịch bản V157.** V205 Val50/BatchNorm chỉ là worktree thử dở, **KHÔNG ĐƯỢC MANG QUA V206**. Không thêm BatchNorm, LayerNorm, Huber, reset, grad clipping, distributional critic, C51, pre-tanh penalty, đổi reward hay đổi XY action.

## 1) Hai notebook Kaggle UI dùng ngay

- `KAGGLE_UI_NOTEBOOKS/V206_KAGGLE_UI_MATD3_T4X2_U4_FP32_VAL100.ipynb` — notebook MATD3.
- `KAGGLE_UI_NOTEBOOKS/V206_KAGGLE_UI_MASAC_T4X2_U4_FP32_VAL100.ipynb` — notebook MASAC.

Cách dùng: Kaggle > New Notebook > File > Import Notebook, chọn file `.ipynb`; tại Settings > Accelerator chọn **GPU T4 ×2**. Kaggle phải thấy **2 GPU CUDA riêng**. Tại ô cấu hình `PARAM_VARIANT='independent'` hoặc `'shared'`, `RUN_MODE='preflight'` (mặc định), `'smoke'` (240 vector steps) hoặc `'train'` (11k/20k). `EPISODES=11000` để pilot trước; đổi `20000` khi thực sự muốn full budget. Không chạy MATD3 và MASAC đồng thời trên cùng 2×T4.

**Tuân thủ V60 freeze:** Hai file `.ipynb` được sinh từ `scripts/gpu/v206_build_kaggle_notebooks.py` và đặt ngoài cây source Git, trong `KAGGLE_UI_NOTEBOOKS/` của ZIP release. Điều này giữ nguyên test không có notebook trong source.

**Source code:** Cách tin cậy nhất là upload file ZIP release này thành Kaggle Dataset, sau đó attach Dataset vào notebook; notebook tự tìm `V206_*FULL_SOURCE*.zip` dưới `/kaggle/input`. Hoặc bật Internet để clone GitHub nhánh `experiment/v206-kaggle-u4-val100-vanilla-fp32-20261202`. Cài `requirements.txt` khi chạy smoke/train (cần Internet hoặc preloaded wheels), frozen SHA scenario và learner được xác minh. `RUN_MODE='train'` cần Kaggle Secrets `WANDB_API_KEY` và `HF_TOKEN`, `ACKNOWLEDGE_COLLAPSE_RISK=True`. Các secrets không có trong code/ZIP.

`RUN_MODE=preflight`: chỉ xem VRAM/dtype; `smoke`: thử thật Warp→Replay GPU FP32→Learner, phải chấp nhận intentional runner exit `Training episode goal unmet` vì chưa chạy hết horizon; script kiểm tra đó không phải lỗi CUDA. Mỗi lần run ghi JSON/log/step200 policy saturation trong `/kaggle/working/v206_outputs/`.

## 2) Cấu hình so sánh 4 nhánh – giữ 1 seed pilot 44

| Hạng mục | Kaggle dual T4 | Vast 1× 24GB | Vast 1× 12GB |
|---|---:|---:|---:|
| Worlds/actor devices | CUDA0 Warp, CUDA1 learner+Replay | CUDA0 tất cả | CUDA0 tất cả |
| E environments | 1024 | 1024 | 1024 |
| B | 2048 | 2048 | 2048 |
| U optimizer updates per vector step | **4** | **4** | **4** |
| FP32 Replay capacity R | **524288** | **1024000** | **262144** |
| Main replay buffer memory | **7.360 GiB** | **13.591 GiB** | **4.092 GiB** |
| Safety reserve (dự toán) | 4.0 GiB | 5.5 GiB | 5.5 GiB |
| Replay rows / per-world steps | 512 | 1000 | 256 |
| `B×U/E` (sample exposures) | 8 | 8 | 8 |
| True updates/collected transition `U/E` | 0.00390625 | 0.00390625 | 0.00390625 |
| Val/Test | Val100 mỗi checkpoint, Test1000 best | Tương tự | Tương tự |

**Lưu ý:** Hai T4 không gộp VRAM. Replay 1,024,000 Full FP32 cần 13.591 + dự phòng 4.0 = **17.591 GiB trên một GPU**, vượt T4 ~16GB; không chạy được ở cấu trúc GPU1-only này. Kaggle `1M FP16` khả thi về dung lượng nhưng mất precision lưu trữ DS belief map; đây là thí nghiệm đổi dtype và không phải baseline Full FP32 mà bạn muốn. `1M CPU` không được implement ở fast GPU path R1M này và thêm CPU→GPU sampling bandwidth/latency, nên không tự tuyên bố đủ RAM hay nhanh hơn. Vast 24GB R1M FP32 phải **preflight VRAM thật** trước khi chạy full. Vast 12GB R262144 được kiểm chứng trực tiếp RTX3060.

Nên giữ `R524288 FP32` trên Kaggle trong giai đoạn thí nghiệm để giữ precision và throughput. Replay lớn hơn có thể tăng mức đa dạng quan sát, nhưng cũng tăng độ cũ policy; không suy ra sẽ cải thiện return/success.

## 3) Có thật U4 là “ngưỡng an toàn” theo Q1/A*?

**KHÔNG.** Hai cách gọi phải phân biệt: `U/E = 4/1024 = 0.00390625` là số optimizer update/transition thu thập, còn `U×B/E = 8` là số lần mẫu được lấy trung bình mỗi transition thu thập. Một số paper gọi những đại lượng này khác nhau; không đồng nhất chúng khi trích paper.

- Nikishin et al., ICML 2022 “The Primacy Bias in Deep Reinforcement Learning” hỗ trợ rủi ro high replay ratio, không cung cấp ngưỡng phổ quát riêng cho kịch bản SAR 6 UAV.
- D'Oro et al., ICLR 2023 “Sample-Efficient Reinforcement Learning by Breaking the Replay Ratio Barrier” và Fedus et al., ICML 2020 khảo sát tỷ lệ cập nhật/capacity và trade-off, không chứng minh U4 luôn ổn.
- Rybkin et al., ICML 2025 **“Value-Based Deep RL Scales Predictably”**: bối cảnh value-based deep RL; không phải định luật bắt buộc cho Multi-Agent MATD3/MASAC.
- FlashSAC (robotic control) dùng `E=1024`, `B=2048`, `U=2`, nhưng là thuật toán/kiến trúc khác. Không nên sao chép U2/U4 vào MATD3 như một định luật.
- Khẳng định trong ZIP audit cũ “U4 luôn an toàn / U8 chắc chắn sụp” là **quá mạnh**; cả U4 MATD3 đã thất bại early actor gate trong thử nghiệm V204/V206.

Lý do chọn U4: dùng ít optimizer hơn U8, giảm chi phí learner và rủi ro high replay reuse; **đây là mốc thử nghiệm, không phải fix mathematically proven**.

## 4) GPU evidence thật V206, sau 240 vector steps (RTX3060 12GB)

Nguồn: 4 smoke test **MATD3/MASAC × Independent/Shared** trên cùng GPU, E1024 B2048 U4 FP32, warmup 131072 transitions, R262144 để vừa RTX3060, seed44, 240 world steps, **452 optimizer updates/nhánh**. Các kết quả đều xác nhận 240/240 overflow guard, không phải full 11k/20k. Policy probe dùng **64 world initial observations thật Warp V157** ở checkpoint step200, không phải held-out Val100.

| Thuật toán | Param | Elapsed thử ngắn trên RTX3060 | Action |a|>0.99 ở step200 | tanh derivative mean | Nhận định |
|---|---|---:|---:|---:|---|
| MATD3 | Independent | ~29.4s | **100%** | ~1.44×10⁻⁵ | **Saturation** |
| MATD3 | Shared | ~29.6s | **100%** | ~1.33×10⁻⁶ | **Saturation** |
| MASAC | Independent | ~37.3s | **0%** | ~0.9918 | Chưa saturation ở bước 200 |
| MASAC | Shared | ~37.6s | **0%** | ~0.9986 | Chưa saturation ở bước 200 |

**Đây là phép đối chứng thật, KHÔNG kết luận MASAC sẽ thắng hoặc MATD3 không thể hồi phục ở bước sau.** Kịch bản safety shield có thể đổi action thực thi; cách Replay `raw` và critic target off-policy có thể tạo mismatch. Đây là giả thuyết cần kiểm nghiệm, chưa xác nhận lỗi gốc. V206 có *diagnostic và cảnh báo*, không tự chỉnh policy MATD3.

V157 MATD3 train hoàn tất nhưng Test1000 best checkpoint Return mean −147.03, GCS Delivery 34.62%, Coverage 38.50%, full15_success 0/1000. Cần dừng full training khi pilot đã bão hòa để tránh lãng phí quota, hoặc chạy full với nhãn **vanilla-failure reference** nhằm đo baseline thật; không lén thay algorithm.

## 5) 11k hay 20k episodes? Kaggle 12h/session

- Đầu tiên chạy 1 seed 44, **11k pilot**, 4 nhánh tuần tự và quan sát Val100. Nếu có dấu hiệu sụp, chặn triển khai full 20k mà không có mục tiêu nghiên cứu rõ ràng.
- Khi cần benchmark bài báo: 20k cùng một budget cho 4 nhánh, có thể chạy riêng mỗi thuật toán, tách session. Một seed chỉ để kiểm tra kỹ thuật; bảng paper nên đủ seeds và khoảng tin cậy.
- V206 snapshot stride `1000 vector steps` cho 11k, `2000` cho 20k: giảm số lần Val100/posttrain so với V157 kiểm tra 100 vec steps, nhưng vẫn có thể bỏ lỡ đỉnh policy giữa hai checkpoint. Vì vậy đây là **trade-off eval cost versus checkpoint-selection granularity**.
- Không bảo đảm E1024 nhanh hơn E4096: B giảm, vector steps cần tăng, số cập nhật optimizer có thể tăng; BMM+GPU replay giảm overhead, nhưng tốc độ end-to-end chỉ xác nhận khi chạy Kaggle thực. 12 giờ/session là giới hạn, không phải bảo chứng đạt 20k.

## 6) FP32 so với BF16

FP32 có **23 fraction mantissa bits**, BF16 có **7 fraction mantissa bits**, đều có 8 exponent bits. FP32 giúp tránh mất thông tin vi sai nhỏ khi lưu DS belief map và dùng `highest` không TF32, nhưng **FP32 không tự làm tăng Return**. BF16 thường nhanh hơn khi khai thác Tensor Cores tương thích nhưng có quantization; T4 không có hỗ trợ BF16 native như Ampere+, nên không ép BF16 trên T4. V206 giữ FP32 theo yêu cầu.

## 7) 100× tốc độ, 100× độ chính xác, 1 seed

- Không được tuyên bố 100× end-to-end speed nếu mới chỉ đo được Replay.sample khoảng 27.9× trên RTX3060 ở bộ B2048 R65536; đó không phải train+eval speed.
- Delivery hiện khoảng 35% (V157 Test1000), tối đa 100% nên tỷ lệ có thể tăng tối đa ~2.9× theo phép chia; một chỉ số thành công từ 0% sang >0% thì phép chia tỷ lệ không xác định. 100× **accuracy** là mục tiêu không có thước đo đã định nghĩa và không được chứng minh.
- Parameter sharing và independent là biến số thí nghiệm hợp lệ: Shared tie actor/optimizer, Independent 6 actors/optimizers; cùng scenario, seed, reward, action XY và loss canonical nhưng hai mạng có khác dung lượng và gradient accumulation. Một seed 44 phù hợp pilot, không đủ kết luận statistically significant superiority.

## 8) Chính xác đã sửa cái gì?

- **KHÔNG sửa** `uav_network/algorithms/baselines/canonical_continuous.py`, kịch bản `scenario_v157_ds_only_1km_step1000.yaml`, reward/shield/network, checkpoint serialization.
- **KHÔNG bật** BatchNorm hoặc Val50; V204 vẫn hiện diện làm lịch sử, nhưng V206 profile đúng `U4` và post-eval `Val100/Test1000`.
- **Đã thêm** script `v206_fourway_fp32_val100_plan.py` cho GPU1 hoặc GPU0, `v206_run_job.py` preflight/smoke/train fail-closed, `v206_actor_saturation_probe.py`, 2 notebook Kaggle, tests đầu-cuối và báo cáo full source.
- Việc **khắc phục actor saturation** yêu cầu nghiên cứu ablation phương pháp ở nhánh khác (ví dụ normalizer, actor optimizer LR, pre-tanh), không hợp lệ khi user muốn vanilla baseline nguyên thủy.

## 9) Lệnh CLI tương ứng – KHÔNG tự bắt đầu train

```bash
python scripts/gpu/v206_fourway_fp32_val100_plan.py --hardware kaggle_2xt4 --episodes 11000
python scripts/gpu/v206_fourway_fp32_val100_plan.py --hardware kaggle_2xt4 --episodes 20000
python scripts/gpu/v206_fourway_fp32_val100_plan.py --hardware vast_24gb --episodes 11000
python scripts/gpu/v206_fourway_fp32_val100_plan.py --hardware vast_12gb --episodes 11000

# Smoke trên Vast single RTX3060, không W&B/HF bắt buộc:
python scripts/gpu/v206_run_job.py --hardware vast_12gb --algorithm matd3 --variant independent --mode smoke
# Dùng Kaggle dual T4 tương ứng, có 2 CUDA GPUs:
python scripts/gpu/v206_run_job.py --hardware kaggle_2xt4 --algorithm masac --variant shared --mode preflight
python scripts/gpu/v206_run_job.py --hardware kaggle_2xt4 --algorithm masac --variant shared --mode smoke
```

Trên Kaggle, thay `--mode train --episodes 11000 --acknowledge-collapse-risk` chỉ sau khi bật `WANDB_API_KEY`, `HF_TOKEN`, biết rõ policy collapse và có đủ GPU quota. Từ `run_job.py` đến launcher gốc đều dùng fail-closed, không tự chạy train khi mở notebook.

## 10) Nguồn paper / tài liệu gốc

- Fujimoto et al., ICML 2018 (TD3): https://proceedings.mlr.press/v80/fujimoto18a.html
- Haarnoja et al., SAC 2018: https://arxiv.org/abs/1812.05905
- Fedus et al., ICML 2020: https://proceedings.mlr.press/v119/fedus20a.html
- Nikishin et al., ICML 2022: https://proceedings.mlr.press/v162/nikishin22a.html
- D'Oro et al., ICLR 2023: https://openreview.net/forum?id=OpC-9aBBVJe
- Rybkin et al., ICML 2025 (value-based): https://proceedings.mlr.press/v267/rybkin25a.html
- FlashSAC research repo: https://github.com/Holiday-Robot/FlashSAC
- Kaggle notebooks official docs: https://www.kaggle.com/docs/notebooks
- V157 HF raw: https://huggingface.co/datasets/duy95/uav-search-diagnostics/tree/main/runs/v1767ad3ed22d163/v157/matd3/seed-44
