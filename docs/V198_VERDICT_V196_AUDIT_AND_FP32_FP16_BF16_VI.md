# V198 — KẾT LUẬN ĐÚNG/SAI CÓ BẰNG CHỨNG: V196–V197, CUDA SYNC, FP32/FP16/BF16, một GPU Vast

**Ngày:** 01/12/2026. **Source gốc cần kiểm:** V196 `ce77b6908ae3df02b6f5204bcbef3a8a8608a432`; **nền tảng thử:** V197 `1e3746a7b3b1ed0fbb9733e94f97b3421c181757`. **Phiên bản đưa vào ZIP:** nhánh V198 audit, không chỉnh scenario V157. **Vast:** 1× GeForce RTX 3060 12 GiB, PyTorch 2.7.1+cu118, Warp 1.18.0, GPU `sm_86`, BF16 supported.

**Tài liệu đối chiếu:** ZIP người dùng cung cấp `UAV_V196_AUDIT_SPEED_ACCURACY_AND_1GPU_VAST_2GPU_KAGGLE.zip`, SHA256 `d85c7f5db8bfabefc240560268ed05f20895a97e15476517807cb06677e7568b`, gồm sáu file MD `00_EXECUTIVE_SUMMARY...`, `01_V196_LINE_BY_LINE...`, `02_SPEED_100X...`, `03_CANONICAL_BASELINES...`, `04_1GPU_VAST...`, `05_Q1_PAPERS...` và một CSV. Đó là **đề xuất/đánh giá của tài liệu**, KHÔNG mặc định là số liệu benchmark đã đo trên dự án.

## Quy ước kết luận

- **ĐÚNG:** có code hoặc thử nghiệm trực tiếp xác nhận phạm vi phát biểu.
- **ĐÚNG MỘT PHẦN:** vấn đề có thật, nhưng nguyên nhân/mức độ/giải pháp tài liệu suy rộng.
- **SAI:** có mã nguồn, thực nghiệm hoặc tính chất toán học phản chứng.
- **CHƯA CHỨNG MINH:** giả thuyết hoặc ngoại suy; không thể kết luận hiệu quả trên UAV hiện tại.

## A. Các nhận định trong audit gốc

| # | Nhận định được kiểm | Phân loại | Nguyên nhân và bằng chứng trực tiếp | Trạng thái mã hiện tại |
|---|---|---|---|---|
| A01 | V196 compact replay có GPU→CPU sync | **ĐÚNG** | `v196_cuda_compact_replay.py`: dòng 85/118 `.cpu().tolist()`, 140/144/147/150 `.item()` và boolean masks. CUDA `torch.nonzero` đồng bộ host. [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html), [NVIDIA](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/sync-free-code.html). | V198 giữ V196 replay làm mặc định vì benchmark nhanh hơn prototype. |
| A02 | Chỉ cần viết zero-sync theo đề xuất là replay nhanh hơn | **SAI trên RTX 3060 đã đo** | `reports/v197_replay_microbench_gpu3060.json`: V196 sample 1.0810ms/add 0.6263ms; V197 zero-sync sample 1.1167ms/add 1.1391ms; chậm hơn ~3.3%/~81.9%. Những `torch.where`/gather mở rộng tạo thêm bộ nhớ/traffic. Chưa đo hệ thống khác. | `v197_cuda_zero_sync_replay.py` chỉ là thử nghiệm, không được bật mặc định. |
| A03 | Batched critic `torch.stack` sao chép trọng số mỗi forward | **ĐÚNG** | `v196_batched_critics.py:30-31` stack 6 weights/biases mỗi tuyến Linear. Với input dim 3330 và hidden `[256,256]`, ~**21.029 MiB**/mỗi ensemble pass; ít nhất 4 pass MATD3 ≈84.117 MiB dữ liệu stack được tạo mỗi learner update, chưa kể actor pass. Đây là khối lượng được tạo, **không** phải chứng minh toàn bộ thời gian bị bottleneck. | Chưa thay bằng persistent `BatchedLinear`: thay optimizer/state_dict cần kiểm định parity và checkpoint; không âm thầm sửa kiến trúc. |
| A04 | V196 gọi `GradScaler.update()` sai lịch nhiều lần | **ĐÚNG cho V196; đã sửa V197** | V197 `_finish_amp_update()` chỉ 1 lần cuối learner update. Theo [PyTorch AMP Multiple Optimizers](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), scaler update sau khi đã step tất cả optimizer. | **ĐÃ SỬA** và kiểm thử trong V197. |
| A05 | V196 hardcode cuda:1 khiến Vast chỉ 1 GPU không chạy | **ĐÚNG cho V196** | V197 có `--gpu-mode single/auto`, preflight/runner/replay dùng `cuda:0`; E1024/B2048/R524288 đã chạy thật. `cuda:1` còn là **giá trị mặc định cục bộ** trong constructor replay cũ nhưng pipeline V197 truyền device tường minh, không phải crash trong cấu hình được kiểm. | **ĐÃ SỬA tuyến launcher** V197. |
| A06 | 1M compact replay FP16 chỉ khoảng 6.85GiB | **ĐÚNG**, không tính world+learner | `compact_bytes()` ở V196, thực nghiệm preflight V197: R1,024,000≈6.8515GiB; RTX3060 12GiB không đủ headroom cho cùng GPU. | V197 Vast đặt R524,288≈**3.708721GiB**, giữ E1024/B2048. |
| A07 | `--gpu-mode auto` tự bật BF16/FP16 như mã đề xuất ở tài liệu | **SAI nếu mô tả trạng thái V197** | V197 tự chọn GPU topology nhưng AMP **opt-in**: `--v197-amp-bf16` hoặc `--v196-amp-fp16`; không tự bật mixed precision chỉ vì card hỗ trợ. Không dùng Kaggle theo yêu cầu hiện tại. | BF16/FP16/FP32 kiểm soát riêng. |
| A08 | Independent Actor chưa có đường BMM giống Shared Actor | **ĐÚNG về thiếu tính năng** | `v196_batched_critics.py` kế thừa `SharedActor*`, CLI yêu cầu `--share-actor-parameters`. Không phải lỗi chạy baseline shared actor, nhưng làm khó controlled ablation. | **CHƯA THỰC HIỆN** independent BMM; không đổi số critic để lấy speedup giả. |
| A09 | `destination int64` là dữ liệu thừa, xóa vô hại | **CHƯA CHỨNG MINH** | Replay thực lưu `destination:int64`; phải truy dấu consumer và chứng minh loại bỏ không ảnh hưởng transition/reward/log. Chỉ từ việc chính sách có 2 XY continuous actions không chứng minh một trường lưu trữ vô dụng. | Không xóa. |
| A10 | Đã đo tốc độ tổng hệ thống nhanh **30–100×** | **CHƯA CHỨNG MINH** | Không có A/B end-to-end wall-clock cùng số env transitions/seed và cùng loại GPU. Nhân tỉ lệ FP32 TFLOPS phần cứng với benchmark paper là phép ngoại suy **không hợp lệ**. | Không công bố speedup này. |
| A11 | SimBa/BRO/HL-Gauss sẽ làm return UAV tăng **2–5×** | **CHƯA CHỨNG MINH** | Papers đo tác vụ khác và thường dùng kiến trúc/loss/budget khác; không chứng minh transfer sang V157+Warp+MAC/PHY. `HL-Gauss` thay value head/loss, không mặc định có chi phí zero. | Chưa đổi thuật toán; chỉ có thể kiểm ablation có kiểm soát. |
| A12 | 1 GPU 24GiB không bao giờ OOM khi tăng E/R | **SAI do phát biểu tuyệt đối** | VRAM còn phụ thuộc allocator, CUDA context, activation, Warp state, checkpoint/compile. Không thể đảm bảo "never OOM" từ phép tính tĩnh. | Có preflight fail-closed dựa trên `mem_get_info`; phải đo peak cho cấu hình thật. |
| A13 | L4 24GiB chắc chắn chậm hơn T4 chỉ vì bandwidth 300<320GB/s | **SAI như kết luận tổng quát** | Throughput phụ thuộc kernel mix, Tensor Cores, memory reuse, precision, architecture, scheduler. Không có direct Warp+RL benchmark L4 vs T4 ở kịch bản này. | Không dùng bandwidth duy nhất để quyết định thuê GPU. |
| A14 | Frozen V157 scenario vẫn giữ nguyên | **ĐÚNG** | Kiểm tra `git diff` trên branch V198 không có sửa `scenario_v157_ds_only_1km_step1000.yaml`, MAC/PHY, reward, 2 XY actions hoặc learner YAML. | Giữ nguyên. |
| A15 | Tách canonical baseline và proposed method, held-out eval nhiều seeds | **ĐÚNG về phương pháp khoa học** | `03_CANONICAL_BASELINES...md`: không trộn LayerNorm/C51/shield penalty vào baseline lúc muốn so sánh công bằng; cần seed, episode, budget và hardware matching. | Đề xuất cho experiment sau, **chưa có** số liệu paper Q1. |

## B. Kiểm chứng FP32 – FP16 – BF16 (thêm theo yêu cầu)

| # | Nhận định | Kết luận | Bằng chứng |
|---|---|---|---|
| P01 | FP32 biểu diễn số chính xác hơn FP16/BF16 thông thường | **ĐÚNG** | FP32 có 23 mantissa bits, FP16 10, BF16 7; bfloat16 và FP32 giữ exponent 8 bits. [PyTorch blog](https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/) và `quantization_and_memory.json`. |
| P02 | FP32 **luôn** làm RL policy tốt hơn | **SAI nếu khẳng định "luôn"**, hiệu quả thực tế **CHƯA CHỨNG MINH** | Độ chính xác số học không đồng nghĩa held-out return. Không có full Train11k/Val/Test đa seed. BF16 có thể giúp thông lượng. |
| P03 | Dùng FP32 compute đồng nghĩa replay cũng FP32 | **SAI** | `v196_cuda_compact_replay.py` ghi observation FP16, sample `.float()`; chữ số mất không phục hồi. `reproduce_replay_quantization.py` cho thấy 130852/131072 giá trị synthetic FP32 bị thay đổi sau FP16 round-trip. |
| P04 | BF16 chính xác số học hơn FP16 ở mọi dải | **SAI** | BF16 exponent rộng hơn nhưng mantissa ngắn hơn; trên 131072 synthetic uniform[-1,1], FP16 RMSE nhỏ hơn BF16 (xem JSON). Giá trị >65504 có thể overflow FP16, vẫn hữu hạn ở BF16. |
| P05 | FP16 AMP chắc chắn làm MATD3 **training crash ngay update 4** | **SAI theo nguyên nhân được gán trước đó** | V197 `v161_optimizer_forensics.py` chủ động ném `FloatingPointError` khi đọc raw gradient sau `GradScaler.update`. Chạy lại FP16 **tắt forensic**, vẫn 132 vector steps/20 learner.update. Trace scaler: **update 4 scale 65536→32768**, sau đó 16 update vẫn tiếp tục. Đây là một AMP backoff có ghi nhận, không tự động là policy corruption. |
| P06 | Cần bỏ hẳn kiểm tra NaN để FP16 chạy | **SAI** | V198 thêm `scripts/gpu/v198_amp_aware_forensics.py`: chỉ coi gradient không hữu hạn là AMP backoff có thể ghi nhận **nếu scaler thực giảm scale**; không tạo giá trị norm giả, FP32 và AMP không backoff vẫn fail-closed. Chạy thực trên Vast forensic **ON** được 132 bước/20 update, JSONL 20 dòng; update 4 ghi flag. |
| P07 | BF16 phải dùng GradScaler | **SAI** | BF16 autocast critic V197 không cần GradScaler, giữ actor/loss/Bellman FP32; dải exponent rộng. Không có nghĩa BF16 miễn nhiễm NaN. |
| P08 | BF16 nhanh hơn FP32 trong learner benchmark hiện tại | **ĐÚNG cho phép đo ngắn trên RTX3060** | B2048, 5 warmup + 20 timed updates, cùng mạng/fused Adam: MATD3 FP32 32.241ms vs BF16 25.568ms (~1.261×); MASAC FP32 49.905ms vs BF16 40.714ms (~1.226×). `precision_bench_gpu3060.json`; **không** gồm Warp. |
| P09 | BF16 chắc chắn giảm peak VRAM | **SAI với phép đo này** | Peak allocated PyTorch trong benchmark MATD3: FP32 708.1MiB vs BF16 752.7MiB; MASAC 864.3 vs 908.8MiB; autocast buffers có overhead. Tổng VRAM của training full khác. |
| P10 | FP32 replay observation ở cùng R524288 sẽ vừa RTX3060 12GB như FP16 | **SAI theo budget hiện tại; chưa chạy FP32 replay** | Công thức từ `compact_bytes`: FP16 replay 3.708721GiB. Nếu chỉ đổi observation/pending/sparse sang FP32: replay **7.360313GiB** (+3.651592GiB). Cộng headroom preflight V197 5.5GiB = **12.860313GiB > 12GiB**. Đây là phép tính capacity, không phải GPU OOM benchmark; chế độ replay FP32 CUDA **chưa được triển khai**. |
| P11 | FP16 replay và BF16 critic là cùng một lựa chọn precision | **SAI** | BF16 `autocast` chỉ trong forward các critic, replay luôn lưu FP16 obs; loss/actor/optimizer FP32. |
| P12 | Đã chứng minh FP32/BF16/FP16 hội tụ và đạt mục tiêu Train11k/Test1000 | **CHƯA CHỨNG MINH** | Các run `status=FAIL` vì cố ý dừng 132 vector steps trước horizon 1000, **0/11.000 completed episodes**. Không có held-out Test1000/multi-seed hoặc learning curve dài. |

## C. Nguyên nhân thực của "MATD3 FP16 update 4" và bản vá V198

1. `run_v151_episode_rollout.py` gọi `learner.update()`, sau đó nếu forensic ON gọi `v161_optimizer_forensics.gradient_metrics`.
2. Khi FP16 loss scaling, một số gradient có thể tràn. `GradScaler.step(opt)` kiểm tra và bỏ qua optimizer step có gradient không hữu hạn; `GradScaler.update()` giảm scale, theo [PyTorch GradScaler documentation](https://docs.pytorch.org/docs/stable/notes/amp_examples.html). **Không nên đồng nhất số lời gọi `learner.update()` với số optimizer steps thực sự được thực thi.**
3. Ở **cập nhật 4** thực tế, `GradScaler` giảm từ `65536` xuống `32768`; code forensic cũ thấy raw gradient norm không hữu hạn và `raise FloatingPointError`, **chặn runner dù scaler đã thực hiện cơ chế backoff**.
4. Chạy 132 vector steps, U4, E1024, B2048 trên Vast: (a) V197 FP16 forensic ON dừng ở step128/update4; (b) V197 FP16 forensic OFF đi đủ 132/update20; (c) V198 AMP-aware forensic ON đi đủ 132/update20, log 20 events, có 1 backoff ở update4; (d) BF16/FP32 mỗi chế độ cũng chỉ được thử tới update20.
5. Bản vá V198 **không che NaN**: nếu không có giảm loss scale hoặc đang FP32, gradient không hữu hạn vẫn raise. Với AMP backoff, không điền norm bằng `0`, `NaN`, `inf`; thay bằng cặp flag hữu hạn `amp_gradscaler_backoff=1.0` và `amp_raw_grad_nonfinite_with_backoff=1.0`, cùng scale before/after, giữ JSONL hợp lệ.
6. **Giới hạn:** chưa đo số optimizer thật sự được step/bỏ qua trên từng optimizer khi AMP backoff, chỉ chứng minh một scaler-backoff event, không chứng minh FP16 hội tụ dài hạn; các lần chạy ngắn đều `status=FAIL` vì target 11.000 episodes chưa hoàn thành, **không** được đổi nhãn thành PASS.

## D. Dữ liệu hiệu năng trực tiếp trên Vast RTX 3060

### D1. Critic/learner benchmark (B2048; median ms/update)

| Thuật toán | FP32 | FP16 autocast | BF16 autocast | BF16 nhanh so FP32 |
|---|---:|---:|---:|---:|
| MATD3 | 32.241 | 25.954 | 25.568 | 1.261× |
| MASAC | 49.905 | 41.135 | 40.714 | 1.226× |

Các mode dùng **đúng class learner V197**, dữ liệu synthetic cố định và cùng torch seed. Bench riêng GPU, không gồm Warp+MAC/PHY và không chứng minh policy quality. File: `reports/v198_claims_precision_audit/precision_bench_gpu3060.json`; tái lập bằng `PYTHONPATH=. .venv/bin/python audits/v198_claims_precision_audit/reproduce_precision_learner_benchmark.py`.

### D2. Numeric round-trip (synthetic 131072 FP32 trong [-1,1])

- FP16: 130852 số khác sau encode/decode; RMSE ≈ 0.00010672.
- BF16: 131039 số khác; RMSE ≈ 0.00085163.
- FP32: 0 số khác, RMSE 0 (giữ cùng dtype).
- Input **70000** → FP16 **Infinity**, BF16 hữu hạn; **1e-8** → FP16 **0**, BF16 ≈1.00117e-8.

Đây là chứng minh **định dạng có tính mất mát**; tuyệt đối không tự suy ra Discovery/Delivery/Return giảm hay tăng trên môi trường UAV từ dữ liệu synthetic này.

## E. Những việc đã làm/chưa làm và ưu tiên

**Đã thực hiện trực tiếp:** V197 sửa topology Vast 1 GPU, GradScaler update, BF16 opt-in, baseline tests; V198 sửa false-fail forensic AMP bằng wrapper, chạy lại FP16 có forensic ON, thử FP32/FP16/BF16 cùng class learner, kiểm quantization+VRAM, thêm test và nhật ký trực tiếp.

**Chưa thực hiện, không tuyên bố đã xong:** persistent batched critic, independent actor BMM, hiệu năng 30–100× tổng wall-clock, RL accuracy 2–5×, LayerNorm/HL-Gauss/C51, CUDA FP32 replay R524288, full Train11k/Val/Test1000, kiểm nhiều seeds, Kaggle (ngoài phạm vi theo yêu cầu người dùng).

**Khuyến nghị vận hành:** FP32 compute làm baseline tin cậy; BF16 critic opt-in để tăng tốc và đối chiếu; FP16 critic có AMP backoff đã phát hiện nên cần giám sát, không cấm tuyệt đối và cũng không mặc định an toàn; replay FP16 hiện tại là cách giữ R524288 trên RTX3060 12GiB. Khi viết paper phải phân biệt `dtype compute`, `dtype replay`, `GPU/VRAM`, `updates attempted`, `actual optimizer steps`, `held-out performance`.

## F. Trace, nguồn gốc, bài kiểm thử

| Mục | Đường dẫn trong ZIP |
|---|---|
| Kết quả benchmark precision | `reports/v198_claims_precision_audit/precision_bench_gpu3060.json` |
| Script benchmark learner | `audits/v198_claims_precision_audit/reproduce_precision_learner_benchmark.py` |
| Quantization + công thức VRAM | `audits/v198_claims_precision_audit/reproduce_replay_quantization.py`, `reports/v198_claims_precision_audit/quantization_and_memory.json` |
| Lần V197 forensic gây dừng | `audits/v197_vast_1gpu/03_matd3_amp_fp16_failure.log`, `reports/v197_gpu_training_smoke/matd3_e1024_132steps.json` |
| FP16 forensic tắt vẫn tiếp tục | `reports/v198_claims_precision_audit/matd3_fp16_no_forensic_132steps.json` |
| Theo dõi chính xác GradScaler update | `audits/v198_claims_precision_audit/reproduce_fp16_scaler_trace.py`, `reports/v198_claims_precision_audit/matd3_fp16_scaler_trace.json` |
| V198 forensic ON ghi cờ backoff | `reports/v198_claims_precision_audit/matd3_fp16_forensic_fixed_132steps.optimizer.jsonl` (20 dòng) và `...json` |
| Mã vá forensic | `scripts/gpu/v198_amp_aware_forensics.py`, `scripts/gpu/run_v151_episode_rollout.py` |
| Kiểm thử bảo vệ fail-closed | `tests/test_v198_amp_aware_forensics.py` |
| Replay sync microbench | `reports/v197_replay_microbench_gpu3060.json` |
| V197 suite | `audits/v197_vast_1gpu/13_full_regression_with_bf16.log` |

### Lệnh chạy lại trên Vast trong repository sau giải nén

```bash
# Numeric evidence; không cần GPU, cần torch.
PYTHONPATH=. .venv/bin/python audits/v198_claims_precision_audit/reproduce_replay_quantization.py

# Targeted regression; không sửa scenario.
.venv/bin/python -m pytest -q tests/test_v198_amp_aware_forensics.py tests/test_v161_optimizer_forensics.py

# Full suite, manifest và project policy.
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/maintenance/verify_source_manifests.py --check
.venv/bin/python scripts/maintenance/check_project_policy.py --scope full
```

**Nguồn khoa học tham chiếu:** [PyTorch AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), [PyTorch mixed precision](https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/), [PyTorch nonzero](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html), [NVIDIA sync-free](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/sync-free-code.html). Dùng papers ngoài task của chúng ta làm lý do để thử ablation, không làm bằng chứng return trên UAV đã tăng.

**Ranh giới ZIP:** Toàn bộ source do Git theo dõi tại commit V198 (Python, YAML, notebook, tests, báo cáo, raw JSON/JSONL/log); không đóng gói `.venv`, `.git`, CUDA cache, W&B/HF secret và checkpoint nặng. Các tài liệu V196 đầu vào là nguồn kiểm toán; file audit này ghi tên và SHA, không tự nhận thay thế bản gốc do người dùng tải lên.

## G. Bộ kiểm thử hồi quy cuối cùng trên Vast RTX3060

Đã chạy `.venv/bin/python -m pytest -q tests` với mã V198 sau sửa lỗi runner 500 dòng. **1.253 passed, 8 skipped, 7 warnings, 125 subtests passed trong 71,28 giây; pytest exit 0.** File đầy đủ `audits/v198_claims_precision_audit/full_pytest_pass.log`. Kiểm tra manifest và policy độc lập: `SOURCE_SHA256_MANIFEST.json` PASS, `research/zhang_xue/SHA256_MANIFEST.json` PASS, `check_project_policy.py --scope full` PASS. *PASS của unit/integration tests không tương đương PASS của training 11.000 episodes hoặc chứng minh return.*
