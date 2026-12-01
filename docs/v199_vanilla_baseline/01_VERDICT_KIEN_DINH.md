# Kiểm định các khẳng định: đúng, sai, chưa đủ bằng chứng

**Cách đọc:** D = đã trực tiếp chứng minh từ code/test/số đo trên Vast, S = trái với code/giả định hoặc phát biểu tuyệt đối sai, U = chưa có đầy đủ thực nghiệm để kết luận. Tài liệu người dùng gốc `UAV_V198_FULL_VERDICT_FP32_BF16_BASELINE_AND_GPU_GUIDE.zip` là **giả thuyết/hướng dẫn tham chiếu**, không phải bằng chứng cho V199.

| ID | Nhận định | Phân loại | Vì sao / bằng chứng kiểm tra |
|---|---|---|---|
| C01 | Có thể dùng **FP32** cho cả MATD3/MASAC | **D** | `canonical_continuous.py`, `v199_independent_bmm.py`: weights, loss, optimizer FP32; `warp_real_e8_smoke.json`, `*fp32_e1024_probe.json` chạy được |
| C02 | FP32 **luôn cho RL return tốt hơn BF16** | **S** (phát biểu luôn) / **U** (kịch bản này) | Numeric accuracy khác reward/generalization; chưa có cùng-seed Train11k/Val100/Test1000 |
| C03 | `torch.set_float32_matmul_precision('high')` là **IEEE FP32 bit identical** | **S** | PyTorch docs: có thể dùng TensorFloat-32 (10-bit mantissa) hoặc decomposition, khác kết quả số học |
| C04 | `highest` là mốc tham chiếu FP32 GEMM đúng nhất | **D** | PyTorch implementation `highest -> IEEE`, v199 CLI mặc định highest |
| C05 | BMM FP32 kernel giữ 6 actors **độc lập** | **D** | `test_two_updates_with_independent_actors_match_original` so 2 updates/weights/alpha, `len(set(id(actor)))==6` |
| C06 | V192 shared actor chính là *original vanilla* MATD3 | **S** | V192 `_tie_actors()` buộc 6 thành 1 actor+1 Adam; original MATD3 Ackermann sử dụng mỗi agent một policy |
| C07 | V196 shared-actor critic benchmark chứng minh tốc độ independent actor | **S** | Đo hai kiến trúc khác nhau; V199 đo riêng `original_fp32` và `bmm_fp32` trên independent actor |
| C08 | V199 BMM FP32 nhanh hơn canonical FP32 trong GPU microbench này | **D** | MATD3 34.816→31.708 ms = 1.10×; MASAC 55.226→46.644 ms = 1.18×; B2048/12 updates, không phải full FPS |
| C09 | V199 BMM BF16 nhanh hơn original FP32 trong benchmark này | **D** | MATD3 34.816→24.725 ms = 1.41×; MASAC 55.226→38.288 ms = 1.44×; chỉ learner update, tính toán bị làm tròn |
| C10 | TF32 `high` giữ float32 API/storage | **D** | PyTorch `set_float32_matmul_precision` không làm đổi dtype input/output (nhưng giảm precision nội bộ); MATD3 27.747 ms, MASAC 41.704 ms |
| C11 | BF16 hoàn toàn giữ được *same* accuracy của FP32 trên UAV V157 | **U** | 1 microbenchmark mất mát gần nhau không kiểm được return/Discovery/Delivery; cần heldout multi-seed |
| C12 | FP16 replay là FP32 replay khi tính toán FP32 | **S** | `v196_cuda_compact_replay.py`: observation storage torch.float16, phục hồi float32 khi sample; mất bits vĩnh viễn |
| C13 | 1 GPU RTX 3060 12GiB có thể chạy E1024/B2048/R524288 FP16 replay | **D (pilot)** | `*_e1024_probe.json`, 132 bước×1024 world, 20 updates, ~3.982 GB allocated replay, preflight PASS |
| C14 | 1GPU RTX3060 đủ VRAM để R1.024M FP16 replay + World+Learner | **S / chưa hợp lệ** | 6.85GiB replay + 5.5GiB conservative reserve > 12GiB; preflight intentionally rejects |
| C15 | Chạy được 2GPU T4×16GiB với dual topology | **D (mã)** / **U (thực nghiệm)** | `v197_device_topology.resolve_gpu_topology('dual', gpu_count=2)` routes cuda0 world/cuda1 learner+replay; chưa thực thi trên Kaggle |
| C16 | BF16 CUDA Tensor Cores có trên T4/Turing | **S** | T4 SM7.5 không có native BF16 Tensor Cores; bf16 opt-in kiểm tra torch.cuda.is_bf16_supported() |
| C17 | Vanilla baseline không nên tự thêm LayerNorm, Huber, raw_penalized, parameter sharing | **D (quy tắc thiết kế)** | V199 guard, giữ nguyên canonical loss, chọn replay-action raw, constant LR. Điều này bảo vệ tên gọi benchmark, không đồng nghĩa luôn đạt return cao |
| C18 | Baseline có thể tự ý dùng FlashSAC cosine LR mà vẫn là đúng bản gốc | **S (strict)** | V199 launcher _replace_value `--lr-schedule constant`, loại riêng thay đổi optimizer schedule |
| C19 | Tăng tốc độ 100× đã thực hiện | **S** | Measured update speedup chỉ 1.10–1.44×, chưa đo end-to-end so với reference throughput |
| C20 | 100× tốc độ luôn bất khả thi về mặt toán học | **S** | Amdahl phụ thuộc fraction of work & đối chứng; 100× có thể có với thay hệ thống/scale đủ lớn; chưa được đo/đảm bảo tại đây |
| C21 | Tăng Discovery/Delivery/Coverage từ baseline >1% lên 100× | **S** | Chỉ số bị chặn ở 100%, ratio max=100% / baseline%. Nếu baseline 20%, tối đa 5×, không phải 100× |
| C22 | 2–5× RL return từ SimBa/HL-Gauss/BRO sẽ đạt cho UAV V157 | **U** | Cross-task transfer chưa được chứng minh, các kỹ thuật ấy phải đặt nhánh Proposed Method và kiểm thử riêng |
| C23 | 5×–30× là **trần phổ quát** Q1/A* cho off-policy training | **S** | Không có định lý trần cứng như vậy, là phạm vi *tham chiếu*, phụ thuộc phần cứng, workload, UTD |
| C24 | MATD3 original Ackermann 2019 là **NeurIPS main track A\*** | **S** | PDF ghi rõ `Accepted for the NeurIPS Deep RL Workshop 2019`, không phải main-conference acceptance |
| C25 | MASAC có một implementation vanilla duy nhất được mọi người công nhận | **S** | SAC gốc single agent ICML2018; multi-agent CTDE là mở rộng, cần công bố rõ cách phối hợp joint Q, entropy và reward |
| C26 | 1 full Train11k→Val100→Test1000 đã PASS | **S** | Mới có pilot 132/1000 bước, 0 completed episode, runner `status=FAIL` chính xác do mục tiêu chưa đạt |
| C27 | Microbench synthetic loss hữu hạn chứng minh policy chất lượng/accuracy | **S** | Thời gian & loss trên random batch không phản ánh discovery, delivery, coverage, final performance |
| C28 | Trạng thái `FAIL` của 132-step pilot là lỗi numerical/nonfinite | **S** | JSON `error='Training episode goal unmet by max vector steps: 0/11000'`; 20 optimizer JSONL records, các grad finite; *chưa đủ để nói train dài hạn ổn* |
| C29 | 1 GPU và 2 GPU cùng source chạy được | **D (tùy chọn)** | Có CLI `--gpu-mode single|dual|auto`, thực tế single đã test, dual dry topology, hai GPU chưa thực nghiệm |
| C30 | Q1/A* papers xác nhận số đo nêu trong report của user | **U** | Không suy trực tiếp bài paper thành KPI V157 hoặc GPU pricing/VRAM; phân loại venue chính xác theo paper và năm |

## Benchmark đúng đối chứng (Vast RTX3060 12GB)

`reports/v199_vanilla_baseline/independent_actor_precision_rtx3060.json` (PyTorch 2.7.1, CUDA RTX3060, batch2048, 3 warmups, 12 timed learner updates, fixed synthetic observations):

| Model | Original FP32 (ms) | BMM FP32 (ms) | BMM TF32 (ms) | BMM BF16 (ms) | BMM BF16 / Orig FP32 |
|---|---:|---:|---:|---:|---:|
| MATD3 | 34.816 | 31.708 | 27.747 | 24.725 | **1.408×** |
| MASAC | 55.226 | 46.644 | 41.704 | 38.288 | **1.442×** |

Dùng GPU synchronize trước và sau update, không bao gồm Warp/sensor/network, replay insert/sample, val/test, upload W&B/HF, không tuyên bố 100× hay độ chính xác tăng. BF16 chỉ autocast GEMM critics, actor forward/log-prob, Bellman target/loss, optimizer giữ FP32.

## Nguồn gốc và giới hạn chứng cứ

1. Ackermann, Gabler, Osa, Sugiyama (2019), *Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics*, NeurIPS **Deep RL Workshop**: https://arxiv.org/pdf/1910.01465 (mục 4, trang 4, mỗi agent hai centralized critics và policy riêng). Không gọi là NeurIPS main A*.
2. Fujimoto, van Hoof, Meger (2018), *Addressing Function Approximation Error in Actor-Critic Methods*, ICML: https://proceedings.mlr.press/v80/fujimoto18a.html (TD3 twin Q, delayed policy, smoothing).
3. Haarnoja et al. (2018), *Soft Actor-Critic*, ICML: https://proceedings.mlr.press/v80/haarnoja18b.html . 2018 phiên bản SAC v2: https://arxiv.org/abs/1812.05905 . Các bản MASAC là những mở rộng CTDE có nhiều biến thể.
4. PyTorch official: https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html và https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html . TF32 10 mantissa bits, không tương đương IEEE FP32.
5. Björck et al. (ICML 2021) https://proceedings.mlr.press/v139/bjorck21a.html (mixed precision RL cần guard, không phải mặc nhiên an toàn trên mọi task).
6. Gorsane et al. (NeurIPS 2022) https://arxiv.org/abs/2209.10485 (multi-seed, protocol); so sánh training wall-clock/samples/wall-time/IQM với seed và confidence interval.

Bất kỳ Q1/Scimago ranking nào cũng phải xác minh theo **tạp chí, năm, subject category**; conference A* theo CORE/ICORE bản tương ứng, không gán A* cho workshop. Các hệ số FastTD3/FlashSAC/SimBa từ bài khác không đại diện cho bài toán này.
