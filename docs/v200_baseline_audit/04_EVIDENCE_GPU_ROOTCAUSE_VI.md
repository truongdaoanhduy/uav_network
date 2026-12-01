# Bằng chứng thực nghiệm: GPU RTX3060 và lỗi gây lệch action/loss

## A. GPU thật / scope không phóng đại
- Card thực: NVIDIA GeForce RTX 3060 (11.624GiB reported CUDA total), PyTorch 2.7.1+cu118.
- CUDA actor inference, E1024, deterministic 40 repeats, 5 warmups, synchronizes pre/post đo:
  - MATD3 original 1.2067ms, BMM 0.8180ms, nhanh hơn 1.475×, max deterministic output abs diff 2.61e-8.
  - MASAC original 2.7062ms, BMM 2.0783ms, nhanh hơn 1.302×, max abs diff 2.24e-8.
  - Nguồn JSON: reports/v200_baseline_audit/actor_inference_cuda3060.json
- CUDA learner UPDATE synthetic replay B2048, 3 warmups, 12 measured updates:
  - MATD3 original FP32 34.761ms, BMM FP32 30.912ms (1.125×), BMM TF32 26.683ms, BMM BF16 24.105ms.
  - MASAC original FP32 55.233ms, BMM FP32 46.793ms (1.180×), BMM TF32 41.466ms, BMM BF16 37.530ms.
  - Đây là learner.update ONLY, không bao gồm Warp simulation + replay + validation/test, không chứng minh return.
  - Nguồn JSON: reports/v200_baseline_audit/independent_learner_precision_rtx3060.json
- CUDA 4× Warp real preflight/pilot: MATD3 Independent 6.012sec, MATD3 Shared 5.963sec, MASAC Independent 6.499sec, MASAC Shared 6.503sec, cùng E2048/B1024/U2/R524288, steps66, optimizer updates6, FP32 highest. **Cả bốn đều status=FAIL vì không hoàn thành 20000 episodes trong 66 steps**, KHÔNG phải gradient failure. 0 completed episodes; 6 optimizer log lines mỗi run. Không thể so policy accuracy hoặc full-step FPS từ 6 update probes.
- GPU replay actual allocation E2048 R524288 = 3,989,004,288 bytes ~3.715GiB, 100% trên learner cuda:0; trên 2×T4 learner cuda:1 dự kiến cùng allocation. R1024000/E1024 ~6.8515GiB; RTX3060 12GB free 11.409GiB, preflight R1M (replay + 5.5GiB headroom) bị từ chối. Lưu replay R1M trên learner GPU cuda:1 Kaggle, không ghép VRAM hai card.

## B. ROOT-CAUSE 01 — stochastic action trông giống nhưng KHÔNG cùng seed
Trước sửa, V199 Independent BMM dùng action torch.tanh(BMM)[N,B,A].transpose(0,1), view không contiguous, rồi torch.randn_like trên view. Canonical dùng torch.stack(actor_i())[B,N,A], contiguous, rồi torch.randn_like. Dù deterministic action khớp, stochastic Gaussian RNG đi theo ordering khác; test ghi max action difference ~0.44 ở cùng seed. Fix .contiguous() trước randn_like, giữ **một** random draw shape [B,N,A], test deterministic/stochastic equality PASS. Lỗi này trực tiếp ảnh hưởng kiểm tra cùng seed & exploration, không phải tối ưu heuristic.

## C. ROOT-CAUSE 02 — Shared V196 BMM không còn loss V192
Shared V196 actor update dùng active UAV weighting, bỏ samples inactive, và _joint_counterfactuals còn nhân alive vào actor action. MASAC cũng mask alpha loss; Independent V199 canonical không làm như vậy. Để so *chỉ riêng parameter sharing*, V200 tạo v200_shared_bmm_vanilla.py với actor loss và alpha loss cùng V192, không mask own counterfactual action. Trong thử nghiệm 2 steps có inactive UAV, khi chỉ bỏ alive-loss weighting nhưng vẫn giữ action mask, actor weight sai lệch tối đa khoảng 0.0006 dù critic gần khớp. Bỏ nốt action masking, paired V192 vs V200 Shared cho cả MATD3/MASAC PASS. V196 gốc giữ nguyên dưới legacy profile; V200 flex mới chọn đúng class.

## D. ROOT-CAUSE 03 — LR schedule / pipeline metadata / checkpoint cadence
V199 IP BMM force constant LR trong launcher, PS BMM default FlashSAC cosine; cả hai học bằng quy tắc update khác nhau => không công bằng. V200 flex ép LR constant hai nhánh. V176 evaluator hardcode Train20000 dù fast target11000; hardcode E1024, snapshot stride100: V200 fix 11k/20k/E động/stride động, giả lập Val100 và immutable Test1000 cả restart PASS. Old V199 100-vector-step actor snapshots tạo rất nhiều validation jobs; V200 s500 giảm eval cost nhưng phải như nhau PS/IP.

## E. Các giả thuyết chưa chứng minh, không áp dụng
- Bỏ CPU/GPU sync trong v168_overflow_guard.py có thể vi phạm fail-closed safety nếu kernel crash. Cần test bảo toàn exception/overflow counters.
- Episode tracker v87 có 2 host copies mỗi vector step (reward,done), các copies còn lại khi done; phát biểu 9 copies *mỗi step* là sai. Hoãn asynchronous metric rewriting vì có thể làm mất pre-reset per-episode counts.
- Gộp 12 Adam thành 2 fused Adam không chắc bit-identical do optimizer ordering, step counter, param groups/state, khởi tạo, finite gradients. Chưa bật.
- 2 CUDA streams trên 2 GPU cần bảo vệ dependency giữa policy và world, cross-stream events và bảo vệ sampled replay concurrency; chưa đo T4. Không tuyên bố 1.4–1.75× speedup.
- User's 100× target: không có GPU speedup 100× so với baseline GPU hiện tại; bounded Discovery/Delivery/Coverage nếu baseline 20% tối đa tăng 5×. Return có thể âm hay gần0 nên tỷ lệ Return 100× là KPI không đáng tin trong mọi trường hợp.

## F. Công thức ngân sách
UDT thực theo vector step: learner updates U, transitions thu thập E ⇒ U/E gradient updates trên 1 transition mới; samples SGD mỗi 1 transition mới = U*B/E. Với E1024/B2048/U4: 0.00390625 updates/transition; 8 SGD samples / transition. Với E2048/B1024/U2: 0.0009765625 updates/transition; 1 SGD sample / transition. Đây là 8× khác biệt sample reuse, không phải cùng training budget. Use exact true transitions and updates from JSONL.

## G. Nhận định cần kiểm toán tiếp để kết luận policy
Trên 2×T4 thật, chạy ít nhất 1 end-to-end 11k seed44 cho 4 arms PS/IP x MATD3/MASAC, cùng E/B/U/R, FP32 highest, same seeds. Sau khi hết lỗi thực thi mới tăng seeds; báo cáo Val100 best Test1000 once + CI khi viết paper. Baseline and Proposed Method phải ở nhánh khác; không thêm SimBa, Huber hay LayerNorm để cứu baseline.

## H. ROOT-CAUSE 04 — Dual-GPU device routing không truyền vào child worker

Lúc đối chiếu generated training_command của V200 --gpu-mode dual trên Vast 1GPU, learner vẫn default cuda:0; test chỉ gọi resolve_gpu_topology('dual',gpu_count=2) đã bỏ sót. V200 ensure_launcher_gpu_devices thêm cuda:1 vào command ở **dry-run** khi yêu cầu dual; nếu dùng explicit cuda:0 với mode dual thì parser reject; khi execute actual preflight buộc có 2 CUDA GPU. Test đọc args của real worker, xác nhận cuda:0 World / cuda:1 Learner+Replay; đây là **source/dryrun fix**, KHÔNG có benchmark thực 2×T4.
