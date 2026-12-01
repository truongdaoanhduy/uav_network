# Kiểm toán Train → Val100 → Test1000 theo từng bước

**0. Frozen kịch bản:** V157, 6 UAV, 15 mục tiêu, XY 2 actions, H1000, obs553, actor/critic canonical không bị sửa. Profile V200 chỉ thay giới hạn vận hành và lựa chọn PS/IP.

**1. Train:** run_v151_episode_rollout.py lưu obs/next_obs/terminated và completed-episode metrics trước auto_reset; world.guard() fail-closed; replay-action-mode=raw, LR constant ở V200, same seed và hyperparameters cho PS/IP. Learning starts 131072 true transitions, TD3 uniform warmup là opt-in, không tự bật. Episodes là số *completed episodes*, không phải số vector steps; training có thể dừng sớm khi goal đủ, hoặc fail khi hết max steps.

**2. Replay:** cuda_compact_fp16 storage mất độ chính xác observation; sample được cast FP32 nhưng không khôi phục bit. Next observation terminal lưu pre-reset sparse pool. R/E là số vector steps gần nhất mỗi env, không phải điều kiện bắt buộc để Bellman updates chính xác.

**3. Checkpoint:** Actor-only checkpoints tại bước 0, stride100/250/500/1000, và final. Mỗi file SHA256 hash + byte-size + true_transitions. Actor-only KHÔNG chứa World/replay/RNG/optimizer, KHÔNG resume training được. Full-state resume cho compact fast-profile vẫn bị chặn, không được xem là đã sửa.

**4. Val100:** Sau training, deterministic policy được đánh giá trên cùng Val100 held-out seed worlds (common random numbers) cho tất cả actor snapshots. Chọn best bằng validation_rank; tuyệt đối không dùng Test1000 để xếp hạng. V200 đã sửa hardcode train20k thành 11k/20k; sửa env metadata thành job.envs; hỗ trợ snapshot stride động và bảo vệ SHA. Giảm stride100→500 thay cả số candidates và độ phân giải model selection; dùng giống nhau cho mọi PS/IP run.

**5. Test1000:** Chỉ best-validation checkpoint được chạy deterministic Test1000 với seed train+200000. Lưu artifact heldout_test1000.immutable.json, kiểm tra SHA và không chạy lại khi supervisor restart. V200 unit test mô phỏng completed Train11k, E2048, actor bank stride500, Val100 cho 2 checkpoints, chọn best, chạy Test1000 một lần, reset supervisor và chắc chắn test vẫn chỉ 1 lần: PASS. Đây là unit test, KHÔNG phải đã chạy policy Test1000 CUDA.

**6. Báo cáo:** Chia riêng train/val/test walltime, true transitions, completed episodes, SGD updates, mean/IQM return, Discovery/Delivery/Coverage %, battery, shield intervention, GPU memory từng card, optimizer NaN, seed. Một seed hợp lệ cho engineering debug, không đủ để kết luận superiority; khuyến nghị nhiều seed và bootstrap CI về sau. Không kết luận FP32 cho Return cao hơn BF16 nếu chưa kiểm tra.

## Bug fix có kiểm thử
- Worker & launcher trước ép E1024/B2048/U4, 10–12k, R524288 single GPU. V200 FLEX opt-in cho E512/1024/2048, B1024/2048, U2/4, R524288/1024000, Train11k/20k, giữ V199 strict mặc định.
- v176_deferred_eval.py trước ép mục tiêu 20k mặc dù fast path launcher 11k, metadata envs=1024, stride100. V200 dynamic target/envs/stride và legacy fixture fallback.
- v176_actor_bank.py cho phép reader E512/1024/2048/4096 và vẫn xác thực true_transitions=vector_step×E.
- v199_independent_bmm.py có lỗi RNG trên transpose view không contiguous; sửa thêm contiguous trước torch.randn_like và kiểm tra action match cùng seed.
- v196_batched_critics.py Shared BMM dùng alive mask trong cả counterfactual action VÀ actor/alpha loss, trong khi canonical IP không có. V200 tạo shared_bmm_vanilla với loss và counterfactual giống V192, kiểm thử 2 updates kể cả dead-UAV. Giữ nguyên V196 cho backward compatibility.
- Flag offline: launcher tùy chọn --offline-ok --no-strict-hf; mặc định online strict không đổi. Không xem offline log là đã upload W&B/HF.

## Chưa thực hiện / vấn đề cần lưu ý
- Chưa chạy full Train11k hay Train20k hoặc Val100/Test1000 trên GPU thật.
- Chưa chạy Kaggle 2×T4, chỉ đã test định tuyến dual bằng unit test và CUDA Vast 1×3060.
- Chưa có full-state resumable compact replay; nếu phiên Kaggle dừng trước khi đủ episodes, actor checkpoint chỉ dùng đánh giá, không resume được.
- Snapshot rất nhiều có thể tốn thời gian Val100 hơn train ngắn; ước lượng dựa trên manifest thực tế, không hứa mọi full-run trong 12h.
- Không bỏ overflow guard .item() khi chưa có GPU safety parity; không loại bỏ reward/done host copies nếu chưa có lossless metric parity.
- Không coi U=2 thay U=4 là tối ưu execution thuần; nó làm thay đổi sample/update ratio và khả năng học.

**Fix bổ sung tại cửa release:** dry-run --gpu-mode dual từng sinh learner_device=cuda:0 (mặc dù model topology test nói cuda:1). V200 thêm ensure_launcher_gpu_devices() để sinh đúng cuda0 World, cuda1 Learner/Replay, không cần yêu cầu 2 GPU trên máy Vast khi chỉ dry-run; execute preflight vẫn kiểm GPU count thật. Test parser người dùng và child worker Kaggle --gpu-mode dual PASS; một lựa chọn --learner-device cuda0 xung đột bị reject. Đây là bug liên quan trực tiếp tính hợp lệ đề xuất 2×T4, không phải số đo benchmark Kaggle.
