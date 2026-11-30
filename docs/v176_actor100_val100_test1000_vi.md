# V176 — 20.000 Training Episodes / Actor100 / Val100 / Best Test1000

Không thay frozen V157 DS-XY2, canonical MASAC/MATD3, 2 actions XY, E1024/B2048/U4, 500k replay CPU.

## Contract thực thi
1. Training: 20.000 completed episodes là ngưỡng dừng, H1000. Có thể kết thúc vượt ngưỡng một ít khi nhiều trong 1.024 môi trường đồng thời kết thúc cùng một vector step; ghi lại train_episode_overshoot thực. Log nguyên V175 mỗi 100 vector steps: episode return khi hoàn thành thật, loss, reward, coverage, delivery, safety và thêm battery cuối episode.
2. Actor-only snapshots: step 0, step 100, 200, 300,... và step cuối (nếu lệch lưới). Chụp sau optimizer update của step tương ứng. Snapshot là immutable file có SHA256 manifest, chỉ chứa actor weights/dimensions/config, KHÔNG chứa critic/replay/optimizer, KHÔNG dùng để resume.
3. Validation: **SAU khi Training hoàn tất**, đánh giá toàn bộ checkpoint trên cùng 100 worlds/seed bank (validation_seed=training_seed+100000), deterministic, H1000, không cập nhật learner. Ghi checkpoint-specific metrics và battery_pct vào result.validation.jsonl; file này là journal dùng để tiếp tục nếu bị ngắt. Snapshot và kết quả được so qua SHA, vector step và cùng seed. Vì episode records lưu theo thứ tự kết thúc, không được dùng raw order làm chỉ số paired-by-seed, dù có cùng thế giới khởi tạo.
4. Best chọn CHỈ dựa vào validation rank: full15_success, GCS_delivery, team coverage, return (lexicographic, tie ưu tiên bản sớm). Copy/checksum thành model.best.pt (Actor-only).
5. Final Test: CHỈ một lần, **đúng 1.000 held-out episodes** trên Actor best, seed=training_seed+200000. Khóa kết quả vào heldout_test1000.immutable.json trước khi trộn với result. Khi recovery, đọc lại Test đã hoàn thành thay vì đánh giá lại. Kết quả test không bao giờ chọn checkpoint.
6. W&B/HF: 1 run xuyên suốt; tracker chỉ đóng sau complete.marker cuối Test1000. HF lưu logs, best/final và Actor snapshots theo SHA khi có token, offline chỉ là lưu cục bộ. V176 đo MAX quan sát từ nvidia-smi qua CẢ TRAIN VÀ EVAL/TEST cho tất cả GPUs, process RSS peak và host RAM peak; sampling không bảo đảm bắt các đỉnh GPU ngắn.
7. Tham số snapshot cố định 100 VECTOR steps, không phụ thuộc 100 training episodes. Không bật validation đồng thời train, không bật full-state resume với V176 khi chưa hỗ trợ resume snapshot bank.

## Lệnh
Dry-run (không train):
  python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --offline-ok
  python scripts/gpu/v176_deferred_launch.py --algorithm masac --offline-ok

Main online (chỉ thực hiện khi có WANDB_API_KEY, HF_TOKEN và chạy --execute):
  python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --episodes 20000 --execute
  python scripts/gpu/v176_deferred_launch.py --algorithm masac --episodes 20000 --execute

Hai thuật toán là hai run riêng; --algorithm both thực hiện tuần tự khi bật --execute. H1000 và E1024 thông thường khoảng 200 snapshot + initial; số snapshot chính xác phụ thuộc vector steps thật đã thực hiện. V9 trước đây có 35 targets/H1500/3D trên T4x2, không đồng nhất với V157 hiện tại.

## W&B plots
- TRAIN: train/episode_return_mean, train/delivery_pct_mean, train/coverage_pct_mean, train/battery_end_pct_mean, optimizer/*, safety/*; x là time/true_transitions, thêm time/train_episodes.
- VAL: validation/return/{mean,iqm,std,median}, validation/gcs_delivery_pct/mean, validation/battery_pct/mean, validation/full15_success/mean, ... theo checkpoint vector step, đúng 100 seeds/CP.
- TEST: một tập test/* của best, gồm test/battery_pct/mean, 1000 episodes; không là đường hội tụ.
- Resources: resources/gpu_i/vram_peak_observed_mib mỗi GPU, resources/process/peak_rss_mib, resources/host/ram_peak_observed_mib toàn run ở W&B Summary.

## Gate
Bắt buộc kiểm thử cadence và SHA Actor, parity với canonical actor, validation same-bank parity, incomplete-eval rejection, one-shot Test1000 và full pytest. Pilot GPU không phải đã train đủ 20.000 episodes.
