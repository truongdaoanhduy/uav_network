# V256 — bản dọn dẹp trước khi đưa V254/V255 vào `main`

Mục tiêu: chọn đúng kịch bản V254 40 targets / 20 buildings và MATD3 V255 `Linear-BN-ReLU-Linear-BN-ReLU-Linear-Tanh` làm lối vào mặc định theo tài liệu của `main`, **không sửa lại các code path khoa học đã qua GPU smoke**.

## Dòng lịch sử và phương án merge

- Nhánh nguồn đã có: `experiment/v255-matd3-actor-hidden-bn-20261205`, commit `6c3622c8c50ce1813f11d68296105069f15d2678`.
- `main` cũ: `a65fcf2ebbdd224e2c906c9f3bcf88be452b9c91`. Git chứng minh commit này là ancestor của V255, chênh 137 commit, cho phép fast-forward an toàn không rewrite lịch sử.
- Dọn dẹp trên nhánh `integration/v256-clean-main-v255-20261205`, kế thừa V255 nguyên bản.
- Phạm vi dọn dẹp: README hiện hành, documentation index, quy tắc phát hành trong AGENTS, mở rộng CI kiểm tra V253–V256 + source manifests, thêm release contract tests và tài liệu bàn giao. **Không** xóa hàng loạt archived evidence, bởi test và nghiên cứu lịch sử có thể phụ thuộc; chúng được phân biệt là lịch sử trong README. Không đưa checkpoint/GPU logs có dung lượng lớn vào source Git.
- Không sửa `uav_network/` hoặc `research/zhang_xue/` giữa V255 và nhánh cleanup. Vanilla MATD3/MASAC còn nguyên; chỉ Opt-in MATD3 Actor hidden BN qua flag `--matd3-actor-hidden-bn`.

## Hợp đồng đang dùng

- Environment: `research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml`; h=100m, roof=110m, horizon=1200, Pd/Pf=0.9/0.1. `legacy12` là so sánh RF, không phải preset chính.
- Learner: `uav_network/algorithms/baselines/matd3_actor_hidden_bn.py`, observation 553D, 6 independent actors, 2D XY, actor BatchNorm trong 2 hidden layers, không BN ở logits/critic.
- Runner: `scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh`, seed 44/45, 512 env × 160 vector steps, batch 256, FP32. Đây là smoke test, không phải full training.
- V255 GPU data được dẫn trong `docs/v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md`: 242 selected tests CUDA passed trên Vast, hai pilot seed hoàn thành, tanh saturation vẫn còn (seed 44: 60.34%, seed 45: 22.97%), full40 success=0/4 cho mỗi seed.
- `full-state` BN checkpoint resume chưa được chứng minh. Không tự động coi `integration_pass` là hội tụ.

## Release gates (cần kiểm tra trước khi push protected main)

1. `git merge-base --is-ancestor a65fcf2ebbdd224e2c906c9f3bcf88be452b9c91 HEAD` (fast-forward và no force).
2. `git diff --exit-code 6c3622c8c50ce1813f11d68296105069f15d2678 HEAD -- uav_network research/zhang_xue scripts/gpu configs/learners` (no scientific code changes in cleanup).
3. `python scripts/maintenance/verify_source_manifests.py --check`.
4. `python scripts/maintenance/check_project_policy.py --scope full` và `git diff --check`.
5. `PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q` cho bộ active CI V240–V256; `bash -n` cho launcher.
6. Kiểm tra kết quả GitHub Actions trên `integration/` branch trước khi update `main`.
7. Đọc lại remote SHA và ruleset trước khi `git push ... staging:refs/heads/main` (không force, account owner duy nhất).
8. Đọc lại SHA của `main` và active docs/config sau push; ghi rõ nếu CI còn lỗi.

Giới hạn: lệnh `git push` fast-forward **không loại bỏ archive trong Git history**, chỉ làm `main` trỏ tới cây làm việc và README/CI hiện hành. Xóa sạch lịch sử với `git filter-repo` sẽ là một nhiệm vụ xâm lấn, **không** nằm trong release này.
