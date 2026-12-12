# Flow đang hỗ trợ: MATD3 & MASAC trên World V399R1

**Thay đổi từ commit** `f9533af44681f6c9aebc99a34cd19b25bbd4baf4` của GitHub Private `truongdaoanhduy/uav_network`.

## Quy tắc cấu hình

- **Chỉ hai thuật toán**: `matd3` (deterministic + twin Q + delayed actor) và `masac` (stochastic + twin Q + entropy alpha).
- Bảo toàn `World V399R1` với 6 UAV, 1 GCS, Neighbor82, cảm biến, Dempster–Shafer, RF/MAC/ACK, năng lượng và blackout. Không sửa toán học actor/critic hay World trong lần loại thuật toán này.
- **Hai profile action được giữ**, và phải đặt nhất quán với observation và checkpoint:

| World profile | Continuous / UAV | Observation / UAV | 8 routing choices | TX-ACK |
|---|---:|---:|---:|---|
| CPU prototype vanilla `cpu-world` | 4 | 90 | 8 | cố định 100mW |
| Unified `fp32-unified` mặc định | 4 | 90 | 8 | cố định 100mW |
| Unified learned ACK V392 | **5** | **91** | 8 | **UAV nhận tự học TX-ACK** |

Các continuous action 4D: `move_x, move_y, tx_hello, tx_data`. Với 5D thêm `tx_ack` **riêng**; ACK không gộp với DATA. Routing: SILENT/UAV0..5/GCS. Đã có test V392 bao gồm correct physical ACK transmitter và full session resume. CPU prototype `run_world.py` **đang khóa 4D**; cần dùng unified cho 5D.

## Lệnh chạy

Chạy từ root của repository sau khi đã chuẩn bị PyTorch + NVIDIA Warp / venv thích hợp:

```bash
# Smoke real CPU World: MATD3 / MASAC
bash run_e2e.sh --backend cpu-world --algo matd3 --smoke
bash run_e2e.sh --backend cpu-world --algo masac --smoke

# Unified MATD3 / MASAC với learned TX-ACK (có 91 features):
bash run_e2e.sh --backend fp32-unified --algo matd3 \
  --learner-device cpu --world-device cpu -- \
  --cont-dim 5 --obs-dim 91 --num-envs 2 --replay-capacity 64 \
  --outer-steps 12 --warmup-outer-steps 2 --batch-size 4 --utd 1 \
  --eval-envs 2 --eval-horizon 5 --horizon 10 --eval-interval 5

bash run_e2e.sh --backend fp32-unified --algo masac \
  --learner-device cpu --world-device cpu -- \
  --cont-dim 5 --obs-dim 91 --num-envs 2 --replay-capacity 64 \
  --outer-steps 12 --warmup-outer-steps 2 --batch-size 4 --utd 1 \
  --eval-envs 2 --eval-horizon 5 --horizon 10 --eval-interval 5
```

Bật CUDA learner trên Clore sau khi có venv đúng bằng `--learner-device cuda:0 --world-device cpu --mode single_gpu`. Full World CUDA chưa PASS (JIT timeout 240 giây trong lần kiểm toán gần nhất), nên **không dùng** `--world-device cuda:0` để tuyên bố production-ready. Một RTX3060 phù hợp `single_gpu`, không phù hợp `dual_seed`/async evaluator 2 GPU.

## Code và dependency đang được bảo trì

- `baselines_clean/matd3_benchmarl_fp32.py`, `baselines_clean/masac_benchmarl_fp32.py`: hai learner FP32 canonical.
- `baselines_clean/unified_e2e_train_eval_2xt4.py`: unified E2E; **chỉ dispatch hai learner này**.
- `baselines/matd3_masac/src/uav_baselines/`: prototype World CPU và ablations seed44.
- `scripts/run_e2e.py`, `run_e2e.sh`: launcher, chỉ cho phép `matd3`/`masac`.
- `baselines_clean/normalization_fp32.py`, `gpu_ring_replay_1m_fp32.py`, `checkpoint_contract_fp32.py`, `zero_drift_adam_fp32.py`: dùng chung; không xóa.
- `research/zhang_xue/`, `scripts/gpu/one_hop_world_v365.py`: World và RF/sensing/routing, giữ nguyên.

**Đã loại khỏi active tree** implementation FastMATD3-SimbaV2, FlashMASAC-Distributional, distributional-only helpers, các unit tests và script audit chỉ dành cho chúng. **Tài liệu/báo cáo lịch sử vẫn có thể nhắc tên và kết quả** để bảo toàn provenance; bản backup trước khi loại nằm ở `backup/before-matd3-masac-only-20261212` (SHA `f9533af...`). Các checkpoint lưu từ Fast/Flash không hỗ trợ nạp bằng runner mới. Khi thay source, baseline source digest có thể thay đổi; checkpoint full-session cũ cần đánh giá tương thích trước khi resume.

## Evidence và kiểm chứng

- Tests: xem receipt commit tương ứng. Group `tests/test_two_algorithm_policy.py` kiểm registry đúng 2 thuật toán và **4D/5D ABI**; các test World/ACK/learner khác được giữ để kiểm tra regression.
- Smoke real CPU World 4D MATD3 và MASAC từ worktree mới: `UAV_TWO_ALGO_FINAL_REAL_CPU_{matd3,masac}_4A_20261212` trên Sandbox Downloads.
- Smoke real CPU World 5D MATD3 và MASAC từ worktree mới: `UAV_TWO_ALGO_FINAL_REAL_CPU_{matd3,masac}_5A_20261212` trên Sandbox Downloads. Mỗi case 12 outer steps và 10 learner updates.
- Smoke là **wiring validation**, không chứng minh policy hội tụ hay chất lượng nhiệm vụ.
- Full V399R1 regression lịch sử còn open failures (179 failure elements, 174 failing test identities); việc loại Fast/Flash không tự làm cho full suite PASS.

## Main vs backup

Nguồn hiện tại là repository Private. Nhánh backup `backup/before-matd3-masac-only-20261212` giữ nguyên code và thí nghiệm trước thay đổi, không bị xóa để bảo vệ khả năng truy nguyên. `main` phải được kiểm tra lại commit SHA sau khi merge/push; không force-push.
