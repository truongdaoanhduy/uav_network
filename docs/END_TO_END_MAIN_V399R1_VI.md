# UAV Network V399R1 - Luồng end-to-end chính thức để chạy từ `main`

> Cập nhật 12/12/2026. Đây là **entrypoint thống nhất cho các runner gốc đã có**, không thay thế scientific algorithms, không thay đổi defaults của World và không khẳng định long-running GPU/CUDA World đã được kiểm chứng hoàn toàn.

**Từ bản tập trung MATD3/MASAC:** CLI hiện chỉ hỗ trợ `matd3` và `masac`. Nhánh `fp32-unified` vẫn hỗ trợ cả **4D mặc định (90 obs)** và **5D learned ACK (91 obs)**. Xem [chỉ dẫn hai thuật toán](MATD3_MASAC_ONLY_V399R1_VI.md); báo cáo/biên bản lịch sử trước đó có thể nhắc đến các thuật toán đã xóa khỏi active tree.

## 1. Bắt đầu: chạy World thật trên CPU

Đứng ở root của `uav_network`, sau khi chuẩn bị Python venv theo `baselines/matd3_masac/README_CPU_VI.md`:

```bash
# Kiểm tra CLI mà không chạy và không tạo output:
python scripts/run_e2e.py --backend cpu-world --algo matd3 --smoke --dry-run

# End-to-end smoke: World V399R1 thật, vài bước, 1 environment:
python scripts/run_e2e.py --backend cpu-world --algo matd3 --smoke

# Lượt nghiên cứu seed44: 512 collector steps, 4 environments, warmup 64.
python scripts/run_e2e.py --backend cpu-world --algo matd3 --seed 44

# Dùng MASAC thay cho MATD3 (cùng loại World, không phải cùng policy):
python scripts/run_e2e.py --backend cpu-world --algo masac --seed 44

# Thay config: A8 là experimental regularized MATD3, KHÔNG phải vanilla:
python scripts/run_e2e.py --backend cpu-world --algo matd3 \
  --config configs/a8_relu_obsnorm_soft_logit_l2.json
```

Ngắn gọn hơn, từ root: `bash run_e2e.sh --backend cpu-world --smoke`. Chạy `--help` để xem cờ wrapper. Nếu Python mặc định không có Torch/Warp, dùng đúng interpreter của venv: `PYTHON_BIN=/duong/dan/venv/bin/python bash run_e2e.sh --backend cpu-world --smoke`. Launcher **không tự cài CUDA, Torch hoặc Warp**, hãy chuẩn bị môi trường theo README baseline trước.

Mặc định output nằm ngoài repo tại `~/uav_e2e_runs/<UTC>_cpu-world_<algo>_seed44/`, không ghi đè thư mục cũ. Có thể chọn `--output /path/new-dir` (đường dẫn **chưa tồn tại** và **không ở trong repo Git**).

Cần tùy chỉnh ngân sách không thay code:

```bash
python scripts/run_e2e.py --backend cpu-world --algo matd3 --seed 44 \
  --output ~/uav_e2e_runs/my_first_real_world \
  -- --steps 512 --warmup 64 --num-envs 4 --horizon 200 \
     --eval-horizon 128 --batch 64 --capacity 4096
```

**Quan trọng:** Tất cả cờ sau `--` được chuyển đến runner gốc; wrapper giữ quyền điều khiển `--seed`, `--config`, `--world-root`, `--out` để không tạo chạy sai source hoặc ghi đè evidence. `--smoke` dùng 8 steps, warmup 2, 1 world, horizon 12 để chỉ kiểm tra wiring. Một smoke PASS không chứng minh policy hội tụ.

## 2. Sơ đồ và các tầng E2E

```text
JSON config + seed (mặc định 44)
        |
        v
Real Warp CPU World V399R1 / Neighbor82
6 UAV + 1 GCS: mobility + sensing + DS belief + HELLO/DATA + MAC/PHY/ACK
        |
        v
Observation [envs, 6 UAV, 90 features] + alive/routing masks
        |
        v
Actor MATD3 hoặc MASAC - phân tán theo từng agent (CTDE)
  | 4 continuous: Move X, Move Y, HELLO TX W, DATA TX W
  | 8 masked routing options: SILENT, UAV0..5, GCS
        v
CPUWorldAdapter: normalize/mask/scale công suất sang W, thực thi hành động
        |
        v
World.step(): cập nhật physics, evidence, forwarding, battery, PHY/MAC
        |
        v
reward + next_obs pre-autoreset + terminal/truncated/valid_mask + metrics
        |
        +----> JointReplay [obs, act, rew, next_obs, done, masks]
                    |
                    v
                minibatch
                    |
                    +--> Q1/Q2 critic + Bellman targets
                    +--> actor update MATD3 delayed / MASAC entropy alpha
        |
        v
Independent deterministic policy evaluation cùng seed (không update)
        |
        v
RESULT.json + PROTOCOL.json + trace.jsonl + World source hashes + learner.pt
```

Đây là **đường thử gần nhất thực sự được kiểm chứng trên CPU (seed44)**. Lưu `learner.pt` trong output **ngoài Git**; checkpoint này là learner-only, không chứa đầy đủ replay/World/RNG để resume nguyên phiên.

### Mapping code

| Tầng | File chính |
|---|---|
| Launcher mức repo | `scripts/run_e2e.py`, `run_e2e.sh` |
| CPU train/collector/evaluate | `baselines/matd3_masac/src/uav_baselines/run_world.py` |
| World adapter, action/reward semantics | `baselines/matd3_masac/src/uav_baselines/world_adapter.py` |
| Network/activation/obs normalization | `baselines/matd3_masac/src/uav_baselines/networks.py` |
| MATD3, MASAC | `baselines/matd3_masac/src/uav_baselines/matd3.py`, `masac.py` |
| Replay | `baselines/matd3_masac/src/uav_baselines/replay.py` |
| Real one-hop World | `scripts/gpu/one_hop_world_v365.py` |
| Simulator (DS/sensing/radio/mobility) | `research/zhang_xue/src/zhang_xue/` |
| Prototype validation | `baselines/matd3_masac/tests/` |

CPU config `matd3_vanilla.json`, `masac_vanilla.json` mặc định hidden Tanh/Tanh; A0–A8 đổi hidden ReLU, obs norm, LayerNorm, reward scale, soft logit penalty một cách tách biệt. **Không trộn bảng so sánh A0–A8 với V313 DSDV**.

## 3. Unified FP32: chỉ MATD3 và MASAC (tùy chọn nâng cao)

Khi muốn chạy **runner V395/V399 lịch sử** (World và checkpoint contracts của nó), wrapper chỉ chuyển tiếp đến `baselines_clean/unified_e2e_train_eval_2xt4.py`. Đây là flow **khác** prototype CPU ở trên, với những lựa chọn V399 preset, strict FP32, replay ring và exact full-session checkpoint **khi chọn `--save-full-checkpoint`**.

Chạy **synthetic** để kiểm tra wiring trainer trên máy chưa có GPU/World:

```bash
python scripts/run_e2e.py --backend fp32-unified --algo masac --self-test \
  -- --num-envs 2 --outer-steps 4 --warmup-outer-steps 1 \
     --batch-size 8 --replay-capacity 32 --eval-envs 2 \
     --eval-horizon 5 --horizon 8 --eval-interval 3
```

***Không báo kết quả `--self-test` là benchmark World thật.***

**Kiểm chứng integration:** bản launcher này đã thử `fp32-unified` với **World Neighbor82 thật trên CPU** (2 World, 12 outer steps, 10 learner updates, evaluation và checkpoint), bên cạnh synthetic self-test. Điều này **không** thay thế full CUDA World smoke hoặc kiểm chứng hội tụ. Xem [biên bản kiểm chứng](END_TO_END_MAIN_VALIDATION_20261212.md).

Để chạy real World, CPU World + CUDA learner trên máy Clore/Kaggle đã cài đúng GPU deps:

```bash
python scripts/run_e2e.py --backend fp32-unified --algo matd3 \
  --q1-preset q1_layernorm --learner-device cuda:0 \
  --world-device cpu --mode single_gpu --seed 44 \
  -- --num-envs 1024 --replay-capacity 1000000 \
     --batch-size 2048 --outer-steps 200 --warmup-outer-steps 4 \
     --eval-envs 256 --eval-horizon 200 --eval-interval 50
```

Thuật toán được hỗ trợ: **chỉ `matd3` và `masac`**. Preset có `vanilla` và `q1_layernorm`. Các biến thể FastMATD3-SimbaV2 và FlashMASAC-Distributional đã được loại khỏi flow đang hỗ trợ; lịch sử còn ở nhánh backup. `--mode dual_seed`/async eval cần từ hai GPU đúng như yêu cầu runner gốc.

Mặc định learner của unified real World là CUDA:0; nếu GPU không có, runner báo lỗi rõ. Mặc định `--world-device cpu` để không tuyên bố CUDA World đã được xác minh. Muốn thử `--world-device cuda:0` phải có phép kiểm và evidence GPU độc lập. Unified có checkpoint/manifest được lưu **ngoài Git** dưới `<output>/checkpoints/`. Dùng `-- --save-full-checkpoint` hoặc `-- --resume-from /path/ckpt.pt` để kích hoạt các tính năng gốc (phải đảm bảo exact config/source hash).

## 4. Output, kiểm chứng và giới hạn

```text
~/uav_e2e_runs/<utc>_<backend>_<algo>_seed44/
    E2E_LAUNCH.json       # commit, CLI, protocol, exit code, timestamps, status
    E2E_RUN.log           # full stdout/stderr gộp của runner thực
    experiment/           # cpu-world: RESULT.json, PROTOCOL.json, EVAL_INITIAL.json,
                          # train_trace.jsonl, WORLD_SOURCE_MANIFEST.json, learner.pt
    checkpoints/          # fp32-unified: policy/full-session checkpoints nếu được bật
```

- Dùng `--dry-run` để xác minh lệnh, không tạo output và không tốn GPU.
- Launcher từ chối output trong Git hoặc output đã tồn tại.
- `E2E_LAUNCH.json` ghi `status=success` **chỉ khi tiến trình runner gốc exit code 0**. Nếu lỗi, giữ log ngoài Git để điều tra.
- Unit tests của wrapper: `python -m pytest -q tests/test_e2e_entrypoint_v399r1.py`.
- Regression prototype: `cd baselines/matd3_masac && PYTHONPATH=$PWD/src python -m pytest -q`.
- Cần kiểm chứng **real CPU World** và **synthetic unified** riêng, không gộp thành full CUDA PASS.
- Báo cáo World V399R1 hiện còn gate full-suite chưa pass (179 failure elements, 174 testcase identities). **Chưa có full CUDA World smoke PASS** được ghi ở lần kiểm chứng trước. Một smoke của wrapper không khắc phục các lỗi lịch sử đó.

## 5. Vì sao không thay `scripts/gpu/train_fullflow.py`?

Script đó thuộc frozen **V313 DSDV / A2A / 15 target / 10 building / 3 blackout** và flow lịch sử `RUN_CANONICAL_FULLFLOW.md`. Đổi nó thành E2E mới sẽ làm mất ý nghĩa các báo cáo/attestations cũ. Wrapper mới tách V399R1 CPU prototype và V395/V399 unified FP32 bằng **`--backend`**, giữ scientific source nguyên vẹn.

Các tài liệu liên quan:
- `docs/PROJECT_OVERVIEW_FOR_NEWCOMERS_VI.md`
- `docs/START_HERE_LATEST_FLOW_V399R1_VI.md`
- `baselines/matd3_masac/REPORT_ACTIVATION_OBSNORM_VI.md`
- `docs/releases/v399r1/reports/BAO_CAO_KIEM_CHUNG_V399R1_VI.md`.
