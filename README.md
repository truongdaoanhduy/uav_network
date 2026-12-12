# MATD3 / MASAC — bản sao lưu source V399R1 và baseline seed 44

**Phạm vi đang phát triển: chỉ MATD3 và MASAC.** Hai biến thể FastMATD3-SimbaV2 và FlashMASAC-Distributional không còn nằm trong active code/CLI. Các source/test lịch sử đã xóa khỏi nhánh hiện hành vẫn có trên nhánh backup `backup/before-matd3-masac-only-20261212`. **TX-ACK learned 5D của V392 vẫn được hỗ trợ** bởi `fp32-unified` (`--cont-dim 5 --obs-dim 91`). Xem [tài liệu profile hai thuật toán](docs/MATD3_MASAC_ONLY_V399R1_VI.md).


Bản source này được đồng bộ ngày **12-12-2026** từ các ZIP đã kiểm SHA256 trên CPU Sandbox. Source V399R1 được giữ ở nhánh sao lưu `backup/matd3-masac-v399r1-no-checkpoints-20261212` và sau đó được đưa lên `main` bằng fast-forward cùng tài liệu onboarding/flow. Các báo cáo và metadata trước thời điểm này có thể vẫn mô tả trạng thái main lịch sử; đọc [luồng mới nhất đã kiểm chứng](docs/START_HERE_LATEST_FLOW_V399R1_VI.md) để tránh nhầm.

## Chạy end-to-end từ nhánh `main`

Launcher **chỉ hỗ trợ MATD3 và MASAC** trên hai backend V399R1 CPU và unified FP32; không viết lại thuật toán. Xem [luồng E2E + lệnh chạy, input/action/output, giới hạn GPU](docs/END_TO_END_MAIN_V399R1_VI.md).

```bash
# Real World V399R1, CPU, MATD3; chạy smoke ngắn để xác nhận wiring.
python scripts/run_e2e.py --backend cpu-world --algo matd3 --smoke

# Luồng đầy đủ của prototype cùng seed44 (512 collector steps, 4 World).
python scripts/run_e2e.py --backend cpu-world --algo matd3 --seed 44

# Synthetic self-test của unified FP32, KHÔNG phải World thật.
python scripts/run_e2e.py --backend fp32-unified --algo masac --self-test
```

Dùng `bash run_e2e.sh` như cách gọi tương đương; hoặc `--dry-run` để xem lệnh mà không chạy. Log và checkpoint được lưu **ngoài Git** tại `~/uav_e2e_runs/`. Luồng GPU real World có option riêng, chưa được chứng nhận full CUDA World PASS.

## Bắt đầu ở đâu?

> **Bắt đầu từ đây nếu mới tham gia dự án:** [Giới thiệu dự án từ con số 0](docs/PROJECT_OVERVIEW_FOR_NEWCOMERS_VI.md). **Luồng V399R1/MATD3–MASAC gần nhất đã thực sự chạy trên CPU, sơ đồ và lệnh tái lập:** [START_HERE_LATEST_FLOW_V399R1_VI.md](docs/START_HERE_LATEST_FLOW_V399R1_VI.md). Đây là prototype seed 44; không nhầm với V254/V255 (main lịch sử) hoặc V313 GPU.

- **Baseline MATD3/MASAC mới:** [baselines/matd3_masac](baselines/matd3_masac).
- **Cấu hình vanilla và ablation A0–A8:** [configs](baselines/matd3_masac/configs).
- **Kết quả activation / observation normalization:** [báo cáo](baselines/matd3_masac/REPORT_ACTIVATION_OBSNORM_VI.md).
- **Đối chiếu paper và source:** [SOURCE_MAP](baselines/matd3_masac/SOURCE_MAP.md), [paper review](baselines/matd3_masac/research/PAPER_REVIEW_VI.md).
- **World V399R1:** source ở root repo, đặc biệt `scripts/gpu/` và `research/zhang_xue/`.
- **Kết luận kiểm chứng V399R1 đã hiệu chỉnh:** [báo cáo R1](docs/releases/v399r1/reports/BAO_CAO_KIEM_CHUNG_V399R1_VI.md).
- **Phạm vi và biên nhận đồng bộ:** [GitHub sync](docs/GITHUB_SYNC_20261212_VI.md).
- [README World lịch sử](docs/archive/README_WORLD_RELEASE_V399R1.md) được giữ để truy nguyên; các tuyên bố về scenario active trong đó thuộc phiên bản lịch sử.

## Kiểm tra package trên CPU

Từ root repo, dùng Python CPU có sẵn (hoặc một venv riêng với các requirements đã ghim):

```bash
UAV_REPO="$PWD"
STUDY_PY=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python
cd "$UAV_REPO/baselines/matd3_masac"
PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$STUDY_PY" -m pytest -q
```

Trên máy mới, thay `STUDY_PY` bằng Python trong venv riêng. World CPU dùng `requirements/cpu.txt`; learner dùng `baselines/matd3_masac/requirements.txt` và `requirements-world-cpu.txt`. Root `requirements.txt` là profile CUDA/cu118 lịch sử. Lần đồng bộ này không cài lại môi trường.

## Chạy World từ source đã clone

Đặt `UAV_REPO` thành đường dẫn clone; `--world-root` nhận **root repository**, không phải thư mục venv. Ví dụ một lượt A8 seed 44, output ngoài Git:

```bash
cd "$UAV_REPO/baselines/matd3_masac"
PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$STUDY_PY" -m uav_baselines.run_world \
  --config configs/a8_relu_obsnorm_soft_logit_l2.json \
  --world-root "$UAV_REPO" --out /path/to/new-run-a8 \
  --seed 44 --steps 512 --warmup 64 --num-envs 4 \
  --horizon 200 --eval-horizon 128 --batch 64 --capacity 4096
```

Đây là lệnh tái lập, không phải một lượt train mới đã chạy khi đồng bộ. A8 thêm soft raw-logit L2 và reward scaling, **không phải vanilla MATD3**. Dùng các config vanilla khi xây baseline đối chứng.

## Replay, log và checkpoint

Git chứa code, config, tests, tài liệu và metadata truy nguyên. Replay arrays, checkpoint, ZIP/PDF/plots và raw log mới giữ trong các gói đã bàn giao ngoài Git.

Lấy `data/REAL_REPLAY_512_V398.npz` từ `MATD3_ACTIVATION_OBSNORM_SEED44_20261212.zip` hoặc từ `learner/data/` của gói tổng hợp. SHA256 replay phải là:

```text
7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d
```

Runner replay nhận `--dataset /absolute/path/to/REAL_REPLAY_512_V398.npz`. Wrapper `tools/reproduce_cpu.sh` nguyên bản yêu cầu replay tại `data/REAL_REPLAY_512_V398.npz`; cần lấy dữ liệu trước khi dùng wrapper. Các liên kết evidence/figures/source_history trong tài liệu gốc trỏ tới nội dung ZIP, không phải file được đưa lên Git.

UavNetSim tham khảo được ghim bằng submodule:

```bash
git submodule update --init third_party/UavNetSim
```

## Trạng thái khoa học

- Thử nghiệm learner mới dùng **một seed 44 trên CPU**; kết quả không chứng minh hội tụ hoặc độ bền đa seed.
- Giảm sat99 không tự chứng minh chất lượng nhiệm vụ tốt hơn; endpoint FP32 đúng ±1 và đạo hàm đúng 0 được báo riêng.
- Full CUDA World chưa có smoke PASS được xác minh trong lượt này; CUDA learner không đồng nghĩa CUDA World.
- Kiểm chứng toàn repo V399R1 vẫn có **179 failure elements / 174 testcase identities**, bên cạnh **3.821 passed / 255 skipped**. Kết quả package nhỏ không thay cho toàn repo.
- Các báo cáo V398/V399 cũ được giữ để truy nguyên; đọc báo cáo V399R1 và báo cáo activation mới để biết phần nào đã sửa hoặc còn mở.
