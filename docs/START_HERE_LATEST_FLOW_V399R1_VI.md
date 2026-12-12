> **Cập nhật phạm vi learner:** Main mới chỉ giữ MATD3 và MASAC. CPU prototype trong tài liệu này dùng 4D/90; unified hỗ trợ **5D/91 khi bật learned TX-ACK V392**. Xem [`MATD3_MASAC_ONLY_V399R1_VI.md`](MATD3_MASAC_ONLY_V399R1_VI.md).

# Luồng chạy gần nhất đã được kiểm chứng — UAV Network V399R1 và MATD3/MASAC

> Ngày đối chiếu: 12-12-2026. Đây là **luồng mới nhất đã chạy thử và lưu bằng chứng**, không phải tuyên bố có một job huấn luyện đang chạy. Không có tiến trình train MATD3/MASAC nào chạy tại thời điểm kiểm tra trên Sandbox. Tài liệu tách rõ **baseline nghiên cứu ngắn trên CPU** với **các pipeline GPU/production lịch sử**.

> **Launcher end-to-end mới trên `main`:** `python scripts/run_e2e.py --backend cpu-world --algo matd3 --smoke` dùng chính `run_world.py` bên dưới; xem [END_TO_END_MAIN_V399R1_VI.md](END_TO_END_MAIN_V399R1_VI.md). Các lệnh/hyperparameters của từng profile vẫn cần giữ riêng.

## 1. Đọc trong 2 phút

Dự án mô phỏng **6 UAV + 1 trạm điều khiển mặt đất (GCS)**. UAV phải tìm mục tiêu, đo đạc, duy trì pin và truyền bằng chứng về GCS qua mạng không dây. Mỗi UAV chỉ nhận observation cục bộ khi hành động; trong quá trình học, critic có thể dùng dữ liệu chung của nhóm (CTDE: centralized training, decentralized execution).

**Luồng mới nhất thực sự đã chạy trong nhánh này**: `baselines/matd3_masac/src/uav_baselines/run_world.py` với World CPU của V399R1, cấu hình JSON riêng cho MATD3/MASAC, seed 44; đối chứng fixed replay do `run_replay.py` đảm nhiệm. 9 profile MATD3 A0–A8 được thử trên replay và trên World CPU. MASAC có baseline và lượt thí nghiệm riêng trước đó, **không** phải chín ca A0–A8.

```text
config JSON + seed 44
        |
        v
CPU World (Warp trên CPU; 6 UAV, GCS, cảm biến, mạng vô tuyến, năng lượng)
        | observation: [số world, 6 UAV, 90 feature]
        v
Actor phân tán MATD3 hoặc MASAC, chỉ quan sát dữ liệu cục bộ
        | 4 action liên tục: move X, move Y, HELLO TX power, DATA TX power
        | 8 lựa chọn routing: SILENT, 6 UAV, GCS (mask ngăn lựa chọn không hợp lệ)
        v
World adapter: đổi action -> chuyển động, công suất watt, packet/PHY/MAC
        | cập nhật vật lý, sensing, Dempster–Shafer, relay, ACK, pin, thời gian
        v
reward + next_obs + terminated/truncated + network/coverage metrics
        |
        +--> replay buffer --> minibatch --> Q1/Q2 critic --> actor update
        |                                             |           |
        |                          MATD3 twin-min/target noise/delayed actor
        |                          MASAC soft Bellman/entropy/alpha updates
        |
        +--> evaluate cùng seed, không huấn luyện tại bước evaluate
                    |
                    v
         RESULT.json, train_trace.jsonl, PROTOCOL.json, learner.pt
```

**Chú ý:** `learner.pt` là checkpoint của learner trong lượt prototype, không phải full-session World + replay + RNG checkpoint. Checkpoint **không có trong GitHub**.

## 2. Hai lớp phần mềm không được nhầm lẫn

| Lớp | Đường dẫn | Nhiệm vụ |
|---|---|---|
| **World / môi trường** | `research/zhang_xue/src/zhang_xue/` và `scripts/gpu/` | Vật lý bay, đối tượng/mục tiêu, cảm biến, Dempster–Shafer, truyền thông, pin, các kernel NVIDIA Warp và entrypoint World. |
| **Baseline nhỏ mới nhất** | `baselines/matd3_masac/src/uav_baselines/` | MATD3/MASAC PyTorch độc lập để so sánh thuật toán, đo bão hòa tanh, chạy một seed trên World CPU. |
| **Learner tích hợp lịch sử** | `uav_network/algorithms/` | MATD3/MASAC và nhiều biến thể khác qua các đời dự án; KHÔNG đồng nhất tự động với baseline nhỏ. |
| **V395/V399 production-style learners** | `baselines_clean/` | Canonical/Fast/Flash và runner e2e lớn, các phương án anti-saturation có checkpoint contract riêng. |
| **Lịch sử và chứng cứ** | `docs/`, `audits/`, `audit/`, `reports/`, `tests/` | Báo cáo đã thử, regression, evidence cũ, kết luận còn mở. Các file tên Vxxx không đều là code đang được chọn. |

Không chạy `scripts/gpu/train_fullflow.py` rồi coi đó là phép thử mới nhất: file này khai báo **V313 frozen scenario** (DSDV, 15 targets, 10 buildings, 3 blackouts, không phải Neighbor82 one-hop của baseline seed44). Tương tự, README `main` trước đây nói về V254/V255 với 40 targets/20 buildings/7 blackouts; đó là **cấu hình lịch sử khác**, không trộn kết quả.

## 3. World thật mà prototype đã dùng

`world_adapter.py::CPUWorldAdapter` tạo World thông qua `scripts/gpu/one_hop_world_v365.py::make_one_hop_world_v365`:
- 6 UAV và 1 GCS; protocol truyền tin HELLO **82-byte Neighbor82**, route selection trực tiếp từng hop; không mặc nhiên DSDV tự chuyển tiếp DATA qua nhiều hop.
- `OneHopWorldV365` kế thừa runtime World và MAC/PHY của các module V345/V80; World được chạy với `device='cpu'` và kiểm tra host nghiêm ngặt trong lần prototype.
- Observation sau compact là **90 feature/UAV**, với alive flag ở index 9.
- Actor xuất 4 continuous commands trước phép chuyển đổi vật lý, và 8 routing logits. Các lệnh công suất điều chỉnh trong khoảng **0.025–0.100 W** cho HELLO và DATA; action chuyển động là XY chuẩn hóa. Nhánh ACK power học riêng chỉ khi tùy chọn tương ứng bật, **không nằm trong bốn action của ca đang báo cáo**.
- World tạo `next_obs`, `reward`, cờ terminal/truncation và thông tin như coverage, AoI, GCS offered/received. Replay giữ **next_obs trước autoreset**; collector dùng `reset_obs` để khởi động episode mới.

Các yếu tố khoa học gồm năng lượng bay và vô tuyến, nhận thức Dempster–Shafer, packet custody, MAC/ACK, giới hạn hình học, mất sóng và tuổi thông tin AoI. Bản CPU World là phép mô phỏng, **không phải phần mềm điều khiển UAV thật**.

## 4. Learner hoạt động như thế nào?

- **MATD3**: actor quyết định (deterministic), hai centralized critics Q1/Q2, Bellman target lấy `min(Q1,Q2)`, noise làm mượt target action; actor/target cập nhật trễ theo `policy_delay`. Actor loss thay action của một agent bằng policy mới, còn teammate actions của loss tương ứng lấy từ replay. File: `src/uav_baselines/matd3.py`.
- **MASAC**: actor Gaussian có tính ngẫu nhiên (stochastic), Tanh để đưa continuous action vào [-1,1], hai centralized critics, entropy theo từng agent và hệ số `alpha` cập nhật được. File: `src/uav_baselines/masac.py`.
- Cả hai có actor chỉ nhận observation cục bộ; critic nhận joint observation/action. Mạng mặc định gồm **2 hidden layers 256 units**, hidden Tanh. Có thể đổi hidden ReLU độc lập ở actor/critic.
- Phần routing `disc_dim=8` với masked categorical/ST-Gumbel là **mở rộng cho UAV**, không phải baseline continuous thuần trong paper. Khi cần so baseline continuous, đặt `disc_dim=0` ở môi trường phù hợp; adapter World ở đây yêu cầu layout hybrid 4+8.
- `Replay` lấy các transition để cập nhật bằng minibatch; optimizer Adam, PyTorch FP32, CPU trong protocol đã kiểm chứng.

## 5. Luồng chạy thực nghiệm một seed 44

1. Chọn `configs/matd3_vanilla.json`, `configs/masac_vanilla.json` hoặc một cấu hình A0–A8.
2. Tạo World CPU, reset với seed 44, khởi tạo learner và replay.
3. Thu **64 collector steps warmup** (4 World song song). Nếu bật observation norm, fit thống kê trong warmup rồi đóng băng; lấy alive/route masks từ observation thô.
4. Từ bước 65 đến bước 512, actor tạo action; World tiến một bước, tạo reward/next_obs/metrics và ghi replay; learner cập nhật từ minibatch **64**.
5. MATD3 có nhịp cập nhật actor bằng một nửa critic khi `policy_delay=2`; MASAC cập nhật actor ở các learner updates của nó.
6. Đánh giá đầu/cuối trên 4 World, horizon 128; kết quả được ghi theo protocol/seed, không gọi đây là hội tụ hoặc đánh giá đa seed.

Lượt chạy prototype đã ghi: **512 collector steps × 4 World = 2.048 joint transitions**, **448 critic updates** sau warmup; MATD3 có **224 actor updates**. Đây là budget ngắn, không phải 20.000 episodes.

### Lệnh chạy từ root repo (venv CPU có đúng requirements)

```bash
cd /duong/dan/den/uav_network
REPO="$PWD"

cd baselines/matd3_masac
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m pytest -q

python -m uav_baselines.run_world \
  --config configs/matd3_vanilla.json \
  --world-root "$REPO" \
  --out /duong/dan/ngoai/git/matd3_seed44_01 \
  --seed 44 --steps 512 --warmup 64 \
  --num-envs 4 --horizon 200 --eval-horizon 128 \
  --batch 64 --capacity 4096
```

Chạy MASAC: **chỉ đổi config** thành `configs/masac_vanilla.json` và `--out` thành thư mục chưa tồn tại. Chạy A8: đổi config thành `configs/a8_relu_obsnorm_soft_logit_l2.json` và output khác. A8 là **biến thể thêm reward scale 0.01 + soft logit L2 0.05**, không gọi là vanilla.

**Môi trường:** dùng Python >=3.10 trong venv riêng, Torch 2.7.1 CPU và `baselines/matd3_masac/requirements.txt`; khi chạy World cài thêm `baselines/matd3_masac/requirements-world-cpu.txt`. Đọc `README_CPU_VI.md` trước khi cài; root `requirements.txt` là profile CUDA/cu118 lịch sử, không dùng để cài CPU theo thói quen. Các lệnh trên là cách **tái lập**, không phải xác nhận vừa chạy lại toàn bộ training trên commit mới.

### Offline replay

```bash
python -m uav_baselines.run_replay \
  --config configs/a0_tanh_raw.json \
  --dataset /duong/dan/REAL_REPLAY_512_V398.npz \
  --out /duong/dan/ngoai/git/a0_replay_seed44_01 \
  --seed 44 --updates 1000 --batch 64
```

Replay NPZ này **không được đưa lên GitHub**, phải lấy từ ZIP evidence đã bàn giao, xác nhận SHA256 `7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d`.

## 6. Hiểu chỉ số và kết quả đúng phạm vi

`sat99` là tỷ lệ các continuous action components có `|tanh(z)| > 0.99`; **khác** tỷ lệ đạo hàm đúng 0 và **không** phải chỉ số chất lượng nhiệm vụ. Cần xem thêm `max|z|`, đạo hàm thành phần, từng kênh (move X, move Y, HELLO, DATA), return và coverage.

Lượt World CPU seed44 của MATD3:
- Đối chứng Tanh A0: `sat99=25%` gộp; kênh **DATA power=100% sat99**.
- Đổi hidden ReLU actor+critic A2: `sat99=100%` cuối World eval, nên đổi ReLU **một mình không sửa được bão hòa**.
- A8 ReLU + frozen obs norm + reward scale + soft logits penalty: `sat99=0%` ở evaluation cuối, return cải thiện so với A7 nhưng coverage giảm **31.67% → 26.67%**.
- Profile Tanh có phạt mềm của gói trước còn có return/coverage tốt hơn A8 trong các lượt ngắn lịch sử; chưa có bằng chứng ReLU tốt nhất toàn diện.

Báo cáo chi tiết: `baselines/matd3_masac/REPORT_ACTIVATION_OBSNORM_VI.md`. Tránh dùng các con số này để nói policy đã hội tụ hay MATD3 thắng MASAC một cách thống kê.

## 7. Trạng thái còn mở

- Lượt toàn repository V399R1 gần nhất còn **179 failure elements/174 test identities**, dù có **3.821 PASS và 255 SKIP**. Có testcase cần CUDA và nhiều gate lịch sử chưa khép lại.
- Chưa có **full CUDA World smoke PASS**. GPU learner chạy được không đồng nghĩa kernel World GPU đã chạy.
- Online GPU cùng seed chưa chứng minh lặp từng bit; nguyên nhân chưa được khoanh đúng thành một toán tử duy nhất.
- Các bài thử learner seed44 trên CPU chỉ là bước thăm dò; chưa đánh giá nhiều seed/hội tụ dài hạn.
- Một số file README/version cũ mô tả scenario khác. Phải cố định config, source hash, seed, protocol trước khi so kết quả.
- `main` được cập nhật bằng fast-forward từ bản source V399R1 **không checkpoint**; không có dữ liệu replay, training weights hoặc log thô mới trong Git.

## 8. Nếu muốn sửa một phần của hệ thống

| Muốn làm gì | File khởi đầu |
|---|---|
| Sửa MATD3 actor loss, twin Q, delayed target | `baselines/matd3_masac/src/uav_baselines/matd3.py` |
| Sửa MASAC entropy/alpha/Gaussian | `baselines/matd3_masac/src/uav_baselines/masac.py` |
| Đổi Tanh/ReLU/LayerNorm, normalizer | `baselines/matd3_masac/src/uav_baselines/networks.py`, `config.py` |
| Sửa action XY, HELLO/DATA, reset/evaluation | `baselines/matd3_masac/src/uav_baselines/world_adapter.py`, `run_world.py` |
| Sửa one-hop relay/Neighbor82 | `scripts/gpu/one_hop_world_v365.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/` |
| Sửa sensor, belief, pin, MAC/PHY | `research/zhang_xue/src/zhang_xue/{sensing,belief,mobility,communication}/` |
| Làm production-style GPU/large-scale flow | `baselines_clean/` và báo cáo V399R1 (chưa đạt full CUDA World smoke) |

Để hiểu từ đầu, đọc thêm `docs/PROJECT_OVERVIEW_FOR_NEWCOMERS_VI.md`, `baselines/matd3_masac/SOURCE_MAP.md` và `docs/releases/v399r1/reports/BAO_CAO_KIEM_CHUNG_V399R1_VI.md`.
