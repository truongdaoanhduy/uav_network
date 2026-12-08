# V361 — G12: CPU-scale 1.024 env / batch 2.048 / U=4; GPU & replay 500k chưa hoàn thành

**Ngày:** 2026-12-08 (Asia/Ho_Chi_Minh). **Repo:** `truongdaoanhduy/uav_network` — nhánh `experiment/v361-incremental-audit-g12-capacity-cpu-20261208` từ V360 commit `4eb17ffa2d8a230b3992f6df505de83e82b7b53e`.

**Trạng thái chính thức: `G12=PENDING`**. Phần nhỏ CPU là **`PASS_CPU_SAMPLE`**, nhưng GPU parity **`BLOCKED_CUDA`**, replay 500k/1m **`BLOCKED_BACKEND`**, 20k episodes **`NOT_TESTED`**. **Không khóa G12**, không ghi `LOCKED_CPU`, `LOCKED_GPU` hoặc hoàn tất long training. G01–G11 vẫn giữ khóa và SHA gốc V360 hợp lệ; lần này **không sửa trainer, network, world, Hybrid MATD3**.

## 1. Hardware có thật, không phỏng đoán

- `/home/aduy/miniconda3/bin/python`; PyTorch `2.7.1+cu126`, NVIDIA Warp `1.18.0`.
- CUDA: `torch.cuda.is_available()==False`, `warp.is_cuda_available()==False`, 0 GPU device; `nvidia-smi` không có; Warp nói "CUDA driver not available". PyTorch được cài với CUDA support **không đồng nghĩa** đã có driver GPU chạy được.
- RAM vật lý ~**7,52 GiB**, RAM free lúc thử ước **3,0–3,3 GiB**, nên không cố cấp phát replay 500k/1m cùng simulator 1024 env. Tool benchmark có memory guard để **chặn** nếu RAM free dưới mức cấu hình thay vì OOM host. CPU/GPU parity không thể gọi; không dùng máy thuê GPU nào khác.

## 2. Năng lực thực tế đã đo bằng Warp CPU + chính Hybrid MATD3 V360

Lệnh tái hiện `scripts/audit/g12_cpu_capacity_v361.py`: gọi **thật** `scripts/gpu/train_joint_radio_v345.py::run_joint_radio_cpu_v345`, bao gồm Zhang reward V357, HELLO110 telemetry, DSDV/PHY/MAC packet thực, P_HELLO/P_DATA, recipient8, replay, six twin-critics, Gumbel-ST, 0,2/0,25W radio RX/IDLE. Phát sinh DATA tới GCS/peer và E2E ACK trong world thật. Những con số dưới là **trên host hiện tại**, không phải GPU benchmark.

| Probe | Môi trường × vector steps | Batch / updates per step | Updates hoàn tất | Wall time (giây) | Peak RSS (MiB) | Kết quả |
|---|---|---|---:|---:|---:|---|
| Seed 44 | **1.024 × 2** | **2.048 / 4** | **4** | **8,33** | **2.299** | PASS CPU |
| Seed 43 | **1.024 × 2** | **2.048 / 4** | **4** | **8,68** | **2.299** | PASS CPU |
| Seed 44 stress | **256 × 20** | **1.024 / 4** | **68** | **21,06** | **1.202** | PASS CPU |

Cả ba: **0 MAC overflow, loss hữu hạn, Zhang Eq27/28 đang chạy**. 1.024 × 2 ở seed44 sinh 28.672 HELLO packets, 536 GCS DATA và 4.629 peer DATA; seed43 sinh 28.672 HELLO, 263 GCS DATA và 4.903 peer DATA. Trong trường hợp seed44 ×256 env ×20 steps, sinh **5.120 transitions** và training vẫn PASS khi pilot bắt đầu cắt replay xuống 4.096.

Cả hai seed 1.024 env kết thúc với `motion_tanh_saturation_fraction=0`, `hello_power_tanh_saturation_fraction=0`, `data_power_tanh_saturation_fraction=0`; chỉ là **ảnh chụp sau 4 optimizer updates**, không chứng minh không bão hòa trong 20.000 episodes. Case 256env×20steps/68 optimizer updates cũng có saturation cuối bằng 0, `data_power_pre_tanh_abs_mean≈0,547`. Những chỉ số này **chỉ đo tại delayed actor update cuối**, không phải thống kê toàn bộ quá trình.

**Thêm probe world chỉ simulation (không training):** thực khởi tạo 1.024 env ~3,5 s, world RSS ~1.863 MiB, hai vector steps tốn ~1,40 s và ~2,44 s, reward hữu hạn, không MAC overflow. Tốc độ CPU đo thay đổi đáng kể theo tình trạng buffer/độ tranh chấp MAC và overhead; **không suy ra** throughput GPU hay thời gian cho 20k episodes từ kết quả hai bước.

### Bằng chứng JSON đã được tạo từ lệnh chạy thật

- `cpu_1024_b2048_u4_seed44.json`
- `cpu_1024_b2048_u4_seed43.json`
- `cpu_256_s20_b1024_u4_seed44.json`
- `cpu_g12_regression.json`

Mỗi benchmark lưu timestamp, phiên bản GPU/CUDA, chính xác envs/steps/batch/U, wall seconds, peak RSS, loss cuối, counters và SHA256 nguồn production. Dùng `tests/test_v361_g12_evidence.py` để đối chiếu JSON, SHA, guard không đánh dấu G12 là LOCKED.

## 3. Replay hiện chưa đáp ứng mục tiêu 500.000/1.000.000

Runner `run_joint_radio_cpu_v345` **chỉ là CPU pilot**:

```python
replay.append({...})
if len(replay)>4096: replay=replay[-4096:]
```

`_sample` chọn từ Python list với NumPy `rng.choice(len(replay), size=batch_size, replace=False)` rồi `torch.stack`. **Replay cố định 4096** là khác 500k/1m mà người dùng đặt cho long training. V361 kiểm qua source `inspect.getsource` và regex exact retention, không điền capacity bằng số bịa trong báo cáo; nếu source đổi, công cụ từ chối đo với contract cũ.

Với **FP32 và ABI thực tế V360**, mỗi transition tối thiểu cần:

- 2 × (6 UAV × 95 floats) observation/next observation = **1.140 floats**.
- 6 UAV × 4 continuous action = **24 floats**.
- 6 UAV × 8 one-hot recipient = **48 floats**.
- Reward scalar và terminated = **2 floats**.
- Tổng **1.214 floats × 4 B = 4.856 B/transition**.

| Replay FP32 | Payload tối thiểu | GiB tối thiểu |
|---|---:|---:|
| Batch 2.048 | 9.945.088 B | ~0,0093 GiB |
| 500.000 transitions | **2.428.000.000 B** | **2,261 GiB** |
| 1.000.000 transitions | **4.856.000.000 B** | **4,522 GiB** |

Các giá trị này là **cận dưới**, chưa tính tensor view, metadata, Python dict/list, sampling stacks, Adam states, mô phỏng Warp, CUDA contexts và fragmentation. Hiện **chưa có bằng chứng** ring replay FP32 500k/1m hoạt động ổn định cùng world 1024 trên CPU/GPU. Để hoàn thành G12 cần backend replay phù hợp (preallocated ring/chunked on CPU/GPU, xử lý seed và dtypes nhất quán), rồi thử nghiệm B2048 U4 và capacity 500k thật.

## 4. Đã harden quy trình chống khóa giả G12

`scripts/audit/close_gate_v353.py` bản V360 chỉ chạy **CPU local + CPU fresh full-flow**, rồi có thể chuyển một candidate thành `LOCKED_CPU`. Điều này **không đủ** cho G12 vì G12 yêu cầu GPU parity và long training. V361 thêm guard `G12_GPU_REQUIRED` **sau các check SHA/test hiện có**: kể cả gán giả `G12=CANDIDATE_CPU` với SHA và đường test hợp lệ, vẫn từ chối khóa G12 nếu chỉ dùng CPU closer. `tests/test_v361_g12_capacity.py` kiểm trường hợp này thực tế. Để khóa G12 tương lai phải xây dựng một đường GPU-aware closure mới, ghi bằng chứng CUDA + long-run, không gỡ guard hoặc bịa attestation.

**Không chỉnh sửa code production của G01–G11** hay SHA đã khóa; không phải mở lại và khóa lại các gate đó. Tuy nhiên đã chạy một **full-flow mới từ reset** theo đúng yêu cầu của người dùng:

`python scripts/audit/g12_cpu_regression_v361.py --output .../cpu_g12_regression.json` đã thực thi trong các tiến trình riêng:

1. `tests/test_v361_g12_capacity.py` **4 PASS**.
2. `tests/test_v353_full_flow_gate.py` **3 PASS** (world mới, bao gồm seed43/44 và reset).
3. `verify_gate_locks_v349.py` **PASS** cho G01–G11; G12 vẫn PENDING.
4. `verify_fullflow_attestations_v353.py` **PASS** cho G01–G11; G12 vẫn PENDING.

**8/8 test kiểm chứng capacity/evidence** cũng PASS; đó là partial G12 CPU tests, không phải G12 GPU completion.

## 5. Những điều kiện chặn G12 cuối cùng

| Yêu cầu G12 | Kết quả hiện tại | Bước bắt buộc trước khóa |
|---|---|---|
| 1.024 env thực | **PASS_CPU_SAMPLE** | GPU same-topology reproducibility + throughput |
| Batch 2.048, U4 | **PASS_CPU_SAMPLE** | GPU FP32 train, loss finite, benchmark đại diện |
| Source UavNetSim/MAC/PHY parity | G04–G07 CPU sample đã seal | CUDA end-to-end + packet/event parity các case source |
| Replay ≥500k FP32 | **BLOCKED_BACKEND**, pilot cap4096 | Backend 500k ring thật, test memory, sample fairness |
| Replay 1m FP32 | **BLOCKED_BACKEND**, pilot cap4096 | Tách GPU/CPU memory, thực test trên phần cứng đích |
| CPU↔CUDA Warp parity | **BLOCKED_CUDA** (0 GPU) | GPU driver, per-case state/PHY/MAC/DS/reward comparisons |
| 20.000 episodes | **NOT_TESTED** | Long training trên GPU phù hợp, nhiều seeds, checkpoints/metrics |
| Long-run tanh/NaN/overflow | **NOT_TESTED** | Time series pre-tanh XY/HELLO/DATA, critic gradients, delivery, energy, MAC |

**G12 vẫn chính thức `PENDING`**. Trong manifest `gates.json` chỉ ghi các **bằng chứng CPU bổ sung và lý do blocked**, không thêm SHA vào `locked_sha256` để ngụy tạo khóa. Thời gian GPU và vốn thuê máy chưa phát sinh; không tự bật Vast.ai/Kaggle/dịch vụ bên ngoài.

## 6. Cách tái hiện, tránh OOM

```bash
cd /home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v361_g12_capacity.py tests/test_v361_g12_evidence.py
# Chỉ khi RAM free >2.6 GiB; output phải là đường mới, không overwrite bằng chứng cũ:
/home/aduy/miniconda3/bin/python scripts/audit/g12_cpu_capacity_v361.py \
  --envs 1024 --steps 2 --batch-size 2048 --updates-per-step 4 \
  --learning-starts 0 --seed 44 --output /tmp/v361_new_cpu_1024.json
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Chưa được làm:** gọi `close_gate_v353.py --gate G12` để qua mặt CUDA. Tool đã được harden tự từ chối và phải giữ nguyên như vậy cho tới khi có GPU-verified release process.
