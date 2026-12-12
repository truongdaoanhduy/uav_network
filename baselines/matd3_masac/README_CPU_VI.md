# MATD3: kiểm tra hidden activation và observation normalization trên CPU

Gói này khảo sát hai câu hỏi cụ thể: đổi hidden Tanh sang ReLU có giảm bão hòa ở **tanh đầu ra actor** không, và chuẩn hóa observation có giúp trong cùng điều kiện không. Chín cấu hình A0–A8 dùng MATD3, một seed `44`, chạy tuần tự trên CPU. Code MASAC từ gói baseline được giữ để dùng tiếp; bảng A0–A8 không phải chín thí nghiệm MASAC.

Kết quả và giới hạn của từng lượt chạy được tổng hợp trong `REPORT_ACTIVATION_OBSNORM_VI.md`. Đây là thử nghiệm prototype với ngân sách ngắn; không suy ra hội tụ, độ bền đa seed hay bảo đảm luôn có `sat99=0`.

## 1. Code thay đổi ở đâu?

`src/uav_baselines/config.py` thêm hai override độc lập: `actor_activation` và `critic_activation`. Khi để `null`, mỗi mạng dùng giá trị chung `activation`; khi đặt `"relu"` hoặc `"tanh"`, chỉ hidden activation của mạng đó đổi. `networks.py` áp dụng lựa chọn này cho **hai hidden layers, mỗi layer 256 units**.

Actor vẫn có Linear head. MATD3 chỉ dùng `tanh` cho bốn continuous logits để tạo box command trong `[-1,1]`. Tám routing logits giữ tuyến tính trước mask/categorical/ST-Gumbel. Critic nhận observation và joint action; Q head tuyến tính, không có tanh đầu ra. Vì vậy A2 thực hiện đúng yêu cầu **hidden ReLU cho actor và critic, tanh chỉ ở continuous action output**. A0/A1 vẫn giữ hidden Tanh theo thiết kế đối chứng.

`activation_diagnostics.py` bổ sung thống kê hidden units, đạo hàm cục bộ và probe gradient Q qua continuous action/logit. `experiment.measure()` gọi các phép đo này. `run_replay.py` ghi thêm hash actor/critic khởi tạo và trạng thái bật/tắt normalizer. Thuật toán MATD3, quyền quan sát của actor và ánh xạ command vật lý trong World được mô tả tại `SOURCE_MAP.md`.

## 2. Chín cấu hình cần đối chiếu

Tất cả dùng sáu agents, observation 90 chiều/agent, bốn continuous commands, tám lựa chọn routing, shared actor/critic và FP32. Cột “Obs norm” là thống kê đóng băng theo mục 3.

| ID / file trong `configs/` | Actor hidden | Critic hidden | Obs norm | Actor LayerNorm | Reward scale | Raw-logit L2 |
|---|---|---|---|---|---:|---:|
| A0 `a0_tanh_raw.json` | Tanh | Tanh | Tắt | Tắt | 1 | 0 |
| A1 `a1_actor_relu_raw.json` | ReLU | Tanh | Tắt | Tắt | 1 | 0 |
| A2 `a2_both_relu_raw.json` | ReLU | ReLU | Tắt | Tắt | 1 | 0 |
| A3 `a3_tanh_obsnorm.json` | Tanh | Tanh | Bật | Tắt | 1 | 0 |
| A4 `a4_actor_relu_obsnorm.json` | ReLU | Tanh | Bật | Tắt | 1 | 0 |
| A5 `a5_both_relu_obsnorm.json` | ReLU | ReLU | Bật | Tắt | 1 | 0 |
| A6 `a6_both_relu_obsnorm_actor_ln.json` | ReLU | ReLU | Bật | Bật | 1 | 0 |
| A7 `a7_relu_obsnorm_reward_scaled.json` | ReLU | ReLU | Bật | Tắt | 0.01 | 0 |
| A8 `a8_relu_obsnorm_soft_logit_l2.json` | ReLU | ReLU | Bật | Tắt | 0.01 | 0.05 |

A0→A1 đổi riêng actor; A1→A2 đổi riêng critic. A0↔A3, A1↔A4, A2↔A5 kiểm tra normalizer với cùng lựa chọn activation. A6 thêm LayerNorm giữa mỗi Linear và ReLU của actor so với A5. **A7 xuất phát từ A5, không kế thừa LayerNorm của A6.** A8 thêm penalty `0.05 × mean(z²)` trên continuous raw logits so với A7.

A2 là baseline đối chứng ReLU gần lựa chọn activation trong source TD3 tác giả, không phải tái lập nguyên xi benchmark TD3. A8 là **biến thể objective thực nghiệm**; penalty mềm không chặn cứng logits và có thể thay đổi policy tối ưu. Reward scale cũng thay đổi động học học và tỷ lệ giữa Q objective với regularizer. Không gọi A8 là vanilla MATD3.

## 3. Observation normalization và protocol

Normalizer dùng mean/variance theo feature, tính từ observations của agents còn active và transition hợp lệ. Nó không chuẩn hóa riêng từng observation như LayerNorm. Masks sống/chết và routing vẫn được đọc từ observation thô.

- **Fixed replay:** fit đúng một lần trên observation của replay huấn luyện, sau đó đóng băng suốt 1.000 critic updates. Cùng seed, minibatch schedule và dữ liệu cho mọi cấu hình; không xem đây là đánh giá trên tập dữ liệu độc lập.
- **CPU World:** fit trong 64 collector steps đầu, mỗi step bốn environments; sau đó đóng băng cả khi học và evaluation. Các cấu hình tắt normalization dùng observation thô, không áp dụng bước clipping của normalizer.
- Khi bật, phép biến đổi dùng variance floor `1e-6` và clip kết quả trong `[-10,10]`. Feature hằng không tự chứng minh dữ liệu lỗi; phải xem ý nghĩa observation và tác động đã đo.

Đây **không phải full SimBa/SimbaV2**: không có toàn bộ residual architecture, adaptive RSNorm hay hyperspherical projection của các công trình đó. Paper và source được đối chiếu trong `research/PAPER_REVIEW_VI.md` và `research/sources.json`.

Replay `data/REAL_REPLAY_512_V398.npz` chứa 512 joint transitions, được runner kiểm SHA256 trước khi dùng:

```text
7f63dea2283b05ca2ea485999ea8da54a26a5de0990a478c222de19ddf9afc6d
```

Fixed replay mặc định: batch 64, 1.000 critic updates, `policy_delay=2`. CPU World: 512 collector steps × 4 environments, warmup 64 steps, episode horizon 200, evaluation horizon 128, batch 64, replay capacity 4096. Nếu không có lượt bỏ qua vì mask, phần sau warmup tương ứng 448 critic và 224 actor updates. Đọc counters thực tế trong `RESULT.json` thay vì suy từ budget.

World evaluation dùng policy deterministic tại cùng seed trước/sau học, tính reward của mỗi episode đúng đến terminal; transition replay giữ `next_obs` trước autoreset. Return báo cáo là reward thô của World, không phải reward sau nhân `reward_scale`. Những trajectory online có thể khác nhau khi policy khác; chúng không phải cùng minibatch như fixed replay.

## 4. Chạy trên CPU Sandbox

Giải nén gói vào một thư mục mới, rồi mở terminal tại thư mục chứa README này. Dùng Python CPU đã có và source World V399R1 đã xác minh:

```bash
STUDY_PY=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/venv_cpu/bin/python
UAV_WORLD_ROOT=/home/aduy/Downloads/UAV_V399_CPU_VERIFICATION_20261212_R1/source
RUN_LABEL=activation_repeat_01

bash tools/reproduce_cpu.sh "$STUDY_PY" "$UAV_WORLD_ROOT" "$RUN_LABEL"
```

Wrapper của gói chạy kiểm thử của gói rồi các cấu hình replay/World tuần tự theo A0–A8. Mỗi lượt có receipt riêng. Chọn `RUN_LABEL` mới nếu chạy lại; runner từ chối ghi đè output. Các phép kiểm thử này chỉ xác minh package nhỏ, không chứng nhận toàn bộ repo V398/V399 PASS.

Để chỉ thử A2 trước, dùng tên output mới và chạy từng lệnh đến khi kết thúc:

```bash
"$STUDY_PY" tools/record_run.py --root "$PWD" --name trial_a2_replay --timeout 600 -- \
  "$STUDY_PY" -m uav_baselines.run_replay \
  --config configs/a2_both_relu_raw.json \
  --dataset data/REAL_REPLAY_512_V398.npz --out evidence/trial_a2_replay \
  --seed 44 --updates 1000 --batch 64

"$STUDY_PY" tools/record_run.py --root "$PWD" --name trial_a2_world --timeout 900 -- \
  "$STUDY_PY" -m uav_baselines.run_world \
  --config configs/a2_both_relu_raw.json --world-root "$UAV_WORLD_ROOT" \
  --out evidence/trial_a2_world --seed 44 --steps 512 --warmup 64 \
  --num-envs 4 --horizon 200 --eval-horizon 128 --batch 64 --capacity 4096
```

`record_run.py` đặt `PYTHONPATH` vào `src` của chính gói, giới hạn CPU threads và tắt CUDA cho process con. Không cần cài lại hoặc sửa môi trường global khi dùng venv trên. `requirements.txt` ghi learner/test dependencies; `requirements-world-cpu.txt` bổ sung Warp/World; `requirements-plots.txt` chỉ phục vụ vẽ báo cáo. World root là cây source, không phải thư mục chứa venv. Gói không chứa toàn bộ World ngoài và các lệnh này không chạy CUDA World.

### Máy CPU mới

Dùng venv riêng và cài Torch CPU trước. Các lệnh dưới là hướng dẫn tái lập môi trường; lượt này dùng venv có sẵn, chưa kiểm một lần cài sạch trên máy mới.

```bash
python3 -m venv .venv_cpu
.venv_cpu/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.venv_cpu/bin/python -m pip install -r requirements.txt
# Chỉ khi chạy World và đã có source V399R1 ngoài gói:
.venv_cpu/bin/python -m pip install -r requirements-world-cpu.txt
```

`common.restore()` chấp nhận hai override activation bị thiếu trong checkpoint focused V1 cũ bằng cách dùng fallback `activation`. Config không tương thích vẫn bị từ chối. Đây là tương thích của learner package; không phải loader checkpoint production V398/V399. File weights của 18 lượt mới giữ trong Sandbox, với đường dẫn và SHA256 tại `evidence/CHECKPOINT_MANIFEST.json`; ZIP bàn giao chứa code/log/data, không nhúng các weights này.

## 5. Đọc bằng chứng và tránh kết luận quá mức

Mỗi lượt lưu config, seed, command, source hashes, thời gian, exit code và log. `PROTOCOL.json` ghi budget, hash dữ liệu hoặc World source, Torch version và device. Replay lưu minibatch schedule; `trace.jsonl`/`train_trace.jsonl` và `RESULT.json` lưu chỉ số qua thời gian. Learner checkpoint do runner tạo có optimizer/counters/RNG cần thiết cho learner; không phải snapshot đầy đủ World/replay/collector.

`sat99` là phần trăm continuous components có `|tanh(z)|>0.99`; nó **không đồng nghĩa đạo hàm bằng 0**. Cần đọc riêng endpoint FP32 đúng ±1, local derivative đúng 0, `max|z|`, thống kê theo agent/channel và kết quả nhiệm vụ. Một tỷ lệ gần biên thấp có thể chấp nhận; không có ngưỡng phần trăm chung cho mọi nhiệm vụ. Giảm sat99 nhưng tăng endpoint đúng ±1 vẫn là đánh đổi phải báo cáo.

Hidden diagnostics chỉ đo các mẫu đang xét. ReLU không active trên toàn probe không có nghĩa unit chết trên mọi trạng thái. `input_at_clip_pct` là tỷ lệ tại/vượt ngưỡng cấu hình; khi normalization tắt, nó không chứng minh có thao tác clip. Probe Q dùng 64 hàng replay đầu, deterministic routing, không bao gồm regularizer, ST-Gumbel routing gradient, gradient clipping hay Adam; đó không phải toàn bộ gradient optimizer. Xem `research/DIAGNOSTIC_REVIEW.md`.

Các file nên đọc tiếp: `REPORT_ACTIVATION_OBSNORM_VI.md` cho kết quả, `SOURCE_MAP.md` cho công thức và provenance, `research/PAPER_REVIEW_VI.md` cho bằng chứng paper, `THIRD_PARTY_NOTICES.md` cho giấy phép. Dữ liệu một seed và budget ngắn chỉ trả lời trong protocol đã ghi; không xác nhận một nguyên nhân duy nhất cho mọi trường hợp tanh saturation.
