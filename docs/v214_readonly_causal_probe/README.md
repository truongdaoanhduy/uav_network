# V214 — Truy vết nguyên nhân MATD3 tanh saturation trên GPU thật (02-12-2026)

**Ưu tiên: GIỮ nguyên baseline MATD3/MASAC.** Không đổi reward, kịch bản, thuật toán, action interface, config, actor/critic network, hoặc optimizer.

## 0. Dữ liệu kiểm toán và tính tái lập

- Nguồn từ ZIP user upload: `UAV_V213_TANH_SATURATION_ROOT_CAUSE_SOLUTIONS_CODE_20261202.zip` (24 KB, **9 tập tin nghiên cứu/code recipes, KHÔNG chứa full source**).
- Nguồn full code: `truongdaoanhduy/uav_network`, cha V213 `fd00a508076a33bb34e9b8baaa835adffdb82cc4`; source V214 là nhánh mới tách riêng.
- Hệ thống: Vast RTX3060 12 GiB, Warp 1.18.0+cu12, PyTorch 2.7.1+cu118, Python 3.10.22, `pip install -r requirements.txt` và `pip check` đều PASS; nhật ký `v214_requirements_reinstall_20261202.log`.
- `canonical_continuous.py` SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`; scenario V157 SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`.
- **Baseline strict vanilla:** LR actor/critic `3e-4`, MATD3 delay `2` (MASAC actor each step), `gamma=.99`, `tau=.005`, MLP `[256,256]` ReLU, 2 continuous XY actions/6 UAV, no LayerNorm/Huber/weight decay/pre-tanh penalty/grad clip; E1024, B2048, U4, replay262144 FP32, seed44, uniform warmup131072 for MATD3, raw proposed replay.
- 3 lượt GPU mới hoàn tất **240 vector steps = 245,760 transitions/lượt**, mỗi lượt **452 critic updates**. Đây là **bounded smoke, KHÔNG phải 20k episodes, không có Val100 mới**. Val100 đã có của V213 là evidence cũ; không dùng thay dữ liệu V214.

## 1. Bằng chứng mới đo trực tiếp, thay suy đoán từ V212/V213

`scripts/gpu/v214_observe_runner.py` monkey-patch *chỉ đọc* quanh original `update` và `WarpParallelMissionV80.step`. Không chạm thuật toán update thật. Probe đo trên 64 mẫu được chọn từ **cùng replay minibatch thực đã dùng để học** trong 6 critics độc lập. `dQ1/da_i` là gradient **w.r.t. INPUT action**; tuyệt đối không đồng nhất nó với `critic_grad_norm_l2` của critic **PARAMETERS**.

| Chỉ tiêu ở optimizer update 448 / Warp step240 | MATD3 **vanilla** | MASAC **vanilla** | MATD3 `p_reg=.001` **non-vanilla** |
|---|---:|---:|---:|
| Mean absolute pre-tanh logits trên replay | **7.7443** | 0.0532 (MASAC mean) | 2.2603 |
| Replay coordinates `abs(tanh)>0.99` | **100%** | 0% (MASAC mean) | **2.083%** |
| `mean(abs(dQ1/da_i))` | 0.058421 | 0.018510 | 0.071299 |
| `mean(abs(dQ1/dz_i))`, chỉ hạng critic | **1.00e-7** | 0.018124 | 0.002640 |
| `Q1` action gradient cùng dấu action | **99.74%** | 91.15% | 100% |
| `Q1` gradient cosine với `Q2` | 0.9940 | 0.9191 | 0.9980 |
| Trung bình `abs(Q1(a) - Q1(project_to_unit_disk(a)))` | **0.0340** | 0, do deterministic mean action trong disk | **0.0385** |
| Action thật (sau noise/clip) có `r>1` trên GPU | **100%** | 24.06% | **99.984%** |
| Tỷ lệ `v_cand != v_safe` (trên 1e-3 norm) | **99.935%** | 7.373% | **99.723%** |
| `shield_cost_sq_sum_per_env` | **0.69564** | 0.02580 | **0.67513** |

**Hai đường khác nhau:** `disk_clip` = tác động đầu ra của `_candidate_v80` khi `sqrt(ax²+ay²)>1`; `shield` = thay đổi vận tốc của `_move_v80`. Không được đọc `shield_cost` như số lượng va chạm hoặc xác suất vi phạm an toàn.

**Dấu hiệu phát triển theo đúng thứ tự thời gian trên MATD3:** optimizer update 1: `z=0.061`, tỉ lệ gradient Q1 hướng ra ngoài ~43.6%; update 2: `z=.097`, ~81.6%; update 32: `z=1.392`, disk clip trên predicted actor =83.3%; update 64: `z=2.821`, saturation 58.3%; update 128: `z=5.253`, saturation 91.7%; update 192: `z=6.375`, saturation 100%; update 448: `z=7.744`, saturation100% và `dQ1/dz ~1e-7`. Như vậy **Q1 outward gradient + network actor optimizer updates diễn ra trước bão hòa**, không phải một mình input raw nằm ngoài [-1,1].

**V213 báo `p_reg` `0%` chỉ ở *64 initial frozen worlds*: kiểm toán V214 phát hiện **2.083% ngay trên replay minibatch step240**, 99.984% output vượt đĩa unit, shield vẫn can thiệp ~99.7%. Vì vậy `0% ở fixed initial states` KHÔNG phải chứng nhận action tốt hoặc giải quyết shield.

## 2. Phép thử nhân quả vật lý, đối chứng thật 32 GPU worlds

`scripts/gpu/v214_projection_counterfactual.py`: tạo hai Warp worlds **state/velocity ban đầu giống hệt, seed44, discretized comm action giống hệt**, thay DUY NHẤT continuous action 2D cho mọi UAV:

1. Bên ngoài đĩa: `a_A=(0.8,0.8)`, `a_B=(1.0,1.0)` — **khác raw action nhưng cùng một ray hướng** sau normalization. Trên **32 GPU worlds thật**: `max_abs_diff(candidates)=0`, `v_safe=0`, `positions=0`, `velocities=0`, `reward=0`. Đây là **bằng chứng trực tiếp action aliasing vật lý**.
2. Trong đĩa: `(0.1,0.1)` vs `(0.2,0.2)`: vận tốc ứng viên khác nhau tối đa **1.5 m/s**, chứng minh test không chỉ so hai worlds bất biến.

Vì true transition và one-step reward bằng nhau trên cùng trạng thái cho cặp outside-disk, `Q^\pi(s,a_A)` và `Q^\pi(s,a_B)` phải bằng nhau nếu future policy và randomness kết hợp như nhau. Nhưng critic Q1 học được đã cho chênh lệch trung bình **0.0340** giữa actor-proposed và *disk-projected* action trên mẫu replay của MATD3; gradient Q1 ra biên ~99.74%. Điều này là **bằng chứng critic không bảo toàn một tương đương hành động do environment tạo ra**. Nó là một nguồn gradient có thể dẫn actor chạy ra biên, **chưa đo được độ đóng góp riêng biệt tương đối so với reward/critic representation**.

Cảnh báo: đại lượng 0.034 là dự đoán critic, không phải chênh lệch measured return; kết quả train 1 seed/horizon ngắn không chứng minh đây là nguyên nhân duy nhất.

## 3. Đối chiếu các cách đã THỬ và trạng thái giải pháp

| Cách / bằng chứng | Kiểm định GPU | Kết luận |
|---|---|---|
| **Giữ MATD3 vanilla LR3e-4, delay2, FP32** | V212 + V214 `100%` sat tại T200 | Đúng algorithm gốc, **không đủ chữa domain mismatch** |
| **MASAC vanilla** | V212 + V214 `0%` T200; shield_cost ~0.0258 T240 | Chống early saturation trong lượt thử; không suy ra tất cả 20k episodes ổn định |
| **MATD3 U1, U2, B4096** | V213: U1=83.33% sat, U2=100%, B4096=100% tại T200 | **Không giải quyết**; U1 chỉ giảm số actor updates |
| **MATD3 B8192** | V213 CLI guard từ chối | **NOT RUN**, không được ghi là OOM/saturation FAIL |
| **Observation affine 2x-1 / reference-centering** | V211 negative evidence | Không giải quyết đơn độc |
| **Ackermann pre-tanh L2=.001** | V213 0% fixed-start threshold T200/T1000; V214 replay 2.08% T240, disk clip99.984% và shield intervention99.7%; V213 Val100: T200 -156.31 vs vanilla T200 -159.74; L2 T1000 -162.07 | Hữu ích cho gradient, không chữa projection/return bền vững; **non-vanilla, không promote** |
| **SOP output normalization (Wang ICML 2020)** | V213 hậu xử lý actor checkpoint, không training/eval | Giảm saturation theo toán nhưng **KHÔNG CÓ bằng chứng nhiệm vụ/UAV** |
| **LayerNorm critic (RLPD), PenaltyCritic, FACMAC, Inverting Gradients, DPre+** | Chưa có controlled full GPU training/Val100 trên V157 | **NOT VERIFIED**, không được gọi là đã chữa |
| **Thay replay `raw` bằng `executed` cũ** | Chưa verify inverse mapping: `v_safe/vmax` là vận tốc không phải action đề xuất | **KHÔNG ÁP DỤNG** vì có thể tạo mismatch nghiêm trọng hơn |

**Giới hạn phép so Val100:** V213 có 100 heldout worlds cùng seed144044 cho vanilla **checkpoint200** (-159.737439 Return, 32.7333% delivery), L2 **checkpoint200** (-156.310842, 33.20%), L2 **checkpoint1000** (-162.070345, 32.1333%). Không có vanilla **checkpoint1000** match cùng training budget, do đó KHÔNG thể kết luận p_reg T1000 tệ hơn vanilla T1000; chỉ đúng là L2 T1000 tệ hơn L2 T200 / vanilla T200 trong các phép đo đã có.

## 4. Papers & GitHub — đúng phạm vi, không mượn danh để suy đoán

- **Fujimoto et al., ICML 2018 (TD3)** https://proceedings.mlr.press/v80/fujimoto18a.html ; implementation chính chủ https://github.com/sfujim/TD3/blob/master/TD3.py: actor và critic Adam LR3e-4, policy delay2, deterministic tanh. **Không có pre-tanh penalty**. V214 giữ y nguyên ý tưởng này.
- **Haarnoja et al., ICML 2018 (SAC)** https://proceedings.mlr.press/v80/haarnoja18b.html: maximum entropy objective giải thích tại sao MASAC không có cùng áp lực boundary drift trong lượt ngắn; không có bằng chứng SAC luôn không saturate trong mọi điều kiện.
- **Wang et al., ICML 2020 (SOP)** https://proceedings.mlr.press/v119/wang20x.html : normalization và inverting gradient được paper thực nghiệm trên control benchmark. **Thay policy update** → không là baseline vanilla.
- **D'Oro & Jaśkowski, NeurIPS 2020 (MAGE)** https://proceedings.neurips.cc/paper/2020/hash/03255088ed63354a54e0e5ed957e9008-Abstract.html: critic có thể học Q-value chính xác nhưng action gradient không nhất thiết hữu dụng. **Không phải chứng minh Q1 trong V157 sai**; cần đo như V214.
- **Matheron et al., ICANN 2020** https://arxiv.org/abs/1911.11679 : reward thưa có thể làm deterministic actor-critic deadlock, không nói UAV V157 có đúng cơ chế đó.
- **Markgraf et al., TMLR *published* March 2026** https://arxiv.org/html/2509.12833v2 : phân biệt SE-RL (shield trong environment) và SP-RL (shield trong policy). **Penalty Critic mới chủ yếu dành cho SP-RL**, trong khi V157 gần SE-RL. Điều này bác bỏ việc tự động đưa `PenaltyCriticShieldLoss` từ ZIP vào vanilla.
- **Ball et al., ICML 2023 (RLPD)** https://proceedings.mlr.press/v202/ball23a.html: LayerNorm cùng nhiều thay đổi khác; không kiểm chứng LayerNorm một mình chữa V157.
- **Peng et al., NeurIPS 2021 (FACMAC)** https://proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract.html : thay MARL credit-assignment/centralized gradient; snippet `build_facmac_joint_actions` trong ZIP **không phải toàn bộ FACMAC**.
- **SOP and FastTD3/other benchmark repos**: tham khảo về scale hay hiệu suất, không suy ra hyperparameter/architecture của họ là baseline nguyên bản cho bài toán UAV này.

**Tạp chí Q1 là phân vị của tạp chí trong đúng năm và lĩnh vực; hội nghị ICML, NeurIPS, ICLR không phải tạp chí Q1; arXiv preprint không tự thành peer-reviewed.** Không dùng số lượng citation/paper để thay kiểm tra code.

## 5. Những gì CHƯA được chứng minh và việc không được sửa mù quáng

- Không có run thử nhân quả toàn bộ `disable disk clip`/change actor to disk-aware/critic action-gradient regularizer **và** paired Val100/T1000/đa seed. Đo Q1 non-invariance chưa chứng minh thay action mapping sẽ tăng Return.
- Chưa định lượng độc lập reward sparse plateau, critic state scale 3318 chiều, MASAC sensitivity sau 20k train hay true critic gradient alignment ở heldout trajectory.
- Chưa chạy đủ 20k episode, 5–10 seeds, repeat Val100 của V214 hoặc Test1000. Không có cơ sở gọi một **cách sửa tối ưu**.
- Nếu nghiên cứu sửa nhiệm vụ: trước tiên tạo **nhánh experimental V215** (không modify V214 vanilla), thử bản policy disk-aware/SE-RL penalty có action semantics đúng, so same-budget with vanilla và MASAC; chỉ promote nếu Val100/Delivery/Coverage/Shield đều không suy giảm có ý nghĩa.

## 6. Tái lập

```bash
# On Vast, in the new V214 source directory:
source /workspace/.venv-uav-v211/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests/test_v214_readonly_causal_probe.py tests/test_v212_strict_original_baseline_lock.py
python scripts/gpu/v214_projection_counterfactual.py
python scripts/gpu/v214_launch_probe.py --mode matd3 --out /workspace/v214_evidence/example_matd3_clean
python scripts/gpu/v214_launch_probe.py --mode masac --out /workspace/v214_evidence/example_masac_clean
# NON-VANILLA only:
python scripts/gpu/v214_launch_probe.py --mode matd3_preg --out /workspace/v214_evidence/example_preg_clean
```

- Đường dẫn GPU evidence gốc `/workspace/v214_evidence/`; log yêu cầu pip tại `/workspace/v214_requirements_reinstall_20261202.log`.
- Bản JSON tổng kết có data trực tiếp: `docs/v214_readonly_causal_probe/REAL_GPU_V214_SUMMARY.json`.
- Thực hiện một AI tự kiểm toán (self-review), test canary, source SHA guard và so sánh **actor state tensors** T0/100/200, reward/optimizer JSONL **byte-identical** giữa trước và sau probe trong cả 3 chế độ. Bản `.pt` nguyên file có thể khác hash do serialization/metadata, không dùng dấu đó để kết luận sai lệch tensor.
- Điều kiện trung thực: chỉ nói những gì đã chạy; không tạo ra Val100 hoặc confidence interval mới khi chưa chạy.
