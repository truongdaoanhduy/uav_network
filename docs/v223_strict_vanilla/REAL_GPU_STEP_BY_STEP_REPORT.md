# V223 — Kiểm toán Tanh Saturation (MATD3/MASAC strict vanilla)

**Ngày:** 2026-12-02 · **GPU:** Vast RTX 3060 12 GiB · **Nguồn:** source riêng trong thư mục `source/`.
**Ưu tiên:** Giữ nguyên mã learner `canonical_continuous.py` và kịch bản V157. Không thay MATD3/MASAC bằng SOP, FastTD3, TD7 hay SimBa. Tất cả thay đổi MDP chỉ nằm ở ablation opt-in.

## 1. Khóa cấu hình

- Learner SHA-256: `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`.
- Scenario V157 SHA-256: `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`.
- `E=1024`, `B=2048`, `U=4`, `seed=44`, `lr=3e-4`, `policy_delay=2` (MATD3), 6 UAV × 2 XY action; `FP32`, replay `cuda_compact_fp32`; original `tanh`, vanilla Adam `eps=1e-8`.
- Held-out `Val100` seed `144044`, eval trên reward gốc V157 (không phạt L2 khi đánh giá). T200 = 200 vector steps, T1000 = 1000 vector steps; metric saturation lấy mẫu **initial states**, không phải toàn tập trajectory.

## 2. Đã chứng minh / chưa chứng minh

- V220 đo `critic_frozen`: 100% saturation T200; `reward_zero`: 91.67%; `actor_sgd`: 0%; `critic_frozen_adam_eps001`: 0%; `masac_alpha_zero`: 100%. Đây là các đối chứng nhân quả có giới hạn, **không phải chứng minh định lý phổ quát**.
- ReLU MLP chỉ *piecewise affine*, không thể suy ra toàn bộ Q(s, a) là affine trên toàn action space từ tỷ lệ 12/3330. Phản ví dụ Q(a)=-|a| có cực đại nội điểm ở 0, dù chỉ dùng ReLU.
- Adam với gradient nhỏ có thể cập nhật mạnh hơn SGD với cùng lr do chuẩn hóa bởi căn moment bậc hai. Điều này giải thích đối chứng, nhưng chưa kết luận bug/khuyết tật chung của Adam.
- Entropy của MASAC là đối chứng quan trọng: MASAC vanilla T1000 cho 0% initial-state saturation và mean |z|=0.399911. **Không** kết luận MASAC mọi trạng thái/đa seed không saturation.
- Bằng chứng V217: trên policy MATD3 đã train, kiểm tra các action vật lý tương đương cho thấy Q có thể khác nhau dù hiệu ứng thật như nhau; đây là *action aliasing / critic inconsistency* đáng điều tra, không phải kết luận duy nhất.
- V216 thử semantic[-1,1] đúng encoder: MATD3 T1000 saturation giảm 100% → 91.67% nhưng Return Val100 giảm -159.82 → -186.38. Không áp dụng scaling này làm baseline.
- V219 có thử acceleration semantics nhưng **với a_max=2.5**, khác V157 gốc a_max=5; saturation T200 vẫn 100%. Không được ghi là thử acceleration semantics hoàn toàn tương đương kịch bản V157.

## 3. GPU V223 reward interventions — MATD3 T200

| Loại | Mean |z| T200 | Tỷ lệ | Val100 Return | Delivery | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Raw V216/V220 reference | 7.034 | 100% | -159.74 | 32.73% | 38.25% |
| command_l2 λ=1 | 6.183 | 100% | -169.122 | 30.80% | 37.00% |
| command_l2 λ=10 | 4.986 | 100% | -125.792 | 37.07% | 42.31% |
| executed_accel_l2 λ=10 | 7.737 | 100% | -252.429 | 20.20% | 22.25% |

Cả ba ablation đã **thực sự đổi reward target** trong replay (xem `v223_cost_exact_trace.jsonl`); không được tuyên bố là baseline nguyên MDP. Giá trị λ=10 có thể lớn so với reward nhiệm vụ và cần báo rõ khi viết paper. Không có phép thử nào **chữa** saturation tại T200.

## 4. GPU V223 strict vanilla MASAC T1000

- 1000 vector steps, 1024 completed episodes, 3492 critic updates, FP32; no reward change.
- Initial-state saturation **0%**, mean pre-tanh |z| **0.399911**.
- Val100 Return **-98.953**, Delivery **39.20%**, Coverage **40.12%**, `safety_failed=0` trên 100 validation worlds.
- Không được dùng kết quả T1000 thay cho 20k episodes/multi-seed hoặc nói MASAC đã giải quyết toàn bộ hiệu quả nhiệm vụ; val return có thể thoái lui theo thời gian.

## 5. Bản gốc / bản ablation phải tách

- **Strict baseline:** `--cost none` và `UAV_V218_ACCEL_MODE=0`, `UAV_V215_DISK_MODE=0`, `V157 raw observation`. Giữ Adam, `lr=3e-4`, `delay=2`, ReLU, tanh; không output normalization, LayerNorm, pnorm, penalty, SGD, AdamW.
- **MDP ablation:** `command_l2`, `executed_accel_l2` ở `scripts/gpu/v223_intervention_runner.py`. Thay reward trong replay nhưng **không** sửa file thuật toán, và **không** được xem là cùng MDP baseline.
- **Proposed-method-only:** SOP/IG, pnorm, SimBa, FastTD3, TD7 nếu muốn tiếp tục nghiên cứu có thể nghiên cứu riêng; không gọi chúng là MATD3/MASAC strict vanilla.
- Nghi vấn chưa được đóng: Q-gradient action/state per-coordinate RMS, kinks trên miền action, thời gian/seed dài hạn, tính tương quan chi phí–đầu ra. File `v223_critic_geometry.py` là công cụ đo gợi ý; **không** ghi là đã chạy nếu không có evidence.
- Original MATD3/MASAC trong project là bản multi-agent CTDE chuyển thể theo các algorithm gốc; không thể khẳng định byte-identical với single-agent TD3/SAC upstream.

## 6. Phương pháp đọc nguồn

- Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods* (ICML 2018): https://arxiv.org/abs/1802.09477
- Wang et al., *Striving for Simplicity and Performance in Off-Policy DRL* (ICML 2020): https://proceedings.mlr.press/v119/wang20x.html
- Bjorck et al., *Is High Variance Unavoidable in RL?* (ICLR 2022): https://arxiv.org/abs/2110.11222
- Hausknecht & Stone, *Deep Reinforcement Learning in Parameterized Action Space* (ICLR 2016): https://arxiv.org/abs/1511.04143
- Original TD3 reference implementation: https://github.com/sfujim/TD3/blob/master/TD3.py
- Gymnasium observation wrappers: https://gymnasium.farama.org/api/wrappers/observation_wrappers/
- Isaac Lab ObservationManager: https://isaac-sim.github.io/IsaacLab/develop/source/api/lab/isaaclab.managers.html

## 7. Kiểm định thực thi

- Test biệt lập `source/tests/test_v223_baseline_contract.py`: **10/10 PASS**, unittest trên Ubuntu Sandbox.
- 100x Engineer `profile=logic`, target `tests/test_v223_baseline_contract.py`: **PASS** với test + git diff check; **SELF-REVIEW**, không có second reviewer. Các gate ngoài phạm vi là NOT_RUN, không được nói full-suite PASS.
- Source mới chỉ thêm script V223 và test; byte hashes gốc được khóa, không mutate baseline. V223 reward 240 và MASAC T1000 được xác nhận với báo cáo GPU; các lần chạy dài hơn cần thêm evidence riêng.

## 8. Tái lập

```bash
cd source
python -m pip install -r requirements.txt
# GPU baseline giữ V157 MDP gốc
python scripts/gpu/v223_launch.py --algorithm masac --cost none --steps 1000 --out /workspace/v223_repro_masac
# chỉ là MDP ablation (không phải same-baseline)
python scripts/gpu/v223_launch.py --algorithm matd3 --cost command_l2 --weight 10 --steps 240 --out /workspace/v223_repro_matd3_l10
python -m pytest -q tests/test_v223_baseline_contract.py
```

**Lưu ý:** script cố ý từ chối ghi đè thư mục output đã tồn tại; các lượt T240 chỉ là bước chẩn đoán, không được ghi là toàn bộ training 20k episodes. Full checkpoint actor nằm trên Vast tại `/workspace/v223_evidence/`; compact source ZIP chủ yếu chứa JSON evidence, không bao gồm các mô hình lớn. Không tái sử dụng training seed làm validation seed.

## 9. Bằng chứng action-space gia tốc V218 — đối chứng cùng thông số V157

Kiểm tra lại trên Vast, hai runner `matd3_elliptical_T1000` và `masac_elliptical_T1000` của V218 có **cùng SHA256 learner và V157 scenario** ở trên, không đổi các giới hạn vật lý gốc; chỉ đổi `UAV_V218_ACCEL_MODE=1`. Đã có thật các phép đo GPU:

- **MATD3 acceleration-space**: saturation T200 91.67%, T1000 **83.33%**, mean |z| T1000 **7.856**. Val100 T1000 Return **-229.791**, Delivery **22.20%**, Coverage **26.00%**.
- **MASAC acceleration-space**: saturation T1000 **0%**, mean |z| T1000 **0.720**. Val100 T1000 Return **+129.769**, Delivery **44.20%**, Coverage **48.38%**.
- Đây là thí nghiệm **MDP/action semantics đã đổi**, không phải chính sách được train trên cùng MDP V157 raw. SAT không biến mất với MATD3; đổi action semantic cần report riêng, chưa đủ để tuyên bố chữa hết nguyên nhân.
- V219 `a_max=2.5` là *một phép thử khác*; không đánh đồng nó với phép V218 giữ `a_max=5`.

## 10. Kết quả T1000 command L2 λ=10

- MATD3 giữ optimizer Adam và source nguyên gốc, chỉ thêm penalty `-10 ||a_cmd||²` vào reward replay.
- T200 saturation 100%, mean |z|=4.986; T1000 saturation **100%**, mean |z|=**11.634**. Chứng tỏ giảm logit ở T200 chỉ là hiệu ứng tạm thời, không chữa tanh saturation tới T1000.
- Kết quả Val100 của checkpoint T1000 phải dựa trên file `gpu_evidence/val100/val100_matd3_command_l2_L10_T1000.json` khi có; không ngoại suy từ Val100 T200.

## 11. Chỉ số khác

- `local_target_discovery_pct` có trong `metrics_mean` Val100; có thể lấy chính xác từ JSON khi báo cáo. `AUC` theo từng bước không xuất hiện dưới dạng chỉ số Val100 trong evaluator hiện hành; **NOT MEASURED** trong V223, không suy diễn từ Coverage kết thúc.

## 12. V223 T1000 — reward shaping không giải quyết Tanh Saturation

**GPU được chạy xong cho cả hai phương án**, trên cùng seed 44, E=1024, B=2048, U=4, FP32, actor–critic vanilla Adam lr=3e-4, MATD3 delay2. T1000 = 3.492 cập nhật Critic và 1.024 episode hoàn tất. Val100 gồm 100 thế giới riêng (seed 144044).

| V223 MATD3 | T1000 saturation | Mean |z| | Val100 Return | Discovery | Delivery | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| command L2 λ=10 | **100%** | 11.634 | -157.103 | 31.667% | 31.733% | 40.75% |
| executed-acceleration L2 λ=10 | **100%** | 9.363 | -252.429 | 20.20% | 20.20% | 22.25% |

Cả hai chính sách thay **reward mà Critic học** nhưng không thay file source learner. Đánh giá dùng MDP reward V157 gốc. Không được trình bày đây là nghiệm giải tanh saturation hoặc bài so sánh MDP y hệt nhau. Phương án command L2 λ=10 cải thiện Return tạm thời T200 rồi Return giảm về −157.103 ở T1000. Executed-acceleration L2 λ=10 còn kém hơn về nhiệm vụ. Các thí nghiệm đều 1 seed và không phải huấn luyện đầy đủ 20k episodes.

## 13. Cài môi trường Vast và regression

- Trên máy Vast mới đã chạy thành công: `/workspace/.venv-uav-v211/bin/python -m pip install -r requirements.txt`, exit code **0**. Hai package local được cài editable mới, `pip check`: **No broken requirements found**.
- GPU stack sau cài: PyTorch **2.7.1+cu118** (CUDA runtime 11.8), NVIDIA Warp **1.18.0**, NumPy **2.2.6**, Pytest **9.2.0**, PyYAML **6.0.4**.
- Chạy 5 nhóm hồi quy gốc: `test_v212_strict_original_baseline_lock.py`, `test_v218_accel_semantics.py`, `test_v219_speed_accel_ablation.py`, `test_v220_causal_root_evidence.py`, `test_v222_component_reward_observation_causality.py`: **42 tests PASS**, khoảng 1.59 giây. Đây là targeted regression, **không** phải full-suite.
- Bằng chứng thực nằm trong `gpu_evidence/verification_logs`, `gpu_evidence/matd3_command_l2_L10_T1000`, `gpu_evidence/matd3_executed_accel_l2_L10_T1000`, `gpu_evidence/val100`, và `gpu_evidence/v218_reference`.

## 14. Longitudinal MASAC strict vanilla T200 → T1000 (cùng một training run)

Đã đánh giá bổ sung checkpoint T200 **của chính MASAC V223 T1000**, trên **cùng** 100 held-out worlds, seed 144044; không dựa vào một lần training khác.

| MASAC V223 strict V157 | T200 | T1000 |
|---|---:|---:|
| Tanh saturation (initial states) | 0% | 0% |
| Return Val100 | +54.536 | −98.953 |
| Discovery | 18.867% | 39.267% |
| Delivery | 18.867% | 39.20% |
| Coverage | 19.275% | 40.117% |
| Episode length mean | 987.81 | 1000.00 |
| Battery remaining mean | 0.0% | 51.938% |

**Quan trọng:** MASAC không bị tanh saturation tại cả hai checkpoint, và Discovery/Delivery/Coverage **đều tăng mạnh**, trong khi Return giảm. Do đó Return và ba metric nhiệm vụ không đồng nhất; không được quy toàn bộ suy giảm Return cho tanh saturation. Reward V157 tính local exploration + GCS delivery trừ các penalty (false positives / retained false positives, safety, shield intervention, airtime, AoI). Cần một bài toán phân rã *held-out reward_components* để xác định penalty nào gây thay đổi Return, trước khi chỉnh reward (vì chỉnh là đổi MDP). Các số liệu này **không chứng minh** riêng AoI hay shield là thủ phạm.

Nguồn: `gpu_evidence/val100/val100_masac_v157_STRICT_T200.json` và `gpu_evidence/val100/val100_masac_v157_STRICT_T1000.json`; kernel reward gốc ở `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py`.
