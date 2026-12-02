# V218 — BÁO CÁO KIỂM TOÁN TANH SATURATION & VANILLA MATD3/MASAC (02/12/2026)

> **Bản chất:** Báo cáo về nguyên nhân, kiểm chứng GPU thật và các ablation môi trường. Không quảng cáo V218 là bản chữa khỏi tanh saturation. **Original baseline V157/V217 hoàn toàn không đổi.** Các số Val100 đều từ **một seed train 44, một seed eval 144044, 100 thế giới** (không phải 100 seed huấn luyện).

## A. Freeze baseline, GPU và requirements
- Git gốc `db0352ffb327ca1005cfdb8597cd5354bcae508e`.
- Thuật toán gốc `uav_network/algorithms/baselines/canonical_continuous.py`, SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`.
- Config V157 `research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml`, SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`.
- MATD3/MASAC decentralized actor + centralized critics, 6 UAV x 2 actions XY, *pure vanilla* non-LayerNorm/non-SimBa, `lr_actor=lr_critic=3e-4`, MATD3 `policy_delay=2`, U=4, B=2048, E=1024, FP32 replay and model, seed44. 1 train seed. DCF/PHY, collision shield, network reward unchanged.
- GPU thực: RTX3060 12 GB. Python venv trên Vast `/workspace/.venv-uav-v211/bin/python`, `pip install -r requirements.txt` PASS, `pip check` PASS; PyTorch2.7.1+cu118, Warp1.18.0.
- `UAV_V218_ACCEL_MODE=0` mặc định: đúng **V157/V217 absolute desired velocity**, qua `_clamp_vel_v80` và `_move_v80`.
- `UAV_V218_ACCEL_MODE=1` (experiment): Elliptical Grid square-to-unit-disk + `Δv=a_max*dt*d(a)` rồi `v_candidate=clip_speed(v_prev+Δv,v_max)`.
- `UAV_V218_ACCEL_MODE=2` (experiment): Shirley–Chiu Concentric + cùng semantics Δv.
- Môi trường mode1/2 **là MDP mới**, không phải bản gốc môi trường V157; thuật toán và các siêu tham số học không bị sửa. Không có critic normalization, pre-tanh L2 hay reward penalty trong thực nghiệm mới.
- Source V218 người dùng cung cấp chỉ có patch/logic tham khảo; `mission_v80_shield_v218_accel_patch.diff` gốc bị `git apply --check` báo *corrupt patch at line 46*. Đã tích hợp sạch trên nhánh riêng và đối chiếu trực tiếp CUDA.

## B. Chuỗi nguyên nhân nào được chứng minh?
1. **Triệu chứng ACTOR:** deterministic MATD3 đặt `a=tanh(z)` với `|z|≫1`, mất độ nhạy `da/dz=1-tanh²(z)`, hành động trở nên gần ±1. Đã đo bằng `critic_action_gradient.jsonl`/actor checkpoint thực. Tanh không tự phát sinh lỗi.
2. **Động lực ACTOR–CRITIC:** Actor MATD3 tối thiểu `L=-Q₁(s,a_θ)`; Critic fitted action gradient hướng ra biên tăng nhanh. Dữ liệu V217 original T448 outward-sign component 99,74%, z≈7,744, saturation100%, Jacobian≈2.86e−6. Critic `Q₁` **không bất biến trên một số cặp action vật lý tương đương** (đo MAE Q1≈0.013865; radial grad≈0.0490; FD/autograd match≈0.000063). Đây là **bằng chứng mismatch và gradient**, KHÔNG chứng minh phần trăm trách nhiệm Actor/Critic hay true-Q(s,a) toàn cục.
3. **Alias môi trường:** với nominal desired speed `15m/s`, `a_max=5m/s²`, `dt=1s`, `v_prev=0`, `(0.25,0.25)` & `(0.50,0.50)` khác nominal velocity nhưng **acceleration cap cho cùng candidate**; `(0.8,0.8)` và `(1,1)` bị raw disk radial projection collapse. Safety shield 66-candidate cũng tạo alias riêng trên một số cặp kiểm tra. Area fraction 88.89–94.84% trong nghiên cứu lý thuyết **KHÔNG** là phần trăm action từ actor bị alias.
4. **Entropy đối chứng:** MASAC raw vẫn có outward Q₁ gradient nhưng chưa saturation T200; MASAC objective chứa `α logπ−min(Q₁,Q₂)`, khác objective `−Q₁` của MATD3. Paper Che Wang et al., ICML 2020 *Striving for Simplicity and Performance in Off-Policy DRL: Output Normalization and Non-Uniform Sampling* **trực tiếp nghiên cứu squashing exploration problem** và thí nghiệm SAC có/không entropy trên Mujoco; thích hợp hơn để lý giải tại sao MASAC khác MATD3. Không chứng minh nguyên nhân entropy duy nhất trong UAV.
5. **PHẢN CHỨNG MỚI:** V218 opt-in loại alias accel ở **candidate stage** trong cặp thử, nhưng MATD3 vẫn saturation T200 91.67%, T1000 83.33% (Elliptical). Vậy giới hạn gia tốc **không thể là nguyên nhân DUY NHẤT**. Shield intervention tăng gần 100% ở vector step500/1000 cả vanilla lẫn V218 MATD3 (cùng seed; không là causal proof). V218 Shirley cũng MATD3 saturation100% T200. FP32 đã kiểm định, không được đổ lỗi FP16/BF16.

## C. Warp RTX3060 đối chứng từng tầng (16 thế giới × ngữ cảnh 0/10/45 bước)
Nguồn raw `REAL_GPU_ACCEL_WARP_PHYSICS_16W.json`.
- Mode0 V157, pair `(.25,.25)` vs `(.5,.5)`: candidate như nhau, 12-step matched return diff=0.
- Mode1 V218 Elliptical (v_prev=0): candidate khác ≈1.57m/s, safe khác, 12-step matched return khác. 
- Mode2 V218 Shirley (v_prev=0): candidate khác ≈1.25m/s, safe khác, 12-step matched return khác.
- Sau 45 bước lịch sử giống nhau, dù candidate V218 Ellip khác, một số **v_safe** vẫn trùng do Shield (2.08% trong mẫu 16×6 UAV của cặp này); các tỉ lệ chỉ là witness đã chọn, không phải global alias measure.
- `max_candidate_speed<=15.001`, `max(Δv)<=5.001`; default V157 controls giữ nguyên.
- V218 patch làm `v_prev + Δv` rồi clip tốc độ, không bypass shield.

## D. MATD3 nguyên bản: Val100 và saturation theo checkpoint
| Env action semantics | T vector | saturation | mean abs z | Return | Discovery | Delivery | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| V157 raw | 200 | 100% | (xem V215 probe) | -159.7374 | (xem V215) | 32.733% | 38.25% |
| V218 Elliptical Δv | 200 | 91.667% | 5.1733 | -101.7083 | 40.267% | 40.200% | 45.5475% |
| V218 Shirley Δv | 200 | 100% | 5.6817 | -144.5737 | 32.933% | 33.000% | 40.500% |
| V157 raw | 1000 | 100% | 9.0592 | -159.8222 | (xem V215) | 32.733% | 38.25% |
| **V218 Elliptical Δv** | **1000** | **83.333%** | **7.8559** | **-229.7906** | **22.133%** | **22.200%** | **26.000%** |

**Quyết định:** Không áp dụng V218 Δv vào frozen baseline mặc định vì Elliptical dù T200 tốt hơn, T1000 Delivery/Coverage **sụt rõ**. Chỉ số saturation giảm không phải thành công của nhiệm vụ.

Theo `world_shield_layers.jsonl`:
- T200 shield intervention vanilla ≈87.646%, V218 Ellip≈60.01%.
- T500 vanilla≈99.95%, V218≈99.93%.
- T1000 cả hai≈100%.
Cơ chế Shield có thể làm mất phân biệt action ở phase cuối; muốn kết luận Shield *gây saturation* phải can thiệp kiểm soát độc lập, giữ safety bằng test chặt, không tùy tiện tắt shield.

## E. MASAC nguyên bản ở T200
| Env semantics | saturation | mean abs z | Return | Discovery | Delivery | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| V157 raw | 0% | ≈0.053 | +54.5364 | (xem V215) | 18.8667% | 19.275% |
| **V218 Elliptical Δv** | **0%** | **0.04262** | **+243.5808** | **39.2%** | **39.2%** | **42.685%** |
| V218 Shirley Δv | 0% | 0.09195 | +177.9549 | 33.733% | 33.733% | 33.9425% |

Các run T200 dùng đúng 240 vector steps (452 optimizer steps) và Val100. Đừng suy rộng tới 20k, chưa có CI across train seeds.
**MASAC T1000 ĐÃ KIỂM ĐỊNH:** với V218 Elliptical Δv, 1.000 vector steps, 3.492 optimizer updates, 1.025 train episodes, T1000 pretanh|z|≈0.72018 và saturation=**0%**. Val100 T1000 Return **+129.76927**, Discovery **44.20%**, Delivery **44.20%**, Coverage **48.38%**. So với V218 T200 Return giảm nhưng Delivery/Coverage tăng. **Không có matched V157 MASAC vanilla T1000 control trong gói V215**, nên không gán một chênh lệch so với raw baseline T1000; T200 so sánh có đối chứng thật. Đọc `REAL_GPU_COMPARE.json`; ô original control cho MASAC T1000 là null/chưa có, không phải giả số. Kết quả 0% saturation đo trên 64 initial observation worlds của checker, không phải mọi action trong toàn bộ 1.025 episodes.

## F. Paper và GitHub source đã đối chiếu (đúng mức độ bằng chứng)
1. **Fujimoto et al., ICML2018 TD3 original** https://github.com/sfujim/TD3/blob/master/TD3.py — `actor_lr=critic_lr=3e-4`, `policy_freq=2`, deterministic `tanh`, actor loss `−Q₁`. Phải giữ 2 và 3e-4.
2. **Wang et al., ICML2020**, https://proceedings.mlr.press/v119/wang20x.html — đã khảo sát *squashing exploration problem* và vai trò entropy trong SAC. Đề xuất Output Normalization hoặc Inverting Gradients (SOP), nhưng **SOP không còn TD3 nguyên bản** (tác giả loại delayed policy update/target), nên **KHÔNG** cài SOP/normalizer vào baseline.
3. **Matheron et al. (DDPG deterministic sparse reward failure)** https://arxiv.org/abs/1911.11679 — chứng minh deadlock khác liên quan actor/critic, không tự động đúng với UAV.
4. **Eßer et al., CoRL proceedings 2025** https://proceedings.mlr.press/v270/esser25a.html — action representation quan trọng nhưng có tradeoffs tùy nhiệm vụ; không trực tiếp bảo đảm Δv tốt hơn velocity.
5. **Kaufmann et al., ICRA2022** https://arxiv.org/abs/2202.10796 — so sánh các control command mức quadrotor, không phải paper chứng minh bijective planar acceleration Δv cures tanh UAV network.
6. **Markgraf et al., TMLR2026** https://arxiv.org/abs/2509.12833 — action projection aliasing, safe RL; không phải định lý chữa MATD3 saturation trong môi trường này.
7. **Kasaura et al. (action constrained RL)** https://github.com/omron-sinicx/action-constrained-RL-benchmark — action projection/constraint-aware alternatives thay đổi MDP hoặc learner, chỉ đặt ở secondary ablations.
8. **CleanRL SAC code** https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py — tanh Gaussian + entropy objective, đối chiếu MASAC vanilla.
9. **Agarwal et al., NeurIPS2021** https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html — few training seeds + large variance = dễ suy diễn quá; cần ≥5–10 train seeds trước publication.
10. **SimBa/LayerNorm critic research** trong original V218 ZIP chỉ là gợi ý research, **CHƯA được train GPU**, không thuộc baseline.

## G. Source chạy lại và vòng test
```bash
cd /workspace/uav_v218_accel_diagnostics_20261202
source /workspace/.venv-uav-v211/bin/activate
pip install -r requirements.txt
python -m pip check
export WANDB_MODE=disabled PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
UAV_V218_ACCEL_MODE=0 python -m pytest -q tests/test_v217_critic_shield_physics.py tests/test_v216_observation_scaling.py tests/test_v215_disk_mdp_ablation.py tests/test_v214_readonly_causal_probe.py
python scripts/gpu/v218_physics_gate.py
# THÍ NGHIỆM; mặc định MDP vẫn V157 (MODE=0)
python scripts/gpu/v218_run_controlled_gpu.py --algorithm matd3 --semantics 1 --steps 1000 --out /workspace/v218_evidence/NEW_MATD3_V218
python scripts/gpu/v218_run_controlled_gpu.py --algorithm masac --semantics 1 --steps 1000 --out /workspace/v218_evidence/NEW_MASAC_V218
# Kết thúc bounded ở 1000 steps được xác thực riêng, NOT a complete 20k training.
```
Data raw gồm train checkpoint, reward/optimizer, gradient critic, shield layers, paired Val100. `docs/v218_accel_causal_audit/` và `scripts/gpu/v218*` là thay đổi đúng trên nhánh độc lập.

## H. CHƯA làm/giới hạn — không được quảng cáo quá bằng chứng
- **Chưa 20.000 training episodes** một run. T1000 tổng cộng 1024 episode của 1024 worlds, với optimizer 3492 updates; còn 19,000 train episodes mục tiêu chưa đạt.
- **Chưa 5–10 training seeds** cho ablation. Val100 100 worlds không thể thay seed variation.
- **Chưa tìm ra duy nhất một root cause**: chứng minh Actor saturation và Critic fitted Q mismatch, environment alias, cùng MASAC entropy/control khác biệt, KHÔNG cô lập nhân quả bằng ablation critic-only/safety-only.
- Trên V218, 83% saturation T1000 + Val100 giảm cho MATD3, nên chưa chữa được.
- Chưa chạy alternative SimBa Critic và không được chỉnh bất kỳ layer/optimizer/safety/reward của baseline gốc để cho đẹp kết quả.
- Diện tích overlap feasibility (11.11%..5.16%) **không** phải tần suất alias trên action sample từ policy và không mang over 1:1 qua square-to-disk bijection.
- Chỉ công bố **MATD3/MASAC original** như controls; **V218** là khác environment MDP.
