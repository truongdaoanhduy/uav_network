# V294 — BenchMARL MADDPG / TD3 / MATD3 parity + DDPG small-head initialization ablation

## Phân biệt 3 nguồn chuẩn

- **BenchMARL (Meta, JMLR 2024):** `benchmarl/algorithms/maddpg.py`, `Maddpg` sử dụng TorchRL `DDPGLoss` và `TanhDelta` khi `use_tanh_mapping=true`; critic centralized; Actor local; Gaussian noise rollout. Đó là **MADDPG, không phải MATD3**. `TanhDelta` không giới hạn *pre-tanh* vào `[-3,3]`. Nguồn: https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/algorithms/maddpg.py
- **TD3 (Fujimoto et al. ICML 2018):** `sfujim/TD3/TD3.py` dùng 2 critic độc lập, `min(Q1,Q2)` cho Bellman target, clipped target action noise, actor+targets update cách 2 critic steps, Q1 cho actor gradient. Default `nn.Linear` output **không** khởi tạo hẹp ±0.003. Nguồn: https://github.com/sfujim/TD3/blob/master/TD3.py
- **MATD3 (Ackermann et al. 2019):** `Q_{i,1}, Q_{i,2}` **cho từng agent i**, CTDE centralized Q trên joint observations/actions, local deterministic actors, same three TD3 refinements. Nguồn: https://arxiv.org/abs/1910.01465 ; official author code https://github.com/JohannesAck/MATD3implementation (TF1.12), https://github.com/JohannesAck/tf2multiagentrl (TF2).
- **DDPG (Lillicrap et al. ICLR 2016), Supplementary §7:** *final output layer WEIGHTS and BIASES* initialized uniformly within `[-3e-3,3e-3]` (low-dim cases) to make **initial** outputs near zero. This is **not** hard clamping of `z = Linear(hidden)` or actions to `[-3,3]`, and is not a BenchMARL default. https://arxiv.org/abs/1509.02971

## MATD3 hiện tại (V293) — kiểm toán thuật toán

- 6 independent Actors (local 95D, 2 XY continuous and 3 learned discrete comm logits), 6 independent Q1 + 6 independent Q2 and matching targets = **12 online Q and 12 target Q** (not 2 total for 6 UAV).
- 6 Actors use Linear(95,256)-BN-ReLU-Linear(256,256)-BN-ReLU-Linear(256,5), tanh ONLY two XY outputs. Three comm logits use masked Gumbel ST (hybrid discrete learned comm extension — **not plain continuous MATD3 or BenchMARL MADDPG**).
- TD3 algorithm features VERIFIED by source/tests: clipped target action noise 0.2/0.5; `y = r+0.99*(1-terminal)*min(Q1',Q2')`; actor loss `-Q1` with other agents' REPLAY actions; delayed actor and target every 2 critic updates; tau=.005; 1 `super().update(batch)` each call (no 2x update bug).
- **Paper Ackermann per-agent r_i** but V293 uses *shared team scalar reward* replicated for 6 Q_i. Valid cooperative variant but **not a faithful reproduction of paper's reward/credit assignment**. `terminated` bootstrap cut, `truncated` separately (check replay semantics). No 66-candidate shield, Zhang-like reward with GCS/FP extensions.
- `|tanh(z)|>0.99` iff `|z|>atanh(0.99)≈2.647`. At `z=3`, tanh≈0.995, derivative≈0.00987. Output-head initialization avoids large **initial** `z`, cannot guarantee avoiding saturation after many updates.

## V294 đã thay đổi (ablation, KHÔNG overwrite V293)

- New isolated class `ZhangV294DDPGSmallHeadMATD3` and versioned checkpoint identity.
- Initializes *only 2 XY rows* of each Actor final Linear weight and bias as `U[-.003,+.003]`; retains 3 learned comm logits unchanged. Initializes final linear of each Q1 and Q2 likewise, then hard-syncs target weights and BN buffers.
- Does not modify target policy smoothing, double Q min, delayed actor or target timing, reward, scene, learned comm, safety, FOV, normalizers or replay.
- Independent launcher `scripts/gpu/run_v294_matd3_ddpg_small_head.py`, original launcher V293 unaffected.

## Kết quả đo ngay sau khởi tạo trên 128 reset scene V293 (seed44, CPU, zero learner updates)

| metric | V293 PyTorch default | V294 DDPG small head |
|---|---:|---:|
| `mean |z_xy|` before tanh | **0.05614** | **0.00345** |
| `max |z_xy|` | 0.16015 | 0.00783 |
| saturation `|tanh(z)|>.99` | **0%** | **0%** |
| `mean |a_xy|` | 0.05595 | 0.00345 |

**Inference:** Initial logit saturation is already zero for V293. Therefore an output initialization fix cannot by itself explain or prove resolution of V293 saturation **94.48% after training**. We must test after same optimizer budget and evaluate mission success. A smaller initial actuator force may also reduce exploration/coverage; not necessarily better.

## Kiểm chứng

- `tests/test_v294_matd3_benchmarl_ddpg_head.py`: exact init weights and target sync, 6×twin critics, no pre-tanh hard clip, target min(Q1,Q2) with terminal oracle, policy delay and BN sync, target action bounds and one-hot discrete, isolated launcher and CPU train+heldout.
- Existing targeted regression V288–V293 unchanged; do NOT alter historical checkpoints or rewrite V293 GPU JSON.
- CPU probe: `PYTHONPATH=research/zhang_xue/src:. python scripts/gpu/probe_v294_ddpg_head_at_reset.py cpu 128`.
- GPU training comparator (seed 44), same V293 settings:

```bash
PYTHONPATH=research/zhang_xue/src:. python -m scripts.gpu.run_v294_matd3_ddpg_small_head \
 --algorithm matd3 --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 \
 --envs 1024 --steps 100 --horizon 1000 --batch-size 2048 --learning-starts 4096 \
 --replay-capacity 500000 --updates-per-step 4 --seed 44 --eval-episodes 8 \
 --eval-seed 55 --log-interval 20 --output /workspace/v294_gpu_e1024s100.json
```

**Critical interpretation:** MATD3 paper ≠ BenchMARL MADDPG's `DDPGLoss`, but V294 deliberately keeps correct MATD3 mechanics and changes ONLY DDPG'16 initialization. This is a named ablation, not 'official MATD3 hyperparameters' and cannot prove solver correctness/convergence from limited tests.

## Bằng chứng bổ sung từ source MATD3 **chính tác giả** (đã clone/đọc)

TF1 source `matd3/matd3/trainer/matd3.py` (https://github.com/JohannesAck/MATD3implementation/blob/master/matd3/matd3/trainer/matd3.py) cho thấy:

- `p_train` tạo `q_func1` và actor loss `-mean(Q1) + 1e-3 * mean(flatparam²)` (regularization động học policy), trong khi V293/V294 chỉ dùng `-mean(Q1)`. **Đây là khác biệt giữa code tham chiếu và implementation V293, không phải yêu cầu bắt buộc của pseudocode MATD3.**
- `q_train` tạo 2 Q riêng; target `np.min([target_q_next1,target_q_next2])`; trong `update()` critic training cả 2, delayed policy/target update `train_step % (args.update_rate * args.policy_update_rate)==0`.
- User code V293 dùng continuous XY `tanh`, **đi kèm** đầu ra Gumbel ST cho discrete communication. TF1 tham chiếu hỗ trợ MPE action distribution, không dùng network MAC V293. Không được gộp hai phần vào claim “exact MATD3 reproduction”.
- Để tách nhân quả, V294 **không** tự thêm regularizer `1e-3` cùng lúc với output head init. Một ablation kế tiếp nên chỉ thêm regularizer trên XY pre-tanh, giữ toàn bộ cấu hình V293 nếu mục tiêu là phân biệt nguyên nhân tanh saturation.

`compare_v294_with_v293.py` kiểm tra exact-parity world params, seed, số env/steps, learner params, số updates, episode eval, rồi mới cho phép so kết quả GPU. Không dùng raw return của hai episode có độ dài khác nhau làm thước đo duy nhất.

**Giới hạn kiểm soát RNG:** V294 khởi tạo lại các head nên tiêu thụ thêm số ngẫu nhiên PyTorch so với V293. Hai run cùng `seed=44` và cùng ngân sách/scene nhưng không nhất thiết cùng *chuỗi nhiễu Gaussian* trong collector/learner. Kết quả vẫn là ablation hợp lệ, nhưng không phải paired common-random-number Monte Carlo; cần nhiều seed hoặc RNG stream độc lập nếu muốn chứng minh cải thiện chắc chắn.
