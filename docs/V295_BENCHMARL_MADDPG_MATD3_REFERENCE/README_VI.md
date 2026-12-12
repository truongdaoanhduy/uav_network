# V295: MATD3 reference based on BenchMARL MADDPG + Lowe 2017 + Ackermann 2019 + Fujimoto 2018

**Branch:** `experiment/v295-benchmarl-maddpg-matd3-reference-20261206`. Original V293/V294 unchanged; this is a new, deliberately separate **reference-continuous** learning variant for the frozen V293 scenario.

## 1. Primary sources read directly

| Item | Verified source/code | Observed fact |
|---|---|---|
| BenchMARL MADDPG | https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/algorithms/maddpg.py (blob SHA `ce3639146e462a0eaf02178786c148cd1fcf0209`) | `DDPGLoss`, `TanhDelta` when mapping is enabled, centralized value, independently parametrized or shared critic depending on `share_param_critic`. Does **NOT** implement MATD3's double-Q minimum + TD3 target smoothing/delayed policy update. |
| BenchMARL model | https://github.com/facebookresearch/BenchMARL/blob/main/benchmarl/models/mlp.py | Uses TorchRL `MultiAgentMLP`, configurable shared/independent weights. |
| Lowe et al. NeurIPS 2017 MADDPG | https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html ; source https://github.com/openai/maddpg/blob/master/maddpg/trainer/maddpg.py | Centralized Q_i(s,a_1..a_N), decentralized actor mu_i(o_i), per-agent Bellman rewards r_i, other agents' actions fixed when differentiating mu_i. |
| Ackermann et al. 2019 MATD3 | https://arxiv.org/pdf/1910.01465 and author's https://github.com/JohannesAck/MATD3implementation/blob/master/matd3/matd3/trainer/matd3.py | Per agent two centralized Q networks, `min(Q1'_i,Q2'_i)`, clipped noise on **all** target joint continuous actions, delayed policy and targets, actor updated using Q1_i only; TF1 code includes actor parameter regularizer 0.001. |
| Fujimoto et al. TD3 ICML 2018 | https://github.com/sfujim/TD3/blob/master/TD3.py and https://github.com/sfujim/TD3/blob/master/main.py | Gaussian exploration, target action noise std .2/clip .5, policy delay 2, tau .005; reference single-agent TD3 uses uniform random initial actions. |

**Not claimed:** We did not reimplement TorchRL's `DDPGLoss` byte-for-byte nor use TorchRL/BenchMARL as a runtime dependency. V295 implements the cited MATD3 equations directly in PyTorch and tests them against fixed numerical oracles, to avoid substituting MADDPG for MATD3.

## 2. Equations + how each is implemented

For agent i, continuous normalized motion a_i in R^2, joint observation x=(o_1,...,o_6), joint action a=(a_1,...,a_6):

- Local actor: `a_i = tanh(mu_i(o_i))` (no hidden or output BN). `obs_dim=95`, actions 2D; network 95→256→256→2, ReLU.
- Target smoothing for **every** i: `a_i' = clip(tanh(mu'_i(o'_i)) + clip(N(0,.2²),-.5,.5),-1,1)` (inactive agents' a_i' =0).
- Twin target per agent: `y_i = r_i + .99*(1-terminated_i)*min(Q'_{i,1}(x',a'), Q'_{i,2}(x',a'))`.
- Centralized critic input is 570+12=582 dims; **Q1_i and Q2_i are independent, two per UAV**. MSE updates each critic every gradient step.
- Actor gradient per i is `-mean(Q_{i,1}(x, a_1^D,..,mu_i(o_i),..a_6^D))`; other agents' actions from replay stay detached, as Ackermann Alg 1 and Lowe MADDPG Eq (5).
- Actor and target weight updates occur only every 2 critic updates; tau=.005.
- `+ 1e-3 mean(z_i²)` actor regularization is an explicit **source-specific** adaptation of Ackermann TF1 `p_reg` (for continuous XY raw action parameters only). It is not needed to satisfy Algorithm 1 and may be disabled by class constructor for a plain-Alg1 ablation. Not added as a hard pre-tanh clip.

## 3. Cooperative team reward vs actual paper

**Crucial honest distinction:** The 2019 MATD3 paper uses a replay tuple with `r_1,..,r_N`. V293 currently has only a scalar team reward `r`, generated after DS, GCS, networking, buildings and battery integration. V295 core supports `reward_mode='per_agent'` with `[B,6]` and rejects `[B]` in that mode. In the frozen UAV V293 training pipeline it uses explicit `reward_mode='shared_team'`, broadcasting r across the six Q targets, which is a **fully cooperative team-reward MATD3 instance**, not a faithful reproduction of original per-agent rewards. To test `r_i`, the environment and replay schema would have to change in a later **separate** scenario revision. No silent pretending that per-agent rewards exist.

## 4. Fixed MAC instead of learned categorical action

- V293/V294 train 5 logits per Actor: 2 continuous XY `tanh` and 3 categorical `SILENT/GCS/PEER` with straight-through Gumbel. That is a legitimate **hybrid extension**, but not equivalent to pure continuous MATD3. It also changes Critic input to 570+6*(2+3)=600 dimensions.
- V295 **only learns the continuous XY**; MAC uses a fixed zero-oracle rule from each UAV's local mask and GCS status (`GCS` if legal+dirty, else `PEER` if legal+dirty, else `SILENT`). Thus XY is the sole learned action. The centralized critics have 582 inputs. The radio environment remains functional, but choices and training distributions differ from V293. **No claim of one-factor A/B parity** with V293.
- Actor inference is decentralized; critics only read the concatenation of 6 local 95D observations, not a hidden simulator truth vector.

## 5. Scenario and launcher isolation

`python -m scripts.gpu.run_v295_matd3_reference` is an opt-in launcher built from the frozen `run_v293_smaller_scenario.py` scenario flag chain. It removes only the V293 learned-comm and hidden-BN flags; keeps Zhang force movement, no safety shield, 15 targets, 10 buildings, 3 blackouts, 6 UAVs, h50m, 1 km², 95D local sensor, DS, GCS, reward, `v_max=50 m/s`, `a_max=10 m/s²`, FP32, MATD3.

A TD3-style random warmup of **4,096 real transitions** is enabled by launcher default (4 vector steps at 1,024 envs). User can override with `--uniform-warmup-transitions 0` to directly test no-warmup behavior. BenchMARL's `AdditiveGaussianModule` is used for exploration in its MADDPG; our V295 uses PyTorch Gaussian exploration σ=.1 on XY; continuous action bounds [-1,1]. This change is isolated from original V293.

`checkpoint_format=v295_paper_maddpg_td3_ctde_xy2_fixedcomm95_sharedteam_fp32` distinguishes checkpoints and refuses V293 hybrid weights; `save/load` roundtrip is tested.

## 6. Verification, remaining limitations

Tests `tests/test_v295_benchmarl_matd3_reference.py` use independent fixed Q-output algebra (clipped double Q / terminal), actor delays and Polyak, reward per agent vs shared team, target-action validity, other-agent replay-action fixed, architecture/params, zero-oracle legal MAC, checkpoint roundtrip, and CPU end-to-end rollout+heldout, plus V287–V294 regression.

**Do not infer that success of unit tests proves optimization convergence or no UAV collision.** Geometry still allows unshielded motion out of AoI, and team reward may remain highly negative. A true proof of baseline quality also requires multiple seeds, matched environment/episode budgets, independent training, Q-diagnostics and heldout outcomes. MATLAB/TF1/PyTorch/CUDA exact numeric parity with author's MATD3 is **not** claimed; author repo is TF1-era, different environment and policy distribution.


## 7. Cảnh báo về đối chiếu kiến trúc paper

V295 dùng MLP ReLU 256×256 theo cấu hình TD3 phổ biến trong code hiện tại, **không** tự nhận sao chép nguyên hyperparameters của môi trường MPE trong paper Ackermann. Section 5 paper MATD3 dùng **64×64 ReLU + Gumbel-Softmax** và grid-search lr/batch/delay; Section 6 Ant-v2 dùng **400×300, sigmoid output** với action scale. Hyperparameters v295 `.99/.005/.2/.5/d=2`, `Adam 3e-4`, batch 2048 và replay 500k được giữ cố định theo baseline UAV của bạn để không thay cả training setup. Hợp lệ theo MATD3 Algorithm 1, nhưng không phải replication số liệu MPE/Ant.

V295 không bảo đảm giảm AoI overflow: reward và vật lý vẫn cho phép UAV ra ngoài; train phải đánh giá trường hợp tanh saturation cao **ngay cả khi toán học algorithm pass**. Khả năng học hành vi nhiệm vụ và tính chính xác của kernel là hai câu hỏi tách biệt.
