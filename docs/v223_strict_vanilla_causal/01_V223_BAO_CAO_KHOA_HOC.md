# V223 — Báo cáo thực nghiệm Tanh Saturation giữ nguyên MATD3 và MASAC

Ngày 02/12/2026. GPU NVIDIA RTX3060, chính sách gốc, kịch bản V157, dùng 1024 environments, batch2048, U=4, full FP32 replay/compute, training seed44, Val100 seed144044.

## 1. Không nhầm định lý toán học và bằng chứng thực nghiệm

**ReLU piecewise-affine không đồng nghĩa affine toàn cục hay cực đại luôn ở biên.** Một mạng ReLU có thể hiện thực Q(a)=−ReLU(a)−ReLU(−a)=−|a|, có cực đại duy nhất ở a=0 (nội điểm). Bauer maximum principle cần hàm lồi trên tập lồi compact; Critic ReLU tùy ý không phải hàm lồi. Test V223 chạy thực phản ví dụ. Q Hessian=0 gần khắp nơi không chứng minh fitted Q affine trên toàn action cube: finite differences dọc 17 mẫu của chính Critic GPU đã đo những điểm gãy.

**12/3330 = 0.36% số chiều Critic input không quyết định độ lớn action gradient.** Phải đo tỷ số RMS per-coordinate và total norm của dQ/da so với dQ/dstate. V223 đo trực tiếp từ Critic sau optimizer update, không suy luận từ đếm dimensions. Ở các policy thử chi phí điều khiển, ratio RMS action/state lần lượt khoảng 0.56, 1.12, 4.37; action gradient không bị triệt tiêu hoàn toàn.

**Adam epsilon và scale invariance chỉ là cơ chế đủ trong các điều kiện thử**, không là định lý mọi MATD3 đều saturation. V220 random frozen Critic + Actor Adam sat100% T200; SGD0%. MASAC với alpha near0 sat100%, alpha normal0%, nhưng SAC entropy policy objective là kỳ vọng alpha logπ − Q, trong đó logπ=log Normal(u;mu,sigma) − sum log(1−tanh²(u)). Không thể lấy riêng Jacobian correction làm toàn bộ đạo hàm hoặc chứng minh universal interior maximum.

**MuJoCo control cost chỉ thay reward, không chứng minh Q strictly concave.** HalfCheetah dùng control cost0.1*||a||²; Ant dùng0.5*||a||², nhưng Q còn bị chi phối bởi transition/value tương lai và có thể không lõm.

## 2. Giữ nguyên Strict Vanilla, không thay source

- Original canonical_continuous.py SHA256: b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.
- Original V157 scenario YAML SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530.
- MATD3 6 independent actors / twin centralized critics, ReLU256x256, Adam lr3e−4 actor+critic, gamma.99, tau.005, MATD3 policy_delay2, no entropy/LayerNorm/Huber/L2/AdamW/gradclip, FP32.
- MASAC original 6 stochastic actors, same vanilla critic, automatic alpha, unchanged original learner.
- Cost-penalty interventions only modify the reward stored in replay for learning, not original physics/shield/reward ledger. This keeps the algorithms vanilla BUT defines a different learning reward MDP; not a strict original V157 control.
- In all V223 cost runs, action semantics original V157 absolute XY target velocity. No Δv acceleration-space, no V215 disk penalty, no V213 pre-tanh penalty.
- No simultaneous GPU learner jobs to prevent OOM or noisy throughput.

## 3. enable_accel_energy=True does NOT work in Warp without a separate implementation

Original environment/transition.py has a CPU-only toggle, but Warp GPUWorldV79Params.from_yaml has required_exact enable_accel_energy=False. Toggle to true triggered ValueError with exact message "Unsupported GPU YAML enable_accel_energy=True"; included regression test. Original V157 has lambda_b=0.0, so don't claim simply turning on YAML adds a negative acceleration reward. The V223 paper-motivated ablations implement actual replay reward subtraction with logged costs.

Two actual isolated penalties:

(A) Command L2: r_learn = r_V157 - λ * mean_over_active(||a_raw||²). This can distinguish two proposed command radii mapping to identical accelerated motion.

(B) Executed-acceleration L2: r_learn = r_V157 - λ * mean_over_active(||(v_safe-v_previous)/5mps||²). Uses previous velocity encoded in V157 obs[2:4] and real accepted v_safe from Warp shield. Physical acceleration bounded, cost often small when shield blocks travel. This does NOT un-alias proposed action space.

## 4. Real GPU T200, 100 held-out V157 worlds

| Mode | Saturation | mean |z| | Return | Delivery % | Coverage % | Safety fails |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla MATD3 V157 | 100% | 7.034 | -159.737 | 32.733 | 38.25 | 0 |
| Command L2 λ1 | 100% | 6.183 | -169.122 | 30.80 | 37.00 | 0 |
| Command L2 λ10 | 100% | 4.986 | -125.792 | 37.067 | 42.310 | 0 |
| Executed acceleration L2 λ10 | 100% | 7.737 | -252.429 | 20.20 | 22.25 | 0 |

Tại vector step200, command_l2 mean≈1.85 trong khi actual executed_accel_l2 mean≈0.0448. Thực tế là L2 lệnh λ10 cải thiện mission T200 dù 100% tanh saturation: giảm saturation và cải thiện mission là hai mục tiêu đo KHÁC nhau. λ10 chi phí gia tốc thực thi làm mission kém, nên không chuyển sang baseline.

## 5. Strict Vanilla MASAC đến T1000 — phép đo MDP nguyên bản

Ở seed44, E1024, B2048, U4, chạy đến T1000 với 3,492 optimizer updates, hoàn thành1024 episodes thực trong1024 environments. Tanh saturation T0,T200,T1000 = 0% cả ba mốc; mean |z| T1000=0.39991, tanh derivative mean0.82839. Alpha mean từ update1=0.19994, update452=0.17465 đến update3492=0.07065.

Val100 MASAC T1000 Return−98.953, Delivery39.20%, Coverage40.1167%, SafetyFailure0, trong khi MATD3 V157 T1000 Return−159.822, Delivery32.733%, Coverage38.25%, tanh saturation100%. MASAC rõ ràng tốt hơn MATD3 vanilla trong một seed này nhưng Return vẫn âm. Prior V215 MASAC T200 Return+54.536, Delivery18.867%, Coverage19.275%; α giảm đồng thời Return giảm không chứng minh α là nguyên nhân.

## 6. Nghiên cứu paper/github: phương pháp nào KHÔNG được gọi vanilla

Original TD3 source https://github.com/sfujim/TD3/blob/master/TD3.py
Original DDPG layer2 critic injection https://github.com/sfujim/TD3/blob/master/DDPG.py
SOP/Output Normalization ICML2020 https://proceedings.mlr.press/v119/wang20x.html and https://github.com/AutumnWu/Streamlined-Off-Policy-Learning
RLPD critic https://github.com/ikostrikov/rlpd
SimBa https://github.com/SonyResearch/simba
FastTD3 https://github.com/younggyoseo/FastTD3
HARL https://github.com/PKU-MARL/HARL
MuJoCo HalfCheetah control cost https://gymnasium.farama.org/main/environments/mujoco/half_cheetah/
MuJoCo Ant control cost https://gymnasium.farama.org/v1.2.3/environments/mujoco/ant/
Seyde et al., NeurIPS2021 bang-bang https://proceedings.neurips.cc/paper_files/paper/2021/hash/e46be61f0050f9cc3a98d5d2192cb0eb-Abstract.html

User requests strict original MATD3 and MASAC. SOP, inverting gradients, RLPD/SimBa critic, FastTD3+C51, TD7 SALE, DDPG layer2 injection, PAVE, NAF/ICNN, Beta policy, HARL/HASAC **change model, loss, gradient flow or optimization and would no longer be strict vanilla**. Do NOT claim they were trained in V223. These can be separate proposed-method studies only, not silently merged.

Acceleration-space Δv was ALREADY trained on real GPU in V218: MATD3 Elliptical Δv T1000 tanh sat83.33%, Delivery22.2%, Coverage26%, Return−229.79; no demonstrated cure. Not an untested novel V223 idea.

## 7. Bằng chứng, giới hạn, code

- scripts/gpu/v223_launch.py: frozen source checksum, exact independent MATD3/MASAC CLI, correct FP32 replay, same seed44, no MDP change if cost none.
- scripts/gpu/v223_intervention_runner.py: isolated raw-command and actual accepted-accel reward shaping, real reward logs, safety checks.
- scripts/gpu/v223_critic_geometry.py: read-only GPU state/action gradient RMS and total norms, finite difference kink detection. Finite differences do not prove global convexity/concavity.
- tests/test_v223_strict_vanilla_new_penalty.py: true energy parser rejection, tensor cost semantics, mathematical counterexample.
- scripts/gpu/v223_aggregate.py: source-derived GPU/Val100 CSV plus full provenance; no imputed values.
- docs/v223_strict_vanilla_causal/V223_REAL_GPU_ALL_CASES_AND_VAL100.csv, docs/v223_strict_vanilla_causal/V223_EVIDENCE_PROVENANCE.json.
- docs/v223_strict_vanilla_causal/V223_PREPARED_UNEXECUTED_20K_STRICT_VANILLA.sh: original exact independent full20k training commands generated from V208 plan. **Prepared but NOT RUN** — do not call this completed.
- Core and scenario SHA checks and 96 prior+new targeted tests passed.

**Giới hạn:** Một seed; T1000 is not 20k; no 5–10 independent seeds; no proven cure for MATD3 that both preserves pure vanilla and improves mission long-term. Full 20k remains to be executed separately with adequate GPU budget.


## 8. Kết quả MATD3 reward penalty đến T1000 (xác minh hoàn thành)

Hai job đã chạy tiếp tới 1000 vector steps (3492 learner optimizer updates; >=1024 complete training episodes trên 1024 vector envs), và đã có Val100 trực tiếp:

| Original actor/critic architecture + learner reward | T1000 tanh saturation | Original-V157 Val100 Return | Delivery % | Coverage % | Safety failure |
|---|---:|---:|---:|---:|---:|
| Strict V157 MATD3 control | 100% | −159.822 | 32.733 | 38.250 | 0 |
| Command L2 λ10 in replay reward | **100%** | −157.103 | 31.733 | 40.750 | 0 |
| Executed-acceleration L2 λ10 in replay reward | **100%** | −252.429 | 20.200 | 22.250 | 0 |
| Strict V157 MASAC (no modifications) | **0%** | **−98.953** | **39.200** | 40.117 | 0 |

**Causal interpretation:** Both reward penalty types FAILED to stop tanh saturation through T1000. Command L2 λ10 increased Coverage somewhat but not Delivery, and its T200 Delivery gain disappeared; executed acceleration L2 λ10 reduced delivery and coverage sharply. MASAC pure vanilla has best Return and Delivery among those tried on one seed; still negative Return and not 20k training. The original V157 baseline remains untouched.

### Evidence freeze

105/105 targeted unit, replay, policy, physics and causal evidence tests PASS after the final T1000 paired Val100 experiments. Only the research branch V223 was changed. The full original learner and V157 config SHA256 remain as above. Full data are materialized in V223_REAL_GPU_ALL_CASES_AND_VAL100.csv and V223_EVIDENCE_PROVENANCE.json, with no imputed runs. 20k train commands remain PREPARED ONLY.
