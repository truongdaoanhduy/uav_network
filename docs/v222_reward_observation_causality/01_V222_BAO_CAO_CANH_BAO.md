# V222 – Kiểm toán Reward và Observation gây Tanh Saturation, ngày 02/12/2026

## Kết luận

**MATD3 bị Tanh Saturation 100% tại T1000** ngay cả khi loại riêng reward khám phá first-visit khỏi replay learner, hoặc đưa 500 chiều map của observation đầu vào Actor về zero. Val100 Return/Delivery/Coverage trong hai trường hợp này đều kém vanilla ở seed đã thử. Không nên triển khai hai cách này làm bản sửa.

V220/V221 xác định: Actor deterministic tối ưu âm Q1 với gradient action khác zero; Adam có thể đẩy pre-tanh logits ra biên, ngay cả khi Critic random frozen không học reward môi trường. Môi trường V157 tạo action alias qua disk projection, acceleration clamp và Safety Shield; Critic fitted không invariant trên các hành động cho cùng chuyển động. Các yếu tố này có thể khuếch đại saturation, nhưng không phải điều kiện bắt buộc; **chưa thể định lượng tỷ lệ trách nhiệm**.

## Gốc code và phương pháp

- Original canonical_continuous.py SHA256: b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.
- V157 YAML SHA256: 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530.
- GPU RTX3060 12GB, float32 full compute and replay, E1024, batch2048, U4, training seed44, lr3e-4, MATD3 policy delay2, uniform warmup131072 transitions, horizon240 or1000 vector steps. V157 Warp, reward source, mission and safety shield unchanged.
- Bỏ reward CHỈ trong replay learner: Warp world buffers reward_components tính nguyên gốc mỗi world step, lấy reward mới bằng reward gốc TRỪ một index tương ứng. Loại riêng index0 = local first_visit; index1 = confirmed delivery; index5 = negative shield intervention. Reward vật lý và Val100 ground-truth không đổi.
- Bỏ map bằng cách đưa 500 chiều local actor observation [14:514] về 0 trong 553 features tại train và eval. Giữ nguyên shape/model network, communication mask. Probe saturation đúng observation transform; không dùng raw obs mặc định cho network đã train bằng zero map.
- Val100 seed144044, 100 heldout worlds, 1000-step mission; one training seed44, không đại diện paper multi-seed/full 20000 episodes.

## T200: thí nghiệm từng thành phần

| Cấu hình | Tanh saturation T200 | mean abs pre-tanh |
|---|---:|---:|
| Vanilla V157 | 100% | 7.0339 |
| Remove first-visit learner reward | **91.67%** | 6.5397 |
| Remove delivered-target learner reward | **100%** | 6.5221 |
| Remove Shield penalty learner reward | **100%** | 7.2071 |
| Zero 500 local spatial map channels | **100%** | 5.1672 |

Từ log GPU tại vector steps 1,64,128,200,240: first_visit reward component mean lần lượt 9.9565, 0.1436, 0.1025, 0.4282, 0.0337; tỷ lệ có reward first_visit khác zero giảm xuống khoảng6.5% tại T240. Thành phần shield penalty mean tại T200 là khoảng -0.355, tại T240 -0.4005. Những con số là world-batch averages của thí nghiệm, không phải hệ số giả định.

## T1000: saturation và Val100 paired

| Cấu hình | Sat | mean abs z | Return | Delivery | Coverage | Safety failures |
|---|---:|---:|---:|---:|---:|---:|
| Original MATD3 | 100% | 9.0592 | -159.82 | 32.73% | 38.25% | 0 |
| Remove first-visit learner reward | 100% | 9.2198 | -161.52 | 31.93% | 37.25% | 0 |
| Zero 500 map features | 100% | 7.3231 | -164.00 | 31.40% | 36.00% | 0 |

Không chạy delivery-reward và shield-penalty đến T1000: chỉ so sánh T200 cho hai intervention đó. Test Val100 với map-zero được đánh giá bằng đúng input zero-map trong mỗi step, không sử dụng input không khớp.

## Liên hệ V220 và V221

- V220 MATD3 frozen random Critic, Actor Adam vẫn saturation100%; reward-zero91.67%; no bootstrap100%; Actor frozen hoặc Q action-blind0%; MASAC entropy alpha bình thường0%, alpha gần zero100%. Offline 12-seed frozen random Q: Adam saturation trung bình87.5%, SGD0%.
- V221 sửa alive mask Actor loss đến T1000 không cải thiện và checkpoint trùng bitwise vanilla; init DDPG small và Orthogonal gain.01 T200 vẫn saturation100%; AdamW wd.01 T200 vẫn100%; Adam epsilon.01 T2000% nhưng T1000 91.67%; pre-tanh L2=.001 T1000 tanh0%, nhưng 100% action ngoài disk và Val100 không cải thiện.
- Do đó nguyên nhân không thể quy cho một thành phần kịch bản duy nhất hoặc lỗi weight init. Cơ chế tương tác Actor-Q-Adam trực tiếp được phản chứng tốt nhất. Reward, observation, action projection và Q fitted error là các modifier đáng nghiên cứu nhưng mức nhân quả định lượng riêng chưa rõ.
- Cần giữ baseline vanilla strict không thêm entropy, L2, LayerNorm, AdamW, change semantics; các thí nghiệm là non-vanilla ablation riêng. Muốn công bố cần matched training seeds5–10, training full20k, Val100 nhiều checkpoints, Q-gradient vs physical return alignment, action disk-out/shield fraction.

## Paper / original source

- Fujimoto et al., ICML 2018, TD3: https://proceedings.mlr.press/v80/fujimoto18a.html , source https://github.com/sfujim/TD3/blob/master/TD3.py
- Haarnoja et al., SAC: https://arxiv.org/abs/1812.05905
- Wang et al., ICML 2020, squashing exploration: https://proceedings.mlr.press/v119/wang20x.html
- Markgraf et al., TMLR 2026, action projection: https://arxiv.org/abs/2509.12833
- Matheron et al., deterministic-policy deadlock: https://arxiv.org/abs/1911.11679
- Original MADDPG trainer p_reg: https://github.com/openai/maddpg/blob/master/maddpg/trainer/maddpg.py

Venue top-tier status không tự động đồng nghĩa mọi nguồn có Q1 SCImago hay A* CORE cho từng năm; không tự khẳng định khi chưa xác minh.

## Files tái lập

- scripts/gpu/v222_runner.py — actual intervention wrappers
- scripts/gpu/v222_run_gpu.py — exact run flags + saturation probe
- scripts/gpu/v222_masked_map_geometry.py — matched masked input probe
- scripts/gpu/v222_val100_matched_observation.py — heldout original V157 physical scenario with masked Actor input
- scripts/gpu/v222_compile_evidence.py — original log to CSV/JSON
- docs/v222_reward_observation_causality/V222_GPU_REWARD_OBS_VAL100_MATRIX.csv
- docs/v222_reward_observation_causality/V222_REWARD_COMPONENT_CAUSAL_TRACES.csv
- docs/v222_reward_observation_causality/V222_PROVENANCE_AND_NUMERIC_AUDIT.json
- tests/test_v222_component_reward_observation_causality.py — regression tests

**Trạng thái cuối:** Đã xác định được những điều kiện đủ/tương tác gây Tanh Saturation, nhưng CHƯA chứng minh giải pháp vừa chữa saturation, vừa tăng UAV Delivery/Coverage qua full training. Không thay đổi MATD3/MASAC vanilla hay YAML V157.
