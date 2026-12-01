# 32 kết luận đúng/sai/chưa xác minh — V200 remaining issues

Nhãn TESTED = proved within a named test; FALSE = contrary to source/experiment; UNPROVEN = missing relevant experiment. Paper evidence and specific code file listed. The submitted ZIP V200 was examined fully, not accepted by default.

| ID | Claim | Verified evidence and reason | Verdict |
|---|---|---|---|
| 01 | V200 Shared BMM actor/alpha loss matches V192 | v200_shared_bmm_vanilla.py and paired 2-step tests, including inactive UAV | TESTED |
| 02 | Independent MATD3 .contiguous fixes RNG | v199_independent_bmm.py, CPU/GPU parity tests | TESTED |
| 03 | V200 PS/IP use constant LR and V157 scenario | v176_deferred_launch.py v200 flex, SHA manifest | TESTED |
| 04 | Train11k/20k and E512/1024/2048, B1024/2048, U2/4, R524288/1024000 | v200_flexible_config.py; worker CLI tests | TESTED as CLI, not full run |
| 05 | Val100 uses dynamic episodes/E | v176_deferred_eval.py and mock Val100/Test1000 tests | TESTED as mock |
| 06 | Dual GPU learner is cuda:1 | child-worker dryrun; 2 real GPUs never run | TESTED dryrun |
| 07 | Active MASAC does not serialize alpha/optimizer state because old masac/learner.py lacks training= | Active baseline is canonical_continuous.py, save/load includes actor_opts, critic_opts, alpha_opt, log_alpha, updates. Old masac/learner.py is not source of truth. | FALSE explanation |
| 08 | Removing --resume guard is sufficient | Old P02 replay lacked kind/next/sparse/pending ring; actor bank refuses reuse; journal cannot be resumed. | FALSE |
| 09 | Compact ring exact snapshot can be implemented | v201_compact_replay_state.py; CPU/CUDA metadata/sample/next parity; real Warp E8/R256 next MASAC update PASS | TESTED component, not 12h |
| 10 | Kaggle Save & Run All must finish <=12h and has 20GB working output | Kaggle official docs | TESTED external docs |
| 11 | HfApi upload_folder(run_as_future=True) is durable across notebook hard-kill | Future belongs to a running process. No verified completed upload = no guarantee. | FALSE guarantee |
| 12 | 9 GPU→CPU numpy copies EACH vector step | episode_metrics_v87.record_step_world copies reward/done every step; extra calls only on done steps. | FALSE |
| 13 | Warp overflow guard .item() syncs every step | v168_overflow_guard.py safety fail-closed; removing can suppress crash detection | TESTED source; keep |
| 14 | Loss float(tensor) syncs each optimizer update | v199_independent_bmm.py and v200_shared_bmm_vanilla.py; runner checks finite metrics | TESTED source; removal not safe by assertion |
| 15 | Compact CUDA replay has additional syncs | v196_cuda_compact_replay._finalize_pending and sample: nonzero().cpu().tolist() and .item() | TESTED source |
| 16 | Two fused Adam are bitwise identical to twelve separate | RTX3060 35 optimizer steps fixed grads: max abs param delta 1.6391277e-7 | FALSE |
| 17 | Two fused Adam is guaranteed faster | RTX3060 optimizer.step-only 2.96594ms separate vs 3.25938ms fused = ~9.9% slower in this setup | FALSE on RTX3060 benchmark; unknown T4 |
| 18 | MASAC has exactly 12 Adam objects | Independent has 6 actor + 6 critic + 1 alpha =13; Shared 1+6+1=8 | FALSE |
| 19 | Shared Actor can use one batched GEMM over B×6 | v200_shared_bmm_vanilla.py changed only shared actor forward and batched act_batch; parity CPU/CUDA | TESTED and implemented |
| 20 | MATD3 Shared inference speeds up | RTX3060 deterministic E1024 old 1.22411 ms→0.59347ms=2.06x | TESTED inference only |
| 21 | MASAC Shared inference speeds up | RTX3060 deterministic E1024 old 2.70633 ms→1.99721ms=1.36x | TESTED inference only |
| 22 | This implies full training 100x faster | Real 66-step V157 MATD3 ~5.94s, MASAC ~6.50s, 6 updates each, 0 complete episodes | UNPROVEN / no |
| 23 | 553-dimensional obs has contiguous 53 telemetry followed by 500 maps | V157 raw ABI 14 telemetry + 500 map [14:514] + 35 HELLO + 4 extras. 53 non-map NOT one contiguous prefix. | FALSE ABI location |
| 24 | Every FP16 belief below 6.1e-5 becomes zero | This is smallest normal, not smallest subnormal (~5.96e-8). | FALSE |
| 25 | FP16 replay cannot affect accuracy because theoretical max error <0.0005 | Real DS 5,760,000 values: 7,714 nonzero→0, 1,024 values <1→1, untrained max abs Q=5.41e-6. No trained policy result. | UNPROVEN return |
| 26 | Uniform uint16 quant is always more accurate in every region | max abs 7.63e-6 (better global), but 9,407 nonzero→0 vs FP16 7,714. | FALSE universal |
| 27 | Converting 500 channels to uint16, 53 others to FP32 keeps total replay VRAM unchanged | 500 channels remain2B; 53 others grow from2B→4B per float, main R1024000*6*53*2=651,264,000 extra bytes (0.6065 GiB), plus terminal/pending. | FALSE |
| 28 | FP32 compute restores FP16 replay precision | Quantization occurred on write; .float() on sample cannot reconstruct lost bits | FALSE |
| 29 | Grossman & Plancher proves universal delta<=0.01 safety guarantee for every SAC and V157 | Paper empirical on locomotion domains; not a V157 learned critic theorem | FALSE universal |
| 30 | Same observation and same shared deterministic MATD3 actor must give same action | Function identical, independent of UAV identity. But not a proof of failed UAV return | TESTED behavior / performance unproven |
| 31 | Kaggle T4 native BF16 | Compute capability sm_75; hardware BF16 native only Ampere+ sm80. | FALSE |
| 32 | 100x improvement in bounded percent KPIs from any baseline | If base success>1%, multiplying raw percent by 100 exceeds 100%; return ratio may have zero/negative denominator. | FALSE |
| 33 | E1024/R1024000 guarantees convergence because R/E=H=1000 | R/E is recent replay window, not universal off-policy sample quality theorem | FALSE |
| 34 | One seed enough for engineering debugging, FPS/VRAM and preliminary observations | YES. Not enough for PS/IP statistically sound superiority. | TRUE limited |
| 35 | Train11k→Val100→Test1000 and 2×T4 actual run done | No such V201 full-run/eval logs; only RTX3060 experiments | NOT RUN |
| 36 | Fused Adam should be applied by default while building clean vanilla baseline | No. Different kernel numerical order, checkpoint schema compatibility missing; benchmark slower here. | REJECT change |

## Sources verified externally and how they relate
1. TD3 — Fujimoto et al., ICML 2018: https://proceedings.mlr.press/v80/fujimoto18a.html ; original code https://github.com/sfujim/TD3/blob/master/TD3.py
2. SAC — Haarnoja et al., ICML 2018: https://proceedings.mlr.press/v80/haarnoja18b.html ; SACv2 https://arxiv.org/abs/1812.05905
3. MATD3 — Ackermann et al., NeurIPS DeepRL WORKSHOP 2019, not main-track: https://arxiv.org/abs/1910.01465
4. Parameter sharing limitations — Fu et al., ICML 2022: https://proceedings.mlr.press/v162/fu22d.html
5. Standard MARL eval — Gorsane et al., NeurIPS 2022: https://proceedings.neurips.cc/paper_files/paper/2022/hash/249f73e01f0a2bb6c8d971b565f159a7-Abstract-Conference.html
6. IQM & interval estimates — Agarwal et al., NeurIPS 2021: https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html
7. Quantized observation empirical paper — Grossman & Plancher, ICRA 2023: https://brianplancher.com/publication/justround/ ; https://arxiv.org/abs/2210.08065
8. PyTorch Adam docs: https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html
9. Kaggle docs on 12h and output storage: https://www.kaggle.com/docs/notebooks
10. NVIDIA CUDA BF16 and floating types: https://docs.nvidia.com/cuda/cuda-programming-guide/index.html
