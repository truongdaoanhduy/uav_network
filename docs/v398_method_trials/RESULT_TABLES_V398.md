# V398 — bảng kết quả đo thực tế

Mỗi link case mở raw JSON; file `.log` và `_RECEIPT.json` cùng prefix chứa lệnh, thời gian và hash.
Đơn vị saturation là %. IG dùng output clamp nên tỷ lệ sát biên của IG không được gọi là bão hòa tanh.
Peak chỉ tính tại checkpoint đã đo. Không gộp lịch minibatch V397 vào bảng V398.

## Replay cố định — cpu, seed 44, 1000 critic updates

| Case | Actor updates | sat95 | sat99 | Peak sat99 | Max raw logit | Mean feature norm | Head norm | Max row norm + abs bias | Mean mapping Jacobian row norm | Jacobian rows <1e-6 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [canonical_baseline](../../audit/v398_method_trials/evidence/CPU_CANONICAL_BASELINE_1000.json) | 500 | 87.46745 | 85.60384 | 85.60384 | 16.94034 | 32.14212 | 1.55618 | 1.04244 | 0.11610 | 27.40885 |
| [canonical_center](../../audit/v398_method_trials/evidence/CPU_CANONICAL_CENTER_1000.json) | 500 | 82.70671 | 71.68782 | 73.10384 | 23.73393 | 19.18455 | 2.35015 | 1.52751 | 0.09487 | 20.84147 |
| [canonical_deadzone_001](../../audit/v398_method_trials/evidence/CPU_CANONICAL_DEADZONE_001_1000.json) | 500 | 77.52278 | 70.41016 | 70.41016 | 10.46574 | 27.43221 | 1.75166 | 1.12008 | 0.14940 | 4.81771 |
| [canonical_elu](../../audit/v398_method_trials/evidence/CPU_CANONICAL_ELU_1000.json) | 500 | 82.56836 | 70.69499 | 77.12402 | 17.26173 | 23.97423 | 1.92481 | 1.28066 | 0.11589 | 18.35124 |
| [canonical_eps1e3](../../audit/v398_method_trials/evidence/CPU_CANONICAL_EPS1E3_1000.json) | 500 | 69.93816 | 64.51009 | 75.00000 | 9.40217 | 25.41751 | 1.46668 | 0.92512 | 0.15836 | 24.97559 |
| [canonical_eps1e4](../../audit/v398_method_trials/evidence/CPU_CANONICAL_EPS1E4_1000.json) | 500 | 83.87044 | 74.38965 | 79.52473 | 10.55303 | 29.73199 | 1.53756 | 0.92513 | 0.12485 | 25.03255 |
| [canonical_fix_c](../../audit/v398_method_trials/evidence/CPU_CANONICAL_FIX_C_1000.json) | 480 | 61.34440 | 47.00521 | 47.59928 | 7.09826 | 14.24392 | 1.37666 | 0.86330 | 0.21122 | 0.00000 |
| [canonical_ig](../../audit/v398_method_trials/evidence/CPU_CANONICAL_IG_1000.json) | 500 | 56.46973 | 40.09603 | 45.32064 | 1.18806 | 24.07463 | 1.32378 | 0.74722 | 0.54215 | 28.62142 |
| [canonical_l2_001](../../audit/v398_method_trials/evidence/CPU_CANONICAL_L2_001_1000.json) | 500 | 77.79134 | 70.70312 | 70.70312 | 11.73144 | 28.47152 | 1.75043 | 1.11683 | 0.13831 | 8.46354 |
| [canonical_layernorm](../../audit/v398_method_trials/evidence/CPU_CANONICAL_LAYERNORM_1000.json) | 500 | 46.85059 | 27.02637 | 27.02637 | 6.54537 | 12.59922 | 1.73113 | 0.99298 | 0.27187 | 0.00000 |
| [canonical_ln_silu](../../audit/v398_method_trials/evidence/CPU_CANONICAL_LN_SILU_1000.json) | 500 | 43.80697 | 24.64193 | 30.89193 | 6.10639 | 11.16360 | 1.68110 | 0.99749 | 0.31121 | 0.00000 |
| [canonical_lr1e4](../../audit/v398_method_trials/evidence/CPU_CANONICAL_LR1E4_1000.json) | 500 | 59.38314 | 44.14062 | 44.14062 | 8.63147 | 24.83783 | 1.52174 | 0.91628 | 0.20722 | 11.65365 |
| [canonical_obsnorm](../../audit/v398_method_trials/evidence/CPU_CANONICAL_OBSNORM_1000.json) | 500 | 64.07063 | 53.76790 | 56.69759 | 22.70383 | 21.74902 | 2.29923 | 1.44341 | 0.20680 | 16.52832 |
| [canonical_obs_returnnorm](../../audit/v398_method_trials/evidence/CPU_CANONICAL_OBS_RETURNNORM_1000.json) | 500 | 67.12239 | 51.57878 | 51.57878 | 15.78963 | 18.93785 | 2.23489 | 1.32744 | 0.17429 | 6.69759 |
| [canonical_radial](../../audit/v398_method_trials/evidence/CPU_CANONICAL_RADIAL_1000.json) | 500 | 58.12988 | 52.40071 | 53.59700 | 13.38174 | 30.73831 | 1.70153 | 1.11768 | 0.05119 | 32.22656 |
| [canonical_returnnorm](../../audit/v398_method_trials/evidence/CPU_CANONICAL_RETURNNORM_1000.json) | 500 | 71.85059 | 62.77669 | 85.75847 | 8.31105 | 27.41007 | 1.49419 | 0.89587 | 0.14583 | 0.57780 |
| [canonical_silu](../../audit/v398_method_trials/evidence/CPU_CANONICAL_SILU_1000.json) | 500 | 70.14160 | 57.65788 | 93.51399 | 14.47743 | 34.72126 | 1.54752 | 1.00995 | 0.14766 | 9.64355 |
| [canonical_small_head](../../audit/v398_method_trials/evidence/CPU_CANONICAL_SMALL_HEAD_1000.json) | 500 | 71.67155 | 60.71777 | 100.00000 | 16.96592 | 51.87117 | 0.70584 | 0.46382 | 0.15183 | 27.43327 |
| [canonical_soft25](../../audit/v398_method_trials/evidence/CPU_CANONICAL_SOFT25_1000.json) | 500 | 65.24251 | 0.00000 | 0.00000 | 15.92045 | 29.47375 | 1.70532 | 1.18445 | 0.16680 | 2.02637 |
| [canonical_soft30](../../audit/v398_method_trials/evidence/CPU_CANONICAL_SOFT30_1000.json) | 500 | 69.73470 | 54.28874 | 54.39453 | 16.47224 | 29.21451 | 1.68790 | 1.14940 | 0.17155 | 0.13021 |
| [canonical_sop](../../audit/v398_method_trials/evidence/CPU_CANONICAL_SOP_1000.json) | 500 | 4.16667 | 0.00000 | 0.00000 | 3.28013 | 22.08186 | 1.51327 | 0.87697 | 0.24854 | 0.00000 |
| [canonical_split](../../audit/v398_method_trials/evidence/CPU_CANONICAL_SPLIT_1000.json) | 500 | 77.26237 | 73.25847 | 76.46484 | 12.06383 | 14.92865 | 1.93719 | 1.29347 | 0.14739 | 5.01302 |
| [canonical_tier1](../../audit/v398_method_trials/evidence/CPU_CANONICAL_TIER1_1000.json) | 400 | 23.53516 | 2.37630 | 2.37630 | 3.17344 | 11.16148 | 0.69773 | 0.40119 | 0.36005 | 0.00000 |
| [canonical_warmup200](../../audit/v398_method_trials/evidence/CPU_CANONICAL_WARMUP200_1000.json) | 400 | 68.90462 | 61.51530 | 62.64648 | 9.99295 | 27.92867 | 1.56296 | 0.92799 | 0.17577 | 25.64290 |
| [canonical_warmup500](../../audit/v398_method_trials/evidence/CPU_CANONICAL_WARMUP500_1000.json) | 250 | 68.50586 | 60.69336 | 74.55241 | 7.62303 | 24.53861 | 1.38607 | 0.88346 | 0.14861 | 0.00814 |
| [fast_baseline](../../audit/v398_method_trials/evidence/CPU_FAST_BASELINE_1000.json) | 500 | 4.03646 | 0.00000 | 0.00000 | 2.39632 | 1.00000 | 5.04601 | 2.93385 | 0.44258 | 0.00000 |
| [fast_bundle](../../audit/v398_method_trials/evidence/CPU_FAST_BUNDLE_1000.json) | 400 | 0.24414 | 0.00000 | 0.00000 | 1.88492 | 1.00000 | 3.52932 | 1.99691 | 0.44245 | 0.00000 |
| [fast_head_bound25](../../audit/v398_method_trials/evidence/CPU_FAST_HEAD_BOUND25_1000.json) | 500 | 1.75781 | 0.00000 | 0.00000 | 2.39023 | 1.00000 | 4.79108 | 2.50000 | 0.46927 | 0.00000 |
| [fast_head_row25](../../audit/v398_method_trials/evidence/CPU_FAST_HEAD_ROW25_1000.json) | 500 | 2.22168 | 0.00000 | 0.00000 | 2.40553 | 1.00000 | 4.83730 | 2.58971 | 0.45864 | 0.00000 |
| [fast_head_wd001](../../audit/v398_method_trials/evidence/CPU_FAST_HEAD_WD001_1000.json) | 500 | 4.06901 | 0.00000 | 0.00000 | 2.46701 | 1.00000 | 5.04435 | 2.92925 | 0.44979 | 0.00000 |
| [fast_head_wd01](../../audit/v398_method_trials/evidence/CPU_FAST_HEAD_WD01_1000.json) | 500 | 3.98763 | 0.00000 | 0.00000 | 2.41345 | 1.00000 | 5.03957 | 2.92220 | 0.44708 | 0.00000 |
| [fast_small_head](../../audit/v398_method_trials/evidence/CPU_FAST_SMALL_HEAD_1000.json) | 500 | 5.68034 | 0.00000 | 0.00000 | 2.10787 | 1.00000 | 4.06158 | 2.45464 | 0.36218 | 0.00000 |
| [fast_warmup200](../../audit/v398_method_trials/evidence/CPU_FAST_WARMUP200_1000.json) | 400 | 0.39062 | 0.00000 | 0.00000 | 2.05943 | 1.00000 | 4.28379 | 2.38069 | 0.49557 | 0.00000 |
| [fast_warmup500](../../audit/v398_method_trials/evidence/CPU_FAST_WARMUP500_1000.json) | 250 | 0.00000 | 0.00000 | 0.00000 | 1.57360 | 1.00000 | 3.29890 | 1.73240 | 0.56087 | 0.00000 |

Head row norm + abs bias là cận logit chỉ khi feature norm ≤1; điều kiện này có ở Fast trong phép đo, không có ở Canonical. Jacobian ở đây gồm mapping đĩa XY và RF; nó không phải toàn bộ Jacobian actor theo observation.

## Replay cố định — cuda:0, seed 44, 10000 critic updates

| Case | Actor updates | sat95 | sat99 | Peak sat99 | Max raw logit | Mean feature norm | Head norm | Max row norm + abs bias | Mean mapping Jacobian row norm | Jacobian rows <1e-6 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [canonical_baseline](../../audit/v398_method_trials/evidence/GPU_CANONICAL_BASELINE_10000.json) | 5000 | 85.28646 | 82.39746 | 82.39746 | 60.59900 | 41.93221 | 2.22681 | 1.50870 | 0.08851 | 63.71257 |
| [canonical_sop](../../audit/v398_method_trials/evidence/GPU_CANONICAL_SOP_10000.json) | 5000 | 2.98665 | 0.03255 | 0.92773 | 6.25122 | 23.49992 | 2.87130 | 1.78486 | 0.25369 | 0.00000 |
| [fast_baseline](../../audit/v398_method_trials/evidence/GPU_FAST_BASELINE_10000.json) | 5000 | 65.61687 | 51.46484 | 51.46484 | 8.04749 | 1.00000 | 15.31912 | 9.53197 | 0.21295 | 0.09766 |
| [fast_head_bound25](../../audit/v398_method_trials/evidence/GPU_FAST_HEAD_BOUND25_10000.json) | 5000 | 2.90527 | 0.00000 | 0.00000 | 2.40474 | 1.00000 | 4.79213 | 2.50000 | 0.40009 | 0.00000 |
| [fast_head_row25](../../audit/v398_method_trials/evidence/GPU_FAST_HEAD_ROW25_10000.json) | 5000 | 6.42090 | 0.00814 | 0.00814 | 2.67138 | 1.00000 | 5.00000 | 2.82822 | 0.38159 | 0.00000 |
| [fast_head_wd01](../../audit/v398_method_trials/evidence/GPU_FAST_HEAD_WD01_10000.json) | 5000 | 63.20801 | 47.24121 | 47.24121 | 7.65304 | 1.00000 | 14.66697 | 9.14854 | 0.22375 | 0.00814 |

Head row norm + abs bias là cận logit chỉ khi feature norm ≤1; điều kiện này có ở Fast trong phép đo, không có ở Canonical. Jacobian ở đây gồm mapping đĩa XY và RF; nó không phải toàn bộ Jacobian actor theo observation.

## World online — cpu, seed 44, 1000 critic updates

| Case | Actor updates | sat95 | sat99 | Return | Coverage | Energy (J) | Unsafe flag | Route entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [canonical_baseline](../../audit/v398_method_trials/evidence/CPU_ONLINE_CANONICAL_BASELINE_1000.json) | 500 | 87.5000 | 87.5000 | -27795.996 | 0.3333 | 250689.688 | 1.0000 | 0.02425 |
| [canonical_sop](../../audit/v398_method_trials/evidence/CPU_ONLINE_CANONICAL_SOP_1000.json) | 500 | 0.0000 | 0.0000 | -29182.439 | 0.1667 | 249588.406 | 1.0000 | 0.00736 |
| [fast_baseline](../../audit/v398_method_trials/evidence/CPU_ONLINE_FAST_BASELINE_1000.json) | 500 | 0.0651 | 0.0000 | -14141.988 | 0.6167 | 270890.656 | 1.0000 | 0.42940 |
| [fast_head_bound25](../../audit/v398_method_trials/evidence/CPU_ONLINE_FAST_HEAD_BOUND25_1000.json) | 500 | 0.0651 | 0.0000 | -14141.988 | 0.6167 | 270890.656 | 1.0000 | 0.42940 |

Saturation đo trên minibatch cuối của training, còn return/coverage đo trên 4 eval worlds. Một training seed, không phải bốn seed học độc lập. Unsafe flag là chỉ báo hình học, không đếm va chạm vật lý.

## World online — cuda:0, seed 44, 1000 critic updates

| Case | Actor updates | sat95 | sat99 | Return | Coverage | Energy (J) | Unsafe flag | Route entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [fast_baseline](../../audit/v398_method_trials/evidence/GPU_ONLINE_FAST_BASELINE_1000.json) | 500 | 0.7487 | 0.0000 | -6891.318 | 0.5500 | 351899.625 | 1.0000 | 0.41594 |
| [fast_baseline (lặp cùng seed)](../../audit/v398_method_trials/evidence/GPU_ONLINE_FAST_BASELINE_REPEAT_1000.json) | 500 | 8.4635 | 0.0000 | -17828.039 | 0.1833 | 257430.312 | 1.0000 | 0.42144 |
| [fast_head_bound25](../../audit/v398_method_trials/evidence/GPU_ONLINE_FAST_HEAD_BOUND25_1000.json) | 500 | 0.4883 | 0.0000 | -17998.078 | 0.3000 | 230062.891 | 1.0000 | 0.45850 |

Saturation đo trên minibatch cuối của training, còn return/coverage đo trên 4 eval worlds. Một training seed, không phải bốn seed học độc lập. Unsafe flag là chỉ báo hình học, không đếm va chạm vật lý.

