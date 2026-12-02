# V216 — All true GPU paired Val100 input normalization findings

**Training is 1 seed44; evaluation is same 100 V157 held-out worlds seed144044.**
FP32 all, E1024 B2048 U4, actor/critic LR3e-4, MATD3 delay2, V157 original physics/reward, canonical vanilla algorithms byte identical.

## Model input shape and range are not sufficient to claim task success

| Input mode | T200 actor saturation | T1000 actor saturation | T1000 mean abs z | T24 raw/model L2 |
|---|---:|---:|---:|---:|
| raw | 100.000% | 100.000% | 9.0592 | 14.6363 |
| semantic_minmax | 100.000% | 100.000% | 9.6668 | 20.3715 |
| semantic_centered | 100.000% | 91.667% | 5.0694 | 4.1313 |

## Held-out Val100 checkpoint scorecard (100 worlds, original reward)

| Checkpoint | Return mean | Delivery % | Coverage % | Discovery % |
|---|---:|---:|---:|---:|
| matd3_raw_T200 | -159.7374 | 32.733 | 38.250 | 32.733 |
| matd3_centered_T200 | -151.1173 | 33.133 | 40.177 | 33.133 |
| matd3_minmax_T200 | -190.4945 | 28.933 | 31.750 | 28.933 |
| matd3_raw_T1000 | -159.8222 | 32.733 | 38.250 | 32.733 |
| matd3_centered_T1000 | -186.3848 | 28.800 | 34.322 | 28.800 |
| matd3_minmax_T1000 | -190.4945 | 28.933 | 31.750 | 28.933 |
| masac_raw_T200 | 54.5364 | 18.867 | 19.275 | 18.867 |
| masac_centered_T200 | 35.5173 | 17.600 | 18.662 | 18.200 |

## Matched per-world changes relative to ORIGINAL raw policy

| Comparison | Paired ΔReturn mean | ~95% t CI (world-level) | ΔDelivery (pp) | ΔCoverage (pp) |
|---|---:|---|---:|---:|
| matd3_centered_T200 vs matd3_raw_T200 | +8.6201 | [-1.6132, +18.8534] | +0.400 | +1.927 |
| matd3_minmax_T200 vs matd3_raw_T200 | -30.7571 | [-42.9904, -18.5238] | -3.800 | -6.500 |
| matd3_centered_T1000 vs matd3_raw_T1000 | -26.5626 | [-42.1854, -10.9398] | -3.933 | -3.928 |
| matd3_minmax_T1000 vs matd3_raw_T1000 | -30.6723 | [-42.8723, -18.4723] | -3.800 | -6.500 |
| masac_centered_T200 vs masac_raw_T200 | -19.0192 | [-33.6354, -4.4029] | -1.267 | -0.613 |

## Interpretation and required caution

- semantic_centered is an observation interface ablation, NOT original frozen V157 representation; original MATD3/MASAC source is unchanged.
- semantic_minmax can increase L2 due to 0→-1 on many sparse/no-evidence map cells even though all values fit [-1,1].
- T200/T1000 saturation reported on fixed beginning-of-episode V157 worlds; an additional live replay minibatch gradient measurement is distinct, included in logs.
- The paired world 95% intervals capture uncertainty across the SAME 100 validation worlds under ONE training seed. Not confidence across independent training seeds, not proof for 20k episodes.
- Physics, network, safety shield and original V157 reward unchanged; no additional actor loss, LayerNorm or grad clipping.
- Source references: Gymnasium RescaleObservation and NormalizeObservation, IsaacLab observation term scale/clip, RSL-RL normalization config. No claim framework requires all observations in [-1,1].
