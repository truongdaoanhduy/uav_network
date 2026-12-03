# V243 GPU MATD3: Compare FINAL LayerNorm vs RMSNorm vs BatchNorm
All models: Linear 553->256, BatchNorm, ReLU, Linear 256->256, BatchNorm, ReLU, selected final norm, Linear 256->2, tanh. NO residual blocks.
One Vast RTX3060Ti 8GiB. Source commit 17091b72c8908b33531d981f3edd65820c1a65fc. Seed 44 training, seed100044 deterministic paired Val100, FP32, E256, batch2048, U4, replay R65536, uniform warmup 32768; MATD3 independent 6 UAVs and unchanged original Critics, original frozen V157 scenario.

## Short pilot T240: saturation on genuine replay mini-batch at update 448
| Final norm | Saturation >0.99 | Mean abs pre-tanh | Mean tanh derivative |
|---|---:|---:|---:|
| LayerNorm | 26.56% | 2.217 | 0.261379 |
| RMSNorm | 76.17% | 3.614 | 0.038712 |
| BatchNorm | 65.10% | 2.985 | 0.057451 |

## T1000: completed 256 TRAINING episodes per mode (NOT validation)
| Final norm | Return | Delivery % | Coverage % | Shield cost |
|---|---:|---:|---:|---:|
| LayerNorm | 280.796 | 82.090 | 84.887 | 0.53738 |
| RMSNorm | -80.729 | 38.802 | 39.462 | 0.66581 |
| BatchNorm | 113.916 | 63.622 | 64.817 | 0.66924 |

## Paired held-out Val100 seed100044 (100 deterministic complete episodes per checkpoint)
| Final norm | Step | Return | Delivery % | Coverage % | Discovery % | Saturation % on 64 initial V157 observations |
|---|---:|---:|---:|---:|---:|---:|
| LayerNorm | 0 | -141.445 | 31.53 | 32.50 | 31.60 | 0.00 |
| LayerNorm | 1000 | -180.827 | 29.47 | 33.86 | 29.53 | 91.67 |
| RMSNorm | 0 | -176.447 | 30.33 | 32.96 | 30.33 | 0.00 |
| RMSNorm | 1000 | -153.566 | 33.13 | 39.51 | 33.13 | 83.33 |
| BatchNorm | 0 | 24.381 | 20.33 | 20.78 | 20.33 | 0.00 |
| BatchNorm | 1000 | -126.085 | 37.47 | 43.01 | 37.47 | 100.00 |

**Best trained by canonical validation rank:** BatchNorm at step 1000.
**Best among initial and trained snapshots:** BatchNorm at step 1000.

One seed, a short 256-episode training pilot, not full Train20k. Test1000 never used. T240 saturation samples and T1000 initial-world probes come from DIFFERENT observation distributions. Critic, scenario and vanilla source not modified. Running statistics of online Actors are copied to target Actors at Polyak updates; action collection uses eval-mode BatchNorm. No residual blocks were added.
