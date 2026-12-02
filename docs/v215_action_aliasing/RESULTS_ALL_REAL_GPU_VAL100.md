# V215 — Real paired Val100 and completed 1024-episode learning trials

**This document is generated from the original GPU validation JSON, not hand-estimated.**
All numbers are means over the same 100 seed144044 heldout V157 worlds. For
penalty-trained policies, the reward penalty is disabled DURING validation
so Return uses the original V157 task objective. Nonlegacy decoders remain
enabled during their own validation; changing decoder changes the MDP.

## A. Original task scorecard

| Checkpoint / action decoder | Return mean | GCS Delivery (%) | Team Coverage (%) | Local Discovery (%) | GCS delivered Coverage (%) |
|---|---:|---:|---:|---:|---:|
| control_matd3_t1000 | -159.8222 | 32.7333 | 38.2500 | 32.7333 | 38.2500 |
| penalty_trained_matd3_t1000 | -168.1185 | 31.1333 | 36.7500 | 31.1333 | 36.7500 |
| elliptical_matd3_t1000 | -168.1185 | 31.1333 | 36.7500 | 31.1333 | 36.7500 |
| control_matd3_t200 | -159.7374 | 32.7333 | 38.2500 | 32.7333 | 38.2500 |
| elliptical_matd3_t200 | -167.8294 | 31.2000 | 36.7500 | 31.2000 | 36.7500 |
| gauge_matd3_t200 | -188.7834 | 28.8000 | 33.7500 | 28.8000 | 33.7500 |
| penalty_trained_matd3_t200 | -168.1058 | 31.1333 | 36.7500 | 31.1333 | 36.7500 |
| control_masac_t200 | 54.5364 | 18.8667 | 19.2750 | 18.8667 | 19.2750 |
| elliptical_masac_t200 | 86.8809 | 21.4000 | 20.8050 | 21.4000 | 20.8050 |

## B. Same heldout world paired differences (single training seed)

*95% approximate paired t-interval on world-level matched differences; it is
NOT confidence across independent training seeds. Comparator must match
algorithm and training vector-step budget.*

| Comparison | Paired delta mean Return | Approximate 95% CI | Delta Discovery | Delta Delivery | Delta Coverage |
|---|---:|---|---:|---:|---:|
| penalty_trained_matd3_t1000__vs__control_matd3_t1000 | -8.2962 | [-12.0364, -4.5561] | -1.6000 | -1.6000 | -1.5000 |
| elliptical_matd3_t1000__vs__control_matd3_t1000 | -8.2962 | [-12.0364, -4.5561] | -1.6000 | -1.6000 | -1.5000 |
| elliptical_matd3_t200__vs__control_matd3_t200 | -8.0920 | [-26.3615, +10.1775] | -1.5333 | -1.5333 | -1.5000 |
| gauge_matd3_t200__vs__control_matd3_t200 | -29.0460 | [-37.3432, -20.7487] | -3.9333 | -3.9333 | -4.5000 |
| penalty_trained_matd3_t200__vs__control_matd3_t200 | -8.3684 | [-12.1288, -4.6080] | -1.6000 | -1.6000 | -1.5000 |
| elliptical_masac_t200__vs__control_masac_t200 | +32.3445 | [+15.9288, +48.7602] | +2.5333 | +2.5333 | +1.5300 |

## C. Learning endpoint (T1000) on identical MATD3 update budget

| Mode | Completed episodes | Updates | Saturation at T1000 (abs(tanh)>0.99) | Mean abs raw actor logit |
|---|---:|---:|---:|---:|
| control_matd3_1000 | 1024 | 3492 | 100.00% | 9.05916 |
| penalty_l2_matd3_1000 | 1024 | 3492 | 100.00% | 8.98478 |
| elliptical_matd3_1000 | 1024 | 3492 | 100.00% | 9.27479 |

## D. Decision with evidence levels

- Vanilla MATD3 T1000 is still 100% saturated. It remains ORIGINAL algorithm and
  ORIGINAL task baseline, not a success at preventing saturation.
- Elliptical decoder and linear residual-penalty w=.10 do not improve tanh and
  do not beat legacy MATD3 on matched T1000 Return / Delivery / Coverage.
- Gauge decoder is worse at matched T200 validation; no reason to promote.
- MASAC original has no early tanh saturation at T200, but its task Delivery/
  Coverage may be worse despite higher reward; do not select by return alone.
- Shirley concentric physical mapping is benchmarked, CPU/Warp parity is
  verified, but NO training/Val100 was performed for that mode; its performance
  remains unknown.
- Full baseline learner and V157 YAML source SHA unchanged. Only MDP
  environment ablation code in this branch, behind explicit env flags.
- Number of training seeds: 1. No full 20,000 train-episode run or heldout
  Test1000. Results should not be generalized to every training seed.
- Root cause is NOT simply raw observation values outside [-1,1]. Evidence
  supports state/action aliasing through disk projection and the acceleration
  cap, critic Q1 outward action-gradient, tanh Jacobian collapse. Adam scaling,
  reward profile and critic state normalization are plausible upstream factors
  not individually causally isolated by this ablation.
