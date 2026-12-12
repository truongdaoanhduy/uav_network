# V271 — GPU trial: rooftop + shadowing + multipath + existing MAC SINR

Ngày 2026-12-05. Branch `experiment/v271-sinr-shadow-multipath-gpu-ablation-20261205`.
**Chỉ chạy thử research.** Không sửa source production PHY/ML, không sửa V267 frozen YAML, không chạy full training MATD3/MASAC, không push GitHub.

## 1. Paper gốc và phạm vi công thức

Lim, R.Y.H., Lim, J.M.-Y., Lan, B.L., Ho, P.W.C., Ho, N.S., Ooi, T.W.M. (2024), **UAV swarm communication reliability based on a comprehensive SINR model**, *Vehicular Communications* 47, article 100781, DOI https://doi.org/10.1016/j.vehcom.2024.100781 . Publisher landing page: https://www.sciencedirect.com/science/article/pii/S2214209624000561 ; university verified abstract: https://research.monash.edu/en/publications/uav-swarm-communication-reliability-based-on-a-comprehensive-sinr/ .

Paper's verified abstract describes SINR of UAV–UAV / UAV–GCS swarm, considers path loss, shadowing, multipath, LoS probability, physical environment, interference and derives **lognormal / generalized beta prime** approximations to reliability; results mention representative swarm heights **60–300m**, up to32 UAVs, and limited accuracy distance regimes. **Our flight at50m is outside that stated height range.** Full derivation and exact calibrated coefficients of the journal article were **not accessible in the retrieved source**, hence no claim to implement their closed-form reliability approximation or exact paper parameters. The V271 code tests the **modeling ideas** using independently declared, illustrative coefficients. The original paper is a motivation, not an identity claim.

## 2. What changes and what DOES NOT

Retain 3D 20 rectangular buildings at **110m roof**, 6 UAV at **50m**, 1000×1000m, static 40 targets, 7 node-based circular radio blackout regions, DS provenance-aware `sum`, 0.1W transmit, 2.4GHz, 22MHz nominal IEEE802.11b noise4.389577e-13W, 6dB receiver threshold and −82dBm CCA, routing and MAC event model.

Original 3D rooftop channel gain (G^{(0)}_{ij}), including dominant-edge diffraction, is computed **unchanged** by the existing Warp production kernel. An isolated subclass multiplies by:

\[
G_{ij}=G^{(0)}_{ij}\,10^{X_{ij}/10}|h_{ij}|^2,
\quad X_{ij}\sim \mathcal N(0,\sigma_{ij}^2).
\]

- **Shadow**: sigma_LOS=2dB; sigma_NLOS=6dB; same random draw for both directions; fixed per undirected link identity across the episode (not yet spatially correlated). Zero-mean **in dB**, so mean gain in linear domain can increase.
- **Fast multipath**: LOS Rician K=10 **linear=10dB**, NLOS K=0 (Rayleigh). Normalize scatter so (E[|h|^2]=1); each link draws independent symmetric real/imag standard normals once per **one-second PHY refresh**, held constant during the 1s MAC micro-event window. No RF sub-second coherence is represented.
- **LOS vs NLOS classification**: code uses deterministic geometry-aware rooftop extra loss >3dB as a proxy for obstructed link. The 3dB cutoff and K/sigma values are **V271 sensitivity assumptions, not source-calibrated parameters**.
- **Preserve exact zeros**: blackout endpoint, dead radio, diagonal, any previously zero gain. Preserve symmetric gains for both link directions, including fading.
- **Do not add separate interference term**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py` (`_sum_interf_v67`,`_start_v67`) and `events_v67.py` already compute (\mathrm{SINR}=P_t G_{ij}/(N+\sum_{k\ne i}P_t G_{kj})\) at actual overlapping MAC frames, with CSMA/CA CCA, DIFS, retransmissions and delivery threshold6dB. Applying the stochastic gain once makes both desired and interfering signals experience the same channel law, without double-counting interference.

The source modules and training configurations are unchanged; the experimental runtime patch is enabled only by running one of the scripts below. `base` uses the original class unmodified. **Initialization caveat:** the original V267 reset performs a 0.6s HELLO MAC warm-up before the experimental subclass attaches fading; this bootstrap phase therefore uses the identical deterministic rooftop gain for all four variants. Stochastic gain is active from the first mission tick onward. This is a matched-start-state sensitivity test, not a channel-model implementation for all initialization events.

## 3. Paired GPU experiment, V267 actual mission

Device **Vast NVIDIA RTX3060 12GB**, Warp1.18.0; same scene/seed, oracle route generation (`scripts/audits/v268_oracle_route_gpu.py`). **16 environments × seed44 and seed45 = 32 maps/condition.** Four modes × two controller routes (`no_return` and `return_home`) = **16 complete CUDA trials**, all 600 steps. Route is A* planned with **ground-truth target coordinates**, not an RL policy. No changes to source; no errors `failed`, `geometry`, `overflow` in any final snapshot.

| Trajectory | PHY mode | Mean targets CAMERA sensed /40 | Mean targets GCS confirmed /40 | Full40 GCS maps |
|---|---|---:|---:|---:|
| No return,600s | Rooftop baseline | 39.9062 | **24.9688** | 0/32 |
| No return,600s | + shadow | 39.9062 | **25.0000** | 0/32 |
| No return,600s | + multipath | 39.9062 | **25.0000** | 0/32 |
| No return,600s | **Full shadow+Rician/Rayleigh** | 39.9062 | **24.9062** | 0/32 |
| Return near GCS,600s | Rooftop baseline | 39.9062 | **39.9062** | 29/32 |
| Return near GCS,600s | + shadow | 39.9062 | **39.9062** | 29/32 |
| Return near GCS,600s | + multipath | 39.9062 | **39.9062** | 29/32 |
| Return near GCS,600s | **Full** | 39.9062 | **39.9062** | 29/32 |

The difference base→full with no-return is **−0.0625 target/map** on 32 samples, not robust evidence of an improvement/degradation. Both phase-2 learning algorithms remain untrained on this ablation.

## 4. PHY link-level and interference stress checks

`v271_sinr_link_snapshot.py`: 512 random scenes/seed44 +512/seed45 = **1024 worlds**; same legal UAV placements and random building/target/blackout scene across variants (hash parity). Ideal link-SNR fraction at threshold 6dB for all pairs:

| Mode | A2A ideal 6dB | UAV–GCS ideal 6dB | Two simultaneous UAV TX→GCS SINR≥6dB |
|---|---:|---:|---:|
| Base | 9.89% | 22.18% | 19.34% |
| Shadow | 9.89% | 22.18% | 19.43% |
| Multipath | 9.89% | 22.18% | 18.95% |
| Full | 9.90% | 22.18% | 19.04% |

The **two-transmitter co-channel** case is a counterfactual simultaneous-transmit stress-test (wanted UAV0, interferer UAV1, GCS receiving). It **does not reproduce DCF contention** and is **not PDR**. Actual DCF behavior is measured in the separate PDR test below.

Without stochastic gain, 30.91% of UAV–GCS and 52.58% of A2A randomly sampled pairs are strictly zero due mainly to endpoint blackout. **Full model perturbed >1dB for ~86% of nonzero links**, with change quantiles approx −15.2 to +9.4dB (5–95th percentile). Therefore identical 6dB threshold fractions do NOT mean the stochastic kernel failed: distance/roof loss often put links far below or above threshold, so additional noise rarely flips binary link eligibility. All zero masks and reciprocity verified unchanged.

## 5. Actual 802.11 MAC cohort PDR, no-return, 32 worlds

`v271_pdr_mac_oracle.py` sets `network.dims.enable_pdr_audit=1` and measures **valid first-received GCS-destined DATA packets / DATA offers** for seed44 and45, E16, steps600. It uses actual hidden-terminal interference, carrier sense and retransmissions; no extra interferer injection. **All 32 worlds valid PDR cohorts** (invalid=0).

| MAC cohort | Rooftop baseline | Full stochastic |
|---|---:|---:|
| Offered DATA | 28,174 | 28,146 |
| Received DATA | 27,798 | 27,754 |
| **Conditional DATA PDR** | **98.66544%** | **98.60726%** |
| MAC retry events | 19,944 | 19,904 |
| MAC drops | 354 | 360 |
| GCS targets confirmed (no return) | 24.9688/40 | 24.9062/40 |

**Critical interpretation**: PDR is **conditional on offered DATA packets**, not an all-target search/delivery rate. Unreachable evidence buffered with no valid route is not captured in this PDR denominator. Thus `PDR≈98.6%` can coexist with `GCS target delivery≈25/40`. To assess actual mission success, use both PDR **and** GCS-confirmed, no-route exposure/AoI, and required return/relay behavior. This study has not benchmarked full latency distributions for the stochastic variant.

## 6. Runtime overhead, 1024 env, RTX3060

50 timed updates after five warmup, fixed map, synchronizing CUDA, CPU NumPy and transfer included for V271 stochastic trial:

| PHY update | median per call | Relative baseline |
|---|---:|---:|
| Base | 0.125ms | 1.00× |
| Shadow only | 0.131ms | ~1.05× |
| Multipath only | 1.188ms | ~9.5× |
| **Full** | **1.190ms** | **~9.5×** |

**This is just `_update_phy`, not wall-clock training or full environment-step throughput.** The 9.5× overhead is chiefly the Python/NumPy random-generation + GPU upload path in this research prototype; a production version should generate deterministic FP32 random factors **on GPU**, ideally with appropriate spatial coherence, before deciding a full20k training configuration.

## 7. Verification and recommendation

- Unit tests: `tests/test_v271_sinr_shadow_multipath.py`, `tests/test_v271_sinr_summary.py`: Rician normalization to mean unit power, reproducible symmetric random links, zero-mask/scene invariants, interference cannot improve SINR, paired seed/route and rejection of corrupted trial results.
- Cross-device numerical parity: 64 worlds for kernel multiplier: **CPU vs CUDA maximum relative difference 3.70624e-7**, symmetry absolute error0, zero links unchanged, positive links2176; `V271_GAIN_PARITY_PASS`.
- All 16 paired CUDA rollout trials passed; 4 additional 600-step PDR trials passed. Dataset and raw console logs `outputs/v271_sinr_trial/` on Sandbox; **raw evidence not committed to Git**.
- `git diff` confirms no edits in `research/zhang_xue/src`, no YAML drift and no MATD3/MASAC updates.

**Recommendation:** keep V267/V270 **rooftop + existing MAC SINR** as canonical full-training model for now. Treat new **shadowing+Rician/Rayleigh** as a separate robustness/sensitivity ablation. It is research-motivated but **not a calibrated reproduction of Lim2024**; there is no demonstrated target-delivery improvement in these oracle trials, while the provisional multipath implementation is expensive. If genuinely using it in a paper baseline, first calibrate sigma/K and coherence to environment and optimize stochastic sampling on GPU, then rerun paired multi-seed trained-policy evaluation. Do not add a second interference term. This conclusion does not mean shadowing/fading are irrelevant in general.

## 8. Reproduction examples

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
PY=/workspace/uav_v265_audit_venv/bin/python  # on Vast; use installed project interpreter elsewhere

# 1024 paired random maps, 4 variants, ideal SNR + two-TX SINR stress
$PY scripts/audits/v271_sinr_link_snapshot.py --envs 512 --seeds 44 45 --device cuda:0 --output outputs/v271_sinr_trial/snapshot_1024_worlds_4_modes.json

# 16 CUDA oracle trials: four PHY × two seeds × two route policies
for seed in 44 45; do
  for route in no_return return_home; do
    for mode in base shadow multipath full; do
      if [ "$route" = return_home ];then flags='--return-home';else flags='';fi
      $PY scripts/audits/v271_sinr_shadow_multipath_gpu.py --mode "$mode" --seed "$seed" --envs 16 --steps 600 --device cuda:0 $flags --output "outputs/v271_sinr_trial/${mode}_${route}_s${seed}_e16_t600.json"
    done
  done
done
$PY scripts/audits/v271_sinr_summary.py --folder outputs/v271_sinr_trial --output outputs/v271_sinr_trial/paired_aggregate_16_runs.json

# Actual MAC cohort PDR without return (base/full, two seeds)
for seed in 44 45;do for mode in base full;do
  $PY scripts/audits/v271_pdr_mac_oracle.py --mode "$mode" --seed "$seed" --envs 16 --steps 600 --device cuda:0 --output "outputs/v271_sinr_trial/pdr_${mode}_no_return_s${seed}_e16_t600.json"
done;done

$PY scripts/audits/v271_kernel_parity.py --envs 64
$PY scripts/audits/v271_phy_runtime_bench.py --envs 1024 --n 50 --device cuda:0 --output outputs/v271_sinr_trial/phy_update_bench_E1024.json
```

To reproduce from a **fresh** output directory, use another empty directory or remove only test trial outputs intentionally; the oracle refuses to overwrite existing JSON results. No production parameters are touched by these commands.
