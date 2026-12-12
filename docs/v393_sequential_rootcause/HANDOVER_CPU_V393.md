# V393 handover: CPU sequential root-cause review, 24 RL pilot runs

- Original V392 baseline: `98d30ec898c51e3990d1c064af5fd40ecfd7ec94`.
- Branch: `experiment/v393-sequential-rootcause-cpu` (commit recorded upon packaging).
- Original UavNetSim pinned SHA: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, source untouched.
- Production V336 and frozen V380 configurations remain unchanged. Active Neighbor82 HELLO82 compact90 actor, MATD3 FP32, 0.025–0.1W HELLO/DATA learned. ACK defaults 0.1W fixed or opt-in 0.025–0.1W learned.
- New reward opt-in: `--reward-information-mode-v393 {zhang_oracle_v392,gcs_delivered_v393,gcs_balanced_v393}`. Default Zhang retains global CTDE team reward. GCS-delivered drops only local oracle cognitive/discovery from trainer reward; balanced uses 0.2×local +24×GCS as experimental, not optimal.
- New energy opt-in `--accel-energy-optin-v393`: CPU no-shield only, uses Zeng 2019 steady model enriched by tilted rotor + nonnegative kinetic-work term, exact CPU/Warp parity tests, distinct kernel to preserve original ABI and conservative full-step reserve. Default OFF.
- `mac_retries` = ACK timeouts, including terminal failed ACK. `mac_actual_retransmit_starts_v393` = actual subsequent DATA frame starts in RF. Do not conflate.
- `matured_valid_pdr_percent_v393` = PDR only over valid completed TTL-matured cohort; null when absent, not 200-step cutoff ratio.
- Legacy moving flight endurance report corrected to use physical `flight_physical_j` separately from FP32 rounding `battery_rounding_j`.
- CPU tests: full 1322 PASS / 74 SKIP / 20 historical SHA exclusions, legacy 272 PASS / 65 SKIP; see report and evidence directory. Entire 24-run paired pilot data saved in CSV/JSON.
- Remaining: source/Warp all MAC event schedule proof, legacy reward farming, GPU parity, 20k-episode convergence, mature PDR. Never claim those are complete.
- Reports: `REPORT_V393_ROOTCAUSE_FIXES_AND_CPU_EXPERIMENTS.md`, `V393_24_RUNS_AGGREGATE.csv`, `V393_24_RUNS_ALL_SEEDS.csv`, per-run JSONs.
- Example commands (run from repo and set PYTHONPATH to repo + repo/research/zhang_xue/src):

```
CUDA_VISIBLE_DEVICES='' python scripts/gpu/train_one_hop_power_v365.py --envs 8 --steps 200 --seed 44 --batch 64 --replay-capacity 4096 --learning-starts-transitions 128 --updates-per-step 1 --neighbor82-v377 --hello-frame-bytes 82 --actor-obs-mode compact90 --power-mode learned_both --max-learned-power-w 0.1 --ack-power-mode fixed --reward-information-mode-v393 zhang_oracle_v392 --output /tmp/v393_fixed.json
CUDA_VISIBLE_DEVICES='' python scripts/gpu/train_one_hop_power_v365.py --envs 8 --steps 200 --seed 44 --batch 64 --replay-capacity 4096 --learning-starts-transitions 128 --updates-per-step 1 --neighbor82-v377 --hello-frame-bytes 82 --actor-obs-mode compact90 --power-mode learned_both --max-learned-power-w 0.1 --ack-power-mode learned --reward-information-mode-v393 gcs_delivered_v393 --accel-energy-optin-v393 --output /tmp/v393_learned_gcs_accel.json
```
