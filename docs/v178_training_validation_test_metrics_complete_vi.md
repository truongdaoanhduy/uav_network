# V178 — Full Train / Val100 / Test1000 Metrics and Episodic Reward

## Frozen experiment unchanged
- 6 UAV, 15 targets, 1km x 1km, 20x20 DS grid, fixed altitude 50m.
- V157 H1000, canonical MATD3/MASAC, two XY actions, E1024/B2048/U4, CPU replay R500k.
- No edits to the six frozen scenario/learner files, MAC/PHY, reward, action, safety shield or optimizer.
- Training budget 20,000 completed episodes, logging 100 vector steps, actor-only snapshots at vector step 0,100,200,...,final.
- Train then paired Val100 on all actor checkpoints; only validation selects best; separate Test1000 performed once.

## Is evaluation reward Episodic Reward?
YES: mean episodic reward is the mean over episodes of the SUM of environmental step rewards.
R_e = sum_{t=1..T_e} r_env(e,t).
Validation return mean = sum_e R_e / 100 on the Val100 seed bank.
Test return mean = sum_e R_e / 1000 on the held-out Test1000 seed bank.
Training episode return mean = mean sum R_e of newly completed training episodes per logging window.

Do NOT confuse them with train/step_environment_reward_mean (one-step average)
or train/step_training_reward_mean (possibly replay/penalty-shaped reward).
Validation and test return also report IQM, std and median of episode returns.

## Training panel (time/true_transitions X-axis)
Group Mission (completed episode window, no artificial zero while none complete):
- train/episode_return_mean: higher episodic reward
- train/episode_length_mean: shorter ONLY if mission success comparable
- train/delivery_pct_mean: GCS confirmed true targets / 15 x100 (NOT network DATA PDR)
- train/coverage_pct_mean, train/team_coverage_legal_pct_mean
- train/gcs_delivered_coverage_pct_mean, train/gcs_delivered_coverage_legal_pct_mean
- train/full15_success_rate: fraction episodes all 15 targets confirmed at GCS, 0 to 1
- train/false_confirmed_cells_mean: lower
- train/safety_failed_rate: fraction episodes with safety failure, 0 to 1
- train/battery_end_pct_mean: average six UAV batteries at episode completion
NEW V178:
- train/local_targets_found_mean: number correct UNIQUE target cells confirmed on any UAV map (0..15)
- train/local_target_discovery_pct_mean: previous count /15 x100 (0..100)
- train/ds_uav_ignorance_legal_mean: mean DS m(Theta) over 6 UAV maps and legal cells (0..1)
- train/ds_gcs_ignorance_legal_mean: mean DS m(Theta) over GCS map and legal cells (0..1)

Group Optimizer: optimizer/* loss and alpha for MASAC, learning_rate as available.
Group Diagnostics: safety/shield_intervention_mean, termination/*, safety/*, reward_trace/*.
Group Progress: time/vector_step, time/true_transitions, time/train_episodes.
Group Resources: resources/gpu_i/* for ALL GPUs, resources/process/* and resources/host/*.
All-GPU VRAM peaks and process/host RAM peaks are MAX in W&B Run Summary.

## Validation (100 held-out worlds per actor snapshot, deterministic)
Each metric m below is saved as validation/m/{mean,iqm,std,median}.
The SAME metrics and statistics are emitted as test/m/{mean,iqm,std,median}
only ONCE for best-validation model on 1000 HELD-OUT test episodes.

Fifteen metrics:
1 return — episodic reward summed over full episode
2 gcs_delivery_pct — correct GCS-confirmed targets /15 x100
3 team_coverage_pct — all-cell coverage (400 cells)
4 team_coverage_legal_pct — legal-cell coverage
5 gcs_delivered_coverage_pct — GCS-received all-cell coverage
6 gcs_delivered_coverage_legal_pct — GCS-received legal-cell coverage
7 full15_success — all 15 GCS-confirmed success, fraction 0..1
8 false_confirmed_cells — count wrong confirmed cells
9 safety_failed — safety-failed fraction 0..1
10 battery_pct — mean battery at episode end, percent
11 length — number of simulation steps
12 local_targets_found — unique correct confirmed target cells at any UAV
13 local_target_discovery_pct — local targets /15 x100
14 ds_uav_ignorance_legal_mean — mean DS mass of unknown over 6 UAV maps and valid cells
15 ds_gcs_ignorance_legal_mean — GCS map mean unknown mass over valid cells

Example: validation/return/mean IS Mean Episodic Reward from paper Zhang and Xue.
Example: validation/local_targets_found/mean IS Mean Number of Targets Found.
Example: validation/ds_uav_ignorance_legal_mean/mean IS DS Uncertainty (team UAV receiver maps),
while validation/ds_gcs_ignorance_legal_mean/mean is uncertainty of GCS map.
Test outputs ONE finalized set of scalars, not a 100-checkpoint learning curve.

## Local discovery and DS definitions — exact instrumented measurement
Warp has for each of 7 receivers (6 UAV + GCS), 6 sensing origins, 400 cells:
ledger_pos, ledger_neg, ledger_gen. The read-only V178 GPU monitor calls
the existing FROZEN _fuse_uq88_v79 DS reconstruction with scenario weights,
age and evidence count. Runs only on steps with at least one completed episode
and before auto_reset_gpu, not on every step. No extra RL action or reward.

A unique target counts as local found iff:
truth of cell = present AND at least one UAV DS receiver has
mass(present) >= scenario.confirm_th AND mass(unknown) <= scenario.ds_uncertainty_ceiling.
Knowledge can come from a peer; metric is currently CONFIRMED at any UAV, not
first raw sensor hit, nor the historical ever-found count.

Mean UAV ignorance = sum_{u=0..5,c in legal} mass_u,c(unknown) / (6*#legal).
Mean GCS ignorance = sum_{c in legal} mass_GCS,c(unknown) / #legal.
Values in [0,1]. Lower means less ignorance, not guaranteed higher correctness
(compare together with false_confirmed_cells). DS ignorance is NOT Shannon entropy.
An independent CPU reference and GPU Warp on actual network buffers are checked
for parity, count cardinality and read-only immutability.

## Model size (STATIC W&B summary)
MATD3: actor 208,130 parameters per UAV; actors 1,248,780;
online critics 11,025,420; trainable total 12,274,200;
target networks 12,274,200; all loaded model 24,548,400.
MASAC: actor 208,644 parameters per UAV; actors 1,251,864;
online critics 11,025,420; entropy 6; trainable 12,277,290;
target networks 11,025,420; all loaded model 23,302,710.
No replay buffers or Adam optimizer states included.

## Matching the two source papers
Zhang et al., IEEE Transactions on Intelligent Vehicles 2024:
https://doi.org/10.1109/TIV.2024.3352581
Figure 10: mean episodic reward; mean targets found; DS uncertainty; collisions.
V178 implements first three; physical collision-event count is not implemented
(separate from safety failure or shield intervention).

Xue et al., Electronics 2026:
https://doi.org/10.3390/electronics15091875
Section 5.2.2: average episode reward; success rate; episode length; targets found.
V178 implements four analogous outcomes, but success definitions differ:
Xue success = at least D targets verified; V178 full15 success = ALL 15 received at GCS.
DO NOT compare absolute reward, success %, or episode length across mismatched scenarios.

## What is NOT measured yet
True packet DATA PDR, E2E delay P50/P95, network connected-time %, routing hop count,
AoI of source observations, physical collision-event COUNT, and first-time raw detection.
No fake values under those keys. For a Q1 networking paper, these require separate
fully auditable instrumentation with immutable scenario/reward and paired experiments.
