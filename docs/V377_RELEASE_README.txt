V377 RELEASE — NEIGHBOR82 (NO DSDV DV) + MATD3 RF PMAX Q1 ABLATION
=================================================================
Created 2026-12-10 from V376 commit 6f2caf86.
Branch experiment/v377-neighbor82-rf-ablation-20261210

User requested:
  - replace V376 110B DSDV HELLO with 82B direct-neighbor HELLO
  - remove DSDV distance-vector advertisements/multihop route selection,
    retain MAC/PHY and ACK, Actor learns immediate UAV/GCS next-hop
  - seek Q1 papers with joint routing/power/trajectory actions
  - compare multiple max TX powers using actual Warp/CPU simulation
  - recommend main experiment Pmax with reasons.

Implemented 82B simulated HELLO:
  58B PHY/MAC/IP + 4B control(type1, ID1, seq2) +20B (x,y,vx,vy,t)
  328us @ 2Mbps compared with DSDV110 440us.
  Python codec validates 24B payload; Warp uses SoA and 82B modeled
  airtime, not literal on-air byte serialization.
  No DV packet snapshot/neighbor multi-hop route construction.
  Only direct successful HELLO events create/refresh neighbor.
  HELLO duplicate/old packets rejected, sequence wrap handled.
  Existing source-compatible MAC still uses route_hop fields
  for direct one-hop TX and reverse ACK; NOT a fully rewritten MAC.

Actual matched UAV trajectories:
  4 seeds 44/55/66/77, 160 steps each, 6 UAVs.
  HELLO/DATA/ACK/GCS HELLO all fixed at tested RF25/50/75/100/200/500mW.
  Neighbor82 RF 75mW and100mW GCS received 2894 and2892 in the
  adaptive peer fallback condition. 500mW got 2832 despite more
  peer delivered (589). Don't treat minor differences as significance.

Actual MATD3 learned Pmax:
  4 seeds x4 env x40 steps per cap 50/75/100/200/500mW.
  Actor obs90D, action12 (XY2,P_HELLO,P_DATA,recipient logits8).
  ACK and GCS HELLO fixed100mW.
  All had 152 gradient calls each across seeds, zero MAC overflow.
  Learned Pmax500mW reduced retries but had highest radio energy
  and did not prove GCS unique information superiority.
  SHORT PILOT, NOT 20K CONVERGENCE.

PHY/MAC stress:
  20 independent seeds, two queued DATA per trial 40 offered,
  fixed PHY gain 10ms cutoff, powers25..500mW.
  NLoS100m/120m: 0/40 by10ms at <=200mW,
  37/40 and36/40 by10ms at500mW; can justify stress ablation.

Q1 paper directly comparable:
  Li et al, Reinforcement Learning Based Energy-Efficient Fast
  Routing for FANETs, IEEE Transactions on Communications, 2024.
  Simulation max transmit power 100mW, 0/25/50/75/100mW levels.
  Paper does not train P_HELLO and P_DATA separately.
  Author PDF:
  https://yongjinliu.github.io/files/2024_Reinforcement_Learning_based_Energy-Efficient_Fast_Routing_for_FANETs.pdf
  Detailed review of 4 closely related Q1 papers is in
  docs/v377_neighbor82_q1_rf_power_full_report.md.

RECOMMENDED:
  MAIN: Pmin=0.025W, Pmax=0.1W, ACK/GCS HELLO 0.1W.
  RF500mW remains a scientific ablation for NLoS edge cases.
  Do not declare optimal before held-out full MATD3 training.

VERIFICATION:
  232 PASS, 7 SKIP wide regression CPU.
  23 PASS V377-specific, incl 82B codec, direct neighbor without 2-hop,
  trigger-free, stale/duplicate sequence and wrap, HELLO airtime,
  real MATD3 training/PHY/ACK.
  Legacy V376 DSDV110 baseline numerically identical across
  256 values under same seed, action and settings.
  100x SOLO critical network 4 selected gates PASS.
  Self review only; no independent researcher/subagent.

TO REPRODUCE:
  cd /home/aduy/Downloads/UAV_NETWORK_V377_NEIGHBOR82_POWER_ABLATION_20261210
  P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python

  $P scripts/gpu/train_one_hop_power_v365.py --envs 4 --steps 40 --batch 8 --learning-starts 2 --hello-frame-bytes 82 --neighbor82-v377 --actor-obs-mode compact90 --power-mode learned_both --max-learned-power-w 0.1 --ack-power-w 0.1 --gcs-hello-power-w 0.1 --output /tmp/v377_learner_example.json

  $P scripts/gpu/compare_neighbor82_power_v377.py --kind controlled --seeds 44 55 66 77 --steps 160 --motion radial --selections gcs_only gcs_else_peer --output /tmp/v377_controlled_again.json

  $P scripts/gpu/compare_neighbor82_power_v377.py --kind learned --seeds 44 55 66 77 --steps 40 --envs 4 --output /tmp/v377_learned_again.json

  PYTHONPATH=.:research/zhang_xue/src $P -m pytest -q tests/test_v377_neighbor82_mac_power.py

CRITICAL LIMITATIONS:
  * no NVIDIA driver on Ubuntu, Clore connection unavailable.
    CPU Warp only; no CUDA parity, GPU 1024env, or 20k training.
  * no literal raw packet serialization in Warp; 82B transmitted airtime
    modeled and SoA sender/sequence/pose fields tracked.
  * direct Neighbor Table uses old route_* buffers and route_mode2 MAC
    to preserve ACK/CSMA; not a totally new PHY/MAC implementation.
  * full source UavNetSim SimPy packet/event equivalence not proven;
    moving PHY refresh still at V376 production default.
  * 4seed 40step learned comparisons are not converged and cannot
    establish statistical superiority of a Pmax.
  * fixed trajectories matched, but radio changes the actual
    offered packet schedules; GCS PDR must use correct denominator.
  * user main branch preserved; new feature is explicitly opted in
    by --neighbor82-v377 and --hello-frame-bytes 82.

FILE CONTENT:
  main source ZIP, sequential V368..V377 change patches, full report,
  JSON raw per-seed experiment evidence, 3 CSV summaries, parity/audit.
