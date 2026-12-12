#!/usr/bin/env python3
"""Warp MATD3/MASAC runner with fail-closed MAC and completed-episode budget."""
from __future__ import annotations
from dataclasses import asdict
import argparse, json, math, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]
def require_no_warp_overflow(world, vector_step: int) -> None:
    """Fail closed on any MAC event overflow before the earliest auto reset."""
    import warp as wp
    count = int(wp.to_torch(world.network.data["overflow"]).sum().item())
    if count:
        raise RuntimeError(
            f"Warp packet event/gen overflow at vector_step={vector_step}: "
            f"{count} events before selective auto-reset"
        )
def _store_transitions(replay, old, state, action, rew, nextobs, nextstate, term,
                       world, params, learner_device, mode, lam, *, return_details=False):
    from replay_v84 import store_transitions
    return store_transitions(replay, old, state, action, rew, nextobs, nextstate, term,
                             world, params, learner_device, mode, lam,
                             return_details=return_details)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["matd3", "masac"], required=True)
    parser.add_argument("--scenario", type=Path, default=ROOT / "research/zhang_xue/configs/scenario_v77_nfz_multi_1km.yaml")
    parser.add_argument("--learner-config", type=Path, default=ROOT / "configs/learners/v81_matd3_masac_stable.yaml")
    parser.add_argument("--scenario-set", action="append", default=[])
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--target-episodes", type=int, default=0, help="Stop after N completed episodes; 0=steps only")
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--strict-braking-terminate", action="store_true")
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-starts", type=int, default=4096)
    parser.add_argument("--replay-capacity", type=int, default=65536)
    parser.add_argument("--replay-backend", choices=("tensor","cuda_compact_fp32"), default="tensor")
    parser.add_argument("--compact-final-capacity", type=int, default=65536)
    parser.add_argument("--replay-action-mode", choices=["raw", "raw_penalized", "executed", "dual"], default="raw")
    parser.add_argument("--baseline-mode", choices=["hybrid", "canonical_continuous"], default="hybrid")
    parser.add_argument("--learned-communication", action="store_true",
                        help="V282 opt-in Zhang55 hybrid MATD3: learn masked SILENT/GCS/PEER destination, not heuristic")
    parser.add_argument("--zhang-force-action", action="store_true",
                        help="V283 opt-in Zhang Eq.(1) force XY, m=1 and Fmax=m*a_max (not V282 target velocity)")
    parser.add_argument("--zhang-reward-no-shield", action="store_true",
                        help="V284 opt-in Zhang penalty Eq29-32 with no 66-candidate safety shield")
    parser.add_argument("--v306-swept-penalty", action="store_true",
                        help="V306 opt-in continuous swept collision penalty; not Zhang endpoint baseline")
    parser.add_argument("--v323-network-candidate", action="store_true",
                        help="Separate V323 networking candidate; NEVER label modified PHY as frozen V313")
    parser.add_argument("--v323-source-multichannel", action="store_true",
                        help="Port UavNetSim original channel_assign 1/6/11 with CCA/SINR filtering")
    parser.add_argument("--v323-gcs-rf-antenna-height-m", type=float, default=0.0,
                        help="Separate GCS RF antenna height above logical z=0; 1.5m is experiment, not source default")
    parser.add_argument("--canonical-v313", action="store_true",
                        help="Internal V313 one-flow provenance gate; public entrypoint is train_fullflow.py")
    parser.add_argument("--canonical-v336", action="store_true",
                        help="V336 h=100m; shared planar target/building/peer R=h*tan(45deg)=100m; Pd/Pf unchanged")
    parser.add_argument("--canonical-v334", action="store_true",
                        help="V334 peer65 vmax40m/s delta-v<=8m/s/tick, peer FoV200m")
    parser.add_argument("--canonical-v333", action="store_true",
                        help="V333 peer65, vmax40m/s, delta-v<=5m/s/tick, peer FoV200m")
    parser.add_argument("--canonical-v332", action="store_true",
                        help="V332 10x3 obstacle Actor50 HELLO90 provenance gate")
    parser.add_argument("--canonical-v331", action="store_true",
                        help="V331 HELLO90 + Actor60 provenance gate; use train_fullflow_v331.py")
    parser.add_argument("--v312-upstream-routing", choices=("greedy", "dsdv"), default=None,
                        help="V312 opt-in original UavNetSim Greedy or DSDV network layer on Warp A2A; require V311")
    parser.add_argument("--v311-uavnetsim-single-source", action="store_true",
                        help="V311 UavNetSim source-generated PHY/MAC config; requires V309 strict inherited mode")
    parser.add_argument("--v309-uavnetsim-borrowed-core", action="store_true",
                        help="V309 strict source-pinned UavNetSim borrowed-core: Q200, 232us header, weighted SINR, independent ACK wait, 1-2ms periodic HELLO jitter; DS routing remains custom")
    parser.add_argument("--v307-overlap-weighted-sinr", action="store_true",
                        help="V307 opt-in UavNetSim-inspired time-weighted packet SINR")
    parser.add_argument("--v308-pdr-cohort", action="store_true", help="V308 opt-in per-source GCS cohort ring R=128; default remains V251")
    parser.add_argument("--v307-decouple-wait-ack", action="store_true",
                        help="V307 opt-in independent MAC ACK wait FSM (half-duplex RX retained)")
    parser.add_argument("--e2e-window",type=int,choices=(1,2,4),default=1,
                        help="V305 experimental maximum E2E snapshots per destination. Default 1 (V304 parity).")
    parser.add_argument("--uavnetsim-warp-a2a-v298",action="store_true",
                        help="Opt-in UavNetSim A2A + corrected CW + strongest capture on Warp GPU; custom routing/payload remain")
    parser.add_argument("--matd3-reference-v295",action="store_true",
                        help="V295 paper-aligned pure continuous XY MATD3, rule-based MAC, no BatchNorm")
    parser.add_argument("--ddpg-small-head-v294",action="store_true",
                        help="V294 DDPG ICLR 2016 final-layer Uniform(+/-3e-3), otherwise V293")
    parser.add_argument("--zhang-smaller-scene-v293",action="store_true",
                        help="V293 15 targets, 10 buildings, 3 no-network zones; V292 physics")
    parser.add_argument("--zhang-amax10-v292",action="store_true",
                        help="V292: 10m/s² acceleration cap with V291 tau .95 and vmax 50")
    parser.add_argument("--zhang-confirm95-v291",action="store_true",
                        help="V291 Zhang Eq18/28 only m(F)>=.95, no m(U) gate")
    parser.add_argument("--zhang-vmax50-v290",action="store_true",
                        help="V290: Zhang v_max 50 m/s scenario, preserve V289 BN and rewards")
    parser.add_argument("--zhang-actor-hidden-bn-v289",action="store_true",
                        help="V289: V288 Zhang hybrid Actor Linear-BN-ReLU x2 (no output or critic BN)")
    parser.add_argument("--zhang-reward-align-v288", action="store_true",
                        help="V288 opt-in Eq27 delta uncertainty + Eq28 belief crossing + V284 penalty; keep GCS and AoI")
    parser.add_argument("--actor-observation-mode", choices=["full553", "ds_lean353", "zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65"], default="full553",
                        help="V277 opt-in actor input ablation; default preserves original 553-dimensional baseline")
    parser.add_argument("--matd3-actor-bn", action="store_true", help="Opt-in last hidden BatchNorm / sqrt(width); native canonical MATD3 only")
    parser.add_argument("--matd3-actor-hidden-bn", action="store_true", help="V255: Linear-BN-ReLU-Linear-BN-ReLU-Linear-tanh MATD3 actor; canonical CTDE only")
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=0,
                        help="Periodic atomic latest model + full-state resumable snapshot in vector steps; 0=off")
    parser.add_argument("--state-checkpoint", type=Path, default=None,
                        help="Full state bundle path; default derived from --save-checkpoint")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an entire P02 state bundle; model-only checkpoint rejected")
    parser.add_argument("--eval-interval", type=int, default=0,
                        help="Validation evaluation every N vector steps; 0=off; never use final heldout for model selection")
    parser.add_argument("--save-validation-snapshots", action="store_true",
                        help="Opt-in immutable model checkpoint at each deterministic validation event; can consume much disk")
    parser.add_argument("--forensic-optimizer-log", action="store_true",
                        help="Opt-in full lossless update metrics JSONL for HF forensics")
    parser.add_argument("--forensic-reward-log", action="store_true",
                        help="Opt-in per-vector-step reward aggregates; small GPU readback overhead")
    parser.add_argument("--validation-episodes", type=int, default=4)
    parser.add_argument("--validation-seed", type=int, default=20044)
    parser.add_argument("--uniform-warmup", "--uniform-warmup-transitions",
                        type=int, default=0, dest="uniform_warmup_transitions",
                        help="Opt-in TD3 reference Uniform[-1,1] random action collection in true transitions (NOT vector steps)")
    parser.add_argument("--eval-episodes", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=10044)
    parser.add_argument("--shield-penalty-lambda", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--allow-no-updates", action="store_true")
    parser.add_argument("--world-device", default="cuda:0")
    parser.add_argument("--learner-device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--allow-experimental-physics", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sum((bool(args.canonical_v313),bool(args.canonical_v331),bool(args.canonical_v332),bool(args.canonical_v333),bool(args.canonical_v334),bool(args.canonical_v336)))>1:
        parser.error("V313/V331/V332/V333/V334/V336 scientific identities are mutually exclusive")
    if args.actor_observation_mode == "zhang_obstacle_peer65" and not (args.canonical_v333 or args.canonical_v334 or args.canonical_v336):
        parser.error("65D peer FoV observation requires --canonical-v333, --canonical-v334 or --canonical-v336")
    if (args.canonical_v333 or args.canonical_v334 or args.canonical_v336) and (args.actor_observation_mode!="zhang_obstacle_peer65" or args.learned_communication):
        parser.error("V333/V334/V336 requires 65D peer FoV Actor and fixed application communication")
    if args.actor_observation_mode == "zhang_obstacle3_50" and not args.canonical_v332:
        parser.error("V332 50D obstacle Actor requires --canonical-v332")
    if args.canonical_v332 and (args.actor_observation_mode!="zhang_obstacle3_50" or args.learned_communication):
        parser.error("V332 requires 50D Zhang obstacle Actor and fixed application communication")
    if args.actor_observation_mode == "zhang_eq26_footprint60" and not args.canonical_v331:
        parser.error("60D HELLO90 observation requires the dedicated --canonical-v331 profile")
    if args.canonical_v331 and (
        args.actor_observation_mode != "zhang_eq26_footprint60" or args.learned_communication
    ):
        parser.error("V331 requires 60D Zhang footprint Actor and fixed network communication")
    if args.v323_network_candidate and (args.canonical_v313 or args.canonical_v331 or args.canonical_v332 or args.canonical_v333 or args.canonical_v334 or args.canonical_v336 or not args.v323_source_multichannel):
        parser.error("V323 networking experiment must be separate from V313 and turn on source multi-channel")
    if args.v323_source_multichannel and not (args.v323_network_candidate
            and args.v312_upstream_routing=='dsdv' and args.v311_uavnetsim_single_source):
        parser.error("V323 channel 1/6/11 requires original pinned DSDV+V311 source")
    if args.v323_gcs_rf_antenna_height_m and not args.v323_network_candidate:
        parser.error("Changing GCS antenna height requires V323 distinct experiment identity")
    if not math.isfinite(args.v323_gcs_rf_antenna_height_m) or not 0<=args.v323_gcs_rf_antenna_height_m<=30:
        parser.error("GCS RF antenna height must be finite in [0,30]")
    if (args.canonical_v313 or args.canonical_v331 or args.canonical_v332 or args.canonical_v333 or args.canonical_v334 or args.canonical_v336 or args.v323_network_candidate) and args.v312_upstream_routing != 'dsdv':
        parser.error("V313 production requires exactly UavNetSim DSDV, not Greedy/legacy")
    if args.v312_upstream_routing and not args.v311_uavnetsim_single_source:
        parser.error("V312 routing requires V311 upstream single-source PHY/MAC")
    if args.v311_uavnetsim_single_source and not args.v309_uavnetsim_borrowed_core:
        parser.error("V311 single-source must inherit V309 strict network mode")
    if args.v309_uavnetsim_borrowed_core and not args.uavnetsim_warp_a2a_v298:
        parser.error("V309 strict borrowed-core requires V298 A2A and MATD3 reference lineage")
    if (args.v307_overlap_weighted_sinr or args.v307_decouple_wait_ack) and not args.uavnetsim_warp_a2a_v298:
        parser.error("V307 networking opt-ins require --uavnetsim-warp-a2a-v298")
    if args.v306_swept_penalty and not args.zhang_reward_no_shield:
        parser.error("V306 swept penalty requires --zhang-reward-no-shield")
    if args.e2e_window != 1 and not args.uavnetsim_warp_a2a_v298:
        parser.error("V305 W2/W4 requires the opt-in V298 networking experiment")
    if args.uavnetsim_warp_a2a_v298 and not args.matd3_reference_v295:
        parser.error("V298 requires continuous MATD3 V295 and its fixed communication rule")
    if args.matd3_reference_v295 and (not args.zhang_smaller_scene_v293 or args.learned_communication
            or args.zhang_actor_hidden_bn_v289 or args.ddpg_small_head_v294
            or args.matd3_actor_bn or args.matd3_actor_hidden_bn
            or args.baseline_mode != "canonical_continuous" or args.algorithm != "matd3"):
        parser.error("V295 requires V293 scene + MATD3 continuous XY + fixed MAC, no Gumbel/BN/V294")
    if args.ddpg_small_head_v294 and not args.zhang_smaller_scene_v293:
        parser.error('V294 requires the exact frozen V293 15/10/3 scenario lineage')
    if args.zhang_smaller_scene_v293:
        if not args.zhang_amax10_v292:
            parser.error('V293 requires the V292 amax10 lineage')
        from scripts.gpu.run_v293_smaller_scenario import SCENARIO as V293_SCENARIO
        if args.uavnetsim_warp_a2a_v298:
            from scripts.gpu.run_v298_uavnetsim_warp_matd3 import SCENARIO as V298_SCENARIO
            if args.canonical_v313 or args.canonical_v331 or args.canonical_v332 or args.canonical_v333 or args.canonical_v334 or args.canonical_v336 or args.v323_network_candidate:
                if args.canonical_v336:
                    from scripts.gpu.train_fullflow_v336 import SCENARIO as required_scenario
                elif args.canonical_v334:
                    from scripts.gpu.train_fullflow_v334 import SCENARIO as required_scenario
                elif args.canonical_v333:
                    from scripts.gpu.train_fullflow_v333 import SCENARIO as required_scenario
                elif args.canonical_v332:
                    from scripts.gpu.train_fullflow_v332 import SCENARIO as required_scenario
                elif args.canonical_v331:
                    from scripts.gpu.train_fullflow_v331 import SCENARIO as required_scenario
                else:
                    from scripts.gpu.train_fullflow import SCENARIO as required_scenario
                if args.scenario.resolve() != required_scenario.resolve():
                    parser.error('Canonical V313/V331 requires the matching frozen production scenario YAML')
            elif args.scenario.resolve() != V298_SCENARIO.resolve():
                parser.error('V298 requires exact dedicated UavNetSim A2A scenario YAML')
        elif args.scenario.resolve() != V293_SCENARIO.resolve():
            parser.error('V293 requires exact dedicated 15/10/3 scenario YAML')
    if args.zhang_amax10_v292:
        if not args.zhang_confirm95_v291:
            parser.error('V292 requires V291 target threshold chain')
        from scripts.gpu.run_v292_zhang_amax10 import SCENARIO as V292_SCENARIO
        if not args.zhang_smaller_scene_v293 and args.scenario.resolve() != V292_SCENARIO.resolve():
            parser.error('V292 locks the 10m/s² scenario YAML')
    if args.zhang_confirm95_v291:
        if not args.zhang_vmax50_v290:
            parser.error('V291 confirm95 requires the V290 vmax50 lineage')
        from scripts.gpu.run_v291_zhang_confirm95 import SCENARIO as V291_SCENARIO
        if not args.zhang_amax10_v292 and args.scenario.resolve() != V291_SCENARIO.resolve():
            parser.error('V291 locks the tau=0.95 threshold-only scenario')
    if args.zhang_vmax50_v290:
        if not (args.zhang_actor_hidden_bn_v289 or args.matd3_reference_v295):
            parser.error('V290 vmax50 requires V289 BN or isolated V295 no-BN MATD3')
        from scripts.gpu.run_v290_zhang_vmax50_bn import SCENARIO as V290_SCENARIO
        if not args.zhang_confirm95_v291 and args.scenario.resolve() != V290_SCENARIO.resolve():
            parser.error('V290 locks a dedicated Zhang vmax50 scenario; do not reuse vmax15 YAML')
    if args.zhang_actor_hidden_bn_v289:
        if not args.zhang_reward_align_v288 or args.matd3_actor_bn or args.matd3_actor_hidden_bn:
            parser.error('V289 hidden BN requires V288 reward and no canonical BN flags')
        if args.batch_size < 2:
            parser.error('V289 BatchNorm actor requires batch_size >= 2')
    if args.zhang_reward_align_v288:
        if (args.algorithm!='matd3' or args.actor_observation_mode not in ('zhang_eq26_footprint95', 'zhang_eq26_footprint60', 'zhang_obstacle3_50', 'zhang_obstacle_peer65')
            or not (args.learned_communication or args.matd3_reference_v295) or not args.zhang_force_action
            or not args.zhang_reward_no_shield):
            parser.error('V288 requires MATD3 + V287 95D or V331 60D footprint Actor + Zhang force + no shield + MATD3 reference or learned communication')
        if args.resume or args.checkpoint_interval or args.state_checkpoint:
            parser.error('V288 distinct reward MDP does not support full-state resume/checkpoint')
        # Disable legacy local-coverage reward: V288 replaces it with EXACT
        # consecutive-step team DS ignorance difference. No YAML mutation.
        if any(x.split('=')[0] in ('w_loc_team','exploration_reward_mode') for x in args.scenario_set):
            parser.error('V288 reward parameters are locked; cannot supply scenario-set reward overrides')
        args.scenario_set.extend(['w_loc_team=0.0','exploration_reward_mode=ds_ignorance'])
    if args.actor_observation_mode in ("ds_lean353", "zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65") and args.baseline_mode != "canonical_continuous":
        parser.error("V277 lean observation is a canonical continuous MATD3/MASAC ablation only")
    if args.learned_communication and (
        args.algorithm != "matd3" or args.actor_observation_mode not in ("zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65")
        or args.baseline_mode != "canonical_continuous" or args.replay_action_mode != "raw"
        or args.matd3_actor_bn or args.matd3_actor_hidden_bn or args.resume
        or args.checkpoint_interval or args.state_checkpoint
    ):
        parser.error("V282 learned communication is a separate Zhang55 hybrid MATD3 experiment; no BN/resume")
    if args.actor_observation_mode in ('zhang_local55_building_fov','zhang_eq26_local95','zhang_eq26_footprint95','zhang_eq26_footprint60', 'zhang_obstacle3_50', 'zhang_obstacle_peer65') and not args.zhang_reward_no_shield:
        parser.error('V285/V286/V287 obstacle-FOV actor requires V284 no-shield mode')
    if args.zhang_force_action and not (args.learned_communication or args.matd3_reference_v295):
        parser.error("V283 Zhang force requires separately identified Zhang55 learned-communication variant")
    if args.zhang_force_action and args.resume:
        parser.error("V283 Zhang force cannot resume a V282 velocity-action model")
    if args.zhang_reward_no_shield and (not args.zhang_force_action or not (args.learned_communication or args.matd3_reference_v295)):
        parser.error("V284 no-shield reward requires Zhang force + Zhang55 learned communications")
    if args.zhang_reward_no_shield and (args.strict_braking_terminate or args.replay_action_mode != "raw"):
        parser.error("V284 collision reward forbids strict braking and safe-action relabelling")
    if args.actor_observation_mode != "full553" and args.resume:
        parser.error("V277 lean observation cannot resume a 553-dimensional checkpoint")
    if args.matd3_actor_bn and args.matd3_actor_hidden_bn: parser.error("Select only one MATD3 actor BatchNorm variant")
    if args.target_episodes < 0 or args.target_episodes > args.steps * args.envs: parser.error("invalid episode goal for vector-step cap")
    from v265_replay_backend import validate_compact_backend, make_replay
    validate_compact_backend(args, parser)
    if (args.matd3_actor_bn or args.matd3_actor_hidden_bn) and (args.algorithm != "matd3" or args.baseline_mode != "canonical_continuous"
                               or args.batch_size < 2 or args.resume or args.checkpoint_interval
                               or args.state_checkpoint):
        parser.error("MATD3 Actor BN requires canonical MATD3, batch >= 2, and no full-state checkpoint/resume")
    if min(args.checkpoint_interval, args.eval_interval, args.uniform_warmup_transitions) < 0:
        parser.error("P02 intervals and uniform warmup transitions must be non-negative")
    if args.checkpoint_interval and args.save_checkpoint is None:
        parser.error("P02 periodic checkpointing requires --save-checkpoint for model and full state")
    if args.resume and not args.checkpoint_interval: parser.error("P02 resume requires --checkpoint-interval to continue saving full state")
    if args.save_validation_snapshots and not args.eval_interval: parser.error("--save-validation-snapshots requires --eval-interval > 0")
    if args.eval_interval:
        if args.validation_episodes < 1 or args.validation_seed in (args.seed,args.eval_seed):
            parser.error("P02 validation must use positive episodes and a distinct seed from training and heldout")
        if args.save_checkpoint is None:
            parser.error("P02 periodic validation / best.pt requires --save-checkpoint")
    if args.uniform_warmup_transitions and (
        args.algorithm!="matd3" or args.baseline_mode!="canonical_continuous"
    ):
        parser.error("P02 uniform exploration only supported as opt-in canonical MATD3 collection ablation")
    if args.uniform_warmup_transitions:
        required_steps=(args.uniform_warmup_transitions+args.envs-1)//args.envs
        if required_steps*args.envs > args.learning_starts:
            parser.error("--uniform-warmup must finish before --learning-starts (rounded up to whole env vectors)")
    if args.save_checkpoint and args.state_checkpoint is None:
        args.state_checkpoint=args.save_checkpoint.with_name(args.save_checkpoint.stem+".resume.pt")
    if args.resume and args.state_checkpoint and args.resume.resolve()==args.save_checkpoint.resolve():
        parser.error("P02 --resume requires a full state bundle, not model-only save path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if (args.output.exists() or args.output.with_suffix(".progress.jsonl").exists()
            or args.output.with_suffix(".validation.jsonl").exists()
            or args.output.with_suffix(".optimizer.jsonl").exists()
            or args.output.with_suffix(".reward.jsonl").exists()):
        parser.error("output or progress or validation already exists; choose a fresh output path")
    result = {
        "status": "RUNNING", "version": "V87", "envs": args.envs, "steps": args.steps,
        "algorithm": args.algorithm, "batch_size": args.batch_size,
        "seed":int(args.seed),"scenario_path":str(args.scenario),
        "scenario_sha256":__import__("hashlib").sha256(args.scenario.read_bytes()).hexdigest(),
        "learner_config": str(args.learner_config),
        "learning_starts": int(args.learning_starts), "log_interval": args.log_interval,
        "replay_capacity_requested": int(args.replay_capacity),
        "replay_backend":args.replay_backend, "replay_storage_dtype":"fp32",
        "replay_action_mode": args.replay_action_mode,
        "baseline_mode": ("v295_maddpg_td3_reference_xy2_fixed_comm" if args.matd3_reference_v295 else
                          "v294_ddpg_small_head_matd3_learned_comm_bn" if args.ddpg_small_head_v294 else
                          "v293_zhang_t15_b10_blackout3_hidden_bn_matd3" if args.zhang_smaller_scene_v293 else
                          "v292_zhang_amax10_hidden_bn_matd3" if args.zhang_amax10_v292 else
                          "v291_zhang_confirm95_hidden_bn_matd3" if args.zhang_confirm95_v291 else
                          "v290_zhang_vmax50_hidden_bn_matd3" if args.zhang_vmax50_v290 else
                          "v289_zhang_reward_actor_hidden_bn_learned_comm" if args.zhang_actor_hidden_bn_v289 else
                          "zhang95_eq27_28_29_reward_augmented_learned_comm" if args.zhang_reward_align_v288 else
                          "zhang95_eq26_footprint_force_reward_no_shield_learned_comm" if args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65") else
                          "zhang95_eq26_force_reward_no_shield_learned_comm" if args.actor_observation_mode == "zhang_eq26_local95" else
                          "zhang155_fov_force_reward_no_shield_learned_comm" if args.actor_observation_mode == "zhang_local55_building_fov" else
                          "zhang55_force_reward_no_shield_learned_comm" if args.zhang_reward_no_shield else
                          "zhang55_force_hybrid_learned_comm" if args.zhang_force_action else
                          "zhang55_hybrid_learned_comm" if args.learned_communication else args.baseline_mode),
        "underlying_config_mode": args.baseline_mode,
        "action_semantics": ("zhang_2024_force_xy_eq1_m1_bounded_Fmax_m_a_max" if args.zhang_force_action
                             else "target_planar_velocity_xy"),
        "actor_architecture": ("linear_relu_linear_relu_linear_xy2_tanh_no_bn" if args.matd3_reference_v295 else
                              "linear_bn_relu_linear_bn_relu_linear_xy_tanh_comm_logits" if args.zhang_actor_hidden_bn_v289 else
                              "independent_relu256x256_xy2_comm3" if args.learned_communication
                              else "two_hidden_batchnorm_relu" if args.matd3_actor_hidden_bn
                              else "penultimate_batchnorm_scaled" if args.matd3_actor_bn else "baseline"),
        "comm_policy": ("learned_masked_3class" if args.learned_communication else
                        "event_driven_zero_oracle" if args.baseline_mode == "canonical_continuous"
                        else "learned_compact_3"),
        "learned_communication": bool(args.learned_communication),
        "algorithm_variant": ("v295_paper_aligned_matd3_xy2_reference" if args.matd3_reference_v295 else
                              "v294_matd3_ddpg_small_head_3e3" if args.ddpg_small_head_v294 else
                              "v293_zhang_t15_b10_blackout3_hidden_bn_matd3" if args.zhang_smaller_scene_v293 else
                              "v292_zhang_amax10_hidden_bn_matd3" if args.zhang_amax10_v292 else
                              "v291_zhang_confirm95_hidden_bn_matd3" if args.zhang_confirm95_v291 else
                              "v290_zhang_vmax50_hidden_bn_95d_matd3" if args.zhang_vmax50_v290 else
                              "v289_zhang_reward_hidden_bn_95d_matd3_learned_comm" if args.zhang_actor_hidden_bn_v289 else
                              "v288_zhang_analogy_reward_95d_matd3_learned_comm" if args.zhang_reward_align_v288 else
                              "zhang95_eq26_footprint_matd3_learned_comm" if args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65") else
                              "zhang95_eq26_matd3_learned_comm" if args.actor_observation_mode == "zhang_eq26_local95" else
                              "zhang155_building_fov_matd3_learned_comm" if args.actor_observation_mode == "zhang_local55_building_fov" else
                              "zhang55_hybrid_matd3_learned_comm" if args.learned_communication
                              else "standard_"+str(args.algorithm)),
        "shield_penalty_lambda": float(args.shield_penalty_lambda),
        "dual_penalty_transitions_added": 0,
        "world_device": args.world_device, "learner_device": args.learner_device,
        "feasible_66cand_shield": not args.zhang_reward_no_shield,
        "l2_corner_braking_fix": not args.zhang_reward_no_shield,
        "shield_mode": ("DISABLED_ZHANG_REWARD_PENALTY" if args.zhang_reward_no_shield else
                        "ENABLED_66_CANDIDATE"),
        "zhang_reward_no_shield": bool(args.zhang_reward_no_shield),
        "zhang_reward_align_v288": bool(args.zhang_reward_align_v288),
        "zhang_actor_hidden_bn_v289": bool(args.zhang_actor_hidden_bn_v289),
        "zhang_vmax50_v290": bool(args.zhang_vmax50_v290),
        "zhang_confirm95_v291": bool(args.zhang_confirm95_v291),
        "zhang_amax10_v292": bool(args.zhang_amax10_v292),
        "zhang_smaller_scene_v293": bool(args.zhang_smaller_scene_v293),
        "ddpg_small_head_v294": bool(args.ddpg_small_head_v294),
        "matd3_reference_v295": bool(args.matd3_reference_v295),
        "uavnetsim_warp_a2a_v298": bool(args.uavnetsim_warp_a2a_v298),
        "v309_uavnetsim_borrowed_core": bool(args.v309_uavnetsim_borrowed_core),
        "v311_uavnetsim_single_source": bool(args.v311_uavnetsim_single_source),
        "v312_upstream_routing": args.v312_upstream_routing,
        "network_backend_attribution": (
            # V326: Source DSDV and channel 1/6/11 are no longer V298's
            # historical custom HELLO-DV. This tag is reporting only; the
            # source PHY/MAC/DSDV remains a Warp PORT, not original SimPy.
            "Pinned_UavNetSim_A2A_DSDV_80211b_CSMA_CA_ported_to_Warp__project_GCS_DS_E2E_extensions"
            if args.v323_network_candidate else
            "UavNetSim_A2A_phy_and_CW_capture_on_Warp__custom_HELLO_DV_DS_packet_E2E_ACK"
            if args.uavnetsim_warp_a2a_v298 else None
        ),
        "strict_uavnetsim_packet_parity_proven": False,
        "v323_network_candidate": bool(args.v323_network_candidate),
        "source_multichannel_1_6_11": bool(args.v323_source_multichannel),
        "gcs_rf_antenna_height_m": float(args.v323_gcs_rf_antenna_height_m),
        "v295_reward_mode": "shared_team" if args.matd3_reference_v295 else None,
        "v295_actor_pre_tanh_regularization": 0.001 if args.matd3_reference_v295 else None,
        "ddpg_small_head_init_range": 0.003 if args.ddpg_small_head_v294 else None,
        "v292_accel_limit_mps2": 10.0 if args.zhang_amax10_v292 and not (args.canonical_v333 or args.canonical_v334 or args.canonical_v336) else None,
        "v291_target_criterion": "mF_ge_0.95_only" if args.zhang_confirm95_v291 else None,
        "v290_max_speed_mps": 50.0 if args.zhang_vmax50_v290 and not (args.canonical_v333 or args.canonical_v334 or args.canonical_v336) else None,
        "v290_accel_limit_mps2": 5.0 if args.zhang_vmax50_v290 and not args.zhang_amax10_v292 else None,
        "actor_bn_policy": ("train_on_delayed_actor_grad_only__rollout_and_target_running_stats" if args.zhang_actor_hidden_bn_v289 else None),
        "zhang_cognitive_omega1":30.0 if args.zhang_reward_align_v288 else None,
        "zhang_target_omega2":10.0 if args.zhang_reward_align_v288 else None,
        "v288_cognitive_rule":('sum_cell_mU_previous_minus_current' if args.zhang_reward_align_v288 else None),
        "v288_target_rule":('team_belief_mF_upcross_tau_without_truth_check' if args.zhang_reward_align_v288 else None),
        "zhang_footprint_intersection_detection": bool(args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65")),
        "local_peer_fov_schema": (("5x(distance, self-minus-peer XY) with same circular FoV as target/building: R=h*tan(half_angle), padded zeros, peer-ID ordered" if args.canonical_v336 else "5x(distance, self-minus-peer XY) within circular200m, padded zeros, peer-ID ordered") if args.actor_observation_mode == "zhang_obstacle_peer65" else None),
        "obstacle_detection_assumption": ("footprint_intersection_exact_center_after_recognition" if args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65") else
                                          "center_in_fov" if args.actor_observation_mode == "zhang_eq26_local95" else None),
        "local_building_fov": bool(args.actor_observation_mode in ("zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65")),
        "zhang_eq26_center_observation": bool(args.actor_observation_mode in ("zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60")),
        "local_building_fov_schema": ("10x(d_to_rectangle_edge,uav_minus_center_xy), circular footprint FoV, nearest-center-first, pad(0,0,0)" if args.actor_observation_mode in ("zhang_obstacle3_50", "zhang_obstacle_peer65") else
                                      "20x(uav_x-center_x,uav_y-center_y), footprint-detected, nearest-first, pad(1,1)" if args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60") else
                                      "20x(uav_x-center_x,uav_y-center_y), nearest-first, pad(1,1)" if args.actor_observation_mode == "zhang_eq26_local95" else
                                      "20x(center_dx,center_dy,half_width,half_length,visible)" if args.actor_observation_mode == "zhang_local55_building_fov" else None),
        "zhang_penalty_omega3": 30.0 if args.zhang_reward_no_shield else None,
        "zhang_penalty_omega4": 20.0 if args.zhang_reward_no_shield else None,
        "strict_braking_terminate": bool(args.strict_braking_terminate),
        "updates": 0, "world_steps": 0, "episodes_ended_total": 0,
        "target_episodes":int(args.target_episodes), "episode_target_met":False,
        "p02_operational_mode": {
            "eval_interval":int(args.eval_interval),
            "checkpoint_interval":int(args.checkpoint_interval),
            "validation_seed":int(args.validation_seed),
            "validation_episodes":int(args.validation_episodes),
            "uniform_warmup_transitions":int(args.uniform_warmup_transitions),
            "resume_requested":bool(args.resume),
            "save_validation_snapshots":bool(args.save_validation_snapshots),
        },
        "validation_history":[],
        "uniform_random_exploration_rows":0,
        "periodic_model_checkpoint":None,
        "periodic_state_checkpoint":None,
        "best_validation_checkpoint":None,
        "termination_reason_counts": {
            "safety_failed": 0, "all_uavs_depleted": 0,
            "all_targets_confirmed_at_gcs": 0, "horizon_truncated": 0,
        },
        "safety_failure_type_counts": {
            "boundary_collision": 0, "building_collision": 0,
            "uav_pair_collision": 0, "braking_margin_warning": 0,
            "invalid_action": 0, "pair_2step_lookahead": 0,
        },
    }
    gpu_totals = None
    start = time.time()
    forensic = None
    reward_journal = None
    if args.forensic_reward_log:
        from v138_forensic_journal import StepRewardJournal
        reward_journal = StepRewardJournal(args.output.with_suffix(".reward.jsonl"))
    if args.forensic_optimizer_log:
        from v138_forensic_journal import ForensicJournal
        forensic = ForensicJournal(args.output.with_suffix(".optimizer.jsonl"))
    try:
        if not args.allow_experimental_physics:
            result["status"] = "BLOCKED_EXPERIMENTAL_PHYSICS_REQUIRES_ACK"
            raise RuntimeError("add --allow-experimental-physics after reviewing V83 scope")
        import torch
        import warp as wp
        from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
        from uav_network.algorithms.configuration.loader import load_learner_config
        from uav_network.algorithms.matd3.learner import MATD3
        from uav_network.algorithms.masac.learner import MASAC
        from uav_network.algorithms.core.replay import TensorReplayBuffer
        from p02_run_state import (
            run_identity,read_full_state,apply_full_state,save_full_state,
            save_model_atomic,validation_rank,uniform_warmup_action,isolated_rng,
        )
        for dev in (args.world_device, args.learner_device):
            if dev == "cuda" or dev.startswith("cuda:"):
                idx = 0 if dev == "cuda" else int(dev.split(":")[1])
                if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
                    raise RuntimeError(f"CUDA unavailable: {dev}")
                torch.cuda.set_device(idx)
                torch.cuda.reset_peak_memory_stats(idx)
        cfg = load_learner_config(args.learner_config)
        from rollout_v82_contracts import configure_learner, provenance, mission_snapshot
        hp = configure_learner(cfg, args)
        result.update(provenance(ROOT, cfg, args.scenario, args.learner_config, args.seed))
        result["learner_hyperparameters"] = asdict(hp)
        import random
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        overrides = {"strict_braking_terminate": bool(args.strict_braking_terminate),
                     "emit_pooled_observation": args.actor_observation_mode not in ("zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65"),
                     "zhang_force_action": bool(args.zhang_force_action),
                     "zhang_reward_no_shield": bool(args.zhang_reward_no_shield),
                     "swept_penalty_optin": bool(args.v306_swept_penalty),
                     "overlap_weighted_sinr_optin": bool(args.v307_overlap_weighted_sinr),
                     "decouple_wait_ack": bool(args.v307_decouple_wait_ack),
                     "pdr_cohort_v308_optin": bool(args.v308_pdr_cohort)}
        if args.uavnetsim_warp_a2a_v298:
            # V305 opt-in E2E window; training and held-out must match.
            overrides.update(
                cw_inclusive_upper=0, enable_strongest_capture=True,
                e2e_window_per_destination=args.e2e_window,
            )
        if args.v309_uavnetsim_borrowed_core:
            # Preserve prior V298 runs; V309 is a separately named world contract.
            overrides.update(queue_capacity=200, data_frame_profile="uavnetsim_plus_ds_app",
                             upstream_hello_jitter=True, overlap_weighted_sinr_optin=True,
                             decouple_wait_ack=True)
        if args.v311_uavnetsim_single_source:
            from scripts.gpu.v311_uavnetsim_single_source import apply_v311_source_defaults
            overrides.update(apply_v311_source_defaults())
        if args.v312_upstream_routing:
            overrides["routing_profile"] = args.v312_upstream_routing
        if args.v323_network_candidate:
            overrides["source_multichannel"] = True
            overrides["gcs_rf_antenna_height_m"] = float(args.v323_gcs_rf_antenna_height_m)
        if args.horizon is not None:
            overrides["horizon"] = int(args.horizon)
        params = GPUWorldV80Params.from_yaml(
            args.scenario, envs=args.envs, device=args.world_device, seed=args.seed,
            scenario_overrides=tuple(args.scenario_set), **overrides,
        )
        if args.zhang_reward_align_v288:
            # This explicit historical Zhang-only run rewards locally held
            # belief (no GCS delivery gate); separate from production Xue C3.
            from dataclasses import replace as _replace_v288
            params=_replace_v288(params,r_tp=0.0,
                enforce_xue_blackout_c3_v395=False,
                zhang_require_truth_v395=False,
                zhang_once_per_cell_v387=False)
        if args.uavnetsim_warp_a2a_v298 and (
            params.obstacle_model != "uavnetsim_a2a"
            or params.cw_inclusive_upper != 0
            or not params.enable_strongest_capture
        ):
            raise ValueError("V298 source mismatch: effective PHY/MAC is not UavNetSim A2A/CW/capture")
        if args.v309_uavnetsim_borrowed_core:
            from scripts.gpu.v309_uavnetsim_borrowed_contract import verify_v309_borrowed_core
            result["v309_upstream_borrowed_contract"] = verify_v309_borrowed_core(ROOT, params)
        if args.v311_uavnetsim_single_source:
            from scripts.gpu.v311_uavnetsim_single_source import verify_v311_single_source
            result["v311_upstream_single_source_contract"] = verify_v311_single_source(ROOT, params)
        if args.v323_network_candidate:
            if not params.source_multichannel or params.routing_profile!='dsdv':
                raise ValueError("V323 effective channel/routing mismatch")
            result['v323_uavnetsim_source_multichannel'] = True
            result['v323_gcs_rf_antenna_height_m'] = params.gcs_rf_antenna_height_m
            result['v323_upstream_channel_source_choices'] = [1,6,11]
            result['v323_channel_rng_python_mt_bit_exact'] = False
            result['v323_app_and_bounded_ack_extensions_remain'] = True
        if args.canonical_v313:
            from scripts.gpu.train_fullflow import validate_effective_v313
            validate_effective_v313(params,args)
            result["v313_single_production_flow"]=True
        if args.canonical_v336:
            import os
            if os.environ.get("UAV_V330_DYNAMIC_PHY_CPU","0") != "0":
                raise ValueError("V336 forbids the experimental V330 dynamic-PHY override")
            from scripts.gpu.train_fullflow_v336 import validate_effective_v336
            validate_effective_v336(params,args)
            result['v336_single_production_flow']=True
            result['v336_max_speed_mps']=40.0
            result['v336_max_delta_velocity_mps_per_step']=8.0
            result['v336_uav_altitude_m']=float(params.uav_alt_m)
            result['v336_target_obstacle_sensor_radius_m']=float(params.fov_radius_m)
            result['v336_peer_sensor_radius_m']=float(params.fov_radius_m)
        if args.canonical_v334:
            import os
            if os.environ.get("UAV_V330_DYNAMIC_PHY_CPU","0") != "0":
                raise ValueError("V334 forbids the experimental V330 dynamic-PHY override")
            from scripts.gpu.train_fullflow_v334 import validate_effective_v334
            validate_effective_v334(params,args)
            result['v334_single_production_flow']=True
            result['v334_max_speed_mps']=40.0
            result['v334_max_delta_velocity_mps_per_step']=8.0
            result['v334_peer_sensor_radius_m']=200.0
        if args.canonical_v333:
            import os
            if os.environ.get("UAV_V330_DYNAMIC_PHY_CPU","0") != "0":
                raise ValueError("V333 source HELLO90 forbids dynamic-PHY experimental override")
            from scripts.gpu.train_fullflow_v333 import validate_effective_v333
            validate_effective_v333(params,args)
            result['v333_single_production_flow']=True
            result['v333_max_speed_mps']=40.0
            result['v333_max_delta_velocity_mps_per_step']=5.0
            result['v333_peer_sensor_radius_m']=200.0
        if args.canonical_v332:
            import os
            if os.environ.get("UAV_V330_DYNAMIC_PHY_CPU","0") != "0":
                raise ValueError("V332 forbids the V330 dynamic-PHY CPU override")
            from scripts.gpu.train_fullflow_v332 import validate_effective_v332
            validate_effective_v332(params,args)
            result["v332_single_production_flow"]=True
        if args.canonical_v331:
            import os
            if os.environ.get("UAV_V330_DYNAMIC_PHY_CPU","0") != "0":
                raise ValueError("V331 source HELLO90 experiment forbids the V330 dynamic-PHY CPU override")
            from scripts.gpu.train_fullflow_v331 import validate_effective_v331
            validate_effective_v331(params,args)
            result["v331_single_production_flow"]=True
        if args.v312_upstream_routing:
            if params.routing_profile != args.v312_upstream_routing:
                raise ValueError("V312 effective routing profile mismatch")
            from scripts.gpu.v312_uavnetsim_routing_contract import verify_v312_routing_source
            result["v312_upstream_routing_contract"] = verify_v312_routing_source(ROOT, params)
            result["v312_routing_profile"] = params.routing_profile
        if args.zhang_vmax50_v290 and not (args.canonical_v333 or args.canonical_v334 or args.canonical_v336) and (params.v_max_mps != 50.0
               or params.a_max_mps2 != (10.0 if args.zhang_amax10_v292 else 5.0)
               or params.dt_s != 1.0):
            raise ValueError('V290–V292 require v_max=50, dt=1 and isolated acceleration cap')
        if args.zhang_smaller_scene_v293 and (
                params.num_targets != 15 or params.num_buildings != 10 or params.num_blackouts != 3):
            raise ValueError('V293 requires exactly 15 targets, 10 buildings, 3 blackouts')
        if args.zhang_confirm95_v291 and (
                params.confirm_th != 0.95 or params.ds_uncertainty_ceiling != 1.0):
            raise ValueError('V291 requires tau=0.95 and disabled uncertainty gate (ceiling=1)')
        result["world_params"] = asdict(params)
        result["max_episode_steps"] = int(params.horizon)
        if args.uavnetsim_warp_a2a_v298:
            # V304: machine-readable *effective* world contract. The launcher
            # may intentionally override YAML peer/mule flags. Persist exactly
            # what the simulator will execute, before allocating Warp worlds.
            from scripts.gpu.effective_manifest_v304 import (
                make_effective_manifest, write_effective_manifest,
            )
            manifest = make_effective_manifest(
                params=params, args=args,
                source_sha256=result["scenario_sha256"],
                git_commit=result.get("git_commit"),
                git_dirty=bool(result.get("git_dirty")),
                upstream_contract=result.get("v309_upstream_borrowed_contract"),
            )
            manifest_path=write_effective_manifest(args.output,manifest)
            result["effective_scenario_manifest_path"]=str(manifest_path)
            result["effective_scenario_manifest_sha256"]=manifest["manifest_sha256"]
        if args.zhang_reward_align_v288:
            from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
            world = WarpParallelMissionV288(params)
        else:
            world = WarpParallelMissionV80(params)
        result["initial_world_invariants"] = world.guard()
        from zhang_xue.learners.actor_adapter import actor_observation_dim_v277
        raw_dim = int(world.buffers["obs"].shape[-1])
        obs_dim = actor_observation_dim_v277(raw_dim, args.actor_observation_mode, int(world.buffers["mask"].shape[-1]))
        if args.actor_observation_mode in ("ds_lean353", "zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65") and int(world.buffers["mask"].shape[-1]) != 3:
            raise ValueError("Lean observations require 3-way compact communication mode")
        result["actor_observation_mode"] = args.actor_observation_mode
        result["actor_observation_dim"] = obs_dim
        state_dim = 6 * obs_dim
        if args.baseline_mode == "canonical_continuous":
            from uav_network.algorithms.baselines.canonical_continuous import (
                CanonicalContinuousMASAC, CanonicalContinuousMATD3,
            )
            learner_cls = CanonicalContinuousMATD3 if args.algorithm == "matd3" else CanonicalContinuousMASAC
            if args.learned_communication:
                from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import Zhang55LearnedCommMATD3
                learner_cls = Zhang55LearnedCommMATD3
                if args.actor_observation_mode == "zhang_obstacle3_50":
                    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
                    triples = obstacle3_from_world_v332(world,learner_device=args.learner_device)
                    return encode_actor_observation_v277(raw,masks,args.actor_observation_mode,
                                                        local_ds=local,building_fov=triples)
                if args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60"):
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV287FootprintLearnedCommMATD3
                    learner_cls = ZhangV287FootprintLearnedCommMATD3
                if args.zhang_reward_align_v288:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV288AlignedRewardMATD3
                    learner_cls = ZhangV288AlignedRewardMATD3
                if args.zhang_actor_hidden_bn_v289:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV289HiddenBNMATD3
                    learner_cls = ZhangV289HiddenBNMATD3
                if args.zhang_vmax50_v290:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV290Vmax50HiddenBNMATD3
                    learner_cls = ZhangV290Vmax50HiddenBNMATD3
                if args.zhang_confirm95_v291:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV291ZhangConfirm95MATD3
                    learner_cls = ZhangV291ZhangConfirm95MATD3
                if args.zhang_amax10_v292:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV292Acceleration10MATD3
                    learner_cls = ZhangV292Acceleration10MATD3
                if args.zhang_smaller_scene_v293:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV293SmallerSceneMATD3
                    learner_cls = ZhangV293SmallerSceneMATD3
                if args.ddpg_small_head_v294:
                    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV294DDPGSmallHeadMATD3
                    learner_cls = ZhangV294DDPGSmallHeadMATD3
        else:
            learner_cls = MATD3 if args.algorithm == "matd3" else MASAC
        if args.matd3_reference_v295:
            from uav_network.algorithms.baselines.benchmarl_matd3_reference import BenchMARLMATD3Reference
            learner_cls = BenchMARLMATD3Reference
            if args.canonical_v336:
                from uav_network.algorithms.baselines.benchmarl_matd3_peer65_v336 import BenchMARLMATD3Peer65V336
                learner_cls = BenchMARLMATD3Peer65V336
            if args.canonical_v334:
                from uav_network.algorithms.baselines.benchmarl_matd3_peer65_v334 import BenchMARLMATD3Peer65V334
                learner_cls = BenchMARLMATD3Peer65V334
            if args.canonical_v333:
                from uav_network.algorithms.baselines.benchmarl_matd3_peer65_v333 import BenchMARLMATD3Peer65V333
                learner_cls = BenchMARLMATD3Peer65V333
            if args.canonical_v332:
                from uav_network.algorithms.baselines.benchmarl_matd3_zhang3_v332 import BenchMARLMATD3Zhang3V332
                learner_cls = BenchMARLMATD3Zhang3V332
            if args.canonical_v331:
                from uav_network.algorithms.baselines.benchmarl_matd3_hello90_v331 import BenchMARLMATD3Hello90V331
                learner_cls = BenchMARLMATD3Hello90V331
        if args.matd3_actor_bn:
            from uav_network.algorithms.baselines.matd3_actor_bn import MATD3ActorBN
            learner_cls = MATD3ActorBN
        elif args.matd3_actor_hidden_bn:
            from uav_network.algorithms.baselines.matd3_actor_hidden_bn import MATD3ActorHiddenBN as learner_cls
        if args.resume is None:
            learner = learner_cls(
                cfg, observation_dim=obs_dim, state_dim=state_dim, device=args.learner_device,
            )
        else:
            learner = None
        replay = make_replay(args, hp, obs_dim, state_dim)
        result["replay_allocated_bytes"] = replay.allocated_bytes
        from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
        def encoded_obs():
            raw = wp.to_torch(world.buffers["obs"]).to(args.learner_device)
            masks = wp.to_torch(world.buffers["mask"]).to(args.learner_device, dtype=torch.float32)
            if args.actor_observation_mode in ("zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65"):
                from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
                local = local_ds_from_world_v280(world, learner_device=args.learner_device)
                if args.actor_observation_mode == "zhang_local55_building_fov":
                    from zhang_xue.gpu.zhang_building_fov_v285 import building_fov_from_world_v285
                    local_buildings = building_fov_from_world_v285(world, learner_device=args.learner_device)
                    return encode_actor_observation_v277(raw, masks, args.actor_observation_mode,
                                                        local_ds=local, building_fov=local_buildings)
                if args.actor_observation_mode == "zhang_obstacle_peer65":
                    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
                    if args.canonical_v336:
                        from zhang_xue.gpu.zhang_peer_fov_v336 import peer_fov_from_world_v336
                        peer = peer_fov_from_world_v336(world,learner_device=args.learner_device)
                        peer_radius = float(world.params.fov_radius_m)
                    else:
                        from zhang_xue.gpu.zhang_peer_fov_v333 import peer_fov_from_world_v333
                        peer = peer_fov_from_world_v333(world,learner_device=args.learner_device)
                        peer_radius = 200.0
                    return encode_actor_observation_v277(raw,masks,args.actor_observation_mode,
                        local_ds=local,
                        building_fov=obstacle3_from_world_v332(world,learner_device=args.learner_device),
                        peer_fov=peer,peer_fov_radius_m=peer_radius)
                if args.actor_observation_mode == "zhang_obstacle3_50":
                    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
                    triples = obstacle3_from_world_v332(world,learner_device=args.learner_device)
                    return encode_actor_observation_v277(raw,masks,args.actor_observation_mode,
                                                        local_ds=local,building_fov=triples)
                if args.actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60"):
                    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
                    centers = eq26_footprint_from_world_v287(world, learner_device=args.learner_device)
                    return encode_actor_observation_v277(raw, masks, args.actor_observation_mode,
                                                        local_ds=local, building_fov=centers)
                if args.actor_observation_mode == "zhang_eq26_local95":
                    from zhang_xue.gpu.zhang_eq26_nfz_v286 import eq26_obstacles_from_world_v286
                    centers = eq26_obstacles_from_world_v286(world, learner_device=args.learner_device)
                    return encode_actor_observation_v277(raw, masks, args.actor_observation_mode,
                                                        local_ds=local, building_fov=centers)
                return encode_actor_observation_v277(raw, masks, args.actor_observation_mode, local_ds=local)
            return encode_actor_observation_v277(raw, masks, args.actor_observation_mode)
        min_update_size = max(args.batch_size, int(args.learning_starts))
        from episode_metrics_v87 import CompletedEpisodeTracker, evaluate_policy_heldout
        ep_tracker = CompletedEpisodeTracker(args.envs, e_max_j=float(params.e_max_j), num_targets=int(params.num_targets))
        gpu_totals = torch.zeros(11, dtype=torch.int64, device=args.learner_device)
        v288_reward_totals = (torch.zeros(3,dtype=torch.float64,device=args.learner_device)
                              if args.zhang_reward_align_v288 else None)
        zhang_penalty_totals = (
            torch.zeros(3,dtype=torch.int64,device=args.learner_device)
            if args.zhang_reward_no_shield else None
        )
        comm_action_totals = torch.zeros(3,dtype=torch.int64,device=args.learner_device) if args.learned_communication else None
        comm_legal_totals = torch.zeros(3,dtype=torch.int64,device=args.learner_device) if args.learned_communication else None
        last_record = None
        previous_logged_totals = [0] * 11
        previous_logged_step = 0
        best_rank = None
        best_checkpoint = None
        start_step = 0
        identity=run_identity(
            args, runner_path=Path(__file__), scenario_path=args.scenario,
            learner_path=args.learner_config,
            model_path=(ROOT/"uav_network/algorithms/baselines/zhang55_learned_comm_matd3.py"
                        if args.learned_communication else
                        ROOT/"uav_network/algorithms/baselines/canonical_continuous.py"
                        if args.baseline_mode=="canonical_continuous" else None),
            device_name=(torch.cuda.get_device_name(0) if args.learner_device.startswith("cuda") or args.learner_device=="cuda" else str(args.learner_device)),
        )
        if args.resume is not None:
            bundle=read_full_state(args.resume,identity)
            start_step=int(bundle["vector_step"])
            if start_step>=args.steps:
                raise ValueError("P02 target total --steps must be greater than resume checkpoint step")
            learner=apply_full_state(
                bundle,learner_cls=learner_cls,device=args.learner_device,
                world=world,replay=replay,tracker=ep_tracker,gpu_totals=gpu_totals,
            )
            if args.target_episodes and int(gpu_totals[0].item()) >= args.target_episodes:
                raise ValueError("Resume state has already reached the episode goal")
            result=dict(bundle["result"])
            result["steps"] = args.steps
            result["p02_operational_mode"] = dict(result["p02_operational_mode"])
            result["p02_operational_mode"]["resume_requested"] = True
            result["status"]="RUNNING"
            result["resume_from"]=str(args.resume)
            result["resume_from_vector_step"]=start_step
            result["target_total_steps"]=args.steps
            result["integration_pass"]=False
            result["validation_history"]=list(result.get("validation_history",[]))
            previous_logged_totals=list(bundle["previous_logged_totals"])
            previous_logged_step=int(bundle["previous_logged_step"])
            last_record=bundle["last_record"]
            best_rank=tuple(bundle["best_rank"]) if bundle["best_rank"] is not None else None
            best_checkpoint=Path(bundle["best_checkpoint"]) if bundle["best_checkpoint"] else None
            if best_checkpoint is not None and not best_checkpoint.is_file():
                raise ValueError("P02 resume missing previous best validation checkpoint: "+str(best_checkpoint))
            world.guard()  # fail closed on malformed restored Warp environment
        def sync_totals():
            if gpu_totals is None:
                return
            tot = gpu_totals.cpu().tolist()
            result["episodes_ended_total"] = tot[0]
            result["termination_reason_counts"] = dict(zip(
                ("safety_failed", "all_uavs_depleted", "all_targets_confirmed_at_gcs", "horizon_truncated"), tot[1:5]))
            result["safety_failure_type_counts"] = dict(zip(
                ("boundary_collision", "building_collision", "uav_pair_collision",
                 "braking_margin_warning", "invalid_action", "pair_2step_lookahead"), tot[5:11]))
            result["counts_complete_for_recorded_world_steps"] = True
        for i in range(start_step,args.steps):
            old = encoded_obs()
            state = old.reshape(args.envs, -1)
            if i*args.envs < args.uniform_warmup_transitions:
                action=uniform_warmup_action(old)
                if args.learned_communication:
                    from uav_network.algorithms.core.action_types import Action
                    # Sample categorical communication uniformly among *legal local actions*.
                    # The original warmup helper is XY-only; do not leak its GCS heuristic
                    # into the learned communication experiment's replay distribution.
                    valid=old[...,-3:].float()
                    destination=torch.multinomial(valid.reshape(-1,3),1).reshape(args.envs,6)
                    destination=torch.where(old[...,9]>0.5,destination,torch.zeros_like(destination))
                    action=Action(action.continuous,destination)
                result["uniform_random_exploration_rows"] += args.envs
            else:
                action = learner.act_batch(old, deterministic=False, return_tensors=True)
            if args.learned_communication:
                comm_action_totals += torch.bincount(
                    action.destination.to(args.learner_device).long().reshape(-1),minlength=3)
                comm_legal_totals += (old[...,-3:]>0.5).long().sum(dim=(0,1))
            act_cont = action.continuous.to(args.world_device).contiguous()
            act_dest = action.destination.to(device=args.world_device, dtype=torch.int32).contiguous()
            world.step(wp.from_torch(act_cont, dtype=wp.float32), wp.from_torch(act_dest, dtype=wp.int32))
            if args.zhang_reward_align_v288:
                b=world.buffers
                v288_reward_totals += torch.stack((
                    wp.to_torch(b['v288_cognitive_bonus']).to(args.learner_device,dtype=torch.float64).sum(),
                    wp.to_torch(b['v288_discovery_bonus']).to(args.learner_device,dtype=torch.float64).sum(),
                    wp.to_torch(b['v288_discoveries']).to(args.learner_device,dtype=torch.float64).sum()))
            if args.zhang_reward_no_shield:
                zhang_penalty_totals += wp.to_torch(world.buffers["zhang_violations"]).to(
                    device=args.learner_device,dtype=torch.int64).sum(dim=0)
            nextobs = encoded_obs()
            nextstate = nextobs.reshape(args.envs, -1)
            rew = wp.to_torch(world.buffers["reward"]).to(args.learner_device, dtype=torch.float32).clone()
            term = wp.to_torch(world.buffers["terminated"]).to(args.learner_device, dtype=torch.float32).clone()
            trunc = wp.to_torch(world.buffers["truncated"]).to(args.learner_device, dtype=torch.float32).clone()
            t_reason = wp.to_torch(world.buffers["termination_reason"]).to(args.learner_device).clone()
            s_reason = wp.to_torch(world.buffers["safety_reason"]).to(args.learner_device).clone()
            if args.v323_network_candidate:
                # V323 diagnostic-only: exact overflow source instead of a vague aggregate.
                faults=world.network.data["overflow"].numpy()
                if int((faults!=0).sum())>0:
                    from collections import Counter
                    import numpy as np
                    net=world.network.data
                    idx=np.flatnonzero(faults!=0)
                    diag={"vector_step":i+1,"overflow_world_count":len(idx),
                          "fault_histogram":dict((str(k),int(v)) for k,v in Counter(faults.tolist()).items()),
                          "sources":{name:{"nonzero_worlds":int(np.count_nonzero(net[name].numpy())),
                                           "bad_world_min":float(net[name].numpy()[idx].min()),
                                           "bad_world_max":float(net[name].numpy()[idx].max())}
                                     for name in ("dsdv_control_lost","event_count","stats_control_generated_v312","dsdv_trigger_generated","dsdv_trigger_rebroadcast","stats_mac_ack","stats_drop")},
                          "sample_bad_worlds":[]}
                    for e0 in idx[:min(6,len(idx))]:
                        j=int(e0)
                        diag["sample_bad_worlds"].append({"e":j,"now":int(net["now"].numpy()[j]),
                          "event_count":int(net["event_count"].numpy()[j]),
                          "control_lost":int(net["dsdv_control_lost"].numpy()[j]),
                          "dsdv_ctrl_count":net["dsdv_ctrl_count"].numpy()[j].tolist(),
                          "q_count":net["q_count"].numpy()[j].tolist(),
                          "hello_pending":net["hello_pending"].numpy()[j].tolist()})
                    path=args.output.with_suffix('.v323_overflow.json')
                    path.write_text(json.dumps(diag,indent=2)+'\n')
                    print('V323_OVERFLOW_FORENSICS',path,diag['fault_histogram'],flush=True)
            require_no_warp_overflow(world, i + 1)
            result["overflow_checked_steps"] = i + 1
            stored = _store_transitions(
                replay, old, state, action, rew, nextobs, nextstate, term,
                world, params, args.learner_device,
                args.replay_action_mode, float(args.shield_penalty_lambda), return_details=True,
            )
            result["dual_penalty_transitions_added"] += stored["extra_rows"]
            result["true_transition_count"] = (i + 1) * args.envs
            result["replay_rows_inserted"] = result.get("replay_rows_inserted", 0) + args.envs + stored["extra_rows"]
            ep_tracker.record_step_world(world, rew, (term + trunc).clamp(max=1.0), t_reason)
            world.auto_reset_gpu()
            step_vec = torch.stack((
                (term + trunc).clamp(max=1.0).to(torch.int64).sum(),
                ((t_reason & 1) != 0).to(torch.int64).sum(),
                ((t_reason & 2) != 0).to(torch.int64).sum(),
                ((t_reason & 4) != 0).to(torch.int64).sum(),
                ((t_reason & 8) != 0).to(torch.int64).sum(),
                ((s_reason & 1) != 0).to(torch.int64).sum(),
                ((s_reason & 2) != 0).to(torch.int64).sum(),
                ((s_reason & 4) != 0).to(torch.int64).sum(),
                ((s_reason & 8) != 0).to(torch.int64).sum(),
                ((s_reason & 16) != 0).to(torch.int64).sum(),
                ((s_reason & 32) != 0).to(torch.int64).sum(),
            ))
            gpu_totals += step_vec
            episode_goal_reached = bool(args.target_episodes and int(gpu_totals[0].item()) >= args.target_episodes)
            if reward_journal is not None:reward_journal.capture(i + 1, args.envs, rew)
            should_log = ((i + 1) % args.log_interval == 0 or i + 1 == args.steps or episode_goal_reached)
            step_updates = []
            result["world_steps"] = i + 1
            if result["true_transition_count"] >= min_update_size and len(replay) >= args.batch_size:
                for _ in range(args.updates_per_step):
                    metrics = {k: float(v) for k, v in learner.update(replay.sample(args.batch_size)).items()}
                    if not all(math.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError("non-finite learner metrics")
                    step_updates.append(metrics)
                    result["updates"] += 1
                    if forensic is not None:
                        forensic.capture(i + 1, args.envs, result["updates"], metrics)
            if should_log:
                if forensic is not None:forensic.flush()
                if reward_journal is not None:reward_journal.flush()
                cumulative = gpu_totals.cpu().tolist()
                sv = [x - y for x, y in zip(cumulative, previous_logged_totals)]
                window_start = previous_logged_step + 1
                previous_logged_totals, previous_logged_step = cumulative, i + 1
                step_tr = {
                    "safety_failed": sv[1], "all_uavs_depleted": sv[2],
                    "all_targets_confirmed_at_gcs": sv[3], "horizon_truncated": sv[4],
                }
                step_sr = {
                    "boundary_collision": sv[5], "building_collision": sv[6],
                    "uav_pair_collision": sv[7], "braking_margin_warning": sv[8],
                    "invalid_action": sv[9], "pair_2step_lookahead": sv[10],
                }
                step_result = {
                    "vector_step": i + 1, "true_transition_count": (i + 1) * args.envs,
                    "counts_scope": "since_previous_progress_record",
                    "window_start_vector_step": window_start,
                    "cumulative_episode_count": cumulative[0],
                    "training_reward_mean": float(stored["training_reward"].mean().item()),
                    "shield_cost_mean": float(stored["shield_cost"].mean().item()),
                    "mean_reward": float(rew.mean().item()), "episodes_ended": sv[0],
                    "termination_reason_counts": step_tr, "safety_failure_type_counts": step_sr,
                }
                if step_updates:
                    step_result["updates"] = step_updates
                last_record = step_result
                with args.output.with_suffix(".progress.jsonl").open("a") as progress:
                    progress.write(json.dumps(step_result, allow_nan=False) + "\n")
            if args.eval_interval and ((i+1)%args.eval_interval==0 or i+1==args.steps or episode_goal_reached):
                with isolated_rng():
                    validation=evaluate_policy_heldout(
                        learner,args.scenario,args.scenario_set,
                        episodes=args.validation_episodes,eval_seed=args.validation_seed,
                        horizon=int(params.horizon),world_device=args.world_device,
                        learner_device=args.learner_device,
                        strict_braking_terminate=bool(args.strict_braking_terminate),
                        actor_observation_mode=args.actor_observation_mode,
                        zhang_force_action=bool(args.zhang_force_action),
                        zhang_reward_no_shield=bool(args.zhang_reward_no_shield),
                        zhang_reward_align_v288=bool(args.zhang_reward_align_v288),
                        uavnetsim_warp_a2a_v298=bool(args.uavnetsim_warp_a2a_v298),
                        e2e_window=int(args.e2e_window),
                    )
                rank=validation_rank(validation)
                row={"vector_step":i+1,
                     "true_transition_count":(i+1)*args.envs,
                     "world_seed":args.seed,"envs":args.envs,
                     "algorithm":args.algorithm,
                     "score_rank":list(rank),"evaluation":validation}
                if args.save_validation_snapshots:
                    import hashlib
                    snapshot_dir=args.save_checkpoint.parent/(args.save_checkpoint.stem+".eval_snapshots")
                    snapshot_dir.mkdir(parents=True,exist_ok=True)
                    snapshot_path=snapshot_dir/("step"+str(i+1).zfill(8)+".pt")
                    if snapshot_path.exists():
                        raise FileExistsError("refuse to overwrite immutable validation snapshot "+str(snapshot_path))
                    save_model_atomic(learner,snapshot_path)
                    sha=hashlib.sha256()
                    with snapshot_path.open("rb") as checkpoint_reader:
                        for chunk in iter(lambda:checkpoint_reader.read(2*1024*1024),b""):
                            sha.update(chunk)
                    row["model_snapshot_path"]=str(snapshot_path)
                    row["model_snapshot_sha256"]=sha.hexdigest()
                    row["model_snapshot_bytes"]=snapshot_path.stat().st_size
                result["validation_history"].append(row)
                with args.output.with_suffix(".validation.jsonl").open("a") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
                if best_rank is None or rank>best_rank:
                    best_rank=rank
                    best_checkpoint=args.save_checkpoint.with_name(args.save_checkpoint.stem+".best.pt")
                    save_model_atomic(learner,best_checkpoint)
                    result["best_validation_checkpoint"]=str(best_checkpoint)
                    result["best_validation_score_rank"]=list(best_rank)
                    result["best_validation_at_vector_step"]=i+1
            if args.checkpoint_interval and ((i+1)%args.checkpoint_interval==0 or i+1==args.steps or episode_goal_reached):
                model_path=args.save_checkpoint.with_name(args.save_checkpoint.stem+".latest.pt")
                save_model_atomic(learner,model_path)
                result["periodic_model_checkpoint"]=str(model_path)
                result["periodic_state_checkpoint"]=str(args.state_checkpoint)
                result["last_full_state_saved_at_vector_step"]=i+1
                info=save_full_state(
                    args.state_checkpoint,identity=identity,learner=learner,
                    world=world,replay=replay,tracker=ep_tracker,gpu_totals=gpu_totals,
                    vector_step=i+1,result=result,previous_totals=previous_logged_totals,
                    previous_step=previous_logged_step,last_record=last_record,
                    best_rank=best_rank,best_checkpoint=best_checkpoint,
                )
                result["last_full_state_size_bytes"]=info["size_bytes"]
            if episode_goal_reached: break
        sync_totals()
        result["episode_target_met"] = not args.target_episodes or result["episodes_ended_total"] >= args.target_episodes
        if not result["episode_target_met"]: raise RuntimeError("Episode goal not reached within the maximum vector steps")
        result["final_world_invariants"] = world.guard()
        result["cuda_peak_memory_bytes"] = {
            dev: {
                "max_allocated": int(torch.cuda.max_memory_allocated(0 if dev == "cuda" else int(dev.split(":")[1]))),
                "max_reserved": int(torch.cuda.max_memory_reserved(0 if dev == "cuda" else int(dev.split(":")[1]))),
            }
            for dev in sorted(set((args.world_device, args.learner_device)))
            if dev == "cuda" or dev.startswith("cuda:")
        }
        if any(not torch.isfinite(p).all() for p in learner.parameters()):
            raise FloatingPointError("non-finite final model parameters")
        if args.learned_communication:
            labels=("SILENT","GCS","PEER")
            result["learned_comm_action_counts"] = dict(zip(labels,comm_action_totals.cpu().tolist()))
            result["learned_comm_legal_counts"] = dict(zip(labels,comm_legal_totals.cpu().tolist()))
        if args.zhang_reward_no_shield:
            entry,collision,outside=zhang_penalty_totals.cpu().tolist()
            result["zhang_penalty_event_counts"]={
                "building_entry":int(entry),"pair_agent_violations":int(collision),
                "outside_AoI":int(outside),
            }
            result["zhang_penalty_total_from_events"]=float(-30*(entry+collision)-20*outside)
        result["mission_snapshot"] = mission_snapshot(world)
        if args.canonical_v313 or args.canonical_v331 or args.canonical_v332 or args.canonical_v333 or args.canonical_v334 or args.canonical_v336 or args.v323_network_candidate:
            from zhang_xue.gpu.metrics_v313 import read_production_metrics
            result["v313_episode_network_metrics"] = read_production_metrics(world.network)
        if args.v312_upstream_routing and not (args.canonical_v313 or args.canonical_v331 or args.canonical_v332 or args.canonical_v333 or args.canonical_v334 or args.canonical_v336 or args.v323_network_candidate):
            from zhang_xue.gpu.metrics_v312 import read_uavnetsim_gcs_metrics_v312
            net_metrics = read_uavnetsim_gcs_metrics_v312(world.network)
            rows=net_metrics.pop("rows")
            net_metrics["world_count"]=len(rows)
            net_metrics["worlds_with_invalid_cohort"]=sum(1 for row in rows if row["cohort_invalid"])
            net_metrics["worlds_with_unmatured_cohorts"]=sum(1 for row in rows if row["active_unmatured_cohorts_in_ring"]>0)
            net_metrics["offered_total"]=sum(row["generated_to_gcs"] for row in rows)
            net_metrics["delivered_total"]=sum(row["delivered_to_gcs"] for row in rows)
            net_metrics["pdr_percent_at_cutoff"]=100*net_metrics["delivered_total"]/max(1,net_metrics["offered_total"])
            net_metrics["sample_worlds"]=rows[:min(4,len(rows))]
            result["v312_upstream_metrics"]=net_metrics
        result["completed_episodes_summary"] = ep_tracker.summary()
        if args.save_checkpoint is not None:
            args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            learner.save(args.save_checkpoint)
            result["saved_checkpoint"] = str(args.save_checkpoint)
        if args.eval_episodes > 0:
            if args.matd3_actor_bn or args.matd3_actor_hidden_bn: learner.start_eval_diagnostics()
            result["heldout_evaluation"] = evaluate_policy_heldout(
                learner, args.scenario, args.scenario_set,
                episodes=int(args.eval_episodes), eval_seed=int(args.eval_seed),
                horizon=int(params.horizon), world_device=args.world_device,
                learner_device=args.learner_device,
                strict_braking_terminate=bool(args.strict_braking_terminate),
                actor_observation_mode=args.actor_observation_mode,
                zhang_force_action=bool(args.zhang_force_action),
                        zhang_reward_no_shield=bool(args.zhang_reward_no_shield),
                        zhang_reward_align_v288=bool(args.zhang_reward_align_v288),
                        uavnetsim_warp_a2a_v298=bool(args.uavnetsim_warp_a2a_v298),
                        e2e_window=int(args.e2e_window),
                        production_v313=bool(args.canonical_v313 or args.canonical_v331 or args.canonical_v332 or args.canonical_v333 or args.canonical_v334 or args.canonical_v336),
                        shared_height_fov_v336=bool(args.canonical_v336),
            )
            if args.matd3_actor_bn or args.matd3_actor_hidden_bn: result["actor_eval_diagnostics"] = learner.end_eval_diagnostics()
        if args.zhang_reward_align_v288:
            values=v288_reward_totals.cpu().tolist()
            result['v288_reward_diagnostics']={
                'cognitive_reward_total':values[0],
                'target_crossing_reward_total':values[1],
                'target_upcrossing_events':int(values[2]),
                'reward_matches_paper_concept_not_full_paper_mdp':True,
                'gcs_delivery_aoi_bonus_retained':True,
            }
        result["integration_pass"] = True
        if args.zhang_reward_align_v288:
            # In no-shield Zhang mode, entering buildings, leaving the AoI,
            # and violating UAV spacing are PENALIZED but do not necessarily
            # terminate an episode. Never report such a run as safety PASS.
            violations = result["zhang_penalty_event_counts"]
            result["safety_violation_free"] = not any(int(v) > 0 for v in violations.values())
            result["safety_gate_definition"] = (
                "zero safety terminations AND zero building_entry, "
                "pair_agent_violations and outside_AoI event counts")
            result["safety_gate_pass"] = (
                result["termination_reason_counts"]["safety_failed"] == 0
                and result["safety_violation_free"])
        else:
            result["safety_gate_pass"] = result["termination_reason_counts"]["safety_failed"] == 0
        result["learning_updates_executed"] = result["updates"] > 0
        result["scientific_status"] = "CONVERGENCE_AND_MISSION_SUCCESS_UNPROVEN"
        result["stop_reason"] = "episode_target" if args.target_episodes else "vector_step_cap"
        result["replay_formulation"] = (
            "UNSHIELDED_FORCE_WITH_ZHANG_COLLISION_REWARD" if args.zhang_reward_no_shield else
            "SHIELDED_ENVIRONMENT_MDP" if args.replay_action_mode == "raw" else
            "ADAPTION_PENALTY_OBJECTIVE" if args.replay_action_mode == "raw_penalized" else
            "EXPERIMENTAL_RELABELLED_SAFE_ACTION_TUPLES")
        result["safe_action_relabelling_idempotence_certified"] = False
        result["status"] = "V84_ROLLOUT_COMPLETED"
        result["final_record"] = last_record
    except Exception as exc:
        if result["status"] == "RUNNING":
            result["status"] = "FAIL"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        if gpu_totals is not None and "sync_totals" in locals():
            try:
                sync_totals()
            except Exception as counter_error:
                result["counts_complete_for_recorded_world_steps"] = False
                result["counter_readback_error"] = str(counter_error)
    finally:
        if forensic is not None:forensic.close()
        if reward_journal is not None:reward_journal.close()
        result["elapsed_s"] = round(time.time() - start, 3)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "V84_ROLLOUT_COMPLETED" else (3 if result["status"].startswith("BLOCKED") else 1)
if __name__ == "__main__":
    sys.exit(main())
