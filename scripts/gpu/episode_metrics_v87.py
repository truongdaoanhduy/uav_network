"""V87 Pre-reset completed-episode metrics tracker (with IQM) & held-out deterministic evaluator.

Fixes the V86 E64x900 evaluation blind spot where `mission_snapshot(world)` ran AFTER
`world.auto_reset_gpu()`, reading freshly-reset 0%-delivery worlds instead of the 52–63
episodes that just completed at step 900.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def compute_iqm(values) -> float:
    """Interquartile Mean (Agarwal et al., NeurIPS 2021 rliable): mean of middle 50%."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = int(arr.size)
    if n == 0:
        return 0.0
    lower, upper = 0.25 * n, 0.75 * n
    idx = np.arange(n, dtype=np.float64)
    w = np.maximum(0.0, np.minimum(idx + 1.0, upper) - np.maximum(idx, lower))
    return float(np.dot(w, arr) / (upper - lower))


def summarize_series(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0, "iqm": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "iqm": compute_iqm(arr),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def coverage_percentages(own_observed, gcs_received, legal_indices) -> Dict[str, np.ndarray]:
    """Four explicit area-coverages, no oracle truth or claim of target confirmation.

    Rows are worlds and columns are cells. LEGAL cells are only those valid
    for target placement (centers outside building footprints). All received
    means at least one actual GCS DATA ledger receipt, not only sensed locally.
    """
    own=np.asarray(own_observed, dtype=np.bool_)
    gcs=np.asarray(gcs_received, dtype=np.bool_)
    # V240 fix: preserve a per-world boolean legal mask. Casting bool->intp
    # before the ndim/type dispatch made this branch unreachable and crashed
    # the first completed episode in randomized building scenarios.
    legal=np.asarray(legal_indices)
    if own.ndim != 2 or own.shape != gcs.shape:
        raise ValueError("Coverage masks must be same (envs, cells) shape")
    if legal.ndim == 1:
        if legal.dtype.kind not in ("i", "u"):
            raise ValueError("legal_indices as 1D ids must be integer")
        legal=legal.astype(np.intp,copy=False)
        if legal.size == 0 or np.any((legal<0)|(legal>=own.shape[1])) or len(np.unique(legal))!=len(legal):
            raise ValueError("Illegal or duplicate legal cell indexes")
        team_legal = own[:,legal].mean(1)*100.0
        gcs_legal = gcs[:,legal].mean(1)*100.0
    elif legal.shape == own.shape and legal.dtype == np.bool_:
        # V230: no single global legal-area list exists with randomized buildings.
        denominator = legal.sum(1)
        if (denominator <= 0).any():
            raise ValueError("V230 world has no legal target-placement cells")
        team_legal = (own & legal).sum(1) / denominator * 100.0
        gcs_legal = (gcs & legal).sum(1) / denominator * 100.0
    else:
        raise ValueError("legal_indices must be 1D ids or per-world boolean grid")
    return {
        "team_coverage_pct": own.mean(1)*100.0,
        "team_coverage_legal_pct": team_legal,
        "gcs_delivered_coverage_pct": gcs.mean(1)*100.0,
        "gcs_delivered_coverage_legal_pct": gcs_legal,
    }


class CompletedEpisodeTracker:
    """Tracks per-env running return/length and snapshots completed worlds BEFORE auto_reset."""

    def __init__(self, num_envs: int, e_max_j: float = 180_000.0,
                 num_targets: int = 15, include_local_ds: bool = False):
        if type(include_local_ds) is not bool:
            raise ValueError("include_local_ds must be opt-in boolean")
        self.include_local_ds = include_local_ds
        self.num_envs = int(num_envs)
        self.e_max_j = float(e_max_j)
        self.num_targets = int(num_targets)
        self.running_return = np.zeros(self.num_envs, dtype=np.float64)
        self.running_length = np.zeros(self.num_envs, dtype=np.int64)
        self.records: Dict[str, List[float]] = {
            "return": [],
            "length": [],
            "gcs_delivery_pct": [],
            "false_confirmed_cells": [],
            "team_coverage_pct": [],
            "team_coverage_legal_pct": [],
            "gcs_delivered_coverage_pct": [],
            "gcs_delivered_coverage_legal_pct": [],
            "battery_pct": [],
            f"full{self.num_targets}_success": [],
            "safety_failed": [],
        }
        if self.include_local_ds:
            for key in ("local_targets_found","local_target_discovery_pct",
                        "ds_uav_ignorance_legal_mean","ds_gcs_ignorance_legal_mean"):
                self.records[key] = []

    def record_step_np(
        self,
        reward,
        done,
        termination_reason,
        gcs_tp_counts,
        gcs_fp_counts,
        coverage_pct,
        battery_pct,
        *,
        team_legal_coverage_pct=None,
        gcs_legal_coverage_pct=None,
        gcs_coverage_pct=None,
        local_targets_found=None,
        ds_uav_ignorance_legal_mean=None,
        ds_gcs_ignorance_legal_mean=None,
    ) -> int:
        """Pure-NumPy update called BEFORE `auto_reset_gpu()`. Returns newly completed count."""
        rew = np.asarray(reward, dtype=np.float64)
        dn = np.asarray(done, dtype=np.float64) > 0.5
        tr = np.asarray(termination_reason, dtype=np.int64)
        self.running_return += rew
        self.running_length += 1
        idxs = np.nonzero(dn)[0]
        self.last_completed_env_ids = [int(v) for v in idxs]
        # Observational termination masks, preserved before any world auto-reset.
        self.last_completed_termination_masks = [int(tr[v]) for v in idxs]
        if idxs.size == 0:
            return 0
        tp = np.asarray(gcs_tp_counts, dtype=np.float64)
        fp = np.asarray(gcs_fp_counts, dtype=np.float64)
        cov = np.asarray(coverage_pct, dtype=np.float64)
        bat = np.asarray(battery_pct, dtype=np.float64)
        add_values = {
            "team_coverage_legal_pct": team_legal_coverage_pct,
            "gcs_delivered_coverage_legal_pct": gcs_legal_coverage_pct,
            "gcs_delivered_coverage_pct": gcs_coverage_pct,
        }
        for k, values in list(add_values.items()):
            if values is not None:
                arr=np.asarray(values,dtype=np.float64)
                if arr.shape!=(self.num_envs,) or not np.isfinite(arr).all() or ((arr<0)|(arr>100)).any():
                    raise ValueError("Invalid episode coverage metric: "+k)
                add_values[k]=arr
        local=None
        if self.include_local_ds:
            raw=(local_targets_found,ds_uav_ignorance_legal_mean,
                 ds_gcs_ignorance_legal_mean)
            if any(v is None for v in raw):
                raise ValueError("local DS metric arrays missing for completed episode")
            arrays=[np.asarray(v,dtype=np.float64) for v in raw]
            if any(a.shape!=(self.num_envs,) or not np.isfinite(a).all() for a in arrays):
                raise ValueError("invalid local DS metric shapes/values")
            found,uav_u,gcs_u=arrays
            if (np.any((found[idxs]<0)|(found[idxs]>self.num_targets))
                or not np.allclose(found[idxs],np.rint(found[idxs]),atol=1e-5)
                or np.any((uav_u[idxs]<-1e-5)|(uav_u[idxs]>1+1e-5))
                or np.any((gcs_u[idxs]<-1e-5)|(gcs_u[idxs]>1+1e-5))):
                raise ValueError("invalid local targets or DS ignorance at completed episode")
            local=arrays
        for e in idxs:
            self.records["return"].append(float(self.running_return[e]))
            self.records["length"].append(float(self.running_length[e]))
            self.records["gcs_delivery_pct"].append(float(tp[e] / max(1, self.num_targets) * 100.0))
            self.records["false_confirmed_cells"].append(float(fp[e]))
            self.records["team_coverage_pct"].append(float(cov[e]))
            for metric, values in add_values.items():
                if values is not None:
                    self.records[metric].append(float(values[e]))
            self.records["battery_pct"].append(float(bat[e]))
            self.records[f"full{self.num_targets}_success"].append(1.0 if (tr[e] & 4) != 0 else 0.0)
            self.records["safety_failed"].append(1.0 if (tr[e] & 1) != 0 else 0.0)
            if local is not None:
                f,mu_u,mu_g=local
                self.records["local_targets_found"].append(float(f[e]))
                self.records["local_target_discovery_pct"].append(
                    float(f[e]/max(1,self.num_targets)*100.0))
                self.records["ds_uav_ignorance_legal_mean"].append(float(mu_u[e]))
                self.records["ds_gcs_ignorance_legal_mean"].append(float(mu_g[e]))
            self.running_return[e] = 0.0
            self.running_length[e] = 0
        return int(idxs.size)

    def record_step_world(self, world, rew_t, done_t, t_reason_t) -> int:
        """Torch/Warp wrapper: only copies to host on steps where at least one episode ended."""
        import torch
        import warp as wp

        rew_np = rew_t.detach().cpu().numpy()
        dn_np = done_t.detach().cpu().numpy()
        if not np.any(dn_np > 0.5):
            self.last_completed_env_ids = []
            self.last_completed_termination_masks = []
            self.running_return += rew_np
            self.running_length += 1
            return 0
        b, n = world.buffers, world.network.data
        tp = wp.to_torch(b["gcs_tp_active"]).float().sum(-1).cpu().numpy()
        fp = wp.to_torch(b["gcs_fp"]).float().sum(-1).cpu().numpy()
        gen = wp.to_torch(n["ledger_gen"])
        ids = torch.arange(6, device=gen.device)
        own_seen=(gen[:, ids, ids] >= 0).any(1)
        cov = (own_seen.float().mean(-1) * 100.0).cpu().numpy()
        gcs_seen=(wp.to_torch(n["gcs_latest"]) >= 0)
        if bool(world.params.random_geometry):
            legal_idx=wp.to_torch(b["target_legal_mask"]).cpu().numpy().astype(np.bool_)
        else:
            legal_idx=wp.to_torch(world.legal).cpu().numpy()
        areas=coverage_percentages(own_seen.cpu().numpy(),gcs_seen.cpu().numpy(),legal_idx)
        bat = (wp.to_torch(b["battery"]).float().mean(-1) / self.e_max_j * 100.0).cpu().numpy()
        tr_np = t_reason_t.detach().cpu().numpy()
        extra={}
        if self.include_local_ds:
            # One read-only GPU reduction only when episodes end; frozen DS
            # kernels/actors/reward are left byte-identical.
            from scripts.gpu.v178_ds_monitor import observe_done_world
            observed=observe_done_world(world)
            extra=dict(local_targets_found=observed[:,0],
                ds_uav_ignorance_legal_mean=observed[:,1],
                ds_gcs_ignorance_legal_mean=observed[:,2])
        return self.record_step_np(
            rew_np,dn_np,tr_np,tp,fp,cov,bat,
            team_legal_coverage_pct=areas["team_coverage_legal_pct"],
            gcs_legal_coverage_pct=areas["gcs_delivered_coverage_legal_pct"],
            gcs_coverage_pct=areas["gcs_delivered_coverage_pct"],**extra)

    def summary(self) -> Dict[str, object]:
        return {
            "completed_episodes": len(self.records["return"]),
            "metrics": {k: summarize_series(v) for k, v in self.records.items()},
        }


def evaluate_policy_heldout(
    learner,
    scenario_path,
    scenario_overrides,
    *,
    episodes: int,
    eval_seed: int,
    horizon: int,
    world_device: str,
    learner_device: str,
    strict_braking_terminate: bool = False,
    include_local_ds_metrics: bool = False,
    actor_observation_mode: str = "full553",
    zhang_force_action: bool = False,
    zhang_reward_no_shield: bool = False,
    zhang_reward_align_v288: bool = False,
    uavnetsim_warp_a2a_v298: bool = False,
    e2e_window: int = 1,
    production_v313: bool = False,
    shared_height_fov_v336: bool = False,
) -> Dict[str, object]:
    """Run deterministic policy evaluation on independent held-out worlds (no training updates)."""
    import torch
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

    extra_network={
        'cw_inclusive_upper':0,'enable_strongest_capture':True,
        'e2e_window_per_destination':e2e_window,
    } if uavnetsim_warp_a2a_v298 else {}
    if production_v313:
        from scripts.gpu.train_fullflow import canonical_network_overrides
        extra_network=canonical_network_overrides()
    params = GPUWorldV80Params.from_yaml(
        scenario_path, envs=int(episodes), device=world_device, seed=int(eval_seed),
        scenario_overrides=tuple(scenario_overrides),
        horizon=int(horizon), strict_braking_terminate=bool(strict_braking_terminate),
        emit_pooled_observation=(actor_observation_mode not in ("zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65")),
        zhang_force_action=bool(zhang_force_action),
        zhang_reward_no_shield=bool(zhang_reward_no_shield),
        **extra_network,
    )
    if zhang_reward_align_v288:
        from dataclasses import replace as _replace_v288
        params=_replace_v288(params,r_tp=0.0,
            enforce_xue_blackout_c3_v395=False,
            zhang_require_truth_v395=False,
            zhang_once_per_cell_v387=False)
    if production_v313:
        from pathlib import Path
        from scripts.gpu.v311_uavnetsim_single_source import verify_v311_single_source
        from scripts.gpu.v312_uavnetsim_routing_contract import verify_v312_routing_source
        root=Path(__file__).resolve().parents[2]
        if (params.routing_profile!='dsdv' or params.enable_peer or
            params.enable_data_mule or params.queue_capacity!=200):
            raise ValueError('V313 heldout network must exactly match canonical training')
        verify_v311_single_source(root,params)
        verify_v312_routing_source(root,params)
    if uavnetsim_warp_a2a_v298 and (
        params.obstacle_model != "uavnetsim_a2a"
        or params.cw_inclusive_upper != 0
        or not params.enable_strongest_capture
    ):
        raise ValueError("V298 held-out evaluation requires verified UavNetSim A2A/CW/capture mode")
    # The standalone evaluator can run before any Warp world or launcher exists.
    # Initialize Warp before converting the first Torch CUDA stream.
    wp.init()
    if zhang_reward_align_v288:
        from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

    # V162: even initial Warp kernel launches (world reset, buffers and observation)
    # must follow the active Torch stream when the evaluator is entered under a
    # non-default CUDA stream. Same pattern used for world.step() below.
    _init_stream = (
        wp.stream_from_torch(torch.cuda.current_stream(torch.device(world_device)))
        if str(world_device).startswith("cuda") and torch.cuda.is_available()
        else None
    )
    if _init_stream is not None:
        with wp.ScopedStream(_init_stream):
            world = (WarpParallelMissionV288(params) if zhang_reward_align_v288
                     else WarpParallelMissionV80(params))
    else:
        world = (WarpParallelMissionV288(params) if zhang_reward_align_v288
                 else WarpParallelMissionV80(params))
    tracker = CompletedEpisodeTracker(int(episodes), e_max_j=float(params.e_max_j),
                                     num_targets=int(params.num_targets),include_local_ds=include_local_ds_metrics)
    finished = np.zeros(int(episodes), dtype=bool)

    if zhang_reward_align_v288:
        from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
    from zhang_xue.learners.actor_adapter import encode_actor_observation_v277

    def _obs():
        raw = wp.to_torch(world.buffers["obs"]).to(learner_device)
        masks = wp.to_torch(world.buffers["mask"]).to(learner_device, dtype=torch.float32)
        if actor_observation_mode in ("zhang_local55", "zhang_local55_building_fov", "zhang_eq26_local95", "zhang_eq26_footprint95", "zhang_eq26_footprint60", "zhang_obstacle3_50", "zhang_obstacle_peer65"):
            from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
            local = local_ds_from_world_v280(world, learner_device=learner_device)
            if actor_observation_mode == "zhang_local55_building_fov":
                from zhang_xue.gpu.zhang_building_fov_v285 import building_fov_from_world_v285
                features = building_fov_from_world_v285(world, learner_device=learner_device)
                return encode_actor_observation_v277(raw, masks, actor_observation_mode,
                                                    local_ds=local, building_fov=features)
            if actor_observation_mode == "zhang_obstacle_peer65":
                from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
                if shared_height_fov_v336:
                    from zhang_xue.gpu.zhang_peer_fov_v336 import peer_fov_from_world_v336
                    peer = peer_fov_from_world_v336(world,learner_device=learner_device)
                    peer_radius = float(world.params.fov_radius_m)
                else:
                    from zhang_xue.gpu.zhang_peer_fov_v333 import peer_fov_from_world_v333
                    peer = peer_fov_from_world_v333(world,learner_device=learner_device)
                    peer_radius = 200.0
                return encode_actor_observation_v277(raw,masks,actor_observation_mode,
                    local_ds=local,
                    building_fov=obstacle3_from_world_v332(world,learner_device=learner_device),
                    peer_fov=peer,peer_fov_radius_m=peer_radius)
            if actor_observation_mode == "zhang_obstacle3_50":
                from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
                features = obstacle3_from_world_v332(world,learner_device=learner_device)
                return encode_actor_observation_v277(raw,masks,actor_observation_mode,
                                                    local_ds=local,building_fov=features)
            if actor_observation_mode in ("zhang_eq26_footprint95", "zhang_eq26_footprint60"):
                from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
                centers = eq26_footprint_from_world_v287(world, learner_device=learner_device)
                return encode_actor_observation_v277(raw, masks, actor_observation_mode,
                                                    local_ds=local, building_fov=centers)
            if actor_observation_mode == "zhang_eq26_local95":
                from zhang_xue.gpu.zhang_eq26_nfz_v286 import eq26_obstacles_from_world_v286
                centers = eq26_obstacles_from_world_v286(world, learner_device=learner_device)
                return encode_actor_observation_v277(raw, masks, actor_observation_mode,
                                                    local_ds=local, building_fov=centers)
            return encode_actor_observation_v277(raw, masks, actor_observation_mode, local_ds=local)
        return encode_actor_observation_v277(raw, masks, actor_observation_mode)

    zhang_penalty_totals=torch.zeros(3,dtype=torch.int64,device=learner_device) if zhang_reward_no_shield else None
    overflow_checked_steps = 0
    for step_idx in range(int(horizon)):
        if finished.all():
            break
        obs = _obs()
        action = learner.act_batch(obs, deterministic=True, return_tensors=True)
        act_cont = action.continuous.to(world_device).contiguous()
        act_dest = action.destination.to(device=world_device, dtype=torch.int32).contiguous()
        # V161: PyTorch actor tensors and Warp simulation share the active stream.
        # Works for CUDA and leaves CPU semantics unchanged.
        _wp_stream = wp.stream_from_torch(torch.cuda.current_stream(act_cont.device)) if act_cont.is_cuda else None
        if _wp_stream is not None:
            with wp.ScopedStream(_wp_stream):
                world.step(wp.from_torch(act_cont, dtype=wp.float32), wp.from_torch(act_dest, dtype=wp.int32))
        else:
            world.step(wp.from_torch(act_cont, dtype=wp.float32), wp.from_torch(act_dest, dtype=wp.int32))
        if zhang_reward_no_shield:
            active=torch.as_tensor((~finished).astype(np.int64),device=learner_device)
            counts=wp.to_torch(world.buffers["zhang_violations"]).to(
                learner_device,dtype=torch.int64)
            zhang_penalty_totals+=(counts*active.unsqueeze(-1)).sum(dim=0)
        # V167 N002: fail closed on Warp sticky MAC event overflow during held-out evaluation.
        if hasattr(world, "network") and hasattr(world.network, "data") and "overflow" in world.network.data:
            ov = wp.to_torch(world.network.data["overflow"]).to(learner_device)
            active_ov = int((ov * torch.as_tensor((~finished).astype(np.int64), device=learner_device)).sum().item())
            overflow_checked_steps = step_idx + 1
            if active_ov > 0:
                raise RuntimeError(
                    f"Warp packet event/gen overflow during held-out evaluation at step={step_idx + 1}: "
                    f"active_overflow_worlds={active_ov}"
                )
        rew = wp.to_torch(world.buffers["reward"]).to(learner_device, dtype=torch.float32)
        done = wp.to_torch(world.buffers["done"]).to(learner_device, dtype=torch.float32)
        tr = wp.to_torch(world.buffers["termination_reason"]).to(learner_device)
        # Mask out already-finished envs so each held-out seed is counted exactly once.
        active_mask = torch.as_tensor((~finished).astype(np.float32), device=learner_device)
        tracker.record_step_world(world, rew * active_mask, done * active_mask, tr)
        finished |= (done.cpu().numpy() > 0.5)
    out = tracker.summary()
    # Report episode-level values for hierarchical / seed-stratified uncertainty.
    # Additive output only: it does not change the policy or the environment.
    out["episode_records"] = {key: list(values) for key,values in tracker.records.items()}
    out["eval_seed"] = int(eval_seed)
    out["eval_episodes_requested"] = int(episodes)
    out["deterministic"] = True
    out["world_params_zhang_force_action"] = bool(params.zhang_force_action)
    out["world_params_zhang_reward_no_shield"]=bool(params.zhang_reward_no_shield)
    if zhang_reward_no_shield:
        entry,collision,outside=zhang_penalty_totals.cpu().tolist()
        out["zhang_penalty_event_counts"]={
            "building_entry":int(entry),"pair_agent_violations":int(collision),
            "outside_AoI":int(outside),
        }
    out["overflow_checked_steps"] = int(overflow_checked_steps)
    if production_v313:
        from zhang_xue.gpu.metrics_v313 import read_production_metrics
        out["network_profile"]="V313_DSDV_A2A_CANONICAL"
        out["network_episode_metrics"]=read_production_metrics(
            world.network, terminal_worlds=finished,
        )
    return out
