"""V177 verified canonical model parameter counts + completed-episode metrics.

Pure metadata/aggregation; no actor, critic, reward, physics, network or gradient
changes. Counts all six independent actors and twin online critics (not just
one UAV); differentiates frozen target copies and inference-only actors.
"""
from __future__ import annotations

import math

_TRAIN_FIELDS={
    "team_coverage_legal_pct":"train_episode_team_coverage_legal_pct_mean",
    "gcs_delivered_coverage_pct":"train_episode_gcs_delivered_coverage_pct_mean",
    "gcs_delivered_coverage_legal_pct":"train_episode_gcs_delivered_coverage_legal_pct_mean",
    "false_confirmed_cells":"train_episode_false_confirmed_cells_mean",
    "full15_success":"train_episode_full15_success_mean",
    "safety_failed":"train_episode_safety_failed_mean",
}
_OPTIONAL_LOCAL_DS_FIELDS={
    "local_targets_found":"train_episode_local_targets_found_mean",
    "local_target_discovery_pct":"train_episode_local_target_discovery_pct_mean",
    "ds_uav_ignorance_legal_mean":"train_episode_ds_uav_ignorance_legal_mean",
    "ds_gcs_ignorance_legal_mean":"train_episode_ds_gcs_ignorance_legal_mean",
}


def model_parameter_counts(model)->dict:
    if (model.algorithm not in ("matd3","masac")
        or model.baseline_mode!="canonical_continuous"
        or (model.obs_dim,model.state_dim,model.num_uavs,model.act_dim)!=(553,3318,6,2)):
        raise ValueError("Model parameter accounting requires canonical frozen V157 six-UAV XY2 model")

    def count(mod):
        return sum(int(p.numel()) for p in mod.parameters())
    actors=count(model.actors)
    actor_each=[count(actor) for actor in model.actors]
    if len(actor_each)!=6 or len(set(actor_each))!=1:
        raise ValueError("Expected six identically shaped UAV actor inputs (shared or independent)")
    critics=count(model.critics_q1)+count(model.critics_q2)
    targets=count(model.target_q1)+count(model.target_q2)
    if model.algorithm=="matd3":
        targets+=count(model.target_actors)
        alpha=0
    else:
        alpha=int(model.log_alpha.numel())
    trainable=sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    if trainable!=actors+critics+alpha:
        raise ValueError("Canonical trainable actor/critic/entropy parameter count drift")
    if targets<=0 or actors<=0 or critics<=0:
        raise ValueError("Nonpositive model weights")
    return dict(
        schema="V177_MODEL_PARAMETER_COUNTS",
        algorithm=str(model.algorithm),
        num_uavs=int(model.num_uavs),
        observation_dim=int(model.obs_dim),
        state_dim=int(model.state_dim),
        action_dim=int(model.act_dim),
        actor_parameters_per_uav=int(actor_each[0]),
        actor_parameters_total=int(actors),
        actor_shared_flag=1 if getattr(model,"shared_actor",False) else 0,
        actor_unique_networks=1 if getattr(model,"shared_actor",False) else 6,
        online_critic_parameters_total=int(critics),
        entropy_parameters_total=int(alpha),
        target_parameters_total=int(targets),
        trainable_parameters_total=int(trainable),
        total_parameters_including_targets=int(trainable+targets),
    )


def completed_episode_fields(tracker,*,completed:int,new_count:int)->dict:
    """Per-completed-episode means; MUST NOT substitute active-world step means.

    All keys are already tracked by CompletedEpisodeTracker before auto-reset;
    this adds no Warp readbacks, no new ground-truth information or reward.
    """
    if not (isinstance(completed,int) and isinstance(new_count,int)
            and 0<=new_count<=completed):
        raise ValueError("Invalid completed episode window")
    if new_count==0:
        return {}
    begin=completed-new_count
    out={}
    for source,destination in {**_TRAIN_FIELDS,**_OPTIONAL_LOCAL_DS_FIELDS}.items():
        if source in _OPTIONAL_LOCAL_DS_FIELDS and source not in tracker.records:
            continue
        seq=tracker.records.get(source)
        if seq is None or len(seq)!=completed:
            raise ValueError("incomplete completed-episode metric records: "+source)
        values=[float(v) for v in seq[begin:completed]]
        if len(values)!=new_count or not all(math.isfinite(v) for v in values):
            raise ValueError("incomplete/nonfinite completed-episode metric: "+source)
        if source in ("safety_failed","full15_success") and not all(v in (0.,1.) for v in values):
            raise ValueError("Invalid completed episode binary metric: "+source)
        if source.endswith("pct") and not all(0<=v<=100 for v in values):
            raise ValueError("Invalid completed episode coverage percent: "+source)
        if source in ("false_confirmed_cells","local_targets_found") and not all(v>=0 for v in values):
            raise ValueError("Invalid count")
        if source=="local_targets_found" and not all(v<=15 and v.is_integer() for v in values):
            raise ValueError("Invalid unique target count")
        if source.startswith("ds_") and not all(0<=v<=1 for v in values):
            raise ValueError("Invalid ignorance mass")
        out[destination]=sum(values)/new_count
    return out
