"""V152 optional TX power and peer destination actions (CPU pilot only).
This is NOT learned packet next-hop routing. GCS route still uses HELLO/DV.
Warp backend with either new action is unsupported and fails closed.
"""
from __future__ import annotations
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import hashlib
import math
import yaml

V103_SHA = "3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5"
CANONICAL_SHA = "b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"

@dataclass(frozen=True)
class Power:
    enabled: bool = False
    fixed_w: float = 0.1
    min_w: float = 0.05
    max_w: float = 0.4

@dataclass(frozen=True)
class Relay:
    enabled: bool = False
    semantics: str = "learned_peer_destination"

@dataclass(frozen=True)
class Profile:
    schema_version: str = "v152_optional_actions_v1"
    backend: str = "warp"
    seed: int = 44
    movement_xy: bool = True
    tx_power: Power = Power()
    relay: Relay = Relay()

    @property
    def continuous_dim(self):
        return 3 if self.tx_power.enabled else 2

    @property
    def discrete_options(self):
        return 7 if self.relay.enabled else 3

    @property
    def label(self):
        return "xy" + ("_power" if self.tx_power.enabled else "") + ("_peer" if self.relay.enabled else "")

    def validate(self):
        if self.schema_version != "v152_optional_actions_v1":
            raise ValueError("Unknown profile schema")
        if type(self.movement_xy) is not bool or not self.movement_xy:
            raise ValueError("XY movement must be enabled")
        if self.backend not in ("cpu","warp") or type(self.seed) is not int or self.seed < 0:
            raise ValueError("Invalid backend or seed")
        if type(self.tx_power.enabled) is not bool or type(self.relay.enabled) is not bool:
            raise ValueError("Toggle flags require boolean YAML true/false, not strings")
        p=self.tx_power
        if not all(type(v) in (float,int) and math.isfinite(v) and v>0
                   for v in (p.min_w,p.fixed_w,p.max_w)):
            raise ValueError("Power bounds must be positive finite Watts")
        if not (p.min_w<=p.fixed_w<=p.max_w):
            raise ValueError("Require min_w <= fixed_w <= max_w")
        if self.relay.semantics!="learned_peer_destination":
            raise NotImplementedError("Learned GCS packet next-hop needs a separate route kernel")
        if self.backend=="warp" and (p.enabled or self.relay.enabled):
            raise NotImplementedError(
                "Warp V151 only supports XY+fixed 0.1W+compact3; new actions are CPU-only. "
                "Cannot silently ignore TX power or learned peer selection.")

def _exact_keys(obj,keys,label):
    if not isinstance(obj,dict) or set(obj)!=set(keys):
        raise ValueError(f"{label} expects exactly {sorted(keys)}")

def load_profile(path):
    d=yaml.safe_load(Path(path).read_text())
    _exact_keys(d,("schema_version","backend","seed","movement_xy","tx_power","relay"),"root")
    _exact_keys(d["tx_power"],("enabled","fixed_w","min_w","max_w"),"tx_power")
    _exact_keys(d["relay"],("enabled","semantics"),"relay")
    x=Profile(d["schema_version"],d["backend"],d["seed"],d["movement_xy"],
              Power(**d["tx_power"]),Relay(**d["relay"]))
    x.validate()
    return x

def frozen_integrity(repo):
    for file,sha in (
        ("research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",V103_SHA),
        ("uav_network/algorithms/baselines/canonical_continuous.py",CANONICAL_SHA)
    ):
        if hashlib.sha256((repo/file).read_bytes()).hexdigest()!=sha:
            raise RuntimeError("Frozen checksum mismatch: "+file)

def cpu_components(profile,repo,algorithm="matd3"):
    """Create a real CPU world and learner for the selected two toggles."""
    if profile.backend!="cpu":
        raise ValueError("cpu_components requires backend=cpu")
    profile.validate()
    if algorithm not in ("matd3","masac"):
        raise ValueError("Algorithm must be MATD3 or MASAC")
    repo=Path(repo)
    frozen_integrity(repo)
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from zhang_xue.learners.actor_adapter import encode_actor_input_scalable
    from uav_network.algorithms.configuration.loader import load_learner_config
    from uav_network.algorithms.baselines.canonical_continuous import (
        CanonicalContinuousMATD3,CanonicalContinuousMASAC)
    from uav_network.algorithms.baselines.v152_canonical_power import (
        CanonicalContinuousMATD3 as PowerMATD3, CanonicalContinuousMASAC as PowerMASAC)
    from uav_network.algorithms.matd3.learner import MATD3 as HybridMATD3
    from uav_network.algorithms.masac.learner import MASAC as HybridMASAC
    rawcfg=load_scenario(repo/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml")
    world=replace(rawcfg,
          enable_tx_power_control=profile.tx_power.enabled,
          tx_power_min_w=float(profile.tx_power.min_w),
          tx_power_max_w=float(profile.tx_power.max_w),
          tx_power_w=float(profile.tx_power.fixed_w),
          comm_action_mode="per_peer" if profile.relay.enabled else "compact_3",
          enable_peer_dissemination=profile.relay.enabled,
          enable_data_mule_forwarding=profile.relay.enabled)
    # EnvConfigV54 validates automatically on dataclass construction.
    env=ZhangXue7NodePacketEnv(world,seed=profile.seed)
    raw,_,mask=env.reset(seed=profile.seed)
    enc=encode_actor_input_scalable(raw,mask)
    assert enc.shape==(6,550+profile.discrete_options)
    learner_cfg=load_learner_config(repo/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml")
    learner_cfg.network.power_control="learned" if profile.tx_power.enabled else "fixed"
    learner_cfg.network.destination_mode="per_peer" if profile.relay.enabled else "compact_3"
    learner_cfg.continuous_dim=profile.continuous_dim
    if profile.tx_power.enabled and not profile.relay.enabled:
        learner_cfg.masac.target_continuous_entropy=-3.0
    learner_cfg.validate()
    idx=0 if algorithm=="matd3" else 1
    classes={
       (False,False):(CanonicalContinuousMATD3,CanonicalContinuousMASAC),
       (True,False):(PowerMATD3,PowerMASAC),
       (False,True):(HybridMATD3,HybridMASAC),
       (True,True):(HybridMATD3,HybridMASAC)
    }
    model=classes[(profile.tx_power.enabled,profile.relay.enabled)][idx](
       learner_cfg,enc.shape[-1],enc.size,device="cpu")
    return env,model,enc,mask

def cpu_one_step(profile,repo,algorithm="matd3"):
    import numpy as np
    from zhang_xue.learners.actor_adapter import step_from_policy_action,decode_tx_power_w
    env,model,encoded,mask=cpu_components(profile,repo,algorithm)
    if hasattr(model,"act"):
        action=model.act(encoded,deterministic=True)
    else:
        from uav_network.algorithms.core.action_types import Action
        batched=model.act_batch(encoded[None],deterministic=True)
        action=Action(batched.continuous[0],batched.destination[0])
    a=np.asarray(action.continuous)
    d=np.asarray(action.destination)
    if a.shape!=(6,profile.continuous_dim) or d.shape!=(6,):
        raise RuntimeError("Actor action shape mismatch")
    if not np.all(mask[np.arange(6),d]>0):
        raise RuntimeError("Actor produced illegal peer destination")
    result=step_from_policy_action(env,action,mask,
         power_control="learned" if profile.tx_power.enabled else "fixed")
    powers=(decode_tx_power_w(a,p_min_w=profile.tx_power.min_w,
               p_max_w=profile.tx_power.max_w).tolist() if profile.tx_power.enabled
            else [float(profile.tx_power.fixed_w)]*6)
    return {"profile":profile.label,"algorithm":algorithm,"cpu_step_pass":True,
            "continuous_dim":a.shape[-1],"discrete_options":mask.shape[-1],
            "actor_discrete":d.tolist(),"tx_power_w":powers,
            "reward":float(result[3]),"terminated":bool(result[4]),
            "truncated":bool(result[5]),
            "routing":"peer data destination is learned only when relay.enabled; GCS packet next-hop remains HELLO/DV"}
