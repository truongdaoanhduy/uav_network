"""V304 immutable source/config/algorithm manifest for a V298 world.

Created AFTER scenario/CLI overrides have been applied and validated, and
BEFORE expensive world construction/training; no simulator semantics changed.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path


def make_effective_manifest(*, params, args, source_sha256: str,
                            git_commit: str | None, git_dirty: bool,
                            upstream_contract: dict | None = None) -> dict:
    overrides=list(args.scenario_set)
    names={}
    for item in overrides:
        key,sep,value=item.partition('=')
        if not sep:
            raise ValueError(f'invalid scenario override {item!r}')
        if key in names and names[key]!=value:
            raise ValueError(f'conflicting scenario override for {key!r}: {names[key]!r} versus {value!r}')
        names[key]=value
    body={
        'schema':'v304_effective_world_v1',
        'scenario_path':str(Path(args.scenario).resolve()),
        'scenario_sha256':source_sha256,
        'git_commit':git_commit,
        'git_dirty_at_start':bool(git_dirty),
        'envs':int(args.envs),
        'seed':int(args.seed),
        'scenario_overrides_in_order':overrides,
        'algorithm':str(args.algorithm),
        'learner_config':str(Path(args.learner_config).resolve()),
        'actor_observation_mode':str(args.actor_observation_mode),
        'matd3_reference_v295':bool(args.matd3_reference_v295),
        'learned_communication':bool(args.learned_communication),
        'force_action':bool(args.zhang_force_action),
        'no_shield':bool(args.zhang_reward_no_shield),
        'zhang_reward_align_v288':bool(args.zhang_reward_align_v288),
        'world_params':asdict(params),
    }
    # V309 adds upstream source provenance only for the new opt-in; the V304
    # manifest bytes/hash for historical V298 runs stay backward compatible.
    if getattr(args, "v309_uavnetsim_borrowed_core", False):
        if upstream_contract is None:
            raise ValueError("V309 effective manifest requires validated upstream source contract")
        body["v309_uavnetsim_borrowed_core"] = True
        body["v309_upstream_contract"] = upstream_contract
    if getattr(args, "v311_uavnetsim_single_source", False):
        from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE, SOURCE_HASHES
        body["v311_uavnetsim_single_source"] = True
        body["v311_upstream_values"] = dict(SOURCE)
        body["v311_upstream_files"] = dict(SOURCE_HASHES)
    if getattr(args, "v312_upstream_routing", None):
        body["v312_upstream_routing"] = args.v312_upstream_routing
        from scripts.gpu.v312_uavnetsim_routing_contract import ROUTING_SOURCE_FILES
        from hashlib import sha256
        upstream = Path(__file__).resolve().parents[2] / "third_party/UavNetSim"
        body["v312_routing_source_hashes"] = {
            name: sha256((upstream / name).read_bytes()).hexdigest()
            for name in ROUTING_SOURCE_FILES
        }
    serialized=json.dumps(body,ensure_ascii=False,sort_keys=True,
                          allow_nan=False,separators=(',',':'))
    return dict(body,manifest_sha256=hashlib.sha256(serialized.encode('utf-8')).hexdigest())


def write_effective_manifest(output_path: Path, manifest: dict)->Path:
    output=Path(output_path).with_suffix('.effective.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    # Create once, never silently overwrite the provenance of a prior run.
    with output.open('x',encoding='utf-8') as f:
        f.write(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return output
