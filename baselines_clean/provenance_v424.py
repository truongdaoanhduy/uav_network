"""Bind V424 actors to the scientific world, independently of seeds and pool size."""
from dataclasses import asdict
import json


def world_contract_v424(world):
    from scripts.gpu.one_hop_checkpoint_v383 import source_digest
    params = asdict(world.params)
    # Evaluation deliberately uses independent maps and a different cohort size.
    params.pop("envs")
    params.pop("seed")
    return json.loads(json.dumps(dict(source_digest=source_digest(), params=params)))
